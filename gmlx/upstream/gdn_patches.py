"""Runtime patches for the gated-delta (Qwen3-Next / Qwen3.5) family.

Split-GDN module fixup, the fused decode/verify Metal kernels, the qwen3.5
MTP-verify guards, and the check that a GGUF's gated-delta layers carry
the tiled V-head order. Each installer is install-once and kill-switchable
via its GMLX_* env flag.
"""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn


import atexit
import os
import sys
import threading
from functools import lru_cache
from typing import Any, Callable, NamedTuple, cast

import gmlx.load.loadlog as loadlog
from gmlx.envflags import env_bool, env_int
from gmlx.load.hadamard_modules import is_folded, shared_linears
from gmlx.load.out_scale import cat_out_scale, set_out_scale
from .patching import ClassPatch, link


def _metal_kernel(**kwargs) -> Callable[..., list[mx.array]]:
    """``mx.fast.metal_kernel``, typed: the mlx stub returns ``object``."""
    return cast(Callable[..., list[mx.array]], mx.fast.metal_kernel(**kwargs))


def gpu_active() -> bool:
    """Metal kernels dispatch only while the default device is the GPU."""
    return mx.default_device() == mx.gpu


@lru_cache(maxsize=None)
def gdn_sg(B: int) -> int:
    """Norm-group count of the fused GDN decode kernel (and its launch
    divisor). The decode kernel sums output squares in ``gdn_sg(B)`` groups
    of ``Dv // gdn_sg(B)`` rows, keeping one fixed norm reduction order.

    ``mx.fast.metal_kernel`` emits no ``max_total_threads_per_threadgroup``
    launch bound, so the compiled pipeline's thread ceiling is register-
    allocation dependent; the M1 Max compiled a 16-simdgroup pipeline to a
    448-thread ceiling and a 512-thread launch threw at eval. M1/M2 stay at
    8 simdgroups (256 threads); override with ``GMLX_GDN_SG`` (restart
    required: the cache reads the env once per process).
    """
    forced = env_int("GMLX_GDN_SG", 0)
    if forced > 0:
        return forced
    from gmlx.load.dtypes import gpu_arch_gen

    gen = gpu_arch_gen()
    if 0 < gen < 15:
        return 8
    return 16 if B == 1 else 32


# One-shot routing dump for the GDN call: which branch each distinct
# (S, B, sink, mask) shape takes. GMLX_GDN_ROUTE_DEBUG=1.
_ROUTE_DEBUG = env_bool("GMLX_GDN_ROUTE_DEBUG", False)
_route_logged: set = set()
# Call counts per (which, S, B, mask, branch). The decode-width histogram this
# yields is the only record of live batch width on the NON-MTP arm, which has
# no round log -- without it a gated-vs-baseline comparison cannot tell a real
# regression from an arm that simply never reached the same width.
_route_counts: dict = {}


_route_calls = [0]
# Dump cadence in GDN calls. The harness SIGTERMs servers, which does not run
# atexit, so the histogram has to land in the log while the process is alive.
_ROUTE_DUMP_EVERY = 2000


def _log_gdn_route_once(which, S, B, sink, mask, taken):
    key = (which, S, B, sink is not None, type(mask).__name__, taken)
    _route_counts[key] = _route_counts.get(key, 0) + 1
    _route_calls[0] += 1
    if _route_calls[0] % _ROUTE_DUMP_EVERY == 0:
        _dump_gdn_route_counts()
    if key in _route_logged:
        return
    _route_logged.add(key)
    print(f"[gdn] route {which}: S={S} B={B} sink={sink is not None} "
          f"mask={type(mask).__name__} -> {taken}", file=sys.stderr, flush=True)


# Single-slot memo for "does this mask exclude anything". Every GDN layer in a
# step is handed the same mask object, so one verdict per step covers all of
# them; holding the reference keeps the identity check honest against id reuse.
_noop_mask_memo: tuple = (None, False)


def _mask_excludes_nothing(mask, cache=None) -> bool:
    """True when `mask` admits every entry, so a kernel that ignores masks is
    still correct. At S=1 the recurrent ssm mask is all-true by construction
    (each live row contributes one real token; left padding is history, not
    input), but a row that is fully padded would make it false and must keep
    the stock path. The model builds the mask from the batch's padding, which
    every recurrent cache of the batch carries, so an ``ArraysCache`` answers
    from its host-side bounds and the decode loop never reads the mask back
    (a read waits behind the step in flight). A mask from anywhere else is
    read once per array."""
    global _noop_mask_memo
    if _noop_mask_memo[0] is mask:
        return _noop_mask_memo[1]
    probe = getattr(cache, "mask_excludes_nothing", None)
    if probe is not None:
        verdict = bool(probe(mask.shape[-1] if mask.ndim > 1 else 1))
    elif mask.dtype == mx.bool_:
        verdict = bool(mx.all(mask).item())
    else:
        verdict = bool(mx.all(mask >= 0).item())
    _noop_mask_memo = (mask, verdict)
    return verdict


_mask_described: set = set()


def _describe_blocking_mask_once(which, S, B, mask):
    """When a mask is what costs this layer the fused kernel, report whether it
    actually masks anything. An all-true mask at S=1 blocks the fast path while
    excluding nothing."""
    if not isinstance(mask, mx.array):
        return
    key = (which, S, B, tuple(mask.shape), str(mask.dtype))
    if key in _mask_described:
        return
    _mask_described.add(key)
    if mask.dtype == mx.bool_:
        blocked = int((~mask).sum())
    else:
        blocked = int((mask < 0).sum())
    print(f"[gdn] blocking mask {which}: S={S} B={B} shape={tuple(mask.shape)} "
          f"dtype={mask.dtype} excluded_entries={blocked} of {mask.size} "
          f"({'NO-OP -> fused path lost for nothing' if blocked == 0 else 'real'})",
          file=sys.stderr, flush=True)


@atexit.register
def _dump_gdn_route_counts():
    if not _ROUTE_DEBUG or not _route_counts:
        return
    # Decode steps only (S == 1); per-layer calls, so divide by layer count for
    # rounds. Prefill chunks (S > 1) are reported separately.
    print("[gdn] route histogram (calls, S=1 decode):", file=sys.stderr)
    for key in sorted(_route_counts, key=lambda k: (-_route_counts[k], str(k))):
        which, S, B, sink, mask, taken = key
        if S != 1:
            continue
        print(f"[gdn]   {which} B={B} sink={sink} mask={mask} -> {taken}: "
              f"{_route_counts[key]} calls", file=sys.stderr)
    print("[gdn] route histogram (calls, S>1 prefill):", file=sys.stderr)
    for key in sorted(_route_counts, key=lambda k: (-_route_counts[k], str(k))):
        which, S, B, sink, mask, taken = key
        if S == 1:
            continue
        print(f"[gdn]   {which} S={S} B={B} -> {taken}: "
              f"{_route_counts[key]} calls", file=sys.stderr, flush=True)


# GGUF V-head order


def gguf_v_heads_tiled(config: dict) -> bool:
    """Whether a GGUF of this config stores its gated-delta V heads tiled.

    convert_hf_to_gguf reorders V heads from grouped to tiled when
    ``linear_num_key_heads != linear_num_value_heads``:
        grouped (HF): [G0_v0 G0_v1 G0_v2 G1_v0 G1_v1 G1_v2 ...]
        tiled (GGUF): [G0_v0 G1_v0 ... GN_v0 G0_v1 G1_v1 ... GN_v1 ...]
    V head hv then reads K head hv % Hk, not hv // (Hv / Hk). The
    synthesized config carries ``kv_head_layout="tiled"``, each gated-delta
    layer reads it into ``gdn_kv_tiled`` and passes it to its scan, so the
    order belongs to the model and a process holds models of both orders.

    qwen3_next is excluded despite its asymmetric heads (16 k / 32 v): its
    GGUFs keep V heads in HF grouped order (the legacy fused ssm_in layout is
    the raw HF tensor, and the newer split converter's de-interleave preserves
    group order). qwen4_exp is excluded too: its V heads are tiled on the
    wire, and its GatedDeltaNet tiles q/k itself before the scan.
    """
    if config.get("model_type") in ("qwen3_next", "qwen4_exp"):
        return False
    k = config.get("linear_num_key_heads", 0)
    v = config.get("linear_num_value_heads", 0)
    return k > 0 and v > 0 and k != v


def require_tiled_gdn(model, config: dict) -> None:
    """Refuse a GGUF load whose gated-delta layers would pair their heads
    in the grouped order. Such a load gives wrong text with no error: the
    no-cache forward looks fine and decode degrades to repetition. It
    happens when the config lost ``kv_head_layout`` on its way to the model
    classes, or a layer class does not read it. A container config holds
    the head counts under ``text_config``."""
    if "linear_num_key_heads" not in config:
        text = config.get("text_config")
        if isinstance(text, dict):
            config = text
    if not gguf_v_heads_tiled(config):
        return
    grouped = sorted({
        f"{type(m).__module__}.{type(m).__name__}"
        for m in model.modules()
        if hasattr(m, "num_k_heads") and hasattr(m, "num_v_heads")
        and m.num_k_heads != m.num_v_heads
        and not getattr(m, "gdn_kv_tiled", False)})
    if grouped:
        raise RuntimeError(
            "this GGUF stores its gated-delta V heads tiled "
            f"({config.get('linear_num_key_heads')} K heads, "
            f"{config.get('linear_num_value_heads')} V heads), and "
            f"{', '.join(grouped)} would pair them in the grouped order: "
            "kv_head_layout did not reach the layer from the config "
            f"(the config has {config.get('kv_head_layout')!r})")


def _patch_qwen3next_split_gdn(model) -> None:
    """Restructure qwen3_next GDN modules for the split GGUF wire layout.

    The current llama.cpp converter de-interleaves each gated-delta
    ``in_proj_qkvz`` into ``attn_qkv`` (q|k|v rows, flat head-major with group
    order preserved) and ``attn_gate`` (z). mlx-lm's class wants the fused
    per-k-head-interleaved tensor; re-fusing would be a row re-interleave on
    quantized blocks, so instead each GDN gets split ``in_proj_qkv`` /
    ``in_proj_z`` Linears (the qwen3.5 names the canonical remap targets) and
    a forward that skips the runtime de-interleave: the split projection's
    output already is the ``mixed_qkv`` concat the stock forward rebuilds, and
    z comes straight out in ``(B, S, num_v_heads, head_v_dim)`` group order.
    ``in_proj_ba`` stays fused on both sides and keeps its stock split.

    Per-instance and structural: ``__class__`` is swapped to a subclass of the
    stock GDN; no mlx-lm module globals are touched, so it cannot leak into
    qwen3.5/mlx-vlm loads in the same process.
    Must run before sanitize/leaf-swap so the remapped weights land on the
    new modules and the fused module leaves no unfilled params.
    """
    from gmlx._vendor.mlx_lm.models.gated_delta import gated_delta_update
    from gmlx._vendor.mlx_lm.models.qwen3_next import Qwen3NextGatedDeltaNet

    class _SplitGDN(Qwen3NextGatedDeltaNet):
        def __call__(self, inputs, mask=None, cache=None):
            B, S, _ = inputs.shape
            mixed_qkv = self.in_proj_qkv(inputs)
            z = self.in_proj_z(inputs).reshape(B, S, -1, self.head_v_dim)
            mixed_ba = self.in_proj_ba(inputs).reshape(B, S, self.num_k_heads, -1)
            b, a = mx.split(mixed_ba, [self.num_v_heads // self.num_k_heads], axis=-1)
            b = b.reshape(B, S, self.num_v_heads)
            a = a.reshape(B, S, self.num_v_heads)

            # From here on: byte-identical to the stock __call__ tail.
            if cache is not None and cache[0] is not None:
                conv_state = cache[0]
            else:
                conv_state = mx.zeros(
                    (B, self.conv_kernel_size - 1, self.conv_dim),
                    dtype=inputs.dtype,
                )

            if mask is not None:
                mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
            conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)

            if cache is not None:
                n_keep = self.conv_kernel_size - 1
                if cache.lengths is not None:
                    ends = mx.clip(cache.lengths, 0, S)
                    positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                    cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
                else:
                    cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])

            conv_out = nn.silu(self.conv1d(conv_input))

            q, k, v = [
                t.reshape(B, S, h, d)
                for t, h, d in zip(
                    mx.split(conv_out, [self.key_dim, 2 * self.key_dim], -1),
                    [self.num_k_heads, self.num_k_heads, self.num_v_heads],
                    [self.head_k_dim, self.head_k_dim, self.head_v_dim],
                )
            ]

            state = cache[1] if cache else None
            inv_scale = k.shape[-1] ** -0.5
            q = (inv_scale**2) * mx.fast.rms_norm(q, None, 1e-6)
            k = inv_scale * mx.fast.rms_norm(k, None, 1e-6)

            out, state = gated_delta_update(
                q,
                k,
                v,
                a,
                b,
                self.A_log,
                self.dt_bias,
                state,
                mask,
                use_kernel=not self.training,
            )

            if cache is not None:
                cache[1] = state
                cache.advance(S)

            out = self.norm(out, z)
            return self.out_proj(out.reshape(B, S, -1))

    n = 0
    for m in model.modules():
        if not isinstance(m, Qwen3NextGatedDeltaNet):
            continue
        m.in_proj_qkv = nn.Linear(
            m.hidden_size, 2 * m.key_dim + m.value_dim, bias=False
        )
        m.in_proj_z = nn.Linear(m.hidden_size, m.value_dim, bias=False)
        del m.in_proj_qkvz  # leaves no unfilled params for strict-load
        m.__class__ = _SplitGDN
        n += 1
    loadlog.verbose_print(
        f"[patch] qwen3_next: split GDN in_proj (attn_qkv/attn_gate wire "
        f"layout) on {n} layers"
    )


# Fused gated-delta decode step (runtime patch)
#
# The gated-delta decode step (S=1) is a strictly serial chain of tiny ops:
# depthwise causal conv (K taps) -> silu -> split q/k/v -> rms_norm(q) -> rms_norm(k)
# -> compute g/beta -> single recurrent scan step -> gated output norm. Each op is
# a separate Metal launch whose launch latency sits on the critical path.
#
# Fusing the whole chain into one kernel collapses ~6 serial launches into one.
# The win is launch-latency-bound, so it only materialises when the surrounding
# per-layer matmuls are too cheap to hide those launches behind -- i.e. on MoE
# models, whose decode activates only a few experts per token (sparse, small
# matmuls). On dense models the full per-layer matmuls already overlap the chain's
# launches, so the fused kernel is a wash there and is left opt-in per instance.
#
# The kernel runs the conv/silu/norms in fp32 and matches the recurrence op order
# of the stock scan kernel; it is fp32-accurate (it tracks an fp32 reference to
# ~1e-7 on the state) rather than bit-identical to the stock bf16-intermediate
# path, so greedy output can differ from stock only at near-ties.
#
# The gated-delta kernels of this file write their math out:
# metal::fast::exp, log and rsqrt, and metal::precise::divide, the forms
# MLX's JIT gives the bare calls and "/" (the same bits on every float32
# input), and the decode norm's squares as metal::fma, the form it
# contracts them to, so their bits do not depend on the compile mode.

_GDN_FUSED_DECODE_TEMPLATE = r"""
    constexpr int n_per_t = Dk / 32;
    constexpr int key_dim = Hk * Dk;
    constexpr int value_dim = Hv * Dv;
    constexpr int conv_dim = 2 * key_dim + value_dim;
    constexpr int n_dv = Dv / SG;
    const float inv_scale = metal::fast::rsqrt((float)Dk);

    uint lane = thread_position_in_threadgroup.x;
    uint sg   = thread_position_in_threadgroup.y;
    uint n = thread_position_in_grid.z;
    uint b_idx = n / Hv;
    uint hv_idx = n % Hv;
    uint hk_idx = TILED ? (hv_idx % Hk) : (hv_idx / (Hv / Hk));

    threadgroup float q_sh[Dk];
    threadgroup float k_sh[Dk];
    threadgroup float v_sh[Dv];
    threadgroup float g_sh_arr[NG];
    threadgroup float g_val_sh;
    threadgroup float beta_val_sh;

/*CI*/
    if (sg == 0) {
        float qn[n_per_t], kn[n_per_t];
        float qsq = 0.0f, ksq = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
            int dk = n_per_t * lane + i;
            int qch = hk_idx * Dk + dk;
            int kch = key_dim + hk_idx * Dk + dk;
            float qa = 0.0f, ka = 0.0f;
            for (int w = 0; w < K_size; ++w) {
                qa += CI(w, qch) * conv_weight[w * conv_dim + qch];
                ka += CI(w, kch) * conv_weight[w * conv_dim + kch];
            }
            if (CONV_BF16) { qa = (float)(InT)qa; ka = (float)(InT)ka; }
            float qs = qa * metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-qa));
            float ks = ka * metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-ka));
            qn[i] = qs; kn[i] = ks; qsq += qs * qs; ksq += ks * ks;
        }
        qsq = simd_sum(qsq); ksq = simd_sum(ksq);
        float qscale = inv_scale * inv_scale
            * metal::fast::rsqrt(metal::precise::divide(qsq, (float)Dk) + 1e-6f);
        float kscale = inv_scale
            * metal::fast::rsqrt(metal::precise::divide(ksq, (float)Dk) + 1e-6f);
        for (int i = 0; i < n_per_t; ++i) {
            q_sh[n_per_t * lane + i] = qn[i] * qscale;
            k_sh[n_per_t * lane + i] = kn[i] * kscale;
        }
/*CS_QK*/
    }
    if (sg == (SG > 1 ? 1u : 0u)) {
        float bv, av;
        if (BA_FOLD == 2) {
            const int is_a = lane >= 16 ? 1 : 0;
            const int lr = (int)lane & 15;
            const int row_bytes = (XK / 32) * 34;
            const device uint8_t* wr = ((const device uint8_t*)ba_in)
                + (size_t)(is_a * Hv + hv_idx) * row_bytes;
            auto xr = x_in + (size_t)b_idx * XK;
            float res = 0.0f;
            for (int k0 = 0; k0 < XK; k0 += 128) {
                const int kg = k0 + lr * 8;
                const int blk = kg >> 5;
                const int within = kg & 31;
                const device uint8_t* blk_p = wr + blk * 34;
                const float d = float(*(const device half*)blk_p);
                const device char* qp = (const device char*)(blk_p + 2 + within);
                float partial = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    partial = metal::fma((float)xr[kg + j], (float)qp[j], partial);
                res = metal::fma(d, partial, res);
            }
            for (int off = 8; off >= 1; off >>= 1) res += simd_shuffle_xor(res, (ushort)off);
            float ra = simd_shuffle_down(res, (ushort)16);
            bv = (float)(TX)res; av = (float)(TX)ra;
        } else if (BA_FOLD == 1) {
            float res = 0.0f;
            if (lane < 16) {
                int lr = (int)lane & 7;
                auto xr = x_in + (size_t)b_idx * XK;
                auto wr = ba_in + (size_t)(lane < 8 ? hv_idx : Hv + hv_idx) * XK;
                for (int k0 = 0; k0 < XK; k0 += 64) {
                    int k = k0 + lr * 8;
                    float acc = 0.0f;
                    for (int j = 0; j < 8; ++j)
                        if (k + j < XK) acc += (float)wr[k + j] * (float)xr[k + j];
                    res += acc;
                }
            }
            for (int off = 4; off >= 1; off >>= 1) res += simd_shuffle_down(res, (ushort)off);
            float ra = simd_shuffle_down(res, (ushort)8);
            bv = (float)(TX)res; av = (float)(TX)ra;
        } else {
            bv = (float)b[(size_t)b_idx * Hv + hv_idx];
            av = (float)a[(size_t)b_idx * Hv + hv_idx];
        }
        if (lane == 0) {
            float ab = av + dt_bias[hv_idx];
            float sp = ab > 20.0f ? ab : metal::fast::log(1.0f + metal::fast::exp(ab));
            g_val_sh = metal::fast::exp(-metal::fast::exp(A_log[hv_idx]) * sp);
            beta_val_sh = metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-bv));
        }
    }

    for (int td = (int)lane; td < n_dv; td += 32) {
        int dv = (int)sg * n_dv + td;
        int vch = 2 * key_dim + hv_idx * Dv + dv;
        float va = 0.0f;
        for (int w = 0; w < K_size; ++w)
            va += CI(w, vch) * conv_weight[w * conv_dim + vch];
        if (CONV_BF16) va = (float)(InT)va;
        v_sh[dv] = va * metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-va));
/*CS_V*/
    }

    constexpr int n4 = VEC4 ? 4 : 0;
    float st_cur[RIF][n_per_t];
    #pragma unroll
    for (int r = 0; r < RIF; ++r) {
        int dv = (int)sg * n_dv + r;
        auto i_state = state_in + ((size_t)(n * Dv + dv)) * Dk;
        if (VEC4) {
            float4 v4 = *(const device float4*)(i_state + 4 * lane);
            for (int i = 0; i < n4; ++i) st_cur[r][i] = v4[i];
        } else {
            for (int i = 0; i < n_per_t; ++i) st_cur[r][i] = (float)i_state[n_per_t * lane + i];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    float g = g_val_sh;
    float beta = beta_val_sh;
    float qn[n_per_t], kn[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
        qn[i] = q_sh[n_per_t * lane + i];
        kn[i] = k_sh[n_per_t * lane + i];
    }

    for (int td = 0; td < n_dv; td += RIF) {
        float st_nxt[RIF][n_per_t];
        if (td + RIF < n_dv) {
            #pragma unroll
            for (int r = 0; r < RIF; ++r) {
                int dv = (int)sg * n_dv + td + RIF + r;
                auto i_state = state_in + ((size_t)(n * Dv + dv)) * Dk;
                if (VEC4) {
                    float4 v4 = *(const device float4*)(i_state + 4 * lane);
                    for (int i = 0; i < n4; ++i) st_nxt[r][i] = v4[i];
                } else {
                    for (int i = 0; i < n_per_t; ++i) st_nxt[r][i] = (float)i_state[n_per_t * lane + i];
                }
            }
        }
/*REPLAY*/
        float mem[RIF];
        #pragma unroll
        for (int r = 0; r < RIF; ++r) {
            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) { st_cur[r][i] *= g; kv_mem += st_cur[r][i] * kn[i]; }
            mem[r] = kv_mem;
        }
        if (RIF == 2) {
            float2 m2 = simd_sum(float2(mem[0], mem[RIF - 1]));
            mem[0] = m2.x;
            mem[RIF - 1] = m2.y;
        } else {
            for (int r = 0; r < RIF; ++r) mem[r] = simd_sum(mem[r]);
        }
        float outv[RIF];
        #pragma unroll
        for (int r = 0; r < RIF; ++r) {
            int dv = (int)sg * n_dv + td + r;
            float delta = (v_sh[dv] - mem[r]) * beta;
            float o = 0.0f;
            for (int i = 0; i < n_per_t; ++i) { st_cur[r][i] += kn[i] * delta; o += st_cur[r][i] * qn[i]; }
            outv[r] = o;
        }
        if (RIF == 2) {
            float2 o2 = simd_sum(float2(outv[0], outv[RIF - 1]));
            outv[0] = o2.x;
            outv[RIF - 1] = o2.y;
        } else {
            for (int r = 0; r < RIF; ++r) outv[r] = simd_sum(outv[r]);
        }
        #pragma unroll
        for (int r = 0; r < RIF; ++r) {
            int dv = (int)sg * n_dv + td + r;
            auto o_state = state_out + ((size_t)(n * Dv + dv)) * Dk;
            if (VEC4) {
                float4 v4(0.0f);
                for (int i = 0; i < n4; ++i) v4[i] = st_cur[r][i];
                *(device float4*)(o_state + 4 * lane) = v4;
            } else {
                for (int i = 0; i < n_per_t; ++i) o_state[n_per_t * lane + i] = (StT)st_cur[r][i];
            }
            if (lane == 0) v_sh[dv] = outv[r];
        }
        if (td + RIF < n_dv) {
            #pragma unroll
            for (int r = 0; r < RIF; ++r)
                for (int i = 0; i < n_per_t; ++i) st_cur[r][i] = st_nxt[r][i];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint t = sg * 32 + lane;
    for (uint gi = t; gi < (uint)NG; gi += SG * 32) {
        float s = 0.0f;
        for (int i = 0; i < GS; ++i) { float o = v_sh[gi * GS + i]; s = metal::fma(o, o, s); }
        g_sh_arr[gi] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int s = 0; s < NG; ++s) tot += g_sh_arr[s];
    float rms_denom = metal::fast::rsqrt(metal::precise::divide(tot, (float)Dv) + 1e-6f);

    for (uint r = t; r < (uint)Dv; r += SG * 32) {
        float xn = v_sh[r] * rms_denom * (float)norm_weight[r];
        float zv = Z_AT(r);
        float sig = metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-zv));
        float gate = GATE_SIGMOID ? sig : zv * sig;
        y[(size_t)n * Dv + r] = (InT)(gate * xn);
    }
"""

# The decode step after a verify round whose state is still a pending
# replay (see set_gdn_replay): each state row first replays the R recorded
# positions, the same float ops the verify scan ran.
_GDN_DECODE_REPLAY = r"""
        for (int p = 0; p < R[b_idx]; ++p) {
            uint rb = ((uint)b_idx * (uint)rd_shape[1] + p) * Hv + hv_idx;
            float gp = rg[rb];
            float kp[n_per_t];
            for (int i = 0; i < n_per_t; ++i) kp[i] = rk[rb * Dk + n_per_t * lane + i];
            for (int r = 0; r < RIF; ++r) {
                int dv = (int)sg * n_dv + td + r;
                float dp = rd[rb * Dv + dv];
                for (int i = 0; i < n_per_t; ++i) {
                    st_cur[r][i] *= gp;
                    st_cur[r][i] += kp[i] * dp;
                }
            }
        }
"""

# The conv window: one [K, C] input (conv_input), or the cached K - 1 rows
# (conv_state) and the step's row (qkv) read in place, with the next
# window's rows written to conv_out by one thread a channel. The same
# float ops either way; the split form drops the concatenate and slice
# copies.
_GDN_CI_JOINED = """    auto ci = conv_input + (size_t)b_idx * K_size * conv_dim;
#define CI(w, ch) ((float)ci[(w) * conv_dim + (ch)])
#define Z_AT(r) ((float)z[(size_t)n * Dv + (r)])
"""
_GDN_CI_SPLIT = """    auto cs = conv_state + (size_t)b_idx * (K_size - 1) * conv_dim;
    auto cq = qkv + (size_t)b_idx * conv_dim;
    auto co = conv_out + (size_t)b_idx * (K_size - 1) * conv_dim;
#define CI(w, ch) ((w) < K_size - 1 ? (float)cs[(w) * conv_dim + (ch)] \\
                                    : (float)cq[(ch)])
#define Z_AT(r) ((float)z[(size_t)n * Dv + (r)])
"""
_GDN_CI_SPLIT_PACKED = """    auto cs = conv_state + (size_t)b_idx * (K_size - 1) * conv_dim;
    auto cq = qkv + (size_t)b_idx * (conv_dim + Hv * Dv);
    auto co = conv_out + (size_t)b_idx * (K_size - 1) * conv_dim;
#define CI(w, ch) ((w) < K_size - 1 ? (float)cs[(w) * conv_dim + (ch)] \\
                                    : (float)cq[(ch)])
#define Z_AT(r) ((float)cq[conv_dim + hv_idx * Dv + (r)])
"""
_GDN_CS_QK = """        if (TILED ? hv_idx < (uint)Hk : hv_idx % (Hv / Hk) == 0) {
            for (int i = 0; i < n_per_t; ++i) {
                int qch = hk_idx * Dk + n_per_t * lane + i;
                int kch = key_dim + qch;
                for (int w = 0; w + 1 < K_size; ++w) {
                    co[w * conv_dim + qch] = (InT)CI(w + 1, qch);
                    co[w * conv_dim + kch] = (InT)CI(w + 1, kch);
                }
            }
        }
"""
_GDN_CS_V = """        for (int w = 0; w + 1 < K_size; ++w)
            co[w * conv_dim + vch] = (InT)CI(w + 1, vch);
"""


def _gdn_decode_src(replay: bool, split: bool, packed: bool = False) -> str:
    """Single-threadgroup-a-head decode kernel with software-pipelined state
    loads (RIF), shared q/k/v staging, and optional inline b/a projection."""
    src = _GDN_FUSED_DECODE_TEMPLATE.replace(
        "/*REPLAY*/\n", _GDN_DECODE_REPLAY if replay else "")
    ci = (_GDN_CI_SPLIT_PACKED if packed else _GDN_CI_SPLIT) if split else _GDN_CI_JOINED
    src = src.replace("/*CI*/\n", ci)
    src = src.replace("/*CS_QK*/\n", _GDN_CS_QK if split else "")
    return src.replace("/*CS_V*/\n", _GDN_CS_V if split else "")


_GDN_JOINED_INPUTS = ["conv_input", "conv_weight", "a", "b", "A_log",
                      "dt_bias", "state_in", "z", "norm_weight"]
_GDN_SPLIT_INPUTS = ["conv_state", "qkv", "conv_weight", "a", "b", "A_log",
                     "dt_bias", "state_in", "z", "norm_weight"]
_GDN_REPLAY_INPUTS = ["rd", "rk", "rg", "R"]


def _gdn_decode_kernel(replay: bool, split: bool, packed: bool = False):
    """The single-threadgroup RIF decode kernel: the window joined or split,
    with or without a pending replay. Outputs y, the state, and the next
    window (split only)."""
    return _metal_kernel(
        name=("gmlx_gated_delta_split_decode" if split
              else "gmlx_gated_delta_fused_decode")
        + ("_packed" if packed else "")
        + ("_replay" if replay else ""),
        input_names=(_GDN_SPLIT_INPUTS if split else _GDN_JOINED_INPUTS)
        + (_GDN_REPLAY_INPUTS if replay else []) + ["ba_in", "x_in"],
        output_names=["y", "state_out"] + (["conv_out"] if split else []),
        source=_gdn_decode_src(replay, split, packed=packed),
    )


def _gdn_ba_q8_weight(self, x: mx.array):
    """Return q8_0 ba_kq weight when eligible for inline BA_Q8 fold, else None."""
    ba_kq = _gdn_ba_kq(self)
    if (ba_kq is None
            or getattr(ba_kq, "kquant_type", None) != "q8_0"
            or getattr(ba_kq, "bias", None) is not None
            or getattr(ba_kq, "out_scale", None) is not None
            or x.shape[-1] % 128 != 0):
        return None
    w = getattr(ba_kq, "weight", None)
    if (w is None or w.dtype != mx.uint8 or w.ndim != 2
            or w.shape[0] != 2 * self.num_v_heads
            or w.shape[1] != (x.shape[-1] // 32) * 34):
        return None
    return w


_gdn_fused_decode_kernel = (
    _gdn_decode_kernel(False, False) if mx.metal.is_available() else None)
_gdn_fused_decode_replay_kernel = (
    _gdn_decode_kernel(True, False) if mx.metal.is_available() else None)
_gdn_split_decode_kernels = (
    tuple(_gdn_decode_kernel(r, True) for r in (False, True))
    if mx.metal.is_available()
    else None
)
_gdn_split_packed_decode_kernels = (
    tuple(_gdn_decode_kernel(r, True, packed=True) for r in (False, True))
    if mx.metal.is_available()
    else None
)


def _gdn_decode_sg(B: int, Hv: int, Dv: int) -> int:
    """Simdgroups per value head for the single-threadgroup RIF decode kernel.
    M1/M2 stay at 8 simdgroups (256 threads); M3+ uses 16 when B * Hv <= 16
    so small head counts saturate wide GPUs, and 8 otherwise."""
    forced = env_int("GMLX_GDN_SG", 0)
    if 0 < forced <= 16 and Dv % forced == 0:
        return forced
    from gmlx.load.dtypes import gpu_arch_gen

    gen = gpu_arch_gen()
    if 0 < gen < 15:
        want = 8
    elif B * Hv <= 16 and Dv % 32 == 0:
        want = 16
    elif B * Hv >= 384 and Dv % 4 == 0:
        want = 4
    else:
        want = 8
    while want > 1 and Dv % want != 0:
        want //= 2
    return want

_FUSED_DECODE_PATCH = ClassPatch()


@lru_cache(maxsize=None)
def _gdn_split_conv_on() -> bool:
    """The split-window decode kernel (``GMLX_GDN_SPLIT_CONV=0`` keeps the
    concatenated window)."""
    from gmlx.envflags import env_bool
    return env_bool("GMLX_GDN_SPLIT_CONV", True)


def _live_cat(gdn, slot, members):
    """The concatenated weight in ``slot`` while every member it was cut
    from is still the plain Linear the concat took, else None. A wrapper
    such as an in-process LoRA replaces the member and has to be called."""
    w = getattr(gdn, slot, None)
    if w is None:
        return None
    for name in members:
        if type(getattr(gdn, name, None)) is not nn.Linear:
            return None
    return w


def _kv_heads_tiled(gdn) -> int:
    """1 when V head hv reads K head hv % Hk (the GGUF tiled order), 0 when
    it reads K head hv // (Hv / Hk). A module sets ``gdn_kv_tiled`` from
    its own config."""
    if gdn.num_k_heads == gdn.num_v_heads:
        return 0
    return int(bool(getattr(gdn, "gdn_kv_tiled", False)))


_QKVZ_PACK_TLS = threading.local()


def _qkvz_one_row(gdn, inputs, x16=None):
    """(qkv, z) of 1 to 16 rows as one call on the file's merged
    ``attn_qkv_gate`` rows, which both members view (``_qkvz_rows``, set
    at install), else None: more rows, or a member replaced or wrapped
    since (an adapter, a CPU pin). ``x16``: float32 ``inputs`` already in
    the 16-bit dtype the k-quant call casts them to (``_x16_serves``), read
    in their place."""
    r = gdn.__dict__.get("_qkvz_rows")
    rows = inputs.size // inputs.shape[-1] if inputs.ndim >= 2 else 0
    if r is None or not (1 <= rows <= 16) or gdn.training:
        return None
    fused, n, qm, zm, wq, wz = r
    if (gdn.in_proj_qkv is not qm or gdn.in_proj_z is not zm
            or qm["weight"] is not wq or zm["weight"] is not wz):
        return None
    is_kq = hasattr(qm, "kquant_type")
    is_pi8 = bool(getattr(qm, "is_planar_int8", False))
    if is_kq or is_pi8:
        from gmlx.load.modules import _kq_fused_device_ok

        if not _kq_fused_device_ok(qm, zm):
            return None
    use_x16 = (is_kq or is_pi8) and _x16_serves(x16, inputs)
    y = fused(x16 if use_x16 else inputs)
    if getattr(_QKVZ_PACK_TLS, "want", False):
        _QKVZ_PACK_TLS.packed = (y, n)
        return y, None
    return y[..., :n], y[..., n:]


def _qkvz_prefill(gdn, inputs):
    """(qkv, z) of prefill rows (> 16) as one call on the file's merged
    ``attn_qkv_gate`` rows, else None."""
    r = gdn.__dict__.get("_qkvz_rows")
    rows = inputs.size // inputs.shape[-1] if inputs.ndim >= 2 else 0
    if r is None or rows <= 16 or gdn.training:
        return None
    fused, n, qm, zm, wq, wz = r
    if (gdn.in_proj_qkv is not qm or gdn.in_proj_z is not zm
            or qm["weight"] is not wq or zm["weight"] is not wz):
        return None
    if hasattr(fused, "kquant_type") or getattr(fused, "is_planar_int8", False):
        from gmlx.load.modules import _kq_fused_device_ok

        if not _kq_fused_device_ok(qm, zm):
            return None
    y = fused(inputs)
    return y[..., :n], y[..., n:]


def _x16_serves(x16, inputs) -> bool:
    """Whether ``x16`` stands for float32 ``inputs`` at a k-quant matmul,
    which reads a float32 activation as bfloat16."""
    return (x16 is not None and inputs.dtype == mx.float32
            and x16.dtype == mx.bfloat16 and x16.shape == inputs.shape)


def _gdn_fused_decode_body(self, inputs, cache, *, vlm_cache_advance=False,
                           x16=None):
    """Shared fused S=1 gated-delta decode step. mlx-lm's ``GatedDeltaNet`` and
    mlx-vlm's ``Qwen3_5GatedDeltaNet`` share the attribute + cache layout, so both
    the text path and the (non-MTP) decode through the mlx-vlm target reuse this:
    the conv -> silu -> q/k rms-norm -> recurrent scan -> gated output norm launch
    chain collapses into one kernel. Caller guarantees ``S == 1``, a recurrent
    state in ``cache[1]``, no array mask, and head dims that tile the kernel grid.

    ``vlm_cache_advance`` replays the left-padding/lengths advance bookkeeping the
    stock mlx-vlm decode maintains alongside ``cache.advance`` (the mlx-lm cache
    has no such metadata, so the text path leaves it False)."""
    B, S, _ = inputs.shape
    Dv = self.head_v_dim
    SG = gdn_sg(B)

    split = (_gdn_split_decode_kernels is not None and cache is not None
             and getattr(cache, "lengths", None) is None
             and _gdn_split_conv_on())
    zba_w = _live_cat(self, "_gdn_zba_weight", ("in_proj_z", "in_proj_b", "in_proj_a"))
    ba_fold = 0
    ba_in = None
    x_ba = None
    qkvz_packed = 0
    if zba_w is not None:
        qkv = self.in_proj_qkv(inputs)
        zba = inputs @ zba_w.T
        vd, hv = self.value_dim, self.num_v_heads
        z = zba[..., :vd].reshape(B, S, hv, Dv)
        b = zba[..., vd:vd + hv]
        a = zba[..., vd + hv:]
    else:
        # One rotation feeds both projections on a Hadamard-folded file.
        x_q = x16 if x16 is not None and _x16_serves(x16, inputs) else inputs
        _QKVZ_PACK_TLS.packed = None
        _QKVZ_PACK_TLS.want = bool(
            split and _gdn_split_packed_decode_kernels is not None
        )
        try:
            qkv_z = _qkvz_one_row(self, inputs, x16)
        finally:
            _QKVZ_PACK_TLS.want = False
            packed = _QKVZ_PACK_TLS.packed
            _QKVZ_PACK_TLS.packed = None
        if (packed is not None
                and packed[1] == self.conv_dim
                and packed[0].shape[-1] == self.conv_dim + self.num_v_heads * Dv):
            qkv = packed[0]
            z = None
            qkvz_packed = 1
        else:
            if packed is not None:
                qkv_z = (packed[0][..., :packed[1]], packed[0][..., packed[1]:])
            if (qkv_z is None and not is_folded(self.in_proj_qkv)
                    and not is_folded(self.in_proj_z)):
                multi = kquant_multi(
                    (self.in_proj_qkv, self.in_proj_z), x_q, small_rows=(1, 16))
                if multi is not None and multi[0] is not None and multi[1] is not None:
                    qkv_z = (multi[0], multi[1])
            if qkv_z is None:
                qkv_z = shared_linears((self.in_proj_qkv, self.in_proj_z), inputs)
            qkv, z = qkv_z
            assert z is not None
            z = z.reshape(B, S, self.num_v_heads, self.head_v_dim)
        ba_w = _live_cat(self, "_gdn_ba_weight", ("in_proj_b", "in_proj_a"))
        if ba_w is not None:
            ba_fold = 1
            ba_in = ba_w
            x_ba = mx.contiguous(inputs)
            b = a = None
        elif (ba_kq := _gdn_ba_kq(self)) is not None:
            # ``x16`` (qwen4_exp): float32 ``inputs`` already in the
            # 16-bit dtype the k-quant rows cast them to.
            x_use = x16 if x16 is not None and _x16_serves(x16, inputs) else inputs
            if (x_use.dtype in (mx.bfloat16, mx.float16)
                    and (ba_q8 := _gdn_ba_q8_weight(self, x_use)) is not None):
                ba_fold = 2
                ba_in = ba_q8
                x_ba = mx.contiguous(x_use)
                b = a = None
            else:
                ba = ba_kq(x_use)
                hv = self.num_v_heads
                b = ba[..., :hv]
                a = ba[..., hv:]
        else:
            b = self.in_proj_b(inputs)
            a = self.in_proj_a(inputs)

    cw = getattr(self, "_gdn_decode_conv_weight", None)
    if cw is None or cw[0] != id(self.conv1d.weight):
        w = mx.contiguous(self.conv1d.weight[:, :, 0].T.astype(mx.float32))
        mx.eval(w)
        cw = (id(self.conv1d.weight), w)
        self._gdn_decode_conv_weight = cw
    conv_weight = cw[1]

    slotted = (
        cache.slotted_gdn()
        if (split and cache is not None and hasattr(cache, "slotted_gdn"))
        else None
    )
    pend = take_gdn_replay(cache) if cache is not None else None
    if slotted is not None and pend is None:
        conv_in, conv_alt, state_pool, state_alt, slots_arr = slotted
        in_dt = qkv.dtype
        kq_slotted = _kq_gdn_decode_slotted()
        Hv = self.num_v_heads
        SGL = _gdn_decode_sg(B, Hv, Dv)
        nw = self.norm.weight
        ba_ok = (
            (ba_fold == 0 and a is not None and b is not None
             and a.dtype == b.dtype and a.dtype in (in_dt, mx.float32))
            or (ba_fold == 1 and ba_in is not None and x_ba is not None
                and ba_in.dtype == in_dt and x_ba.dtype in (in_dt, mx.float32))
            or (ba_fold == 2 and ba_in is not None and x_ba is not None
                and ba_in.dtype == mx.uint8 and x_ba.dtype == in_dt
                and x_ba.shape[-1] % 128 == 0)
        )
        z_ok = bool(qkvz_packed) or (
            z is not None and z.dtype == in_dt and z.size == B * Hv * Dv
        )
        pool_ok = (
            self.conv_kernel_size >= 2
            and slots_arr.ndim == 1
            and slots_arr.shape[0] == B
            and state_pool.ndim == 4
            and state_pool.shape[0] > 0
            and state_pool.shape[1:] == (Hv, Dv, self.head_k_dim)
            and conv_in.ndim == 3
            and conv_in.shape
            == (state_pool.shape[0], self.conv_kernel_size - 1, self.conv_dim)
            and conv_alt.shape == conv_in.shape
            and state_alt.shape == state_pool.shape
        )
        if (
            kq_slotted is not None
            and in_dt in (mx.bfloat16, mx.float16)
            and conv_in.dtype == in_dt
            and conv_alt.dtype == in_dt
            and state_pool.dtype in (mx.float32, in_dt)
            and state_alt.dtype == state_pool.dtype
            and nw.dtype in (mx.float32, in_dt)
            and self.head_k_dim <= 128
            and self.head_k_dim % 32 == 0
            and Dv <= 128
            and Dv % SGL == 0
            and Dv % SG == 0
            and Hv % self.num_k_heads == 0
            and SG <= 32
            and ba_ok
            and z_ok
            and pool_ok
        ):
            dummy = _no_conv_rows(in_dt)
            a_log_f32 = (
                self.A_log
                if self.A_log.dtype == mx.float32
                else self.A_log.astype(mx.float32)
            )
            dt_bias_f32 = (
                self.dt_bias
                if self.dt_bias.dtype == mx.float32
                else self.dt_bias.astype(mx.float32)
            )
            outs = kq_slotted(
                conv_in,
                conv_alt,
                qkv,
                conv_weight,
                dummy if a is None else a,
                dummy if b is None else b,
                a_log_f32,
                dt_bias_f32,
                state_pool,
                dummy if z is None else z,
                nw,
                slots_arr,
                dummy if ba_in is None else ba_in,
                dummy if x_ba is None else x_ba,
                self.num_k_heads,
                Hv,
                self.head_k_dim,
                Dv,
                self.conv_kernel_size,
                SGL,
                SG,
                tiled=bool(_kv_heads_tiled(self)),
                gate_sigmoid=bool(getattr(self, "gdn_gate_sigmoid", False)),
                qkvz_packed=bool(qkvz_packed),
                ba_fold=ba_fold,
                norm_eps=float(getattr(self, "eps", 1e-6)),
                state_out_buf=state_alt,
            )
            y, state_out, conv_out = outs[0], outs[1], outs[2]
            cache.commit_slotted_gdn(conv_out, state_out)
            cache.advance(S)
            if vlm_cache_advance:
                from gmlx.models.qwen35.owned import (
                    _qwen3_5_advance_left_padding_info,
                    _qwen3_5_advance_lengths_info,
                )

                _qwen3_5_advance_left_padding_info(cache, S)
                _qwen3_5_advance_lengths_info(cache, S)
            return self.out_proj(y.reshape(B, S, -1))
        if conv_in.dtype != in_dt and hasattr(cache, "_unpool"):
            # Short raw prefills (<= 8 tokens) can leave conv_state in float32;
            # unpool once instead of gathering and scattering the whole state
            # pool on every decode step.
            cache._unpool()

    conv_state = (
        cache[0]
        if (cache is not None and cache[0] is not None)
        else mx.zeros((B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype)
    )
    if split:
        win = [conv_state, qkv]
        in_dt = (conv_state.dtype if conv_state.dtype == qkv.dtype
                 else (conv_state[:0, :0, :0] + qkv[:0, :0, :0]).dtype)
    else:
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        win = [conv_input]
        in_dt = conv_input.dtype
        if cache is not None:
            n_keep = self.conv_kernel_size - 1
            if cache.lengths is not None:
                ends = mx.clip(cache.lengths, 0, S)
                positions = (ends[:, None] + mx.arange(n_keep))[..., None]
                cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
            else:
                cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])

    state = cache[1]
    replay = []
    if pend is not None:
        state, records, steps = pend
        replay = [*records, steps]
    tiled = _kv_heads_tiled(self)
    Hv = self.num_v_heads
    kernel = _gdn_fused_decode_replay_kernel if pend is not None else _gdn_fused_decode_kernel
    if split:
        pair = (
            _gdn_split_packed_decode_kernels
            if qkvz_packed and _gdn_split_packed_decode_kernels is not None
            else _gdn_split_decode_kernels
        )
        assert pair is not None
        kernel = pair[int(pend is not None)]
    SGL = _gdn_decode_sg(B, Hv, Dv)
    rif = 2 if (Dv // SGL) % 2 == 0 else 1
    vec4 = int(state.dtype == mx.float32 and self.head_k_dim == 128)
    dummy = _no_conv_rows(in_dt)
    a_arg = dummy if a is None else a
    b_arg = dummy if b is None else b
    z_arg = dummy if z is None else z
    ba_arg = dummy if ba_in is None else ba_in
    x_arg = dummy if x_ba is None else x_ba
    tx_dt = (
        (ba_in[:0, :0] + x_ba[:0, :0, :0]).dtype
        if ba_fold == 1 and ba_in is not None and x_ba is not None
        else x_arg.dtype
    )
    outs = kernel(
        inputs=[
            *win,
            conv_weight,
            a_arg,
            b_arg,
            self.A_log,
            self.dt_bias,
            state,
            z_arg,
            self.norm.weight,
            *replay,
            ba_arg,
            x_arg,
        ],
        template=[
            ("InT", in_dt),
            ("StT", state.dtype),
            ("TX", tx_dt),
            ("Dk", self.head_k_dim),
            ("Dv", Dv),
            ("Hk", self.num_k_heads),
            ("Hv", Hv),
            ("K_size", self.conv_kernel_size),
            ("SG", SGL),
            ("RIF", rif),
            # The norm's order: SG groups of Dv / SG rows.
            ("NG", SG),
            ("GS", Dv // SG),
            ("TILED", tiled),
            ("CONV_BF16", 1),
            # output gate: silu(z) (qwen3.5) or sigmoid(z) (qwen4exp)
            ("GATE_SIGMOID", int(bool(getattr(self, "gdn_gate_sigmoid", False)))),
            ("BA_FOLD", ba_fold),
            ("XK", int(inputs.shape[-1])),
            ("VEC4", vec4),
        ],
        grid=(32, SGL, B * Hv),
        threadgroup=(32, SGL, 1),
        output_shapes=[(B, 1, Hv, Dv), state.shape] + (
            [(B, self.conv_kernel_size - 1, self.conv_dim)] if split else []),
        output_dtypes=[in_dt, state.dtype] + ([in_dt] if split else []),
    )
    y, state = outs[0], outs[1]
    if split:
        cache[0] = outs[2]
    if cache is not None:
        cache[1] = state
        cache.advance(S)
        if vlm_cache_advance:
            from gmlx.models.qwen35.owned import (
                _qwen3_5_advance_left_padding_info,
                _qwen3_5_advance_lengths_info,
            )

            _qwen3_5_advance_left_padding_info(cache, S)
            _qwen3_5_advance_lengths_info(cache, S)
    return self.out_proj(y.reshape(B, S, -1))


_KQ_GDN_SLOTTED_UNSET = object()
_kq_gdn_slotted_cached: Any = _KQ_GDN_SLOTTED_UNSET


def _kq_gdn_decode_slotted() -> Callable[..., Any] | None:
    global _kq_gdn_slotted_cached
    if _kq_gdn_slotted_cached is _KQ_GDN_SLOTTED_UNSET:
        fn = None
        try:
            import mlx_kquant as _kq

            cand = getattr(_kq, "gdn_decode_slotted", None)
            if cand is not None and "state_out_buf" in (
                getattr(cand, "__doc__", None) or ""
            ):
                fn = cand
        except ImportError:
            fn = None
        _kq_gdn_slotted_cached = fn
    return _kq_gdn_slotted_cached


def _gdn_fused_decode_call(self, inputs, mask=None, cache=None):
    """Patched mlx-lm ``GatedDeltaNet.__call__`` routing the S=1 decode step through
    the fused kernel. Falls back to the stock implementation for prefill (S>1), when
    the fused path is disabled on this instance, when no recurrent state exists yet,
    or when the head dims don't tile evenly onto the kernel grid."""
    B, S, _ = inputs.shape
    has_state = (
        cache is not None
        and (
            (
                hasattr(cache, "slotted_gdn")
                and getattr(cache, "batch_size", None) == B
                and cache.slotted_gdn() is not None
            )
            or cache[1] is not None
        )
    )
    Dv = self.head_v_dim
    SG = gdn_sg(B)
    # A mask that excludes nothing must not cost the fused kernel: BatchGenerator
    # hands every batched decode step an ssm mask built from the cache's left
    # padding, and at S=1 that mask is all-true, so bailing on `mask is not None`
    # dropped all 30 gated-delta layers onto the unfused chain for nothing.
    if (
        not getattr(self, "_gdn_fused", False)
        or S != 1
        or (mask is not None
            and not (isinstance(mask, mx.array)
                     and _mask_excludes_nothing(mask, cache)))
        or not has_state
        or _gdn_fused_decode_kernel is None
        or Dv % SG != 0
        or self.head_k_dim % 32 != 0
    ):
        if _ROUTE_DEBUG:
            _log_gdn_route_once("lm", S, B, None, mask, "STOCK-unfused")
            _describe_blocking_mask_once("lm", S, B, mask)
        return _FUSED_DECODE_PATCH.stock(self, inputs, mask, cache)
    if _ROUTE_DEBUG:
        _log_gdn_route_once("lm", S, B, None, mask, "fused-decode")
    return _gdn_fused_decode_body(self, inputs, cache)


def _patch_gated_delta_fused_decode(model) -> None:
    """Enable the fused gated-delta decode kernel on every GatedDeltaNet in
    ``model``. Installs the class-level dispatch once (a no-op for any instance
    without the per-instance ``_gdn_fused`` flag, so unrelated/dense loads in the
    same process are untouched) and flags this model's instances."""
    from gmlx._vendor.mlx_lm.models.qwen3_5 import GatedDeltaNet

    if (
        _gdn_fused_decode_kernel is None
        or not env_bool("GMLX_FUSED_GDN", True)
    ):
        return
    _FUSED_DECODE_PATCH.install(GatedDeltaNet, "__call__", _gdn_fused_decode_call)
    n = 0
    # z/b/a matvec merge: token-exact but an E2E wash on qwen3.6-27b
    # (-0.4%, within noise) -- launch gaps are already hidden inside the
    # step, so fewer dispatches buy nothing there. Off by default; opt-in
    # for re-measure at other geometries.
    merge_zba = env_bool("GMLX_GDN_ZBA", False)
    cat_ba = env_bool("GMLX_GDN_BA_CAT", True)
    n_zba = 0
    n_ba = 0
    for m in model.modules():
        if isinstance(m, GatedDeltaNet):
            m._gdn_fused = True
            n += 1
            if merge_zba and _gdn_try_merge_zba(m):
                n_zba += 1
            elif cat_ba and _gdn_try_cat_ba(m):
                n_ba += 1
    zba = f", z/b/a matvecs merged on {n_zba}" if n_zba else ""
    ba = f", b/a matvecs concatenated on {n_ba}" if n_ba else ""
    loadlog.verbose_print(
        f"[patch] gated_delta: fused decode kernel enabled on {n} "
        f"layers{zba}{ba}")


def _gdn_try_merge_zba(gdn) -> bool:
    """Collapse the three float in-projections (z, b, a) into one matvec for
    the fused decode step. The merged weight owns the storage; the original
    modules' weights become row-slice views into it, so the stock path
    (prefill, S>1 fallback, verify) is untouched and no memory is duplicated.
    Only applies when all three are plain unbiased Linears of one dtype
    (quantized z, e.g. pure-K-quant files, keeps the separate path)."""
    import mlx.nn as nn

    mods = [gdn.in_proj_z, gdn.in_proj_b, gdn.in_proj_a]
    for m in mods:
        if type(m) is not nn.Linear or "bias" in m:
            return False
    if len({m.weight.dtype for m in mods}) != 1:
        return False
    if gdn.in_proj_z.weight.shape[0] != gdn.value_dim:
        return False
    merged = mx.concatenate([m.weight for m in mods], axis=0)
    mx.eval(merged)
    v, h = gdn.value_dim, gdn.num_v_heads
    gdn.in_proj_z.weight = merged[:v]
    gdn.in_proj_b.weight = merged[v:v + h]
    gdn.in_proj_a.weight = merged[v + h:]
    # Plain instance attr: nn.Module.__setattr__ would file the merged
    # array into the parameter tree, aliasing the three views above and
    # double-counting any parameter-size audit.
    object.__setattr__(gdn, "_gdn_zba_weight", merged)
    return True


def _gdn_try_cat_ba(gdn) -> bool:
    """Concatenate the two tiny float decay/gate in-projections (b, a) into
    one [2*Hv, K] weight for the fused decode step. This is the k-quant
    complement of the zba merge above: on k-quant files z is quantized (the
    merge can never fire), while b/a load as plain bf16 Linears whose
    per-step matvecs collapse onto MLX's steel GEMM tile at batched decode
    (M>=2) at ~70 us wall each for ~1 MB of weights. The decode body routes
    the concatenated weight through the M-stationary head kernel instead.
    Same storage discipline as the merge: the cat owns the rows, the
    original modules' weights become row-slice views, so prefill and every
    stock path are untouched and no memory is duplicated."""
    import mlx.nn as nn

    if getattr(gdn, "_gdn_zba_weight", None) is not None:
        return False  # zba merge already owns these rows
    if getattr(gdn, "_gdn_ba_weight", None) is not None:
        return False  # already cat: arming may run on both load paths
    if getattr(gdn, "_gdn_ba_kq", None) is not None:
        return False
    mods = [getattr(gdn, "in_proj_b", None), getattr(gdn, "in_proj_a", None)]
    if _gdn_try_cat_ba_kq(gdn, mods):
        return True
    for m in mods:
        if m is None or type(m) is not nn.Linear or "bias" in m:
            return False
    if len({m.weight.dtype for m in mods}) != 1:
        return False
    h = getattr(gdn, "num_v_heads", None)
    if not h or any(m.weight.shape[0] != h for m in mods):
        return False
    cat = mx.concatenate([m.weight for m in mods], axis=0)
    mx.eval(cat)
    gdn.in_proj_b.weight = cat[:h]
    gdn.in_proj_a.weight = cat[h:]
    # Same reason as the zba merge: keep the cat out of the parameter
    # tree, it only aliases the two view weights above.
    object.__setattr__(gdn, "_gdn_ba_weight", cat)
    return True



def _gdn_try_cat_ba_kq(gdn, mods) -> bool:
    """The k-quant form of the b/a cat, for files that store b and a in a
    block codec: one KQuantLinear over b's rows then a's, so each step
    runs one quantized matmul where it ran two. Block-codec rows are
    self-contained, so the cat is bit-exact against the two calls. Same
    storage discipline: the cat owns the wire rows and b and a become
    row-slice views of it."""
    KQuantLinear = _kquant_linear_cls()
    b, a = mods
    if type(b) is not KQuantLinear or type(a) is not KQuantLinear:
        return False
    if "bias" in b or "bias" in a or b.kquant_type != a.kquant_type:
        return False
    h = getattr(gdn, "num_v_heads", None)
    if (not h or b.weight.ndim != 2 or a.weight.ndim != 2
            or b.weight.shape != a.weight.shape or b.weight.shape[0] != h):
        return False
    in_dims = int(getattr(gdn, "hidden_size", 0) or 0)
    if not in_dims:
        return False
    cat = KQuantLinear(in_dims, 2 * h, bias=False, codec=b.kquant_type)
    if cat.weight.shape != (2 * h, b.weight.shape[1]):
        return False
    cat.weight = mx.concatenate([b.weight, a.weight], axis=0)
    cat.scales = b.scales
    set_out_scale(cat, cat_out_scale((b, a)))
    mx.eval(cat.parameters())
    b.weight = cat.weight[:h]
    a.weight = cat.weight[h:]
    # Kept out of the parameter tree like the float cat: its weight is
    # the storage b and a view.
    object.__setattr__(gdn, "_gdn_ba_kq", cat)
    return True



def _kquant_linear_cls():
    import importlib

    return importlib.import_module("mlx_kquant.nn").KQuantLinear


def kquant_multi(linears, x: mx.array, prefill: bool = False, *,
                 small_rows=None):
    """The outputs of ``linears`` on ``x`` from ``kq.quantized_matmul_multi``
    calls, one per codec, or None where none applies.

    It applies at 2 to 8 rows of ``x``, the verify widths, ``small_rows``
    when given, or with ``prefill`` past 128 rows, to plain unbiased
    KQuantLinears: the op runs the weights of one codec that share ``x`` in
    one dispatch, each read from its own buffer, with the bits of a call per
    weight. Members are grouped by codec, and a codec with two or more
    members runs as one call. The other members, those an adapter or a fold
    wraps, float ones and a codec's only member, come back as None for the
    caller to run. None on an mlx-kquant without the op, so callers keep
    their per-weight calls."""
    import importlib

    multi = getattr(importlib.import_module("mlx_kquant"),
                    "quantized_matmul_multi", None)
    if multi is None or len(linears) < 2 or x.ndim < 2:
        return None
    rows = x.size // x.shape[-1]
    if small_rows is not None and small_rows[0] <= rows <= small_rows[1]:
        pass
    elif prefill:
        if rows <= 128 or os.environ.get("GMLX_KQ_MULTI_PREFILL", "1") == "0":
            return None
    elif not 2 <= rows <= 8:
        return None
    cls = _kquant_linear_cls()
    groups: dict = {}
    for i, lin in enumerate(linears):
        if type(lin) is cls and "bias" not in lin and "_gmlx_site_name" not in lin.__dict__:
            groups.setdefault(lin.kquant_type, []).append(i)
    out: list = [None] * len(linears)
    ran = False
    for codec, idx in groups.items():
        if len(idx) < 2:
            continue
        skw = {}
        if any("out_scale" in linears[i] for i in idx):
            skw["out_scales"] = [linears[i].get("out_scale") for i in idx]
        res = multi(x, [linears[i]["weight"] for i in idx], codec, **skw)
        for i, r in zip(idx, res):
            out[i] = r
        ran = True
    return tuple(out) if ran else None


def kquant_multi_or(linears, x: mx.array, rest, prefill: bool = False, *,
                    small_rows=None):
    """``kquant_multi`` with the members it leaves out run by
    ``rest(members)``, which returns their outputs in order. None where
    ``kquant_multi`` is None."""
    out = kquant_multi(linears, x, prefill, small_rows=small_rows)
    if out is None:
        return None
    left = [lin for lin, o in zip(linears, out) if o is None]
    if not left:
        return out
    more = iter(rest(left))
    return tuple(o if o is not None else next(more) for o in out)

def _gdn_ba_kq(gdn):
    """The k-quant b/a cat while b and a are still the modules it was cut
    from, else None. A wrapper such as an in-process LoRA replaces a
    member and has to be called."""
    cat = getattr(gdn, "_gdn_ba_kq", None)
    if cat is None:
        return None
    for name in ("in_proj_b", "in_proj_a"):
        if type(getattr(gdn, name, None)) is not type(cat):
            return None
    return cat

# The multi-position (S>1) analog of the decode kernel above, for the MTP
# speculative-verify forward, in two dispatches. The scan kernel runs the
# serial per-position chain (depthwise causal conv, silu, q/k rms-norm,
# recurrent scan) for RPS state rows per simdgroup and emits the pre-norm
# outputs plus what the rejection rollback needs. Its threadgroups never
# synchronize, so one head spreads over Dv / (SGS * RPS) of them and a layer
# over every core, where the one-threadgroup-per-head form left most of the
# GPU idle. The gate kernel then applies the gated output norm per
# (position, head) row.
#
# The scan has two forms. The states form writes the final state and the
# state after every position but the last, which the rollback indexes. The
# records form writes, per position, the three values a step adds to
# the state: the decay g, the scaled key and the delta row. A state is then
# its start state plus a replay of the first R records, and the next kernel
# to read the state replays them in registers before its own first step
# (set_gdn_replay). That drops the per-position state store, 7 full states
# per layer at S=8 (22 MB on the 27B), for about 0.4 MB of records.
#
# Same fp32-accurate (not bit-identical) recurrence as the decode kernel;
# greedy verify output can differ from the stock path only at near-ties. A
# replay runs the scan's own float ops in the same order, so a replayed
# state equals the stored one bit for bit.

_GDN_VERIFY_SGS = 4
_GDN_VERIFY_RPS = 4
_GDN_VERIFY_ROWS = _GDN_VERIFY_SGS * _GDN_VERIFY_RPS


def verify_dims_fit(Dk: int, Dv: int) -> bool:
    """Whether the fused verify kernels take these head dims: the scan puts
    Dk / 32 key entries on each of 32 lanes and the value rows in blocks of
    _GDN_VERIFY_ROWS, and the gate puts Dv / 32 value entries on each lane.
    A value dim off a multiple of 32 leaves gate outputs unwritten."""
    return Dk % 32 == 0 and Dv % 32 == 0 and Dv % _GDN_VERIFY_ROWS == 0


_GDN_VERIFY_SCAN_TEMPLATE = r"""
    constexpr int n_per_t = Dk / 32;
    constexpr int key_dim = Hk * Dk;
    constexpr int value_dim = Hv * Dv;
    constexpr int conv_dim = 2 * key_dim + value_dim;
    constexpr int rows_per_tg = SGS * RPS;
    constexpr int NTG = Dv / rows_per_tg;
    const float inv_scale = metal::fast::rsqrt((float)Dk);

    uint lane = thread_position_in_threadgroup.x;
    uint sgl  = thread_position_in_threadgroup.y;
    uint tgz  = threadgroup_position_in_grid.z;
    uint part = tgz % NTG;
    uint n    = tgz / NTG;
    uint b_idx = n / Hv;
    uint hv_idx = n % Hv;
    uint hk_idx = TILED ? (hv_idx % Hk) : (hv_idx / (Hv / Hk));
    uint Tn = (uint)T;
    int row0 = (int)(part * rows_per_tg + sgl * RPS);

    float A = metal::fast::exp((float)A_log[hv_idx]);
    float dtb = (float)dt_bias[hv_idx];

    uint Tin = Tn + (K_size - 1);
    auto ci_b = conv_input + (uint)b_idx * Tin * conv_dim;

    float st[RPS][n_per_t];
    for (int r = 0; r < RPS; ++r) {
        auto i_state = state_in + ((uint)(n * Dv + row0 + r)) * Dk;
        for (int i = 0; i < n_per_t; ++i) st[r][i] = (float)i_state[n_per_t * lane + i];
    }
/*PROLOGUE*/
    for (uint t = 0; t < Tn; ++t) {
        // ba packs the b then a projections per position ([B, T, 2, Hv]):
        // one combined gemv upstream instead of two tiny dispatches.
        uint ba_base = ((b_idx * Tn + t) * 2) * Hv;
        float ab = (float)ba[ba_base + Hv + hv_idx] + dtb;
        float sp = ab > 20.0f ? ab : metal::fast::log(1.0f + metal::fast::exp(ab));
        float g = metal::fast::exp(-A * sp);
        float beta = metal::precise::divide(
            1.0f, 1.0f + metal::fast::exp(-(float)ba[ba_base + hv_idx]));

        auto ci_t = ci_b + t * conv_dim;
        float qn[n_per_t], kn[n_per_t];
        float qsq = 0.0f, ksq = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
            int dk = n_per_t * lane + i;
            int qch = hk_idx * Dk + dk;
            int kch = key_dim + hk_idx * Dk + dk;
            float qa = 0.0f, ka = 0.0f;
            for (int w = 0; w < K_size; ++w) {
                qa += (float)ci_t[w * conv_dim + qch] * conv_weight[w * conv_dim + qch];
                ka += (float)ci_t[w * conv_dim + kch] * conv_weight[w * conv_dim + kch];
            }
            if (CONV_BF16) { qa = (float)(InT)qa; ka = (float)(InT)ka; }
            float qs = qa * metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-qa));
            float ks = ka * metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-ka));
            qn[i] = qs; kn[i] = ks; qsq += qs * qs; ksq += ks * ks;
        }
        qsq = simd_sum(qsq); ksq = simd_sum(ksq);
        float qscale = inv_scale * inv_scale
            * metal::fast::rsqrt(metal::precise::divide(qsq, (float)Dk) + 1e-6f);
        float kscale = inv_scale
            * metal::fast::rsqrt(metal::precise::divide(ksq, (float)Dk) + 1e-6f);
        for (int i = 0; i < n_per_t; ++i) { qn[i] *= qscale; kn[i] *= kscale; }
/*STEP*/
        for (int r = 0; r < RPS; ++r) {
            int dv = row0 + r;
            int vch = 2 * key_dim + hv_idx * Dv + dv;
            float va = 0.0f;
            for (int w = 0; w < K_size; ++w)
                va += (float)ci_t[w * conv_dim + vch] * conv_weight[w * conv_dim + vch];
            if (CONV_BF16) va = (float)(InT)va;
            float v_val = va * metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-va));
            float kv_mem = 0.0f;
            for (int i = 0; i < n_per_t; ++i) { st[r][i] *= g; kv_mem += st[r][i] * kn[i]; }
            kv_mem = simd_sum(kv_mem);
            float delta = (v_val - kv_mem) * beta;
            float out = 0.0f;
            for (int i = 0; i < n_per_t; ++i) { st[r][i] += kn[i] * delta; out += st[r][i] * qn[i]; }
            out = simd_sum(out);
/*ROW*/
            if (lane == 0) pre[(((uint)b_idx * Tn + t) * Hv + hv_idx) * Dv + dv] = out;
        }
    }
/*EPILOGUE*/
"""

# States form. Rollback targets are positions 0..Tn-2 only (the state after
# all Tn positions is state_out and rollback never fires on full accept),
# so the last position is not recorded.
_GDN_VERIFY_STATES_ROW = r"""
            if (t + 1 < Tn) {
                auto states_t = states + ((((uint)b_idx * (Tn - 1) + t) * Hv + hv_idx) * Dv + dv) * Dk;
                for (int i = 0; i < n_per_t; ++i) states_t[n_per_t * lane + i] = (StT)st[r][i];
            }
"""
_GDN_VERIFY_STATES_EPILOGUE = r"""
    for (int r = 0; r < RPS; ++r) {
        auto o_state = state_out + ((uint)(n * Dv + row0 + r)) * Dk;
        for (int i = 0; i < n_per_t; ++i) o_state[n_per_t * lane + i] = (StT)st[r][i];
    }
"""

# Records form. The replay loop is shared with the replay-only kernel below.
_GDN_REPLAY_ROWS = r"""
    for (int p = 0; p < R[b_idx]; ++p) {
        uint rb = ((uint)b_idx * (uint)rd_shape[1] + p) * Hv + hv_idx;
        float gp = rg[rb];
        float kp[n_per_t];
        for (int i = 0; i < n_per_t; ++i) kp[i] = rk[rb * Dk + n_per_t * lane + i];
        for (int r = 0; r < RPS; ++r) {
            float dp = rd[rb * Dv + row0 + r];
            for (int i = 0; i < n_per_t; ++i) { st[r][i] *= gp; st[r][i] += kp[i] * dp; }
        }
    }
"""
# A kernel that replayed pending records starts from a state no buffer
# holds, so it stores that state as the base of its own records. Every
# row stores it, a row with no records to replay too, so the base of a
# batch is one array.
_GDN_VERIFY_REC_PROLOGUE = _GDN_REPLAY_ROWS + r"""
    if (REPLAY) {
        for (int r = 0; r < RPS; ++r) {
            auto s_state = start + ((uint)(n * Dv + row0 + r)) * Dk;
            for (int i = 0; i < n_per_t; ++i) s_state[n_per_t * lane + i] = (StT)st[r][i];
        }
    }
"""
_GDN_VERIFY_REC_STEP = r"""
        if (part == 0 && sgl == 0) {
            uint rt = ((uint)b_idx * Tn + t) * Hv + hv_idx;
            for (int i = 0; i < n_per_t; ++i) kstore[rt * Dk + n_per_t * lane + i] = kn[i];
            if (lane == 0) gstore[rt] = g;
        }
"""
_GDN_VERIFY_REC_ROW = r"""
            if (lane == 0) dstore[(((uint)b_idx * Tn + t) * Hv + hv_idx) * Dv + dv] = delta;
"""


def _verify_scan_src(prologue="", step="", row="", epilogue=""):
    return (_GDN_VERIFY_SCAN_TEMPLATE
            .replace("/*PROLOGUE*/\n", prologue)
            .replace("/*STEP*/\n", step)
            .replace("/*ROW*/\n", row)
            .replace("/*EPILOGUE*/\n", epilogue))


_GDN_VERIFY_SCAN_SRC = _verify_scan_src(
    row=_GDN_VERIFY_STATES_ROW, epilogue=_GDN_VERIFY_STATES_EPILOGUE)
_GDN_VERIFY_REC_SRC = _verify_scan_src(
    prologue=_GDN_VERIFY_REC_PROLOGUE, step=_GDN_VERIFY_REC_STEP,
    row=_GDN_VERIFY_REC_ROW)

# Materializes a pending replay for a reader that is not a fused kernel:
# the start state plus R records, one thread tile per verify-scan tile.
_GDN_REPLAY_SRC = r"""
    constexpr int n_per_t = Dk / 32;
    constexpr int rows_per_tg = SGS * RPS;
    constexpr int NTG = Dv / rows_per_tg;
    uint lane = thread_position_in_threadgroup.x;
    uint sgl  = thread_position_in_threadgroup.y;
    uint tgz  = threadgroup_position_in_grid.z;
    uint part = tgz % NTG;
    uint n    = tgz / NTG;
    uint b_idx = n / Hv;
    uint hv_idx = n % Hv;
    int row0 = (int)(part * rows_per_tg + sgl * RPS);

    float st[RPS][n_per_t];
    for (int r = 0; r < RPS; ++r) {
        auto i_state = state_in + ((uint)(n * Dv + row0 + r)) * Dk;
        for (int i = 0; i < n_per_t; ++i) st[r][i] = (float)i_state[n_per_t * lane + i];
    }
""" + _GDN_REPLAY_ROWS + r"""
    for (int r = 0; r < RPS; ++r) {
        auto o_state = state_out + ((uint)(n * Dv + row0 + r)) * Dk;
        for (int i = 0; i < n_per_t; ++i) o_state[n_per_t * lane + i] = (StT)st[r][i];
    }
"""

_GDN_VERIFY_GATE_SRC = r"""
    constexpr int n_per_t = Dv / 32;
    uint lane = thread_position_in_threadgroup.x;
    uint row = thread_position_in_grid.y;
    if (row >= (uint)nrows) return;
    auto prow = pre + (size_t)row * Dv + n_per_t * lane;
    auto zrow = z + (size_t)row * Dv + n_per_t * lane;
    float v[n_per_t];
    float ss = 0.0f;
    for (int i = 0; i < n_per_t; ++i) { v[i] = prow[i]; ss += v[i] * v[i]; }
    ss = simd_sum(ss);
    float rms_denom = metal::fast::rsqrt(metal::precise::divide(ss, (float)Dv) + 1e-6f);
    for (int i = 0; i < n_per_t; ++i) {
        float xn = v[i] * rms_denom * (float)norm_weight[n_per_t * lane + i];
        float zv = (float)zrow[i];
        float sig = metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-zv));
        float gate = GATE_SIGMOID ? sig : zv * sig;
        y[(size_t)row * Dv + n_per_t * lane + i] = (InT)(gate * xn);
    }
"""

_gdn_fused_verify_kernel = (
    _metal_kernel(
        name="gmlx_gated_delta_verify_scan",
        input_names=[
            "conv_input",
            "conv_weight",
            "ba",
            "A_log",
            "dt_bias",
            "state_in",
            "T",
        ],
        output_names=["pre", "state_out", "states"],
        source=_GDN_VERIFY_SCAN_SRC,
    )
    if mx.metal.is_available()
    else None
)

_gdn_verify_rec_kernel = (
    _metal_kernel(
        name="gmlx_gated_delta_verify_scan_rec",
        input_names=[
            "conv_input",
            "conv_weight",
            "ba",
            "A_log",
            "dt_bias",
            "state_in",
            "T",
            "rd",
            "rk",
            "rg",
            "R",
        ],
        output_names=["pre", "start", "dstore", "kstore", "gstore"],
        source=_GDN_VERIFY_REC_SRC,
    )
    if mx.metal.is_available()
    else None
)

_gdn_replay_kernel = (
    _metal_kernel(
        name="gmlx_gated_delta_replay",
        input_names=["state_in", "rd", "rk", "rg", "R"],
        output_names=["state_out"],
        source=_GDN_REPLAY_SRC,
    )
    if mx.metal.is_available()
    else None
)

_gdn_verify_gate_kernel = (
    _metal_kernel(
        name="gmlx_gated_delta_verify_gate",
        input_names=["pre", "z", "norm_weight", "nrows"],
        output_names=["y"],
        source=_GDN_VERIFY_GATE_SRC,
    )
    if mx.metal.is_available()
    else None
)

class GdnRecords(NamedTuple):
    """What a records-form verify leaves in the sink for the rollback: the
    state before the round and the per-position (delta, key, g) records."""

    base: mx.array
    records: tuple


_NO_RECORDS: list = []


def _no_records() -> tuple:
    """Placeholder records for a kernel called with R=0, which reads none."""
    if not _NO_RECORDS:
        z = (mx.zeros((1, 1, 1, 1)), mx.zeros((1, 1, 1, 1)), mx.zeros((1, 1, 1)))
        mx.eval(z)
        _NO_RECORDS.append(z)
    return _NO_RECORDS[0]


_STEPS_CONST: dict = {}
# Set by a caller that replays records outside an eval (qwen4_exp
# verify_bound) on a thread while it holds a session: the thread's step
# counts are then arrays built from host values, there with no eval, one a
# (count, rows, use). Other threads keep the step counts of today (a later
# model in a server runs on a generation worker of its own).
_host_steps = threading.local()


def host_steps(on: bool) -> None:
    """Host-built step counts for replay_steps on this thread, or not."""
    _host_steps.on = bool(on)


def replay_steps(steps, rows: int, use: int = 0) -> mx.array:
    """Per-row replay step counts as the int32 [rows] array the replay
    kernels read: an int applies to every row, a sequence gives one count
    per row. ``use`` keeps the arrays of two readers apart (the state
    replay and the conv window of one cache are two inputs of a record)."""
    if isinstance(steps, mx.array):
        return steps.astype(mx.int32).reshape(rows)
    if isinstance(steps, int):
        if not getattr(_host_steps, "on", False):
            return mx.full((rows,), steps, dtype=mx.int32)
        key = (steps, rows, use)
        a = _STEPS_CONST.get(key)
        if a is None:
            if len(_STEPS_CONST) > 256:
                _STEPS_CONST.clear()
            a = _STEPS_CONST[key] = mx.array([steps] * rows, dtype=mx.int32)
        return a
    return mx.array([int(t) for t in steps], dtype=mx.int32)


def gdn_replay_state(base: mx.array, records: tuple, steps) -> mx.array:
    """The recurrent state after the first ``steps`` recorded positions of
    each row, replayed onto ``base``. ``steps`` is an int for every row or
    one count per row. Lazy: a fused kernel that takes the replay itself
    leaves this array unevaluated."""
    B, Hv, Dv, Dk = base.shape
    SGS, RPS = _GDN_VERIFY_SGS, _GDN_VERIFY_RPS
    (state,) = _gdn_replay_kernel(
        inputs=[base, *records, replay_steps(steps, B)],
        template=[("StT", base.dtype), ("Dk", Dk), ("Dv", Dv), ("Hv", Hv),
                  ("SGS", SGS), ("RPS", RPS)],
        grid=(32, SGS, B * Hv * (Dv // _GDN_VERIFY_ROWS)),
        threadgroup=(32, SGS, 1),
        output_shapes=[base.shape],
        output_dtypes=[base.dtype],
    )
    return state


def set_gdn_replay(cache, base: mx.array, records: tuple, steps) -> None:
    """Leave ``cache``'s recurrent state as ``base`` plus a replay of
    ``steps`` records (an int for every row, or one count per row).
    ``cache[1]`` becomes the lazy replay, so any reader gets the right
    state, and the fused kernels take the pending replay into their own
    prologue instead (take_gdn_replay)."""
    steps = replay_steps(steps, int(base.shape[0]))
    state = gdn_replay_state(base, records, steps)
    cache[1] = state
    cache._gdn_replay = (state, base, records, steps)


def take_gdn_replay(cache):
    """``(base, records, steps)`` when ``cache[1]`` is still the replay
    set_gdn_replay left, else None. Clears the pending record either way.
    A writer that replaces ``cache[1]`` voids the record by identity; one
    that updated the array in place would not, and none does."""
    pend = getattr(cache, "_gdn_replay", None)
    if pend is None:
        return None
    cache._gdn_replay = None
    if pend[0] is not cache[1]:
        return None
    return pend[1], pend[2], pend[3]


# One-kernel verify ("v2"), records form only. One threadgroup per (row,
# value head): a prologue computes the conv, silu, q/k norm and gates of
# every position once, one simdgroup a position, into threadgroup memory;
# the recurrence runs from threadgroup memory with RIF state rows in flight
# per simdgroup and the next rows loaded before the current rows are
# stored; the gated output norm runs after it in the same threadgroup. The
# conv window is read from the carried rows and the pending block's rows
# (set_gdn_conv), so the forward builds no concatenated conv input, and a
# rollback copies no state and no conv rows. Where b and a are float or
# q8_0 rows the kernel takes their weight and x and computes them in the
# prologue, so the layer runs no b/a GEMV.
#
# The float ops and their order are those of the scan and gate kernels
# above (and of the head GEMV for float b and a), so its outputs, records
# and replayed states equal theirs bit for bit at every width. With
# GMLX_GDN_V2_FAST (default on for Dk=128, float32 state, and BA_FOLD 0
# or 2), the kernel uses float4 state loads/stores and picks NSG=16, RIF=4
# on M5+ (NSG=8, RIF=2 on M3/M4 and unknown chips; override with
# GMLX_GDN_V2_NSG and GMLX_GDN_V2_RIF), keeping the same bits.
#
# The layout (a threadgroup per value head, phases that hand operands over
# in threadgroup memory, rows in flight) follows the verify_gdn_fused
# kernel of Splash (Apache-2.0). No code is copied.
_GDN_V2_NSG = 8
_GDN_V2_RIF = 2
_GDN_V2_MAX_ROWS = 16
# Metal's threadgroup memory limit on Apple GPUs.
_GDN_V2_TG_BYTES = 32768

_GDN_VERIFY_V2_SRC = r"""
    constexpr int n_per_t = Dk / 32;
    constexpr int v_per_t = Dv / 32;
    constexpr int key_dim = Hk * Dk;
    constexpr int value_dim = Hv * Dv;
    constexpr int conv_dim = 2 * key_dim + value_dim;
    constexpr int RPSG = Dv / NSG;
    constexpr int PASSES = (SMAX + NSG - 1) / NSG;
    constexpr int KEEP = K_size - 1;
    const float inv_scale = metal::fast::rsqrt((float)Dk);

    uint lane = thread_position_in_threadgroup.x;
    uint sg   = thread_position_in_threadgroup.y;
    uint n    = threadgroup_position_in_grid.z;
    uint b_idx = n / Hv;
    uint hv_idx = n % Hv;
    uint hk_idx = TILED ? (hv_idx % Hk) : (hv_idx / (Hv / Hk));
    bool qk_writer = TILED ? (hv_idx < Hk) : (hv_idx % (Hv / Hk) == 0);
    uint Tn = (uint)T;
    int Rs = REPLAY ? (int)R[b_idx] : 0;
    int Rc = REPLAY ? (int)RC[b_idx] : 0;

    threadgroup float q_sh[SMAX * Dk];
    threadgroup float k_sh[SMAX * Dk];
    // v of each position, then the recurrent output in its place.
    threadgroup float v_sh[SMAX * Dv];
    threadgroup float g_sh[SMAX];
    threadgroup float beta_sh[SMAX];

    float A = metal::fast::exp((float)A_log[hv_idx]);
    float dtb = (float)dt_bias[hv_idx];
    auto cb = conv_base + (uint)b_idx * KEEP * conv_dim;
    auto pqb = pq + (uint)b_idx * (uint)pq_shape[1] * conv_dim;
    auto xb = qkv + (uint)b_idx * Tn * conv_dim;

    // The conv rows the pending block leaves (row sg of the window this
    // block starts from) and the rows this block leaves when all of it is
    // kept, loaded ahead of the stores.
    InT carry[2][v_per_t + 2 * n_per_t];
    if (sg < KEEP) {
        int hs = Rc + (int)sg;
        int u = (int)Tn + (int)sg;
        int hu = Rc + u;
        const device InT* src[2];
        src[0] = hs < KEEP ? cb + (uint)hs * conv_dim : pqb + (uint)(hs - KEEP) * conv_dim;
        src[1] = u >= KEEP ? xb + (uint)(u - KEEP) * conv_dim
               : (hu < KEEP ? cb + (uint)hu * conv_dim : pqb + (uint)(hu - KEEP) * conv_dim);
        for (int c = REPLAY ? 0 : 1; c < 2; ++c) {
            for (int i = 0; i < v_per_t; ++i)
                carry[c][i] = src[c][2 * key_dim + hv_idx * Dv + v_per_t * lane + i];
            for (int i = 0; i < n_per_t; ++i) {
                carry[c][v_per_t + i] = src[c][hk_idx * Dk + n_per_t * lane + i];
                carry[c][v_per_t + n_per_t + i] = src[c][key_dim + hk_idx * Dk + n_per_t * lane + i];
            }
        }
    }

    for (int pass = 0; pass < PASSES; ++pass) {
        uint t = sg + (uint)pass * NSG;
        if (t >= Tn) break;
        // Tap w of position t: the carried window, then the block.
        const device InT* tap[K_size];
        for (int w = 0; w < K_size; ++w) {
            int u = (int)t + w;
            if (u >= KEEP) {
                tap[w] = xb + (uint)(u - KEEP) * conv_dim;
            } else {
                int h = Rc + u;
                tap[w] = h < KEEP ? cb + (uint)h * conv_dim
                                  : pqb + (uint)(h - KEEP) * conv_dim;
            }
        }
        float bv, av;
        if (BA_FOLD == 2) {
            // q8_0 ba_weight [2 * Hv, XK / 32 * 34]: lanes 0..15 compute b,
            // lanes 16..31 compute a.
            const int is_a = lane >= 16 ? 1 : 0;
            const int lr = (int)lane & 15;
            const int row_bytes = (XK / 32) * 34;
            const device uint8_t* wr = ((const device uint8_t*)ba)
                + (size_t)(is_a * Hv + hv_idx) * row_bytes;
            auto xr = x + ((uint)b_idx * Tn + t) * XK;
            float res = 0.0f;
            for (int k0 = 0; k0 < XK; k0 += 128) {
                const int kg = k0 + lr * 8;
                const int blk = kg >> 5;
                const int within = kg & 31;
                const device uint8_t* blk_p = wr + blk * 34;
                const float d = float(*(const device half*)blk_p);
                const device char* qp = (const device char*)(blk_p + 2 + within);
                float partial = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    partial = metal::fma((float)xr[kg + j], (float)qp[j], partial);
                res = metal::fma(d, partial, res);
            }
            for (int off = 8; off >= 1; off >>= 1) res += simd_shuffle_xor(res, (ushort)off);
            float ra = simd_shuffle_down(res, (ushort)16);
            bv = (float)(InT)res; av = (float)(InT)ra;
        } else if (BA_FOLD == 1) {
            // b and a of position t from x and the b/a weight (in ba): lanes
            // 0..7 take row hv and lanes 8..15 row Hv + hv, in the head
            // GEMV's order, so the bits are its bits.
            float res = 0.0f;
            if (lane < 16) {
                int lr = (int)lane & 7;
                auto xr = x + ((uint)b_idx * Tn + t) * XK;
                auto wr = ba + (lane < 8 ? hv_idx : Hv + hv_idx) * XK;
                for (int k0 = 0; k0 < XK; k0 += 64) {
                    int k = k0 + lr * 8;
                    float acc = 0.0f;
                    for (int j = 0; j < 8; ++j)
                        if (k + j < XK) acc += (float)wr[k + j] * (float)xr[k + j];
                    res += acc;
                }
            }
            for (int off = 4; off >= 1; off >>= 1) res += simd_shuffle_down(res, (ushort)off);
            float ra = simd_shuffle_down(res, (ushort)8);
            bv = (float)(TX)res; av = (float)(TX)ra;
        } else {
            uint ba_base = ((b_idx * Tn + t) * 2) * Hv;
            bv = (float)ba[ba_base + hv_idx]; av = (float)ba[ba_base + Hv + hv_idx];
        }
        float ab = av + dtb;
        float sp = ab > 20.0f ? ab : metal::fast::log(1.0f + metal::fast::exp(ab));
        float g = metal::fast::exp(-A * sp);
        float beta = metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-bv));

        float qn[n_per_t], kn[n_per_t];
        float qsq = 0.0f, ksq = 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
            int dk = n_per_t * lane + i;
            int qch = hk_idx * Dk + dk;
            int kch = key_dim + hk_idx * Dk + dk;
            float qa = 0.0f, ka = 0.0f;
            for (int w = 0; w < K_size; ++w) {
                qa += (float)tap[w][qch] * conv_weight[w * conv_dim + qch];
                ka += (float)tap[w][kch] * conv_weight[w * conv_dim + kch];
            }
            if (CONV_BF16) { qa = (float)(InT)qa; ka = (float)(InT)ka; }
            float qs = qa * metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-qa));
            float ks = ka * metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-ka));
            qn[i] = qs; kn[i] = ks; qsq += qs * qs; ksq += ks * ks;
        }
        float vv[v_per_t];
        for (int i = 0; i < v_per_t; ++i) {
            int vch = 2 * key_dim + hv_idx * Dv + v_per_t * lane + i;
            float va = 0.0f;
            for (int w = 0; w < K_size; ++w)
                va += (float)tap[w][vch] * conv_weight[w * conv_dim + vch];
            if (CONV_BF16) va = (float)(InT)va;
            vv[i] = va * metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-va));
        }
        qsq = simd_sum(qsq); ksq = simd_sum(ksq);
        float qscale = inv_scale * inv_scale
            * metal::fast::rsqrt(metal::precise::divide(qsq, (float)Dk) + 1e-6f);
        float kscale = inv_scale
            * metal::fast::rsqrt(metal::precise::divide(ksq, (float)Dk) + 1e-6f);
        uint rt = ((uint)b_idx * RSTRIDE + t) * Hv + hv_idx;
        for (int i = 0; i < n_per_t; ++i) {
            qn[i] *= qscale; kn[i] *= kscale;
            q_sh[t * Dk + n_per_t * lane + i] = qn[i];
            k_sh[t * Dk + n_per_t * lane + i] = kn[i];
            kstore[rt * Dk + n_per_t * lane + i] = kn[i];
        }
        for (int i = 0; i < v_per_t; ++i) v_sh[t * Dv + v_per_t * lane + i] = vv[i];
        if (lane == 0) { g_sh[t] = g; beta_sh[t] = beta; gstore[rt] = g; }
/*CAPROWS*/
    }
    if (sg < KEEP) {
        for (int c = REPLAY ? 0 : 1; c < 2; ++c) {
            auto dst = (c == 0 ? conv_start : conv_out) + ((uint)b_idx * KEEP + sg) * conv_dim;
            for (int i = 0; i < v_per_t; ++i)
                dst[2 * key_dim + hv_idx * Dv + v_per_t * lane + i] = carry[c][i];
            if (qk_writer) {
                for (int i = 0; i < n_per_t; ++i) {
                    dst[hk_idx * Dk + n_per_t * lane + i] = carry[c][v_per_t + i];
                    dst[key_dim + hk_idx * Dk + n_per_t * lane + i] = carry[c][v_per_t + n_per_t + i];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int row_base = (int)sg * RPSG;
    float st[RIF][n_per_t], nx[RIF][n_per_t];
    for (int r = 0; r < RIF; ++r) {
        if (V2_FAST && n_per_t == 4) {
            float4 sv = *(const device float4*)(state_in + ((uint)(n * Dv + row_base + r)) * Dk + 4 * lane);
            st[r][0] = sv.x; st[r][1] = sv.y; st[r][2] = sv.z; st[r][3] = sv.w;
        } else {
            auto i_state = state_in + ((uint)(n * Dv + row_base + r)) * Dk;
            for (int i = 0; i < n_per_t; ++i) st[r][i] = (float)i_state[n_per_t * lane + i];
        }
    }
    for (int bt = 0; bt < RPSG; bt += RIF) {
        int row0 = row_base + bt;
        for (int p = 0; p < Rs; ++p) {
            uint rb = ((uint)b_idx * (uint)rd_shape[1] + p) * Hv + hv_idx;
            float gp = rg[rb];
            float kp[n_per_t];
            if (V2_FAST && n_per_t == 4) {
                int kb = (int)(rb * Dk + 4 * lane);
                kp[0] = rk[kb]; kp[1] = rk[kb + 1]; kp[2] = rk[kb + 2]; kp[3] = rk[kb + 3];
            } else {
                for (int i = 0; i < n_per_t; ++i) kp[i] = rk[rb * Dk + n_per_t * lane + i];
            }
            for (int r = 0; r < RIF; ++r) {
                float dp = rd[rb * Dv + row0 + r];
                for (int i = 0; i < n_per_t; ++i) { st[r][i] *= gp; st[r][i] += kp[i] * dp; }
            }
        }
        if (bt + RIF < RPSG) {
            for (int r = 0; r < RIF; ++r) {
                if (V2_FAST && n_per_t == 4) {
                    float4 sv = *(const device float4*)(state_in + ((uint)(n * Dv + row0 + RIF + r)) * Dk + 4 * lane);
                    nx[r][0] = sv.x; nx[r][1] = sv.y; nx[r][2] = sv.z; nx[r][3] = sv.w;
                } else {
                    auto i_state = state_in + ((uint)(n * Dv + row0 + RIF + r)) * Dk;
                    for (int i = 0; i < n_per_t; ++i) nx[r][i] = (float)i_state[n_per_t * lane + i];
                }
            }
        }
        if (REPLAY) {
            for (int r = 0; r < RIF; ++r) {
                if (V2_FAST && n_per_t == 4) {
                    *(device float4*)(start + ((uint)(n * Dv + row0 + r)) * Dk + 4 * lane) =
                        float4(st[r][0], st[r][1], st[r][2], st[r][3]);
                } else {
                    auto s_state = start + ((uint)(n * Dv + row0 + r)) * Dk;
                    for (int i = 0; i < n_per_t; ++i) s_state[n_per_t * lane + i] = (StT)st[r][i];
                }
            }
        }
        for (uint t = 0; t < Tn; ++t) {
            float g = g_sh[t];
            float beta = beta_sh[t];
            float kn[n_per_t], qn[n_per_t];
            for (int i = 0; i < n_per_t; ++i) {
                kn[i] = k_sh[t * Dk + n_per_t * lane + i];
                qn[i] = q_sh[t * Dk + n_per_t * lane + i];
            }
            // One reduction a phase for the rows in flight.
            vec<float, RIF> mem, delta, out;
            for (int r = 0; r < RIF; ++r) {
                float kv_mem = 0.0f;
                for (int i = 0; i < n_per_t; ++i) { st[r][i] *= g; kv_mem += st[r][i] * kn[i]; }
                mem[r] = kv_mem;
            }
            mem = simd_sum(mem);
            for (int r = 0; r < RIF; ++r) {
                delta[r] = (v_sh[t * Dv + row0 + r] - mem[r]) * beta;
                float o = 0.0f;
                for (int i = 0; i < n_per_t; ++i) { st[r][i] += kn[i] * delta[r]; o += st[r][i] * qn[i]; }
                out[r] = o;
            }
            out = simd_sum(out);
            if (lane == 0) {
                for (int r = 0; r < RIF; ++r) {
                    dstore[(((uint)b_idx * RSTRIDE + t) * Hv + hv_idx) * Dv + row0 + r] = delta[r];
                    v_sh[t * Dv + row0 + r] = out[r];
                }
            }
        }
        for (int r = 0; r < RIF; ++r)
            for (int i = 0; i < n_per_t; ++i) st[r][i] = nx[r][i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int pass = 0; pass < PASSES; ++pass) {
        uint t = sg + (uint)pass * NSG;
        if (t >= Tn) break;
        float ov[v_per_t];
        float ss = 0.0f;
        for (int i = 0; i < v_per_t; ++i) {
            ov[i] = v_sh[t * Dv + v_per_t * lane + i];
            ss += ov[i] * ov[i];
        }
        ss = simd_sum(ss);
        float rms_denom = metal::fast::rsqrt(metal::precise::divide(ss, (float)Dv) + 1e-6f);
        uint row = ((uint)b_idx * Tn + t) * Hv + hv_idx;
        for (int i = 0; i < v_per_t; ++i) {
            float xn = ov[i] * rms_denom * (float)norm_weight[v_per_t * lane + i];
            float zv = (float)z[row * Dv + v_per_t * lane + i];
            float sig = metal::precise::divide(1.0f, 1.0f + metal::fast::exp(-zv));
            float gate = GATE_SIGMOID ? sig : zv * sig;
            y[row * Dv + v_per_t * lane + i] = (InT)(gate * xn);
        }
    }
"""

# The fixed row capacity form (GatedDeltaNet._verify_row_cap): the records
# are written at SMAX rows a batch row whatever the block's width, and the
# block's conv rows are copied out at the same capacity, so the arrays a
# round leaves for the next one have one shape for every width. Rows past
# the block's width are never written and never read (a replay reads the
# first R records, a window the first RC rows). The plain form's source is
# the text below with the block's width as the stride and no copy.
_GDN_V2_CAP_ROWS = r"""
        {
            auto cr = crows + ((uint)b_idx * (uint)SMAX + t) * conv_dim;
            auto xr = tap[K_size - 1];
            for (int i = 0; i < v_per_t; ++i) {
                int vch = 2 * key_dim + hv_idx * Dv + v_per_t * lane + i;
                cr[vch] = xr[vch];
            }
            if (qk_writer) {
                for (int i = 0; i < n_per_t; ++i) {
                    int dk = hk_idx * Dk + n_per_t * lane + i;
                    cr[dk] = xr[dk];
                    cr[key_dim + dk] = xr[key_dim + dk];
                }
            }
        }
"""

_GDN_V2_INPUTS = [
    "conv_base",
    "pq",
    "qkv",
    "conv_weight",
    "ba",
    "A_log",
    "dt_bias",
    "state_in",
    "T",
    "rd",
    "rk",
    "rg",
    "R",
    "RC",
    "z",
    "norm_weight",
    "x",
]
_GDN_V2_OUTPUTS = ["y", "start", "conv_start", "dstore", "kstore", "gstore",
                   "conv_out"]

_gdn_verify_v2_kernel = (
    _metal_kernel(
        name="gmlx_gated_delta_verify_v2",
        input_names=_GDN_V2_INPUTS,
        output_names=_GDN_V2_OUTPUTS,
        source=_GDN_VERIFY_V2_SRC.replace("RSTRIDE", "Tn")
        .replace("/*CAPROWS*/\n", ""),
    )
    if mx.metal.is_available()
    else None
)

_gdn_verify_v2_cap_kernel = (
    _metal_kernel(
        name="gmlx_gated_delta_verify_v2_cap",
        input_names=_GDN_V2_INPUTS,
        output_names=[*_GDN_V2_OUTPUTS, "crows"],
        source=_GDN_VERIFY_V2_SRC.replace("RSTRIDE", "(uint)SMAX")
        .replace("/*CAPROWS*/\n", _GDN_V2_CAP_ROWS),
    )
    if mx.metal.is_available()
    else None
)


class GdnConvRows(NamedTuple):
    """What a v2 verify leaves in the sink for the conv rollback: the conv
    window the block started from and the block's own conv input rows."""

    base: mx.array
    rows: mx.array


def gdn_conv_window(base: mx.array, rows: mx.array, steps) -> mx.array:
    """The conv window after the first ``steps`` of ``rows`` on ``base``
    (an int for every row, or one count per row). Lazy."""
    keep = int(base.shape[1])
    hist = mx.concatenate([base, rows], axis=1)
    if isinstance(steps, int):
        return mx.contiguous(hist[:, steps:steps + keep])
    if not isinstance(steps, mx.array):
        steps = mx.array([int(t) for t in steps], dtype=mx.int32)
    idx = steps[:, None] + mx.arange(keep, dtype=mx.int32)[None, :]
    return mx.take_along_axis(hist, idx[..., None], axis=1)


def set_gdn_conv(cache, base: mx.array, rows: mx.array, steps) -> None:
    """Leave ``cache``'s conv state as the window after ``steps`` of
    ``rows`` on ``base``. ``cache[0]`` becomes the lazy window, so any
    reader gets the right rows, and the v2 kernel reads ``base`` and
    ``rows`` itself instead (take_gdn_conv)."""
    win = gdn_conv_window(base, rows, steps)
    cache[0] = win
    cache._gdn_conv = (win, base, rows,
                       replay_steps(steps, int(base.shape[0]), 1))


def take_gdn_conv(cache):
    """``(base, rows, steps)`` when ``cache[0]`` is still the window
    set_gdn_conv left, else None. Clears the pending window either way."""
    pend = getattr(cache, "_gdn_conv", None)
    if pend is None:
        return None
    cache._gdn_conv = None
    if pend[0] is not cache[0]:
        return None
    return pend[1], pend[2], pend[3]


def gdn_verify_v2_default() -> bool:
    """Whether the one-kernel verify is on: ``GMLX_GDN_VERIFY_V2`` when
    set (1 forces it on any GPU), else on from the M3 generation up. Its
    256-thread groups (512 on M5 and later with ``GMLX_GDN_V2_FAST``) are
    not validated on M1 and M2 (see gdn_sg)."""
    forced = env_int("GMLX_GDN_VERIFY_V2", -1)
    if forced >= 0:
        return forced > 0
    from gmlx.load.dtypes import gpu_arch_gen

    gen = gpu_arch_gen()
    return gen == 0 or gen >= 15


_NO_CONV_ROWS: dict = {}


def _no_conv_rows(dtype) -> mx.array:
    """Placeholder pending rows for a kernel called with RC=0. Eight
    elements, so mlx binds it in the device address space like the rows it
    stands in for."""
    if dtype not in _NO_CONV_ROWS:
        z = mx.zeros((1, 1, 8), dtype=dtype)
        mx.eval(z)
        _NO_CONV_ROWS[dtype] = z
    return _NO_CONV_ROWS[dtype]


def _gdn_verify_v2(self, inputs, mixed_qkv, ba, z, mask, cache, gdn_sink,
                   ba_weight=None):
    """The verify forward from the projections on, through the one-kernel
    form. None where it does not apply and the caller runs the two-kernel
    form: more than 16 positions, head dims that do not tile its grid, a
    ragged batch (``cache.lengths``), or a conv state of another dtype.
    With ``ba_weight`` (b's rows then a's, float or packed q8_0 uint8)
    ``ba`` is not read: the kernel computes b and a from ``inputs``, with
    the head GEMV's bits for float weights. With ``GMLX_GDN_V2_FAST`` on
    (default), Dk=128 calls without float ``ba_weight`` use ``float4``
    state loads/stores and ``NSG=16, RIF=4`` on M5+ (``NSG=8, RIF=2`` on
    M3/M4 and unknown chips), overridable via ``GMLX_GDN_V2_NSG`` and
    ``GMLX_GDN_V2_RIF``.
    A layer with ``_verify_row_cap`` set gets the fixed row capacity form:
    records and conv rows of 8 rows (16 past 8 positions) a batch row, of
    which the first S are written, and a pending conv window after a full
    accept too."""
    B, S, _ = inputs.shape
    Dv, Dk = self.head_v_dim, self.head_k_dim
    Hv, Hk = self.num_v_heads, self.num_k_heads
    K = self.conv_kernel_size
    NSG, RIF = _GDN_V2_NSG, _GDN_V2_RIF
    # gmlx: vectorize state loads and widen verify v2 on M5+ for BA_FOLD 0/2.
    # M3/M4 and unknown chips stay at 8 simdgroups (256 threads) unless
    # GMLX_GDN_V2_NSG overrides, because 512-thread launches are untested there.
    v2_fast = env_bool("GMLX_GDN_V2_FAST", True)
    if v2_fast and Dk == 128 and (
        ba_weight is None or ba_weight.dtype == mx.uint8
    ):
        from gmlx.load.dtypes import gpu_arch_gen

        default_nsg = 16 if gpu_arch_gen() >= 17 else _GDN_V2_NSG
        NSG = env_int("GMLX_GDN_V2_NSG", default_nsg)
        RIF = env_int("GMLX_GDN_V2_RIF", 4 if NSG >= 16 else 2)
        if (
            NSG < 1
            or NSG > 32
            or RIF < 2
            or Dv % (NSG * RIF) != 0
            or not 2 <= K <= NSG + 1
        ):
            NSG, RIF = _GDN_V2_NSG, _GDN_V2_RIF
            v2_fast = False
    else:
        v2_fast = False
    smax = 8 if S <= 8 else _GDN_V2_MAX_ROWS
    if (
        _gdn_verify_v2_kernel is None
        or cache is None
        or S > _GDN_V2_MAX_ROWS
        or Dk % 32 != 0
        or Dv % 32 != 0
        or Dv % (NSG * RIF) != 0
        or not 2 <= K <= NSG + 1
        or 4 * smax * (2 * Dk + Dv + 2) > _GDN_V2_TG_BYTES
        or getattr(cache, "lengths", None) is not None
    ):
        return None
    dtype = mixed_qkv.dtype
    conv_state = cache[0]
    if conv_state is not None and (
            conv_state.shape[0] != B or conv_state.dtype != dtype):
        if conv_state.shape[0] == B:
            return None
        conv_state = None
    pend_conv = take_gdn_conv(cache)
    if conv_state is None:
        conv_state = mx.zeros((B, K - 1, self.conv_dim), dtype=dtype)
        pend_conv = None
    if pend_conv is not None and pend_conv[1].dtype != dtype:
        pend_conv = None
    if mask is not None and mask.shape[0] == B:
        mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)

    init_state = cache[1]
    state = init_state
    pend = take_gdn_replay(cache)
    if state is None or state.shape[0] != B:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
        pend = None

    cw = getattr(self, "_gdn_verify_conv_weight", None)
    if cw is None or cw[0] != id(self.conv1d.weight):
        w = self.conv1d.weight[:, :, 0].T.astype(mx.float32)
        mx.eval(w)
        cw = (id(self.conv1d.weight), w)
        self._gdn_verify_conv_weight = cw

    replay = pend is not None or pend_conv is not None
    if pend is None:
        base, records, steps = state, _no_records(), replay_steps(0, B)
    else:
        base, records, steps = pend
    if pend_conv is None:
        conv_base, conv_rows, conv_steps = (
            conv_state, _no_conv_rows(dtype), replay_steps(0, B, 1))
    else:
        conv_base, conv_rows, conv_steps = pend_conv
    fold = 0 if ba_weight is None else (2 if ba_weight.dtype == mx.uint8 else 1)
    x = mx.contiguous(inputs) if fold else _no_conv_rows(dtype)
    v2_fast_t = int(
        v2_fast and Dk == 128 and base.dtype == mx.float32 and fold != 1
    )
    # Fixed row capacity form: see _GDN_V2_CAP_ROWS.
    cap = bool(getattr(self, "_verify_row_cap", False))
    rows = smax if cap else S
    y, start, conv_start, rd, rk, rg, conv_out, *crows = (
            _gdn_verify_v2_cap_kernel if cap else _gdn_verify_v2_kernel)(
        inputs=[conv_base, conv_rows, mixed_qkv, cw[1],
                ba_weight if fold else ba, self.A_log,
                self.dt_bias, base, S, *records, steps, conv_steps,
                z, self.norm.weight, x],
        template=[
            ("InT", dtype),
            ("StT", base.dtype),
            ("Dk", Dk),
            ("Dv", Dv),
            ("Hk", Hk),
            ("Hv", Hv),
            ("K_size", K),
            ("TILED", _kv_heads_tiled(self)),
            ("CONV_BF16", 1),
            ("GATE_SIGMOID", int(bool(getattr(self, "gdn_gate_sigmoid", False)))),
            ("REPLAY", int(replay)),
            ("NSG", NSG),
            ("RIF", RIF),
            ("SMAX", smax),
            ("BA_FOLD", fold),
            ("V2_FAST", v2_fast_t),
            ("XK", int(x.shape[-1])),
            ("TX", x.dtype),
        ],
        grid=(32, NSG, B * Hv),
        threadgroup=(32, NSG, 1),
        output_shapes=[
            (B, S, Hv, Dv),
            # Written only after a replay; else the inputs are the start.
            base.shape if replay else (1,),
            conv_base.shape if replay else (1,),
            (B, rows, Hv, Dv),
            (B, rows, Hv, Dk),
            (B, rows, Hv),
            (B, K - 1, self.conv_dim),
            *([(B, rows, self.conv_dim)] if cap else []),
        ],
        output_dtypes=[dtype, base.dtype, dtype, mx.float32, mx.float32,
                       mx.float32, dtype, *([dtype] if cap else [])],
    )
    rollback = GdnRecords(start if replay else base, (rd, rk, rg))
    conv = GdnConvRows(conv_start if replay else conv_base,
                       crows[0] if cap else mixed_qkv)
    # Full accept; the rollback shortens the replay and moves the window on
    # a rejection.
    cache[0] = conv_out
    set_gdn_replay(cache, rollback.base, rollback.records, S)
    if cap:
        # conv_out is the window after all S rows. It is left pending as
        # one, so the next verify reads the same arrays after a full
        # accept as after a rollback (the same values either way).
        cache._gdn_conv = (conv_out, conv.base, conv.rows,
                           replay_steps(S, B, 1))
    if hasattr(cache, "advance"):
        cache.advance(S)
        from gmlx.models.qwen35.owned import (
            _qwen3_5_advance_left_padding_info,
            _qwen3_5_advance_lengths_info,
        )

        _qwen3_5_advance_left_padding_info(cache, S)
        _qwen3_5_advance_lengths_info(cache, S)
    if gdn_sink is not None:
        # Slot 9 holds the conv rows (a GdnConvRows) and slot 11 the
        # records; the rollback needs nothing else.
        gdn_sink.append((None, None, None, None, None, self.A_log, self.dt_bias,
                         init_state, mask, conv, K, rollback))
    return _bf16_verify_linear(self.out_proj, y.reshape(B, S, -1))


# Dense (bf16/f16) lm_head verify projection. mx.matmul runs the F16 head at
# ~68% of peak for verify widths M=2-8 (tuned for M=1 GEMV and large-M GEMM, not
# the small-batch middle). This M-stationary GEMV-ext -- one output row per
# thread, LPR lanes reducing K, M register accumulators reused across the single
# weight read -- holds ~95% of peak flat across M=2..8, like the quantized
# mv_ext the K-quant linears use. GMLX_F16_HEAD_KERNEL=0 falls back to matmul.
_F16_HEAD_GEMV = (
    _metal_kernel(
        name="gmlx_f16_head_gemv_ext",
        input_names=["x", "w"],
        output_names=["y"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=r"""
        constexpr int LPR = 8;                 // lanes per output row (K reduction)
        constexpr int ROWS_PER_SG = 32 / LPR;  // output rows per simdgroup
        constexpr int NSG = 2;
        constexpr int BN = ROWS_PER_SG * NSG;
        constexpr int VPT = 8;                 // K values per lane per step
        constexpr int KSTEP = LPR * VPT;
        uint n_tile = threadgroup_position_in_grid.y;
        uint b_idx = threadgroup_position_in_grid.z;
        uint simd_gid = simdgroup_index_in_threadgroup;
        uint simd_lid = thread_index_in_simdgroup;
        int row_in_sg = int(simd_lid) / LPR;
        int lane_in_row = int(simd_lid) % LPR;
        int out_row = int(n_tile) * BN + int(simd_gid) * ROWS_PER_SG + row_in_sg;
        const device TX* x_base = x + (int(b_idx) * VERIFY_T) * K;
        const device TW* w_base = (out_row < N_SIZE) ? (w + out_row * K) : w;
        float result[VERIFY_T];
        for (int t = 0; t < VERIFY_T; ++t) result[t] = 0.0f;
        for (int k0 = 0; k0 < K; k0 += KSTEP) {
            int k = k0 + lane_in_row * VPT;
            float wv[VPT];
            for (int j = 0; j < VPT; ++j) wv[j] = (k + j < K) ? float(w_base[k + j]) : 0.0f;
            for (int t = 0; t < VERIFY_T; ++t) {
                float acc = 0.0f;
                for (int j = 0; j < VPT; ++j)
                    acc += wv[j] * ((k + j < K) ? float(x_base[t * K + k + j]) : 0.0f);
                result[t] += acc;
            }
        }
        for (int t = 0; t < VERIFY_T; ++t) {
            float s = result[t];
            for (int off = LPR / 2; off >= 1; off >>= 1) s += simd_shuffle_down(s, off);
            if (lane_in_row == 0 && out_row < N_SIZE)
                y[(int(b_idx) * VERIFY_T + t) * N_SIZE + out_row] = TX(s);
        }
        """,
    )
    if mx.metal.is_available()
    else None
)


# The head gemv's sums (8 lanes a row, 8 inputs a lane a 64-input step,
# summed in order, then the 3-level shuffle) with whole 8-input loads, U
# steps of weight loads issued ahead, S simdgroups a threadgroup, and the
# M rows taken T at a time across the grid, which keeps a lane's
# registers off the stack from 9 rows up. A row's sums are those of
# _F16_HEAD_GEMV whatever U, S and T are. K a multiple of 8.
_F16_HEAD_ROWS = (
    _metal_kernel(
        name="gmlx_f16_head_gemv_rows",
        input_names=["x", "w"],
        output_names=["y"],
        header="#include <metal_simdgroup>\nusing namespace metal;\n",
        source=r"""
        constexpr int KSTEP = 64;
        const int sg = int(simdgroup_index_in_threadgroup);
        const int lid = int(thread_index_in_simdgroup);
        const int lane = lid % 8;
        const int row = (int(threadgroup_position_in_grid.y) * S + sg) * 4 + lid / 8;
        const int b_idx = int(threadgroup_position_in_grid.z) / PASSES;
        const int t0 = (int(threadgroup_position_in_grid.z) % PASSES) * T;
        const device TX* xb = x + (b_idx * M + t0) * K + lane * 8;
        const device TW* wb = w + (size_t)min(row, N_SIZE - 1) * K + lane * 8;
        float res[T];
        for (int t = 0; t < T; ++t) res[t] = 0.0f;
        for (int k0 = 0; k0 < K; k0 += KSTEP * U) {
            float wv[U][8];
            for (int u = 0; u < U; ++u) {
                const int k = k0 + u * KSTEP;
                if (k + lane * 8 < K) {
                    const vec<TW, 4> lo = *(const device vec<TW, 4>*)(wb + k);
                    const vec<TW, 4> hi = *(const device vec<TW, 4>*)(wb + k + 4);
                    for (int j = 0; j < 4; ++j) {
                        wv[u][j] = float(lo[j]);
                        wv[u][4 + j] = float(hi[j]);
                    }
                }
            }
            for (int u = 0; u < U; ++u) {
                const int k = k0 + u * KSTEP;
                if (k + lane * 8 < K) {
                    for (int t = 0; t < T; ++t) {
                        if (t0 + t < M) {
                            const float4 xl = float4(*(const device vec<TX, 4>*)(xb + t * K + k));
                            const float4 xh = float4(*(const device vec<TX, 4>*)(xb + t * K + k + 4));
                            const float xv[8] = {xl[0], xl[1], xl[2], xl[3],
                                                 xh[0], xh[1], xh[2], xh[3]};
                            float acc = 0.0f;
                            for (int j = 0; j < 8; ++j) acc += wv[u][j] * xv[j];
                            res[t] += acc;
                        }
                    }
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            float s = res[t];
            for (int off = 4; off >= 1; off >>= 1) s += simd_shuffle_down(s, off);
            if (lane == 0 && row < N_SIZE && t0 + t < M)
                y[(b_idx * M + t0 + t) * N_SIZE + row] = TX(s);
        }
        """,
    )
    if mx.metal.is_available()
    else None
)


# GMLX_F16_HEAD_ROWS=0 keeps the first head gemv kernel (same sums).
_HEAD_ROWS_ON = env_bool("GMLX_F16_HEAD_ROWS", True)


def _head_rows_plan(M: int, N: int = 0) -> tuple[int, int, int]:
    """(rows a pass T, weight steps ahead U, simdgroups S) for M rows of
    N outputs. A 4-row pass that ends short of 4 rows is two to three
    times slower than these plans at 5 to 7 rows, and from 8192 outputs
    one pass is the fastest at 5 to 8 rows."""
    if M <= 4:
        return M, 2, 4
    if M <= 8:
        if N >= 8192:
            return M, 1, 2
        if M <= 6:
            return 3, 2, 4
        return (2, 2, 4) if M == 7 else (4, 2, 4)
    return 8, 1, 2


def _f16_head_gemv(x, w):
    """x [B, M, K], w [N, K] (dense bf16/f16) -> [B, M, N] == x @ w.T.
    M-stationary GEMV-ext; ~95% of peak at M=2..8 where mx.matmul is ~68%."""
    if not gpu_active():
        return x @ w.T
    B, M, Kd = x.shape
    Nd = w.shape[0]
    if _HEAD_ROWS_ON and _F16_HEAD_ROWS is not None and Kd % 8 == 0:
        T, U, S = _head_rows_plan(int(M), int(Nd))
        passes = (M + T - 1) // T
        tiles = (Nd + 4 * S - 1) // (4 * S)
        return _F16_HEAD_ROWS(
            inputs=[mx.contiguous(x), w],
            template=[("TX", x.dtype), ("TW", w.dtype), ("M", int(M)),
                      ("K", int(Kd)), ("N_SIZE", int(Nd)), ("T", T), ("U", U),
                      ("S", S), ("PASSES", passes)],
            grid=(32, S * tiles, B * passes),
            threadgroup=(32, S, 1),
            output_shapes=[(B, M, Nd)],
            output_dtypes=[x.dtype],
        )[0]
    BN = (32 // 8) * 2  # ROWS_PER_SG * NSG
    n_groups = (Nd + BN - 1) // BN
    return _F16_HEAD_GEMV(
        inputs=[mx.contiguous(x), w],
        template=[("TX", x.dtype), ("TW", w.dtype), ("VERIFY_T", int(M)),
                  ("K", int(Kd)), ("N_SIZE", int(Nd))],
        grid=(32, 2 * n_groups, B),
        threadgroup=(32, 2, 1),
        output_shapes=[(B, M, Nd)],
        output_dtypes=[x.dtype],
    )[0]


def _float_weight(linear):
    """The float ``weight`` a head GEMV can read, or None for a quantized
    linear or an adapter wrapper, which have to be called."""
    if hasattr(linear, "scales"):
        return None
    w = getattr(linear, "weight", None)
    return w if isinstance(w, mx.array) else None


def _bf16_verify_linear(linear, x):
    """Route plain nn.Linear through _f16_head_gemv at M>1. Subclasses that
    own a faster small-row route (such as _F32RowLinear) keep their own
    forward; when B > 1 and B * M <= 8, flatten B into the row axis so the
    weight is read once across the batch."""
    if (type(linear) is nn.Linear and x.shape[1] > 1
            and _F16_HEAD_GEMV is not None
            and _float_weight(linear) is not None):
        B, M, Kd = x.shape
        if B > 1 and B * M <= 8:
            out = _f16_head_gemv(
                x.reshape(1, B * M, Kd), linear.weight
            ).reshape(B, M, -1)
        else:
            out = _f16_head_gemv(x, linear.weight)
        b = getattr(linear, "bias", None)
        if b is not None:
            out = out + b
        return out
    return linear(x)


_FUSED_VERIFY_PATCH = ClassPatch()


def _gdn_fused_verify_call(
    self, inputs, mask=None, cache=None, gdn_sink=None, target_verify=False
):
    """Patched mlx-vlm ``Qwen3_5GatedDeltaNet.__call__`` routing the multi-position
    MTP verify branch (``gdn_sink`` set, S>1) through the fused kernel. Every other
    path (prefill, S=1 decode, no-sink) and any instance without the per-instance
    ``_gdn_fused_verify`` flag falls back to the stock implementation."""
    B, S, _ = inputs.shape
    target_verify = target_verify or gdn_sink is not None
    Dv = self.head_v_dim
    # S=1 plain decode (no MTP verify sink): route through the fused decode kernel -
    # the same launch-collapse the mlx-lm text path already gets. Without this,
    # text decode through the mlx-vlm class (VLM generation, MTP base/first-token
    # decode) runs the unfused conv->norm->scan->gate chain, ~7% slower per token on
    # MoE gated-delta hybrids (dense is a wash). Same fp32-accurate (not
    # bit-identical) kernel as the text path; greedy diverges only at near-ties.
    if (
        S == 1
        and gdn_sink is None
        and getattr(self, "_gdn_fused_verify", False)
        and _gdn_fused_decode_kernel is not None
        and (mask is None or not isinstance(mask, mx.array))
        and cache is not None
        and cache[1] is not None
        and Dv % gdn_sg(B) == 0
        and self.head_k_dim % 32 == 0
    ):
        if _ROUTE_DEBUG:
            _log_gdn_route_once("vlm", S, B, gdn_sink, mask, "fused-decode")
        return _gdn_fused_decode_body(self, inputs, cache, vlm_cache_advance=True)
    if (
        not getattr(self, "_gdn_fused_verify", False)
        or gdn_sink is None
        or S <= 1
        or _gdn_fused_verify_kernel is None
        or not verify_dims_fit(self.head_k_dim, Dv)
    ):
        if _ROUTE_DEBUG:
            _log_gdn_route_once("vlm", S, B, gdn_sink, mask, "STOCK-unfused")
        return _FUSED_VERIFY_PATCH.stock(
            self, inputs, mask, cache, gdn_sink, target_verify
        )
    if _ROUTE_DEBUG:
        _log_gdn_route_once("vlm", S, B, gdn_sink, mask, "fused-verify")

    return _gdn_fused_verify_body(self, inputs, mask, cache, gdn_sink)


def _verify_conv_state(state, inputs, qkv, stream_dtype=None):
    """The conv state a fused verify concatenates with its ``qkv`` rows.
    A wide verify runs 16-bit streams (bf16 past 8 rows) on a state the
    narrow float32 calls before it left float32; concatenated, it would
    run the conv, the output and the streams after it float32, where the
    hc prefill kernels decline, so the state takes the rows' dtype, as
    the plain call's does (_conv_state_in). The dtype is the streams'
    (``stream_dtype``, where the hc mixer narrowed ``inputs`` from
    float32 streams) or the inputs', as the plain call decides it. A
    float32 call keeps the state the concatenation promotes: its k-quant
    rows are bf16 off float32 inputs, and a cast to them would round a
    wider state."""
    dt = stream_dtype or inputs.dtype
    if (dt in (mx.bfloat16, mx.float16) and qkv.dtype == dt
            and state.dtype.size > dt.size):
        return state.astype(dt)
    return state


def _gdn_fused_verify_body(self, inputs, mask, cache, gdn_sink, *, records=False,
                           v2=False, stream_dtype=None):
    """Fused multi-position verify forward, shared by the class patch
    (stock fallback loads) and the owned GatedDeltaNet class. Callers
    guarantee the route conditions: sink set, S>1, kernel available,
    verify_dims_fit(Dk, Dv).

    ``records`` runs the records form of the scan: the sink carries a
    GdnRecords and the cache a pending replay of all S positions, so the
    caller's rollback must know GdnRecords (the owned qwen3.5 one does).

    ``v2`` runs the one-kernel form where it applies (_gdn_verify_v2): the
    sink carries a GdnRecords and a GdnConvRows, which the caller's
    rollback must know (the qwen4_exp one does).

    ``stream_dtype``: the residual streams' dtype where the hc mixer
    narrowed ``inputs`` from it (_verify_conv_state)."""
    B, S, _ = inputs.shape
    Dv = self.head_v_dim

    multi = None
    if is_folded(self.in_proj_z):
        mixed_qkv, z = shared_linears((self.in_proj_qkv, self.in_proj_z), inputs)
    else:
        # At verify widths, the k-quant projections of each codec among
        # qkv, z and the b/a pair run as one multi-weight matmul.
        ba_kq = _gdn_ba_kq(self)
        multi = kquant_multi(
            (self.in_proj_qkv, self.in_proj_z)
            + ((ba_kq,) if ba_kq is not None
               else (self.in_proj_b, self.in_proj_a)),
            inputs, small_rows=(1, 16))
        if multi is not None and multi[0] is not None:
            mixed_qkv = multi[0]
        else:
            mixed_qkv = self.in_proj_qkv(inputs)
        if multi is not None and multi[1] is not None:
            z = multi[1]
        else:
            z = _bf16_verify_linear(self.in_proj_z, inputs)
    # b and a are tiny [D -> Hv] dense rows; two separate dispatches cost
    # ~2x the combined one at these sizes, so run them as one [2 * Hv]
    # gemv against the concatenated weight (row-independent, bit-exact).
    # Keyed on the modules as well: an adapter wrapper replaces the module
    # and has no weight of its own.
    wb = _float_weight(self.in_proj_b)
    wa = _float_weight(self.in_proj_a)
    ba_key = (id(self.in_proj_b), id(self.in_proj_a), id(wb), id(wa))
    cba = getattr(self, "_gdn_verify_ba_weight", None)
    if cba is None or cba[0] != ba_key:
        fuse_ok = (
            _F16_HEAD_GEMV is not None
            and wb is not None
            and wa is not None
            and getattr(self.in_proj_b, "bias", None) is None
            and getattr(self.in_proj_a, "bias", None) is None
            and wb.dtype == wa.dtype
        )
        wba = None
        if fuse_ok and wb is not None and wa is not None:
            wba = mx.concatenate([wb, wa], axis=0)
            mx.eval(wba)
        cba = (ba_key, wba)
        self._gdn_verify_ba_weight = cba
    ba_q8_verify_w = None
    ba_multi = multi[2:] if multi is not None else ()
    if ba_multi and all(o is not None for o in ba_multi):
        ba = (ba_multi[0] if len(ba_multi) == 1
              else mx.concatenate(list(ba_multi), axis=-1))
    elif any(o is not None for o in ba_multi):
        # b and a are of two codecs, and one of them ran with qkv or z.
        ba = mx.concatenate(
            [o if o is not None else _bf16_verify_linear(m, inputs)
             for o, m in zip(ba_multi, (self.in_proj_b, self.in_proj_a))],
            axis=-1)
    elif cba[1] is not None:
        # The one-kernel verify computes b and a itself.
        ba = (None if v2
              else (_f16_head_gemv(inputs.reshape(1, B * S, -1), cba[1]).reshape(B, S, -1)
                    if B > 1 and B * S <= 8
                    else _f16_head_gemv(inputs, cba[1])))
    elif (ba_kq := _gdn_ba_kq(self)) is not None:
        if v2 and (ba_q8_verify_w := _gdn_ba_q8_weight(self, inputs)) is not None:
            ba = None
        else:
            ba = ba_kq(inputs)
    else:
        ba = mx.concatenate(
            [
                _bf16_verify_linear(self.in_proj_b, inputs),
                _bf16_verify_linear(self.in_proj_a, inputs),
            ],
            axis=-1,
        )
    z = z.reshape(B, S, self.num_v_heads, Dv)
    if cache is not None and cache[0] is not None:
        cache[0] = _verify_conv_state(cache[0], inputs, mixed_qkv,
                                      stream_dtype)
    if v2:
        ba_w_arg = (cba[1] if cba[1] is not None else ba_q8_verify_w) if ba is None else None
        out = _gdn_verify_v2(self, inputs, mixed_qkv, ba, z, mask, cache, gdn_sink,
                             ba_weight=ba_w_arg)
        if out is not None:
            return out
    if ba is None:
        if cba[1] is not None:
            ba = (_f16_head_gemv(inputs.reshape(1, B * S, -1), cba[1]).reshape(B, S, -1)
                  if B > 1 and B * S <= 8
                  else _f16_head_gemv(inputs, cba[1]))
        else:
            ba = _gdn_ba_kq(self)(inputs)
    b = ba[..., : self.num_v_heads]
    a = ba[..., self.num_v_heads :]

    conv_state = cache[0] if (cache is not None and cache[0] is not None) else None
    if conv_state is None or conv_state.shape[0] != B:
        conv_state = mx.zeros(
            (B, self.conv_kernel_size - 1, self.conv_dim), dtype=inputs.dtype
        )
    if mask is not None and mask.shape[0] == B:
        mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
    conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
    if cache is not None:
        n_keep = self.conv_kernel_size - 1
        if getattr(cache, "lengths", None) is not None:
            ends = mx.clip(cache.lengths, 0, S)
            positions = (ends[:, None] + mx.arange(n_keep))[..., None]
            cache[0] = mx.take_along_axis(conv_input, positions, axis=1)
        else:
            cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])

    init_state = cache[1] if cache else None
    state = init_state
    if state is None or state.shape[0] != B:
        state = mx.zeros((B, self.num_v_heads, Dv, self.head_k_dim), dtype=mx.float32)

    cw = getattr(self, "_gdn_verify_conv_weight", None)
    if cw is None or cw[0] != id(self.conv1d.weight):
        w = self.conv1d.weight[:, :, 0].T.astype(mx.float32)
        mx.eval(w)
        cw = (id(self.conv1d.weight), w)
        self._gdn_verify_conv_weight = cw
    conv_weight = cw[1]

    SGS, RPS = _GDN_VERIFY_SGS, _GDN_VERIFY_RPS
    Hv, Dk = self.num_v_heads, self.head_k_dim
    tiled = _kv_heads_tiled(self)
    template = [
        ("InT", conv_input.dtype),
        ("StT", state.dtype),
        ("Dk", Dk),
        ("Dv", Dv),
        ("Hk", self.num_k_heads),
        ("Hv", Hv),
        ("K_size", self.conv_kernel_size),
        ("SGS", SGS),
        ("RPS", RPS),
        ("TILED", tiled),
        ("CONV_BF16", 1),
    ]
    grid = (32, SGS, B * Hv * (Dv // _GDN_VERIFY_ROWS))
    records = records and _gdn_verify_rec_kernel is not None
    if records:
        pend = take_gdn_replay(cache) if cache is not None else None
        if pend is None:
            base, replay, steps = state, _no_records(), replay_steps(0, B)
        else:
            base, replay, steps = pend
        pre, start, rd, rk, rg = _gdn_verify_rec_kernel(
            inputs=[conv_input, conv_weight, ba, self.A_log, self.dt_bias, base, S,
                    *replay, steps],
            template=template + [("REPLAY", int(pend is not None))],
            grid=grid,
            threadgroup=(32, SGS, 1),
            output_shapes=[
                (B, S, Hv, Dv),
                # Written only after a replay; else the base is the start.
                base.shape if pend is not None else (1,),
                (B, S, Hv, Dv),
                (B, S, Hv, Dk),
                (B, S, Hv),
            ],
            output_dtypes=[mx.float32, base.dtype, mx.float32, mx.float32,
                           mx.float32],
        )
        rollback = GdnRecords(start if pend is not None else base, (rd, rk, rg))
        if cache is not None:
            # Full accept; the rollback shortens the replay on a rejection.
            set_gdn_replay(cache, rollback.base, rollback.records, S)
    else:
        pre, new_state, rollback = _gdn_fused_verify_kernel(
            inputs=[
                conv_input,
                conv_weight,
                ba,
                self.A_log,
                self.dt_bias,
                state,
                S,
            ],
            template=template,
            grid=grid,
            threadgroup=(32, SGS, 1),
            output_shapes=[
                (B, S, Hv, Dv),
                state.shape,
                # Per-position rollback states for positions 0..S-2;
                # position S-1 would duplicate state_out and no rollback
                # path reads it (every engine call site guards accepted <
                # bs - 1).
                (B, S - 1, Hv, Dv, Dk),
            ],
            output_dtypes=[mx.float32, state.dtype, state.dtype],
        )
        if cache is not None:
            cache[1] = new_state
    nrows = B * S * self.num_v_heads
    (y,) = _gdn_verify_gate_kernel(
        inputs=[pre, z, self.norm.weight, nrows],
        template=[
            ("InT", conv_input.dtype),
            ("Dv", Dv),
            # output gate: silu(z) (qwen3.5) or sigmoid(z) (qwen4exp)
            ("GATE_SIGMOID", int(bool(getattr(self, "gdn_gate_sigmoid", False)))),
        ],
        grid=(32, nrows, 1),
        threadgroup=(32, 8, 1),
        output_shapes=[(B, S, self.num_v_heads, Dv)],
        output_dtypes=[conv_input.dtype],
    )

    if cache is not None:
        if hasattr(cache, "advance"):
            cache.advance(S)
            from gmlx.models.qwen35.owned import (
                _qwen3_5_advance_left_padding_info,
                _qwen3_5_advance_lengths_info,
            )

            _qwen3_5_advance_left_padding_info(cache, S)
            _qwen3_5_advance_lengths_info(cache, S)

    if gdn_sink is not None:
        # The rejection rollback indexes the per-position intermediate states
        # (or replays the records) and slices the conv input; the q/k/v
        # entries are only read by the no-intermediate-states fallback, which
        # this path never hits.
        gdn_sink.append(
            (
                None,
                None,
                None,
                a,
                b,
                self.A_log,
                self.dt_bias,
                init_state,
                mask,
                conv_input,
                self.conv_kernel_size,
                rollback,
            )
        )

    return _bf16_verify_linear(self.out_proj, y.reshape(B, S, -1))


_BATCHED_VERIFY_SDPA_PATCHED = False
# Stock upstream _target_verify_left_padded_attention, captured at patch
# install; tests use it as the bit-exact reference.
_STOCK_VERIFY_LEFT_PADDED = None


def _patch_batched_verify_sdpa() -> None:
    """Replace the per-position SDPA loop in _target_verify_left_padded_attention
    with a single batched call.

    For MTP verify (S=K+1 query positions), the stock code does S separate
    mx.fast.scaled_dot_product_attention calls per attention layer.  A single
    call with mask='causal' is numerically identical (verified bit-exact for
    GQA, B=1..4, d up to 4096) and saves S-1 kernel launches per layer.

    Left-padded batches (ragged prompt lengths) get the same treatment with
    an explicit [B, 1, S, T] boolean mask that encodes the per-row pad and
    causality together.  The stock path for that case groups rows by pad
    value and does an mx.take of full-depth K/V per group plus a
    per-query-position SDPA, so at depth every verify step re-reads the
    whole KV once more; the masked call touches each key exactly once.
    Masked columns contribute exp(-inf) = 0 to reductions, so the result is
    bit-exact against the group loop.  GMLX_VERIFY_RAGGED_MASK=0 restores
    the stock group-loop path (read per call)."""
    global _BATCHED_VERIFY_SDPA_PATCHED, _STOCK_VERIFY_LEFT_PADDED
    if _BATCHED_VERIFY_SDPA_PATCHED:
        return

    import os

    import gmlx.models.qwen35.language as _L

    _orig_left_padded = _L._target_verify_left_padded_attention
    _STOCK_VERIFY_LEFT_PADDED = _orig_left_padded
    _ragged_noted = set()

    def _note_ragged(route, B, L, T, pads):
        key = (route, B, L)
        if key in _ragged_noted:
            return
        _ragged_noted.add(key)
        # warn, not verbose_print: live verify traffic should never reach
        # this seam, so the one-shot must survive quiet serve logs.
        loadlog.warn(f"[verify] ragged-pads route: {route} B={B} S={L} T={T} "
                     f"max_pad={max(pads)}")

    def _batched_verify_attention(queries, keys, values, *, cache, scale, mask):
        if hasattr(cache, "bits") or queries.ndim != 4 or keys.ndim != 4:
            return _orig_left_padded(
                queries, keys, values, cache=cache, scale=scale, mask=mask
            )
        pads = getattr(cache, "_qwen3_5_decode_left_padding", None)
        if pads is None:
            pads = []
        padded = len(pads) > 0 and max(pads) > 0
        L = queries.shape[-2]
        if padded and (
            L <= 1
            or len(pads) != queries.shape[0]
            or isinstance(mask, mx.array)
            or os.environ.get("GMLX_VERIFY_RAGGED_MASK", "1") == "0"
        ):
            if L > 1:
                _note_ragged("stock-loop", queries.shape[0], L,
                             keys.shape[-2], pads)
            return _orig_left_padded(
                queries, keys, values, cache=cache, scale=scale, mask=mask
            )
        if L <= 1:
            return None
        if padded:
            _note_ragged("masked-sdpa", queries.shape[0], L,
                         keys.shape[-2], pads)
            T = keys.shape[-2]
            t = mx.arange(T)[None, None, :]
            end = (T - L) + mx.arange(L)[None, :, None]
            pad_arr = mx.array(pads, dtype=mx.int32)[:, None, None]
            sdpa_mask = ((t >= pad_arr) & (t <= end))[:, None, :, :]
        else:
            sdpa_mask = mask if isinstance(mask, mx.array) else "causal"
        return mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=scale, mask=sdpa_mask
        )

    _L._target_verify_left_padded_attention = link(_batched_verify_attention,
                                                   _orig_left_padded)
    _BATCHED_VERIFY_SDPA_PATCHED = True


_BF16_VERIFY_LINEAR_PATCHED = False


def _patch_bf16_verify_linear() -> None:
    """Route bf16 nn.Linear through the M-stationary GEMV-ext at verify width.

    MLX's bf16 matmul at small M (2..8) dispatches through a general GEMM path
    that runs at ~65-70% of peak BW. The GEMV-ext kernel (same weight read,
    M register accumulators) holds ~95% flat across M=2..8. This patches
    _target_verify_linear in the vendored qwen3.5 base so every bf16
    projection at verify width (MLP gate/up/down, attention q/k/v/o in
    UD-protected layers) benefits."""
    global _BF16_VERIFY_LINEAR_PATCHED
    if _BF16_VERIFY_LINEAR_PATCHED or _F16_HEAD_GEMV is None:
        return
    import gmlx.models.qwen35.language as _L

    _stock_tvl = _L._target_verify_linear

    def _fast_target_verify_linear(linear, x, target_verify):
        if target_verify and x.shape[1] > 1 and not hasattr(linear, "scales"):
            out = _f16_head_gemv(x, linear.weight)
            b = getattr(linear, "bias", None)
            if b is not None:
                out = out + b
            return out
        return _stock_tvl(linear, x, target_verify)

    _L._target_verify_linear = _fast_target_verify_linear
    _BF16_VERIFY_LINEAR_PATCHED = True


_S0_MODEL_GUARD_INSTALLED = False


def _patch_qwen35_empty_sequence_guard() -> None:
    """Guard Qwen3_5Model.__call__ against S=0 (empty sequence) inputs.

    mlx-vlm's batched-prefill per-row loop can produce S=0 when a row's
    left-padding consumes the entire chunk. MLX's reshape(-1) raises on
    empty arrays, crashing gated-delta and attention layers. The guard
    returns self.norm(empty) immediately -- correct because padding tokens
    produce zero hidden states, and the caller zero-pads the output."""
    global _S0_MODEL_GUARD_INSTALLED
    if _S0_MODEL_GUARD_INSTALLED:
        return
    from gmlx.models.qwen35.language import Qwen3_5Model

    _orig_model_call = Qwen3_5Model.__call__

    def _s0_guarded_call(self, inputs, inputs_embeds=None, **kw):
        if inputs_embeds is not None and inputs_embeds.shape[1] == 0:
            return self.norm(inputs_embeds)
        return _orig_model_call(self, inputs, inputs_embeds=inputs_embeds, **kw)

    Qwen3_5Model.__call__ = link(_s0_guarded_call, _orig_model_call)  # pyright: ignore[reportAttributeAccessIssue]
    _S0_MODEL_GUARD_INSTALLED = True


def _patch_gated_delta_fused_verify(model) -> None:
    """Enable the fused gated-delta verify kernel on every Qwen3_5GatedDeltaNet in
    the MTP target. Installs the class-level dispatch once (a no-op for instances
    without the per-instance ``_gdn_fused_verify`` flag) and flags this model's
    instances."""
    from gmlx.models.qwen35.language import Qwen3_5GatedDeltaNet

    _patch_qwen35_empty_sequence_guard()

    if (
        _gdn_fused_verify_kernel is None
        or not env_bool("GMLX_FUSED_GDN", True)
    ):
        return
    _FUSED_VERIFY_PATCH.install(
        Qwen3_5GatedDeltaNet, "__call__", _gdn_fused_verify_call)
    n = 0
    n_ba = 0
    cat_ba = env_bool("GMLX_GDN_BA_CAT", True)
    lm = getattr(model, "language_model", model)
    for m in lm.modules():
        if isinstance(m, Qwen3_5GatedDeltaNet):
            m._gdn_fused_verify = True
            n += 1
            # The S=1 decode branch above routes these instances through
            # _gdn_fused_decode_body too, so they need the b/a cat as much
            # as the mlx-lm text path does.
            if cat_ba and getattr(m, "_gdn_ba_weight", None) is None \
                    and _gdn_try_cat_ba(m):
                n_ba += 1
    ba = f", b/a matvecs concatenated on {n_ba}" if n_ba else ""
    loadlog.verbose_print(
        f"[patch] gated_delta: fused verify kernel enabled on {n} layers{ba}")


def _patch_dense_head_verify(model) -> None:
    """Route the MTP verify-width (M=2..8) dense-head projection through the
    M-stationary GEMV-ext kernel (``_f16_head_gemv``). mx.matmul runs a dense
    bf16/f16 head at ~68% of peak for those widths; this lifts it to ~95%.

    Arch-agnostic: instead of hooking a per-arch logits method, it runtime-
    subclasses the head module and gates on the verify width, so it fires for any
    model whose head is a dense bf16/f16 untied Linear -- qwen native-head, the
    gemma assistant's target head, llama, future arches alike. Only the verify
    branch is intercepted (decode is M=1, prefill projects M=1); every other call
    falls through to the stock matmul, so non-MTP loads are unaffected even though
    the head is subclassed. Lossless modulo f32-accum reduction order (validated
    token-identical). GMLX_F16_HEAD_KERNEL=0 disables (matmul fallback)."""
    if _F16_HEAD_GEMV is None or not env_bool("GMLX_F16_HEAD_KERNEL", True):
        return
    lm = getattr(model, "language_model", model)
    head = getattr(lm, "lm_head", None)
    w = getattr(head, "weight", None)
    if (w is None or not hasattr(w, "ndim") or w.ndim != 2
            or w.dtype not in (mx.bfloat16, mx.float16)
            or getattr(head, "bias", None) is not None):
        return  # quantized (packed-uint weight), tied, or biased -> stock path
    if getattr(type(head), "_f16_gemv_kernel", False):
        return  # already subclassed in this process

    base = cast(type[nn.Module], type(head))

    class _HeadWithGemvVerify(base):
        _f16_gemv_kernel = True
        _f16_gemv_on = True  # flip on the class for A/B; install gate is the env

        def __call__(self, x):
            if (type(self)._f16_gemv_on and x.ndim == 3 and 2 <= x.shape[1] <= 8
                    and x.shape[-1] == self.weight.shape[1]):
                return _f16_head_gemv(x, self.weight)
            return super().__call__(x)

    head.__class__ = _HeadWithGemvVerify
    loadlog.verbose_print(f"[patch] dense head: M-stationary GEMV-ext verify kernel "
          f"(vocab={w.shape[0]}, dtype={w.dtype})")
