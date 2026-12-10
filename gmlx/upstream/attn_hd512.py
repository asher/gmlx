"""Fused vector attention for head dims stock MLX leaves unfused, via mlx-kquant.

Stock MLX's fused scaled_dot_product_attention has two head_dim allowlists: a
vector path {64,96,128,256} (qL==1 decode only) and a tiled path {64,80,128}
(qL>1). Two cases fall through to a materialized matmul -> softmax -> matmul:

  - head_dim 512 (gemma-4 global/full-attention layers): excluded from both, so
    even decode materializes and leaves the GPU bandwidth-idle.
  - head_dim 256 at verify width (Qwen3.x full-attention layers, speculative
    verify with qL>1): in the vector allowlist so qL==1 decode is fused, but the
    tiled path excludes 256, so a qL>1 verify forward materializes a [Hq, qL, kL]
    score per full-attn layer at depth.

Head_dim 512 decode and verify at B == 1 take one of three mlx-kquant routes,
picked by the GQA fold's rows (qL x G), the KV heads and the depth
(_hd512_route): mlx_kquant.sdpa_vector, a compiled two-pass online-softmax kernel
(256/512 instantiations of MLX's own sdpa_vector_2pass) that walks the KV once
per folded row; the kq.sdpa_fa_verify d-split kernel, one flash-attention KV
sweep per 32-row tile; and a GQA-folded GEMM with a precise softmax, one
matrix-unit KV sweep for the whole fold. Output matches stock SDPA to bf16
rounding. GMLX_VERIFY_FA=0 and GMLX_VERIFY_GEMM=0 send the calls those two
routes would take to stock.

The head_dim-256 verify route (qL>=2; its qL==1 decode is already fused by the
vector path) is on by default. Disable it with GMLX_HD256_VERIFY=0. A verify
whose GQA fold (qL x G rows) holds 18 rows or more goes to kq.sdpa_fa_verify
once the KV passes a depth set by the fold and the KV heads, from 512 keys for
most folds. Stock's vector kernel declines folds over 32 rows (e.g. Qwen3.x
24/4 at qL 6..8, 32/2 from qL 3) and materializes their scores at every depth.
Head_dim 128 verify (qL 2..8) takes the same kernel by its own table: folds
over 32 rows from 512 keys (e.g. Nemotron-H 32/2 from qL 3), narrower folds
at 2 or more KV heads from 1024 to 8192 keys.

Separately, GQA decode (qL==1, gqa 2..8) routes to mlx_kquant.sdpa_decode_gqa
once the KV is deep enough. head_dim 64 (e.g. gpt-oss full-attn layers) engages
at GMLX_GQA_SDPA_MINKV (default 4096): stock MLX's fused vector path
plateaus near 37% of read-once bandwidth at long KV; the kq kernel's coarse
contiguous splits + GQA-shared K/V tile staging reach ~55-60% (1.3-1.6x per
call from 16k up). One head_dim 128 row, float16 or bfloat16, with no mask
or under its batch cache's decode mask, engages from GMLX_GQA_SDPA_MINKV128
keys (default 1024) at a group of 8 or 10 (Flint, Ripple), from
GMLX_GQA_SDPA_MINKV128_MID keys (default 2048) at a group of 5 to 7, and from
GMLX_GQA_SDPA_MINKV128_MASK keys (default 4096) at a group of 2 to 4 (the
Llama 3 class 32/8 is 4). A batch under its cache's decode mask, at a group
of 2 to 8 or 10, takes it with the row starts the cache recorded for the
mask, from GMLX_GQA_SDPA_MINKV128_MASK keys. A batch with no mask stays
stock. head_dim 512 (gemma-4 global layers) engages from
GMLX_GQA_SDPA_MINKV512 keys. On NAX GPUs with mlx-kquant 0.4.15 or later the
op runs its hd512 pass on the matrix units, and every layout with a group of
2 to 8 takes it once KV heads x batch x keys reaches 3072 (768 keys at 4 KV
heads, 3072 at 1). Elsewhere layouts with 4 or more KV heads, or a group of
4 or less, take it from 32768 keys, where it overtakes the kq.sdpa_vector
route below (1.02x-1.28x per call on gemma-4-31b from 32k to 131k,
token-exact +1.7% whole-step at 49k).
Attention sinks ride through the kernel's merge pass. Disable with
GMLX_GQA_SDPA=0.

No kq route runs on the CPU device (gmlx run --stream-cpu, or a stream=
on the CPU): the kq ops have no CPU kernel and refuse a CPU stream only at
eval, where the wrapper's fallback cannot catch it.

Also tiles a pathological single-shot full-width prefill (qL > GMLX_HD512_TILE)
so its score materialization stays bounded; the runtime's normal chunked prefill
(<= 2048 per step) passes straight through. Disable the head_dim-512 kernel route
entirely with GMLX_HD512=0.

On mlx 0.32.5 the install also pins MLX_SDPA_PAD_HEAD_DIM when the user has
not set it, and the calls that reach stock SDPA pad head dims 72 and 80 to 96
where mlx 0.32.3 did, call by call (_pads_as_0323). mlx 0.32.5 reads the key
once, with the default of the first such call of the process.
"""
from __future__ import annotations

import logging
import os
import re

import mlx.core as mx

from gmlx.envflags import env_bool, env_int
from gmlx.upstream.patching import link, under, wrapped_with

_log = logging.getLogger(__name__)

_FALLBACK_WARNED: set[str] = set()


def _warn_fallback_once(route: str, exc: BaseException) -> None:
    """Kernel build failed at call time: the route stays eligible and
    fails again every call, silently costing the fallback path. Eval-time
    (lazy) errors escape this guard by design."""
    if route not in _FALLBACK_WARNED:
        _FALLBACK_WARNED.add(route)
        _log.warning("sdpa route %s failed (%s: %s); using the stock "
                     "fallback for such shapes", route,
                     type(exc).__name__, exc)

try:
    import mlx_kquant
    _HAS_COMPILED = hasattr(mlx_kquant, "sdpa_vector")
    _HAS_GQA_DECODE = hasattr(mlx_kquant, "sdpa_decode_gqa")
    # The op takes per-row key starts, a left-padded batch's mask.
    _GQA_STARTS = _HAS_GQA_DECODE and "starts" in (
        mlx_kquant.sdpa_decode_gqa.__doc__ or "")
except Exception:  # pragma: no cover - mlx_kquant always present in practice
    mlx_kquant = None
    _HAS_COMPILED = False
    _HAS_GQA_DECODE = False
    _GQA_STARTS = False

# Decode + verify: route to the compiled kernel up to this query width; above it
# the stock materialized fallback is as fast or faster (the two-pass partials
# buffer scales with qL). 6 is the measured crossover at 32k context.
_MAX_QL = env_int("GMLX_HD512_MAXQL", 6)
# Depth from which kq.sdpa_vector takes head_dim-256 verify and the gemma-4
# batched row route claims head_dim-512 calls; B == 1 head_dim-512 calls take
# their depths from _hd512_route.
_MIN_KV = env_int("GMLX_HD512_MINKV", 4096)
# Tile width for the chunked-prefill guard. Defaults to the runtime's prefill step
# (2048), so a normally-chunked prefill passes straight through (qL <= tile) and
# only a pathological single-shot full-width forward (qL > 2048) gets tiled to keep
# its score materialization bounded.
_PREFILL_TILE = env_int("GMLX_HD512_TILE", 2048)
# head dims stock MLX has a fused full/prefill SDPA kernel for; any other head_dim
# materializes the full score tensor at prefill (see MLX sdpa cpp dispatch).
_FULL_HD = (64, 80, 128)
# head dims mlx-kquant ships a kq.sdpa_vector instantiation for (bf16/f16 x {256,
# 512}); see metal/kq_sdpa.metal. 512 routes from qL==1; the 256 verify route
# (qL>=2; its qL==1 decode is already fused by stock) is on by default -- without
# it, stock MLX materializes the full [H, qL, kL] score tensor at verify width
# since 256 is not in its fused full-kernel allowlist {64, 80, 128}.
_KQ_HD = (256, 512)
_HD256_VERIFY = env_bool("GMLX_HD256_VERIFY", True)
# hd64 GQA decode route (kq.sdpa_decode_gqa): fixed coarse key splits +
# threadgroup-staged K/V tiles shared across the GQA group, sinks folded into
# the merge. hd64 beats the stock vector path 1.27-1.6x from 16k up at gpt-oss
# shapes (hd64 GQA-8). hd256 (qwen3.5/3.6 full-attn, GQA 4-6) is instantiated
# but off by default: stock's hd256 vector kernel already runs ~78-86% of
# peak, and while an isolated per-call probe read 1.08-1.19x at 49k+, the
# token-exact E2E on qwen3.6-27b lost (-2.9% at 65k, -4.2% at 110k) -- the
# probe pipelined independent calls (throughput) where the decode step
# serializes the two-pass dispatch (latency). Opt back in with
# GMLX_GQA_SDPA_HD256=1 (e.g. to re-measure under batch/verify). hd128
# routes one row with a group of 8 (Flint, 32 query and 4 KV heads) or 10
# (Ripple, 80/8) from GMLX_GQA_SDPA_MINKV128 keys: chained per call against
# stock with no mask, 1.07-1.13x from 1k keys at 8, 1.01-1.12x to 16k and
# 1.09-1.14x at 64-128k at 10. One row with no mask takes it from
# GMLX_GQA_SDPA_MINKV128_MID keys at a group of 5 to 7 (40/8, 48/8, 56/8)
# and from GMLX_GQA_SDPA_MINKV128_MASK keys at 2 to 4 (32/16, 24/8, 32/8).
# Timed in a serial chain on mlx 0.32.5, each query the previous call's
# output as in a decode step, the kernel against stock at 4096 keys: 0.0563
# against 0.0577 ms at 32/16, 0.0373 against 0.0375 at 24/8, 0.0409 against
# 0.0409 at 32/8 (Llama 3 class), 0.040 to 0.046 against 0.047 to 0.067 at
# groups 5 to 7; at 67000 keys 0.961 against 1.032, 0.509 against 0.622,
# 0.507 against 0.575, and 0.511 to 0.518 against 0.678 to 0.711. At 2048
# keys the kernel beat stock at groups 5 to 7 (0.0327 against 0.0362,
# 0.0384 against 0.0516, 0.0344 against 0.0471), matched it at 32/8 and
# lost at 24/8 (0.0295 against 0.0280); at 1024 keys it lost at 40/8
# (0.0287 against 0.0281). Stock at 32/8 and 67000 keys took 0.575 ms a
# call on mlx 0.32.5 against 0.530 on 0.32.3. Calls with no data dependency
# overlap on the GPU and hide that gap, so a timing of this route chains
# each query on the previous output.
# Served decode passes the batch cache's bool mask, one row included, and
# mlx 0.32.5's two-pass vector kernel reads the mask inside its key loop
# (mlx #4596). Per call (pipelined) at 32/8 on 0.32.5, the kernel with the
# mask's row starts against stock with the mask: 0.028 ms against 0.047 at
# 4k keys, 0.134 against 0.162 at 17k, 0.475 against 0.720 at 67k, and at
# 67k 0.841 against 1.262 over 2 rows and 1.945 against 3.512 over 4.
# Stock with no mask read 0.032, 0.125 and 0.513 ms at one row. In a serial
# chain at one row and 2048 keys, the kernel with the row starts against
# stock with the mask took 0.0284 against 0.0427 ms at 40/8, 0.0260 against
# 0.0397 at 48/8 and 0.0264 against 0.0423 at 56/8, and it led at groups 4
# to 7 at every depth from 1024 to 4096 keys, with left padding or none. So
# a decode mask whose row starts its batch cache recorded takes the kernel
# at a group of 2 to 8 or 10 and any batch, from GMLX_GQA_SDPA_MINKV128_MASK
# keys, or at one row from the floor of its group with no mask, where the
# kernel already matched or beat stock with no mask. Any other array mask
# stays stock.
_GQA_DECODE = env_bool("GMLX_GQA_SDPA", True)
_GQA_MIN_KV = env_int("GMLX_GQA_SDPA_MINKV", 4096)
_GQA_MIN_KV_128 = env_int("GMLX_GQA_SDPA_MINKV128", 1024)
_GQA_MIN_KV_128_MID = env_int("GMLX_GQA_SDPA_MINKV128_MID", 2048)
_GQA_MIN_KV_128_MASK = env_int("GMLX_GQA_SDPA_MINKV128_MASK", 4096)
_GQA_HD256 = env_bool("GMLX_GQA_SDPA_HD256", False)
_GQA_MIN_KV_256 = env_int("GMLX_GQA_SDPA_MINKV256", 49152)
_GQA_GROUPS_128 = (8, 10)
_GQA_MID_GROUPS_128 = (5, 6, 7)
_GQA_MASK_GROUPS_128 = (2, 3, 4, 5, 6, 7, 8, 10)
# hd512 GQA decode (gemma-4 global layers). On NAX GPUs, mlx-kquant 0.4.15
# and later runs the op's one-query hd512 pass on the matrix units
# (KQ_GQA_NAX=0 turns that off), and decode takes it at every KV-head count
# with a group of 2 to 8 once KV heads x batch x keys reaches 3072, twelve
# of its 256-key tiles. Chained per call at 1 to 4 KV heads, that is where
# it passes stock (1.10x at 4 KV heads and 768 keys) and kq.sdpa_vector
# (1.07-1.08x at 1536 keys over 2 and 3072 over 1).
# Below it, too few tiles hold keys. GMLX_GQA_SDPA_NAX512=0 or 1 overrides
# the detection, and a positive GMLX_GQA_SDPA_MINKV512 sets a fixed key
# floor. Calls under kq's 3072-row switch, or with K/V strides that are not
# multiples of 8 elements, run the op's simdgroup kernel. Every gemma-4
# cache layout meets the stride rule.
# Elsewhere it takes the simdgroup kernel from 32768 keys, where that beats
# kq.sdpa_vector at 4 or more KV heads (31b 32/4: 1.02-1.07x at 32k-48k,
# 1.28x @131k) and at groups of 4 or less (e4b 8/2: 1.11-1.22x at 32k-64k).
# A group of 8 over 2 KV heads (26b-a4b 16/2) underfills the split grid and
# loses 1.06-1.16x at 32k-48k, and one KV head (e2b, 12b) loses at every
# depth. Those decode by _hd512_route.
def _c_int(text) -> int:
    """``text`` read as C's atoi does: the leading integer, else 0."""
    m = re.match(r"\s*([+-]?\d+)", text)
    return int(m.group(1)) if m else 0


def _nax512_default() -> bool:
    # kq reads KQ_GQA_NAX with atoi at each call. This reads it at import.
    flag = os.environ.get("KQ_GQA_NAX")
    if not _HAS_GQA_DECODE or (flag is not None and _c_int(flag) == 0):
        return False
    from gmlx.cache.kvarn_sdpa import _version_tuple
    try:
        nax = bool(mlx_kquant.nax_available())
    except Exception:
        return False
    version = _version_tuple(getattr(mlx_kquant, "__version__", ""))
    return nax and version >= (0, 4, 15)


_GQA_NAX512 = env_bool("GMLX_GQA_SDPA_NAX512", _nax512_default())
_GQA_NAX512_SPAN = 3072
_GQA_MIN_KV_512 = env_int("GMLX_GQA_SDPA_MINKV512", 0)


def _gqa_min_kv_512(rows):
    """Key floor for hd512 decode over ``rows`` = KV heads x batch."""
    if _GQA_MIN_KV_512 > 0:
        return _GQA_MIN_KV_512
    if _GQA_NAX512:
        return -(-_GQA_NAX512_SPAN // max(rows, 1))
    return 32768
# hd512 speculative verify: fold the GQA group into the query rows
# ([B,Hq,qL,D] -> [B,Hkv,G*qL,D], exact since query heads are grouped
# kv-major) and run plain batched-GEMM attention with a bottom-right causal
# mask and precise softmax. One matrix-unit KV sweep serves all G*qL rows
# where the kq.sdpa_vector route pays a strided sweep per query row.
# _hd512_route picks it at 4 or more KV heads and on wide folds. Disable
# with GMLX_VERIFY_GEMM=0 (those calls go to stock).
_VERIFY_GEMM = env_bool("GMLX_VERIFY_GEMM", True)
# Speculative verify on the matrix units: kq.sdpa_fa_verify, a
# simdgroup-matrix flash-attention pass over the GQA fold. One KV sweep
# serves all G x qL folded rows, so its cost barely moves with the rows,
# while stock and kq.sdpa_vector walk the keys once per row, and stock
# materializes any fold over 32 rows at every depth. At hd256 the gate keys
# on the folded rows and the KV heads (_fa_min_kv_256). Chained over 16
# layers, bf16, on mlx-kquant's GPU-filling split count: folds over 32 rows
# gain 1.35-1.8x at 512 keys and 1.7-4x at 16k (24/4 at qL 6..8, 16/2 at
# 5..8, 32/2 at 3..4); 24-32 rows 1.2-1.75x from 512 keys at 4 KV heads
# and 1.05-1.75x from 1024 at 2; 18-23 rows 1.03-1.15x from 1024 keys at 4
# KV heads and 1.0-1.1x from 8192 at 2, to 131k; under 18 rows (16/4 and
# 8/2 at qL 3..4, qL 2 below G 9) fa loses at every depth. Below 256 keys stock wins
# every shape, since fa's per-split partials cost about 23 us. The kernel
# takes one row tile (hd256: probed 32 or 64; hd512 d-split: 32); folds up
# to 4x that (e.g. 32/2 gqa16 at qL 5..8) run as per-chunk calls over a
# kv-major split of the GQA group, each sweeping the KV again, which pays
# from 1024 keys (1.4-2.2x to 16k). hd512 takes fa where _hd512_route
# says (2 KV heads, 21 to 32 rows). At hd128 stock fuses up to 32 folded
# rows (its vector kernel) and from qL 9 (its tiled kernel); qL 3..8 at
# gqa 16 materializes. The gate keys on the same terms (_fa_min_kv_128).
# Chained over 8 layers, bf16: folds over 32 rows gain 1.1-2.4x at 512 keys
# and 1.6-15x at 16k (gqa 7 to 16); 24-32 rows 1.1-1.6x from 1024 at 4 or
# more KV heads and 1.4-2x from 4096 at 2; 16-23 rows 1.1-1.5x from 8192 at
# 4 or more KV heads. One KV head (32/1) loses at every depth: stock's
# broadcast matmul is one GEMM there. Disable with GMLX_VERIFY_FA=0.
_VERIFY_FA = env_bool("GMLX_VERIFY_FA", True)
_HAS_FA_VERIFY = mlx_kquant is not None and hasattr(mlx_kquant, "sdpa_fa_verify")
# hd256 wide-group decode (gqa > 8, i.e. qwen3.5-122b 32/2): the per-key dot
# fan-out (16 dots/staged element) is compute-bound on the FMA-path kernels
# -- stock and kq.sdpa_decode_gqa both plateau ~40% of read-once bandwidth --
# so decode routes to the matrix-unit fa kernel as a 1-query fold (G rows,
# q_len 1). Measured at 32/2 hd256: par to +10% per call from 32k up, and
# ~2.5x when stock hits its slow mode at 16-32k. Requires the q_len>=1
# mlx-kquant op gate. Disable with GMLX_FA_DECODE=0.
_FA_DECODE = env_bool("GMLX_FA_DECODE", True)
_FA_DECODE_MIN_KV = env_int("GMLX_FA_DECODE_MINKV", 32768)


def _probe_fa_max_rows():
    # Kernel tile capability: newer mlx-kquant accepts a 64-row fold (one
    # KV sweep for gqa16 x qL4); older builds cap at 32. The op validator
    # runs at build time, so probing costs no GPU work (nothing is evaled).
    if not _HAS_FA_VERIFY:
        return 0
    try:
        z = mx.zeros((1, 1, 64, 256), dtype=mx.float16)
        mlx_kquant.sdpa_fa_verify(z, z, z, 1.0, 4)
        return 64
    except Exception:
        return 32


_FA_MAX_ROWS = _probe_fa_max_rows()
_orig_sdpa = None
_installed = False
_FLAG = "_gmlx_hd512"

# mlx pads head dims 72 and 80 to 96 for its NAX kernel when
# MLX_SDPA_PAD_HEAD_DIM reads 1. The key's default is per call: on for 512
# or more query and key rows with no mask, no causal mask and no sinks. mlx
# 0.32.3 read it from the environment at each call. mlx 0.32.5 reads it
# through mx.config, which keeps the first value it returns for a key
# nobody set, so the first such call of the process decides for every
# later one. When neither the environment nor mx.config holds the key, the
# install pins it to a value mlx never pads on, and _stock pads where 0.32.3
# did. A user's own value, set before or after, goes to mlx untouched.
_PAD_KEY = "MLX_SDPA_PAD_HEAD_DIM"
_PAD_PIN = 2  # mlx pads only on 1, and a user's 0 or 1 reads apart from it
_PAD_HEAD_DIMS = (72, 80)
_PAD_TO = 96
_PAD_ROWS = 512
_pad_pinned = False
_NAX: list = []


def _pad_latches() -> bool:
    """Whether this mlx keeps the first default it returns for the key."""
    from gmlx.cache.kvarn_sdpa import _version_tuple

    return (0, 32, 5) <= _version_tuple(mx.__version__) < (0, 33)


def _pin_pad_key() -> bool:
    """Pin the key when the environment and mx.config hold none, before
    mlx reads it. Returns whether the pin holds. A key mx.config already
    holds stays: the user set it, or an earlier call already fixed it. A
    held value of the pin's own is the pin, from before a reload of this
    module reset the flag."""
    global _pad_pinned
    if _pad_pinned or not _pad_latches() or _PAD_KEY in os.environ:
        return _pad_pinned
    unset = -(2**31)
    held = mx.config.get(_PAD_KEY, unset)
    if held == _PAD_PIN:
        _pad_pinned = True
        return True
    if held != unset:
        return False
    mx.config.update(_PAD_KEY, _PAD_PIN)
    _pad_pinned = True
    return True


def _nax() -> bool:
    if not _NAX:
        try:
            _NAX.append(bool(mx.metal.is_nax_available()))
        except Exception:
            _NAX.append(False)
    return _NAX[0]


def _on_gpu(kw) -> bool:
    s = kw.get("stream")
    if s is None:
        return mx.default_device() == mx.gpu
    return getattr(s, "device", s) == mx.gpu


def _pads_as_0323(q, k, v, mask, kw) -> bool:
    """Whether mlx 0.32.3 padded this stock call to 96 by default: head dim
    72 or 80 on q and v, float16 or bfloat16, 512 or more query and key
    rows, no mask and no sinks, on a GPU stream of a NAX GPU. Only while the
    install's pin holds the key. mlx attends in the type q, k and v promote
    to, which is half only when the three share it."""
    d = q.shape[-1]
    if not _pad_pinned or d not in _PAD_HEAD_DIMS or v.shape[-1] != d:
        return False
    if mask is not None or kw.get("sinks") is not None or q.ndim != 4:
        return False
    if q.dtype not in (mx.float16, mx.bfloat16):
        return False
    if k.dtype != q.dtype or v.dtype != q.dtype:
        return False
    if q.shape[2] < _PAD_ROWS or k.shape[2] < _PAD_ROWS:
        return False
    if not (_on_gpu(kw) and _nax()):
        return False
    return mx.config.get(_PAD_KEY, _PAD_PIN) == _PAD_PIN


def _stock(q, k, v, *, scale, mask=None, **kw):
    """Stock SDPA, with the head dim padded to 96 and sliced back where
    _pads_as_0323 says. The zero lanes add nothing to the scores or the
    output, and the caller's scale stays."""
    if not _pads_as_0323(q, k, v, mask, kw):
        return _orig_sdpa(q, k, v, scale=scale, mask=mask, **kw)
    d = q.shape[-1]
    width = [(0, 0)] * 3 + [(0, _PAD_TO - d)]
    s = kw.get("stream")
    out = _orig_sdpa(mx.pad(q, width, stream=s), mx.pad(k, width, stream=s),
                     mx.pad(v, width, stream=s), scale=scale, **kw)
    return out[..., :d]


def _causal_str(mask):
    return mask is None or (isinstance(mask, str) and mask == "causal")


def _kq_dtypes(q, k, v):
    # The kq kernels take a 16-bit query with keys and values of its dtype
    # and raise on anything else, so a float32 verify query (float32
    # streams) would fail and fall back on every call.
    return (q.dtype in (mx.float16, mx.bfloat16) and k.dtype == q.dtype
            and v.dtype == q.dtype)


# head_dim 512 route table, from per-call sweeps over the five gemma-4
# global-layer shapes (12b 16/1, e2b 8/1, e4b 8/2, 26b-a4b 16/2, 31b 32/4),
# chained over 16 layers, bf16, qL 1..8, depths from 128 to 65536 keys.
# Stock has no fused kernel at head_dim 512, so it materializes the scores
# at every width. Every route starts at 384 keys, where the table's pick
# beats stock by 1.03-1.75x (8/2 at 8 queries runs 2% behind); below that
# the gains are a few microseconds. At one KV head stock's broadcast matmul
# is itself a folded GEMM, so kq.sdpa_vector (one KV walk per folded row)
# wins only while the depth is short for the fold, decode included: to
# 16384 keys at 8 rows, 8192 at 16, 4096 at 24 and 1024 at 32. Past that
# it loses up to 3.5x. At 2 or more KV heads decode takes kq.sdpa_vector
# from 1024 keys (1.05-1.96x) until _gqa_decode_eligible claims it. At 4 or
# more KV heads the GEMM fold wins every verify width (1.01-1.19x over fa
# at qL 3, 1.16-1.45x at qL 4, 1.6-3.3x over stock at qL 5..8). At qL 2
# there, kq.sdpa_vector is up to 6% ahead from 8192 to 16384 keys. At 2 KV
# heads kq.sdpa_vector takes up to 16 rows, and 20 rows below 65536 keys,
# where fa pulls 1.10x ahead. fa takes 21 to 31 rows from 1024 keys, 32
# rows go to the GEMM below 4096 keys and fa from there, and wider folds go
# to the GEMM, where fa would sweep the KV once per 32-row chunk (1.4-1.9x
# slower). At one KV head and 24 rows fa is up to 1.16x ahead from 4096 to
# 8192 keys. The table leaves that fold to kq.sdpa_vector and stock, since
# only e2b verifying 3 tokens produces it.
def _hd512_route(q, k):
    """The route for a B == 1 head_dim-512 call: "vector", "fa", "gemm",
    or None for stock."""
    kv = k.shape[1]
    if kv == 0 or q.shape[1] % kv != 0:
        return None
    qL, kL = q.shape[2], k.shape[2]
    if qL > 8 or qL > kL or kL < 384:
        return None
    rows = (q.shape[1] // kv) * qL
    vector = "vector" if qL <= _MAX_QL else None
    if kv == 1:
        top = (16384 if rows <= 8 else 8192 if rows <= 16 else 4096 if rows <= 24
               else 1024 if rows <= 32 else 0)
        return vector if kL <= top else None
    if qL == 1:
        return vector if kL >= 1024 else None
    if kv >= 4 or rows > 32:
        return "gemm"
    if rows <= 16 or (rows <= 20 and kL < 65536):
        return vector
    if rows <= 20:
        return "fa"
    if rows < 32:
        return "fa" if kL >= 1024 else None
    return "fa" if kL >= 4096 else "gemm"


def _eligible(q, k, v, mask):
    # B==1, a kq.sdpa_vector head_dim (q and v), verify/decode width, deep enough,
    # causal/full mask.
    if q.shape[0] != 1 or q.ndim != 4 or not _kq_dtypes(q, k, v):
        return False
    hd = q.shape[-1]
    if hd not in _KQ_HD or v.shape[-1] != hd:
        return False
    qL = q.shape[2]
    kL = k.shape[2]
    if qL > _MAX_QL or qL > kL or q.shape[1] % k.shape[1] != 0:
        return False
    if hd == 512:
        if _hd512_route(q, k) != "vector":
            return False
    elif not (_HD256_VERIFY and qL >= 2 and kL >= _MIN_KV):
        # hd256 qL==1 decode is already fused on stock; verify is not
        return False
    # Only a causal/full mask is handled (global/full-attn layers pass "causal"/None).
    return _causal_str(mask)


def _prefill_eligible(q, k, v, mask):
    # B==1, query wider than the verify path (a prefill), and a shape that stock
    # has no fused full-attention kernel for. Stock's full kernel handles head_dim
    # in _FULL_HD, and 256 at fused_min_rows(256) rows or more with a causal or
    # array mask on NAX GPUs; anything else materializes the whole [Hq, qL, kL]
    # score tensor for every such layer (~128 GB for a 32-head model at 32k) and
    # thrashes to swap. gemma-4 has two such prefill head dims: 512 (global/causal
    # layers) and 256 (sliding/array-mask layers, the majority of the layer
    # count), so both must be chunked. A tile under the fused width would run
    # unfused, so a query stock fuses goes to stock whole.
    if q.shape[0] != 1 or q.ndim != 4:
        return False
    hd = q.shape[-1]
    if hd == v.shape[-1] and hd in _FULL_HD:
        return False  # stock has a fused prefill kernel for this head_dim
    qL = q.shape[2]
    if qL <= 8 or qL > k.shape[2]:
        return False
    if (mask is not None and hd == v.shape[-1] and q.dtype != mx.float32
            and _stock_fuses(hd, qL)):
        return False
    # None (a bidirectional encoder's full attention) and "causal" both tile by
    # query rows; _chunked_prefill keeps them apart, since only causal may also
    # slice keys to the tile horizon.
    if _causal_str(mask):
        return True
    # an array mask we can slice along the query axis (sliding-window layers)
    return isinstance(mask, mx.array) and mask.ndim >= 2 and mask.shape[-2] == qL


def _stock_fuses(hd: int, qL: int) -> bool:
    from gmlx.device import cpu_default_device
    from gmlx.gen.prefill_decay import fused_min_rows

    rows = fused_min_rows(hd)
    return bool(rows) and qL >= rows and not cpu_default_device()


def _chunked_prefill(q, k, v, scale, mask, tile, sinks=None):
    """Tile the query so the materialized scores stay [Hq, tile, kL]. Each query
    row's attention is independent, so slicing query rows is exact -- including
    under attention sinks, a per-head additive logit in every row's softmax
    denominator regardless of key slicing. Causal: also slice keys to the tile
    horizon (mask='causal' keeps it causal). Array mask (sliding): slice the
    mask's query rows, keep all keys. ``mask=None`` is *unmasked*, not causal:
    a bidirectional encoder (a vision tower) attends to every key from every
    query row, so its keys are never sliced.

    Each tile is eval'd before the next so its [Hq, tile, kL] score is freed
    instead of accumulating across tiles (and layers) in one lazy graph -- without
    this, peak memory stays as high as the full materialization and still swaps."""
    skw = {} if sinks is None else {"sinks": sinks}
    qL = q.shape[2]
    causal = isinstance(mask, str) and mask == "causal"
    if qL <= tile:
        return _stock(q, k, v, scale=scale, mask=mask, **skw)
    # With a cached prefix (kL > qL, chunk 2+ of a chunked prefill) the causal
    # horizon of query row t is offset + t, not t: slicing keys to t1 would
    # select only the head of the cached prefix and drop the chunk's own keys.
    offset = k.shape[2] - qL
    outs = []
    for t0 in range(0, qL, tile):
        t1 = min(t0 + tile, qL)
        qt = q[:, :, t0:t1, :]
        if causal:
            ot = _stock(qt, k[:, :, :offset + t1, :],
                        v[:, :, :offset + t1, :],
                        scale=scale, mask="causal", **skw)
        else:
            sliced = mask[..., t0:t1, :] if isinstance(mask, mx.array) else None
            ot = _stock(qt, k, v, scale=scale, mask=sliced, **skw)
        mx.eval(ot)
        outs.append(ot)
    return mx.concatenate(outs, axis=2)


def _mask_starts(q, k, mask):
    """The row starts a batch cache recorded for ``mask``, its decode mask
    over this call's keys (bool [B, 1, 1, kL]), else None. Row b of such a
    mask holds keys from its start on; the starts are the cache's left
    padding, so nothing reads the mask."""
    if not (mask.dtype == mx.bool_ and mask.ndim == 4
            and tuple(mask.shape) == (q.shape[0], 1, 1, k.shape[2])):
        return None
    from gmlx.cache.attention import _registered_starts

    return _registered_starts(mask)


def _gqa_row_min_kv_128(group):
    # The fewest keys at which one head_dim 128 row takes the kernel, with
    # no mask or under its batch cache's decode mask.
    if group in _GQA_GROUPS_128:
        return _GQA_MIN_KV_128
    if group in _GQA_MID_GROUPS_128:
        return _GQA_MIN_KV_128_MID
    return _GQA_MIN_KV_128_MASK


def _gqa_decode_eligible(q, k, v, mask):
    # GQA decode (qL == 1) at deep KV; sinks are handled by the kernel. An
    # array mask takes it only at head_dim 128, as the row starts its batch
    # cache recorded (_mask_starts); any other array mask stays stock.
    if q.ndim != 4 or q.shape[2] != 1:
        return False
    hd = q.shape[-1]
    kv_heads = k.shape[1]
    if kv_heads == 0 or q.shape[1] % kv_heads != 0:
        return False
    group = q.shape[1] // kv_heads
    masked = not _causal_str(mask)
    half = (q.dtype in (mx.float16, mx.bfloat16)
            and k.dtype == q.dtype and v.dtype == q.dtype)
    if masked:
        if not (_GQA_STARTS and hd == 128 and group in _GQA_MASK_GROUPS_128
                and isinstance(mask, mx.array) and half):
            return False
        min_kv = (_gqa_row_min_kv_128(group) if q.shape[0] == 1
                  else _GQA_MIN_KV_128_MASK)
    elif hd == 64:
        min_kv = _GQA_MIN_KV
    elif hd == 128:
        if not (q.shape[0] == 1 and group in _GQA_MASK_GROUPS_128 and half):
            return False
        min_kv = _gqa_row_min_kv_128(group)
    elif hd == 256 and _GQA_HD256:
        min_kv = _GQA_MIN_KV_256
    elif hd == 512 and (_GQA_NAX512 or (kv_heads >= 2 and (
            kv_heads >= 4 or group <= 4))):
        min_kv = _gqa_min_kv_512(kv_heads * q.shape[0])
    else:
        return False
    if v.shape[-1] != hd or k.shape[-1] != hd:
        return False
    if k.shape[2] < min_kv:
        return False
    if not 2 <= group <= (10 if hd == 128 else 8):
        return False
    if masked and _mask_starts(q, k, mask) is None:
        return False
    return group <= 8 or _gqa_wide_ok(q.dtype, hd, group)


_GQA_WIDE_OK: dict = {}


def _gqa_wide_ok(dtype, hd, group):
    # Past 256 threads (a group over 8) some GPUs cap the register-heavy
    # pass-1 pipeline below the dispatch width, and kq refuses that at eval
    # time, after this route is chosen. One tiny run per shape finds out.
    key = (dtype, hd, group)
    ok = _GQA_WIDE_OK.get(key)
    if ok is None:
        try:
            from gmlx.eval_guard import guard

            q = mx.zeros((1, group, 1, hd), dtype=dtype)
            kv = mx.zeros((1, 1, 64, hd), dtype=dtype)
            # Scratch arrays: the guard drains before the fallback runs.
            guard.eval(mlx_kquant.sdpa_decode_gqa(q, kv, kv, 1.0),
                       site="gqa-wide-probe", owner="scratch")
            ok = True
        except Exception as exc:
            _warn_fallback_once("gqa_decode", exc)
            ok = False
        _GQA_WIDE_OK[key] = ok
    return ok


def _verify_gemm_eligible(q, k, v, mask):
    # B==1 hd512 verify where _hd512_route picks the GQA-folded GEMM,
    # causal/full mask. Never at one KV head: stock's broadcast matmul is the
    # same GEMM there.
    if q.ndim != 4 or q.shape[0] != 1:
        return False
    hd = q.shape[-1]
    if hd != 512 or v.shape[-1] != hd or k.shape[-1] != hd:
        return False
    return _hd512_route(q, k) == "gemm" and _causal_str(mask)


def _verify_gemm(q, k, v, scale, causal):
    B, hq, qL, hd = q.shape
    kv = k.shape[1]
    g = hq // kv
    kL = k.shape[2]
    qg = (q * scale).reshape(B, kv, g * qL, hd)
    s = qg @ k.swapaxes(-1, -2)
    if causal and qL > 1:
        # bottom-right aligned: folded row r is query r % qL of head r // qL,
        # visible keys <= kL - qL + (r % qL)
        rows = mx.tile(mx.arange(kL - qL, kL), g).reshape(g * qL, 1)
        s = mx.where(mx.arange(kL).reshape(1, kL) <= rows, s,
                     mx.array(-float("inf"), dtype=s.dtype))
    o = mx.softmax(s, axis=-1, precise=True) @ v
    return o.reshape(B, hq, qL, hd)


def _fa_chunks(g, qL, cap=None):
    # Smallest kv-major split of the GQA group whose fold fits the kernel's
    # row tile (probed: 64 on newer mlx-kquant, else 32); each chunk pays
    # its own KV sweep, so cap the split at 4.
    cap = _FA_MAX_ROWS if cap is None else cap
    for n in (1, 2, 4):
        if g % n == 0 and (g // n) * qL <= cap:
            return n
    return None


def _fa_decode_eligible(q, k, v, mask):
    # B==1 hd256 decode with a wide GQA group (> 8, beyond the FMA kernels'
    # compute knee); the group must fit one fa tile (<= 64 rows).
    if (q.ndim != 4 or q.shape[0] != 1 or q.shape[2] != 1 or q.shape[-1] != 256
            or not _kq_dtypes(q, k, v)):
        return False
    if v.shape[-1] != 256 or k.shape[-1] != 256:
        return False
    kv = k.shape[1]
    if kv == 0 or q.shape[1] % kv != 0:
        return False
    g = q.shape[1] // kv
    if not 8 < g <= 64:
        return False
    if k.shape[2] < _FA_DECODE_MIN_KV:
        return False
    return _causal_str(mask)


def _fa_row_cap(hd):
    # hd512 runs the d-split kernel variant: fixed 32-row tile (no 64-row
    # instantiation), regardless of the probed hd256 cap.
    return 32 if hd == 512 else _FA_MAX_ROWS


def _fa_min_kv_256(rows, chunks, kv):
    # First key count from which the hd256 fold beats stock and
    # kq.sdpa_vector, or None where it never does (see _VERIFY_FA).
    if chunks > 1:
        return 1024
    if rows > 32:
        return 512
    if rows >= 24:
        return 512 if kv >= 4 else 1024
    if rows >= 18:
        return 1024 if kv >= 4 else 8192
    return None


def _fa_min_kv_128(rows, chunks, kv):
    # First key count from which the hd128 fold beats stock, or None where
    # it never does or was not measured (see _VERIFY_FA).
    if chunks > 2 or kv < 2:
        return None
    if rows > 32:
        return 512
    if rows >= 24:
        return 1024 if kv >= 4 else 4096
    if rows >= 16 and kv >= 4:
        return 8192
    return None


def _fa_verify_eligible(q, k, v, mask):
    # B==1 verify width, causal only, fold must split into <=4 row tiles
    # along the GQA group. hd128 = nemotron-h, llama-class; hd256 = qwen3.x
    # full-attn; hd512 = gemma-4 global layers, one 32-row tile where
    # _hd512_route picks fa.
    if q.ndim != 4 or q.shape[0] != 1 or not _kq_dtypes(q, k, v):
        return False
    hd = q.shape[-1]
    if hd not in (128, 256, 512) or v.shape[-1] != hd or k.shape[-1] != hd:
        return False
    qL = q.shape[2]
    kv = k.shape[1]
    if kv == 0 or q.shape[1] % kv != 0:
        return False
    if hd == 512:
        return (_hd512_route(q, k) == "fa" and isinstance(mask, str)
                and mask == "causal")
    g = q.shape[1] // kv
    n = _fa_chunks(g, qL, _fa_row_cap(hd))
    if n is None:
        return False
    table = _fa_min_kv_128 if hd == 128 else _fa_min_kv_256
    min_kv = table(g * qL, n, kv) if 2 <= qL <= 8 else None
    if min_kv is None:
        return False
    if qL > k.shape[2] or k.shape[2] < min_kv:
        return False
    return isinstance(mask, str) and mask == "causal"


_SDPA_DEBUG = [24] if env_bool("GMLX_SDPA_DEBUG", False) else None

# Route visibility, always on: per-(route, head_dim, q_len, kv-bucket) call
# counts (dict bump, negligible next to the Python wrapper itself), an exit
# summary under GMLX_ROUTE_LOG=1, and a one-shot loud warning when a
# verify-shaped causal call at depth lands on the stock materialized path --
# the regression signature that previously needed ad-hoc taps to surface.
# Head_dim-512 shapes that _hd512_route or a kill switch sends to stock
# do not warn.
# Counts are taken at claim time; a kernel exception that falls through to a
# later branch double-counts, which is itself a signal worth seeing.
_ROUTE_COUNTS: dict = {}
_STOCK_WARNED: set = set()


def _kv_bucket(kv):
    return 0 if kv < 4096 else 1 << (kv.bit_length() - 1)


def route_counts() -> dict:
    """SDPA route -> call count, keyed (route, head_dim, q_len, kv_bucket)."""
    return dict(_ROUTE_COUNTS)


def note_route(name, q, k, mask=None):
    """Count a model-owned attention route, such as one that builds its
    own bias, under ``name``. The call it makes is counted again by route."""
    _route(name, q, k, mask)


def _route(name, q, k, mask):
    key = (name, q.shape[3], q.shape[2], _kv_bucket(k.shape[2]))
    _ROUTE_COUNTS[key] = _ROUTE_COUNTS.get(key, 0) + 1
    _sdpa_debug(name, q, k, mask)


def _stock_depth_warning(q, k, mask, sinks):
    if sinks is not None or not (isinstance(mask, str) and mask == "causal"):
        return
    B, hq, qL, hd = q.shape
    if B != 1 or not 2 <= qL <= 8 or k.shape[2] < 16384:
        return
    if hd == 128:
        if (qL * (hq // max(k.shape[1], 1)) <= 32 or k.shape[1] < 2
                or not (_VERIFY_FA and _HAS_FA_VERIFY)):
            return  # stock fuses it, or stock by the table or a kill switch
    elif hd < 256:
        return
    elif hd == 512:
        r = _hd512_route(q, k)
        if (r is None or (r == "fa" and not (_VERIFY_FA and _HAS_FA_VERIFY))
                or (r == "gemm" and not _VERIFY_GEMM)):
            return  # stock by the table or by a kill switch
    key = (hd, qL, hq, k.shape[1])
    if key in _STOCK_WARNED:
        return
    _STOCK_WARNED.add(key)
    import sys
    print(f"[gmlx] warning: verify-shaped causal SDPA q={tuple(q.shape)} "
          f"k={tuple(k.shape)} fell to the stock materialized path at depth; "
          f"a fused verify route (fa_verify/verify_gemm/sdpa_vector) should "
          f"claim this shape. GMLX_SDPA_DEBUG=1 traces routes.",
          file=sys.stderr, flush=True)


if env_bool("GMLX_ROUTE_LOG", False):
    import atexit

    def _dump_route_counts():
        import sys
        for (name, hd, qL, kvb), n in sorted(_ROUTE_COUNTS.items()):
            print(f"[sdpa-route] {name} hd={hd} qL={qL} kv_bucket={kvb}: {n}",
                  file=sys.stderr, flush=True)

    atexit.register(_dump_route_counts)


def _sdpa_debug(route, q, k, mask):
    if _SDPA_DEBUG is None or _SDPA_DEBUG[0] <= 0:
        return
    if k.shape[2] < 4096:  # shallow KV is stock by design; log deep routes only
        return
    _SDPA_DEBUG[0] -= 1
    import sys
    m = mask if isinstance(mask, (str, type(None))) else f"array{tuple(mask.shape)}"
    print(f"[sdpa-debug] route={route} q={tuple(q.shape)} k={tuple(k.shape)} "
          f"mask={m}", file=sys.stderr, flush=True)


def _wrapped_sdpa(q, k, v, *, scale=1.0, mask=None, **kw):
    # The kq routes attend over every key, so a sliding window stays stock.
    if kw.get("window_size", -1) != -1:
        _route("stock", q, k, mask)
        return _orig_sdpa(q, k, v, scale=scale, mask=mask, **kw)
    # The kq ops have no CPU kernel and refuse a CPU stream only at eval,
    # past the try blocks below, so a call on the CPU takes no kq route.
    on_gpu = _on_gpu(kw)
    if (on_gpu and _HAS_GQA_DECODE and _GQA_DECODE
            and _gqa_decode_eligible(q, k, v, mask)):
        try:
            _route("gqa_decode", q, k, mask)
            starts = None if _causal_str(mask) else _mask_starts(q, k, mask)
            return mlx_kquant.sdpa_decode_gqa(
                q, k, v, float(scale), sinks=kw.get("sinks"), starts=starts)
        except Exception as exc:  # any unsupported shape -> stock fallback
            _warn_fallback_once("gqa_decode", exc)
    if (on_gpu and _FA_DECODE and _HAS_FA_VERIFY and kw.get("sinks") is None
            and _fa_decode_eligible(q, k, v, mask)):
        try:
            B, hq, _, hd = q.shape
            kv = k.shape[1]
            _route("fa_decode", q, k, mask)
            out = mlx_kquant.sdpa_fa_verify(
                mx.contiguous(q.reshape(B, kv, hq // kv, hd)),
                k, v, float(scale), 1)
            return out.reshape(B, hq, 1, hd)
        except Exception as exc:  # older kernel gate (q_len >= 2) -> stock
            _warn_fallback_once("fa_decode", exc)
    if (on_gpu and _VERIFY_FA and _HAS_FA_VERIFY and kw.get("sinks") is None
            and _fa_verify_eligible(q, k, v, mask)):
        try:
            B, hq, qL, hd = q.shape
            kv = k.shape[1]
            g = hq // kv
            n = _fa_chunks(g, qL, _fa_row_cap(hd))
            _route(f"fa_verify(chunks={n})", q, k, mask)
            if n == 1:
                out = mlx_kquant.sdpa_fa_verify(
                    q.reshape(B, kv, g * qL, hd), k, v, float(scale), qL)
            else:
                # Oversized fold (e.g. gqa16 x qL4 = 64 rows): kv-major chunks
                # of the GQA group, one kernel call (= one KV sweep) each.
                qc = q.reshape(B, kv, n, (g // n) * qL, hd)
                out = mx.concatenate(
                    [mlx_kquant.sdpa_fa_verify(mx.contiguous(qc[:, :, i]),
                                               k, v, float(scale), qL)
                     for i in range(n)],
                    axis=2)
            return out.reshape(B, hq, qL, hd)
        except Exception as exc:  # any unsupported shape -> stock fallback
            _warn_fallback_once("fa_verify", exc)
    if (_VERIFY_GEMM and kw.get("sinks") is None
            and _verify_gemm_eligible(q, k, v, mask)):
        try:
            _route("verify_gemm", q, k, mask)
            return _verify_gemm(q, k, v, float(scale), mask == "causal")
        except Exception as exc:  # any unsupported shape -> stock fallback
            _warn_fallback_once("verify_gemm", exc)
    if (on_gpu and _HAS_COMPILED and _eligible(q, k, v, mask)
            and kw.get("sinks") is None):
        try:
            _route("sdpa_vector", q, k, mask)
            return mlx_kquant.sdpa_vector(
                q, k, v, float(scale), causal=(mask == "causal"))
        except Exception as exc:  # any unsupported shape -> stock fallback
            _warn_fallback_once("sdpa_vector", exc)
    elif _prefill_eligible(q, k, v, mask):
        try:
            _route("chunked_prefill", q, k, mask)
            return _chunked_prefill(q, k, v, scale, mask, _PREFILL_TILE,
                                    sinks=kw.get("sinks"))
        except Exception as exc:  # any unsupported shape -> stock fallback
            _warn_fallback_once("chunked_prefill", exc)
    _route("stock", q, k, mask)
    if on_gpu:
        _stock_depth_warning(q, k, mask, kw.get("sinks"))
    return _stock(q, k, v, scale=scale, mask=mask, **kw)


def install_hd512_sdpa() -> bool:
    """Route head_dim-512 SDPA through the compiled kernel + chunked prefill,
    and pin MLX_SDPA_PAD_HEAD_DIM (_pin_pad_key). Idempotent. GMLX_HD512=0
    leaves SDPA stock but still pins the key, so head dim 72 and 80 calls run
    unpadded whatever came first in the process (one kernel each, not the
    padding mlx 0.32.3 chose per call). Returns True if the patch is active."""
    global _orig_sdpa, _installed
    _pin_pad_key()
    if not env_bool("GMLX_HD512", True):
        return False
    if _installed:
        return True
    # A prior install (e.g. before a module reload) may have left its wrapper
    # in place: take the original under it instead of wrapping the wrapper,
    # replace it when it is on top, and keep it under another wrap.
    cur = mx.fast.scaled_dot_product_attention
    _orig_sdpa = under(cur, _FLAG)
    link(_wrapped_sdpa, _orig_sdpa, _FLAG)
    if getattr(cur, _FLAG, False) or not wrapped_with(cur, _FLAG):
        mx.fast.scaled_dot_product_attention = _wrapped_sdpa
    _installed = True
    return True
