"""QSA decode attention over the cache rows a selection names, read in place.

A one-row query attends over the members of its selected blocks and its tail
block. The gathered path copies those rows out of the cache as float32 and
runs ``mx.fast.scaled_dot_product_attention`` over the copy. The two kernels
here read the rows where they sit, in the cache dtype, and do the arithmetic
of MLX's two-pass vector kernels on them: the same keys in the same blocks,
the same sums in the same order. The result has the bits of the gathered
path. ``GMLX_Q4_QSA_CORE=0`` keeps the gathered path.

Below the sparse boundary a one-row query attends over every row of the
cache. ``qsa_dense_attend`` reads them in place the same way, with the
arithmetic of the kernel MLX takes for that key count (one pass, or the two
passes), in place of sdpa over a float32 copy of the whole K and V.
"""

import mlx.core as mx

from gmlx.envflags import env_bool

_HEADER = "#include <metal_simdgroup>\nusing namespace metal;\n"

# MLX sdpa_vector_2pass_1 with a bool mask, one query row a batch entry. Key
# i of query n is row sel[n, i / RR] * RR + i % RR of the cache for i < KK *
# RR, else tail[n % LQ, i - KK * RR]; a row below meta[0] sits in the base
# segment, the rest in the tail segment.
_PASS1 = r"""
    constexpr int BD = 32;
    constexpr int qk = D / BD;
    constexpr int KR = KK * RR;
    constexpr int W = KR + RR;
    const int kvh = int(threadgroup_position_in_grid.x);
    const int n = int(threadgroup_position_in_grid.y);
    const int block = int(threadgroup_position_in_grid.z);
    const int g = int(thread_position_in_threadgroup.y);
    const int lane = int(thread_index_in_simdgroup);
    const int Hkv = kb_shape[1];
    const int H = Hkv * G;
    const int b = n / LQ;
    const int l = n % LQ;
    const int o_offset = n * H + G * kvh + g;
    const device QT* qp = q + o_offset * D + lane * qk;
    float qs[qk];
    float o[qk];
    for (int i = 0; i < qk; i++) {
        qs[i] = sc[0] * float(qp[i]);
        o[i] = 0;
    }
    float max_score = -FLT_MAX;
    float sum_exp_score = 0;
    const int bl = meta[0];
    const size_t hb = (size_t)(b * Hkv + kvh);
    const size_t so = (size_t)n * KK;
    const size_t mo = (size_t)n * W;
    for (int i = block; i < W; i += BLOCKS) {
        if (bmask[mo + i]) {
            const int row = i < KR
                ? sel[so + i / RR] * RR + i % RR : tail[l * RR + i - KR];
            const device KT* kp;
            const device KT* vp;
            if (row < bl) {
                const size_t s = (hb * kb_shape[2] + row) * D + lane * qk;
                kp = kb + s;
                vp = vb + s;
            } else {
                const size_t s =
                    (hb * kt_shape[2] + (row - bl)) * D + lane * qk;
                kp = kt + s;
                vp = vt + s;
            }
            float score = 0;
            for (int j = 0; j < qk; j++) {
                score += qs[j] * float(kp[j]);
            }
            score = simd_sum(score);
            float new_max = max(max_score, score);
            float factor = fast::exp(max_score - new_max);
            float exp_score = fast::exp(score - new_max);
            max_score = new_max;
            sum_exp_score = sum_exp_score * factor + exp_score;
            for (int j = 0; j < qk; j++) {
                o[j] = o[j] * factor + exp_score * float(vp[j]);
            }
        }
    }
    if (lane == 0) {
        sums[o_offset * BLOCKS + block] = sum_exp_score;
        maxs[o_offset * BLOCKS + block] = max_score;
    }
    device float* op =
        part + ((size_t)o_offset * BLOCKS + block) * D + lane * qk;
    for (int i = 0; i < qk; i++) {
        op[i] = o[i];
    }
"""

# MLX sdpa_vector_2pass_2.
_PASS2 = r"""
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int ept = D / BD;
    const int head = int(threadgroup_position_in_grid.x);
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    float o[ept];
    for (int i = 0; i < ept; i++) {
        o[i] = 0;
    }
    threadgroup float outputs[BN * BD];
    const device float* pp =
        part + (size_t)head * BLOCKS * D + simd_gid * D + simd_lid * ept;
    const device float* sp = sums + head * BLOCKS;
    const device float* mp = maxs + head * BLOCKS;
    device QT* outp = out + head * D + simd_gid * ept;
    float sum_exp_score = 0.0;
    float max_score = -FLT_MAX;
    for (int b = 0; b < BLOCKS / BN; ++b) {
        max_score = max(max_score, mp[simd_lid + BN * b]);
    }
    max_score = simd_max(max_score);
    for (int b = 0; b < BLOCKS / BN; ++b) {
        float factor = fast::exp(mp[simd_lid + BN * b] - max_score);
        sum_exp_score += factor * sp[simd_lid + BN * b];
    }
    sum_exp_score = simd_sum(sum_exp_score);
    for (int b = 0; b < BLOCKS / BN; ++b) {
        float factor = fast::exp(mp[simd_gid] - max_score);
        for (int i = 0; i < ept; i++) {
            o[i] += factor * pp[i];
        }
        mp += BN;
        sp += BN;
        pp += BN * D;
    }
    for (int i = 0; i < ept; i++) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (simd_lid == 0) {
        for (int i = 0; i < ept; i++) {
            outp[i] = QT(o[i]);
        }
    }
"""



def _dense_pass1() -> str:
    """_PASS1 over rows 0 .. meta[1] - 1 of the cache, one query a batch
    entry, no mask."""
    src = _PASS1
    for old, new in (
        ("    constexpr int KR = KK * RR;\n    constexpr int W = KR + RR;\n",
         "    const int W = meta[1];\n"),
        ("    const int b = n / LQ;\n    const int l = n % LQ;\n",
         "    const int b = n;\n"),
        ("    const size_t so = (size_t)n * KK;\n"
         "    const size_t mo = (size_t)n * W;\n", ""),
        ("        if (bmask[mo + i]) {\n"
         "            const int row = i < KR\n"
         "                ? sel[so + i / RR] * RR + i % RR : tail[l * RR + i - KR];\n",
         "        {\n            const int row = i;\n"),
    ):
        if src.count(old) != 1:
            raise AssertionError("qsa_core: _PASS1 changed under its dense form")
        src = src.replace(old, new)
    return src


# MLX sdpa_vector with no mask, one query row a batch entry, over rows
# 0 .. meta[1] - 1 of the cache (a row below meta[0] sits in the base
# segment, the rest in the tail segment).
_ONE_PASS = r"""
    constexpr int BN = 32;
    constexpr int BD = 32;
    constexpr int qk = D / BD;
    const int head = int(threadgroup_position_in_grid.x);
    const uint simd_gid = simdgroup_index_in_threadgroup;
    const uint simd_lid = thread_index_in_simdgroup;
    const int Hkv = kb_shape[1];
    const int H = Hkv * G;
    const int b = head / H;
    const int kvh = (head % H) / G;
    float qs[qk];
    float k[qk];
    float o[qk];
    threadgroup float outputs[BN * BD];
    threadgroup float max_scores[BN];
    threadgroup float sum_exp_scores[BN];
    const device QT* qp = q + (size_t)head * D + simd_lid * qk;
    device QT* outp = out + (size_t)head * D + simd_gid * qk;
    for (int i = 0; i < qk; i++) {
        qs[i] = sc[0] * float(qp[i]);
    }
    for (int i = 0; i < qk; i++) {
        o[i] = 0;
    }
    float max_score = -FLT_MAX;
    float sum_exp_score = 0;
    const int bl = meta[0];
    const int N = meta[1];
    const size_t hb = (size_t)(b * Hkv + kvh);
    for (int i = int(simd_gid); i < N; i += BN) {
        const device KT* kp;
        const device KT* vp;
        if (i < bl) {
            const size_t s = (hb * kb_shape[2] + i) * D + simd_lid * qk;
            kp = kb + s;
            vp = vb + s;
        } else {
            const size_t s = (hb * kt_shape[2] + (i - bl)) * D + simd_lid * qk;
            kp = kt + s;
            vp = vt + s;
        }
        for (int j = 0; j < qk; j++) {
            k[j] = float(kp[j]);
        }
        float score = 0;
        for (int j = 0; j < qk; j++) {
            score += qs[j] * k[j];
        }
        score = simd_sum(score);
        float new_max = max(max_score, score);
        float factor = fast::exp(max_score - new_max);
        float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        for (int j = 0; j < qk; j++) {
            o[j] = o[j] * factor + exp_score * float(vp[j]);
        }
    }
    if (simd_lid == 0) {
        max_scores[simd_gid] = max_score;
        sum_exp_scores[simd_gid] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    max_score = max_scores[simd_lid];
    float new_max = simd_max(max_score);
    float factor = fast::exp(max_score - new_max);
    sum_exp_score = simd_sum(sum_exp_scores[simd_lid] * factor);
    for (int i = 0; i < qk; i++) {
        outputs[simd_lid * BD + simd_gid] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
        o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (simd_lid == 0) {
        for (int i = 0; i < qk; i++) {
            outp[i] = QT(o[i]);
        }
    }
"""

# The dense form is matched to MLX up to this many keys. Past 8191 MLX
# takes other kernels for some head layouts; a QSA layer is sparse long
# before.
_DENSE_MAX_KEYS = 4096

_kernels = None
_dense_kernels = None
_arch = None


def _kerns():
    global _kernels
    if _kernels is None:
        _kernels = (
            mx.fast.metal_kernel(
                name="gmlx_q4_qsa_core_p1",
                input_names=["q", "kb", "kt", "vb", "vt", "sel", "tail",
                             "bmask", "meta", "sc"],
                output_names=["part", "sums", "maxs"],
                source=_PASS1, header=_HEADER),
            mx.fast.metal_kernel(
                name="gmlx_q4_qsa_core_p2",
                input_names=["part", "sums", "maxs"],
                output_names=["out"], source=_PASS2, header=_HEADER),
        )
    return _kernels


def _dense_kerns():
    global _dense_kernels
    if _dense_kernels is None:
        _dense_kernels = (
            mx.fast.metal_kernel(
                name="gmlx_q4_qsa_dense_p1",
                input_names=["q", "kb", "kt", "vb", "vt", "meta", "sc"],
                output_names=["part", "sums", "maxs"],
                source=_dense_pass1(), header=_HEADER),
            mx.fast.metal_kernel(
                name="gmlx_q4_qsa_dense_one",
                input_names=["q", "kb", "kt", "vb", "vt", "meta", "sc"],
                output_names=["out"], source=_ONE_PASS, header=_HEADER),
        )
    return _dense_kernels


def _gpu_class() -> str:
    global _arch
    if _arch is None:
        from gmlx.device import metal_info
        _arch = str((metal_info() or {}).get("architecture", "?"))[-1:]
    return _arch


def _two_pass_blocks(n_simds: int, n_keys: int):
    """The block count MLX's vector sdpa splits ``n_keys`` keys into for
    ``n_simds`` query heads a KV head, or None where MLX does not take its
    two-pass kernels (the result would not be the gathered path's)."""
    arch = _gpu_class()
    if arch not in ("d", "s") or n_keys < 1024:
        return None
    if arch == "s":
        blocks = 64
        if n_keys > 1024 and n_simds > 4:
            blocks = (128 if n_keys <= 8192 else 256 if n_keys <= 32768
                      else 512 if n_keys <= 65536 else 1024)
    else:
        blocks = 128
        if n_simds <= 2 and n_keys > 8192:
            blocks = 256
        elif n_simds >= 6:
            if 16384 <= n_keys < 65536:
                blocks = 512
            elif n_keys >= 65536:
                blocks = 1024
    forced = _forced_blocks()
    if forced > 0:
        blocks = (forced + 31) // 32 * 32
    return blocks


def _forced_blocks() -> int:
    """``MLX_SDPA_BLOCKS`` as MLX's sdpa reads it, through ``mx.config`` at
    each call: a scoped or process-wide update, else the environment as
    first read in the process."""
    return mx.config.get("MLX_SDPA_BLOCKS", 0)


_HALF = (mx.bfloat16, mx.float16)


def qsa_core_attend(q, kb, kt, vb, vt, sel, tail, bias, base_len: int,
                    scale: float):
    """``mx.fast.scaled_dot_product_attention`` of the one-row queries ``q``
    [n, H, 1, D] float32 over the cache rows ``sel`` [B, L, K] int32 and
    ``tail`` [L, R] int32 name, under the bool key mask ``bias`` (n rows of
    K * R + R), with n = B * L. Rows below ``base_len`` are read from
    ``kb`` and ``vb``, the rest from ``kt`` and ``vt``. Returns [n, H, 1, D]
    float32, or None where the kernels do not apply."""
    if not env_bool("GMLX_Q4_QSA_CORE", True):
        return None
    if mx.default_device().type != mx.DeviceType.gpu:
        return None
    if (q.ndim != 4 or kb.ndim != 4 or kt is None or kt.ndim != 4
            or sel.ndim != 3 or tail.ndim != 2):
        return None
    n, H, one, D = q.shape
    B, Hkv = kb.shape[:2]
    L, R = tail.shape
    K = sel.shape[2]
    W = K * R + R
    if (one != 1 or q.dtype != mx.float32 or D not in (128, 256)
            or kb.shape[3] != D or Hkv < 1 or H % Hkv or not 1 <= H // Hkv <= 16
            or n != B * L or sel.shape[:2] != (B, L)
            or sel.dtype != mx.int32 or tail.dtype != mx.int32
            or bias.dtype != mx.bool_ or bias.size != n * W
            or kb.dtype not in _HALF
            or kt.dtype != kb.dtype or vb.dtype != kb.dtype
            or vt.dtype != kb.dtype
            or vb.shape != kb.shape or vt.shape != kt.shape
            or kt.shape[:2] != (B, Hkv) or kt.shape[3] != D):
        return None
    G = H // Hkv
    blocks = _two_pass_blocks(G, W)
    if blocks is None:
        return None
    k1, k2 = _kerns()
    part, sums, maxs = k1(
        inputs=[q, kb, kt, vb, vt, sel, tail, bias,
                mx.array([base_len], dtype=mx.int32),
                mx.array([scale], dtype=mx.float32)],
        template=[("D", D), ("G", G), ("BLOCKS", blocks), ("KK", K),
                  ("RR", R), ("LQ", L), ("KT", kb.dtype), ("QT", mx.float32)],
        grid=(32 * Hkv, G * n, blocks), threadgroup=(32, G, 1),
        output_shapes=[(n, H, blocks, D), (n, H, blocks), (n, H, blocks)],
        output_dtypes=[mx.float32, mx.float32, mx.float32])
    return k2(
        inputs=[part, sums, maxs],
        template=[("D", D), ("BLOCKS", blocks), ("QT", mx.float32)],
        grid=(1024 * n * H, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(n, H, 1, D)], output_dtypes=[mx.float32])[0]


def qsa_dense_attend(q, kb, kt, vb, vt, base_len: int, n_keys: int,
                     scale: float):
    """``mx.fast.scaled_dot_product_attention`` of the one-row queries ``q``
    [B, H, 1, D] float32/bfloat16/float16 over rows ``0 .. n_keys - 1`` of
    the cache, no mask. Rows below ``base_len`` are read from ``kb`` and
    ``vb``, the rest from ``kt`` and ``vt`` (``None`` when every row is in
    the base). Returns [B, H, 1, D] in q's dtype, or None where the kernels
    do not apply. Float32 queries match sdpa bit for bit at every key count;
    half-float queries match bit for bit below 1024 keys and keep float32
    partial sums past 1024 keys (closer to float64 than stock sdpa)."""
    if not env_bool("GMLX_Q4_QSA_CORE", True):
        return None
    if mx.default_device().type != mx.DeviceType.gpu:
        return None
    if kt is None:
        if base_len < n_keys:
            return None
        kt, vt = kb, vb
    if q.ndim != 4 or kb.ndim != 4 or kt.ndim != 4:
        return None
    B, H, one, D = q.shape
    Hkv = kb.shape[1]
    if (one != 1 or q.dtype not in (mx.float32, mx.bfloat16, mx.float16)
            or D not in (128, 256)
            or kb.shape[0] != B or kb.shape[3] != D
            or Hkv < 1 or H % Hkv or not 1 <= H // Hkv <= 16
            or kb.dtype not in _HALF
            or kt.dtype != kb.dtype or vb.dtype != kb.dtype
            or vt.dtype != kb.dtype
            or vb.shape != kb.shape or vt.shape != kt.shape
            or kt.shape[:2] != (B, Hkv) or kt.shape[3] != D
            or not 1 <= n_keys <= _DENSE_MAX_KEYS
            or not 0 <= base_len <= min(n_keys, kb.shape[2])
            or n_keys - base_len > kt.shape[2]):
        return None
    G = H // Hkv
    ins = [q, kb, kt, vb, vt, mx.array([base_len, n_keys], dtype=mx.int32),
           mx.array([scale], dtype=mx.float32)]
    blocks = _two_pass_blocks(G, n_keys)
    k1, one_pass = _dense_kerns()
    if blocks is None:
        # MLX's one pass, under 1024 keys on every GPU class. Past that
        # the other classes choose by the head grouping: not followed.
        if n_keys >= 1024:
            return None
        return one_pass(
            inputs=ins,
            template=[("D", D), ("G", G), ("KT", kb.dtype), ("QT", q.dtype)],
            grid=(1024 * B * H, 1, 1), threadgroup=(1024, 1, 1),
            output_shapes=[(B, H, 1, D)], output_dtypes=[q.dtype])[0]
    part, sums, maxs = k1(
        inputs=ins,
        template=[("D", D), ("G", G), ("BLOCKS", blocks), ("KT", kb.dtype),
                  ("QT", q.dtype)],
        grid=(32 * Hkv, G * B, blocks), threadgroup=(32, G, 1),
        output_shapes=[(B, H, blocks, D), (B, H, blocks), (B, H, blocks)],
        output_dtypes=[mx.float32, mx.float32, mx.float32])
    return _kerns()[1](
        inputs=[part, sums, maxs],
        template=[("D", D), ("BLOCKS", blocks), ("QT", q.dtype)],
        grid=(1024 * B * H, 1, 1), threadgroup=(1024, 1, 1),
        output_shapes=[(B, H, 1, D)], output_dtypes=[q.dtype])[0]
