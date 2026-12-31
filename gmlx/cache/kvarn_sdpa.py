"""KVarN SDPA route: attention over KVarNKVCache regions.

The owned ``scaled_dot_product_attention`` (gmlx.cache.attention), which
every mlx_lm and mlx_vlm model module calls, sends each call whose keys
are KVarNView handles to ``kvarn_attention`` here.

Decode (qL 1, plain causal masking) runs fused on the vector kernel: the
query is WHT-rotated, kq.sdpa_decode_gqa_kvarn walks sink rows + sealed
records + live rows in one dispatch, and the output is un-rotated. A
batch cache (BatchKVarNKVCache) decodes and verifies at up to
KVARN_BATCH_QL queries on the same kernel with a geometry per row: the
body leg walks each row's records from its own start to tail_cap short of
its own end, the tail leg covers each row's own tail window, and the mask
the stack shares is never consulted (it describes the fp16 layers'
right-justified shadow). Verify
width (qL 2 to 8) runs the same walk on the matrix-unit FA kernels
(kq.sdpa_fa_verify_kvarn over the kv-major GQA fold; a fold wider than the
tile splits the group into at most four chunks): the vector kernel's
per-query cost climbs steeply past two queries, the matrix tile prices
extra rows at nearly zero. When the cache carries a precision tail, the
body walk stops at the tail boundary (n_attend, causal clamp lifted) and a
second plain-fp16 attention over the original-domain tail rows merges in
through the log-sum-exp weights, so no token is counted twice and the
freshest context stays full fidelity.

Prefill (wider queries or array masks) materializes the rotated cache once
per call and runs stock mx.fast attention on it with the rotated query,
composing with the attn_hd512 wrapper's chunked-prefill routes.

Kill switches: GMLX_KVARN=0 drops the scheme when the policy resolves at
cache build (kvarn_cache.py); GMLX_KVARN_SDPA=0 forces the materialize
path for decode as well (correct, slower); GMLX_KVARN_FA=0 keeps verify
width on the vector kernel (an A/B). Both read at call time.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import mlx.core as mx

from gmlx.envflags import env_bool
from .kvarn_cache import BatchKVarNKVCache, KVarNKVCache

_log = logging.getLogger(__name__)

# Widest query block the batched kernel route serves (the decode kernels'
# qL limit); a wider batched round materializes.
KVARN_BATCH_QL = 4

_probe_result = None


def kvarn_ops_missing():
    """Reason the kvarn kernel surface is unusable, or None. Memoized."""
    global _probe_result
    if _probe_result is None:
        _probe_result = (_probe(),)
    return _probe_result[0]


def _probe():
    try:
        import mlx_kquant as kq
    except ImportError:
        return "mlx-kquant not importable"
    if mx.default_device().type != mx.DeviceType.gpu:
        return "kvarn kernels are Metal-only (cpu default device)"
    missing = [
        op
        for op in (
            "kvarn_quantize",
            "kvarn_dequant",
            "kvarn_rotate",
            "sdpa_decode_gqa_kvarn",
        )
        if not hasattr(kq, op)
    ]
    if missing:
        return "mlx-kquant build lacks " + ", ".join(missing)
    have = getattr(kq, "KVARN_RECORD_VERSION", None)
    want = KVarNKVCache.kvarn_layout_version
    if have != want:
        return (f"mlx-kquant kvarn record layout {have} does not match "
                f"gmlx layout {want}")
    return None


_sdpa_env = None


def _route_enabled() -> bool:
    """GMLX_KVARN_SDPA, read once: 0 forces the materialize path."""
    global _sdpa_env
    if _sdpa_env is None:
        _sdpa_env = env_bool("GMLX_KVARN_SDPA", True)
    return _sdpa_env


_row_ends_result = None


def kvarn_row_ends_ok() -> bool:
    """Whether the installed mlx-kquant takes per-row ``ends`` on the decode
    ops (0.4.9 or later), memoized. The bound ops expose no signature, so
    the version string decides."""
    global _row_ends_result
    if _row_ends_result is None:
        _row_ends_result = (_probe_row_ends(),)
    return _row_ends_result[0]


def _probe_row_ends() -> bool:
    try:
        import mlx_kquant as kq
    except ImportError:
        return False
    return _version_tuple(getattr(kq, "__version__", "")) >= (0, 4, 9)


def _version_tuple(text) -> tuple:
    """The leading three integers of a version string, missing or
    non-numeric pieces as 0."""
    parts = []
    for piece in str(text).split(".")[:3]:
        digits = ""
        for ch in piece:
            if not ch.isdigit():
                break
            digits += ch
        parts.append(int(digits) if digits else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


_tg_limits: dict[tuple, int] = {}
_tg_lock = __import__("threading").Lock()


def _kvarn_ext_class(n_extents: int) -> int:
    if n_extents <= 1:
        return 1
    if n_extents <= 4:
        return 4
    return 16


def _parse_kvarn_pipeline_limit(msg: str) -> int | None:
    import re

    m = re.search(r"pipeline limit\s*\((\d+)\)", msg)
    return int(m.group(1)) if m is not None else None


def _tg_limit(
    d: int,
    multi: bool,
    *,
    is_pool: bool = False,
    k_bits: int = 6,
    v_bits: int = 6,
    n_extents: int = 1,
    dtype: mx.Dtype = mx.float16,
    is_batch: bool = False,
) -> int:
    """Largest fused-decode threadgroup this GPU runs for the kernel
    variant (device, head_dim, qL > 1, dense vs pool, bit widths, extent class,
    dtype, batch mode), probed once per variant."""
    dev_type = mx.default_device().type
    import mlx_kquant as kq

    ext_c = _kvarn_ext_class(int(n_extents)) if is_pool else 0
    kb = int(k_bits)
    vb = int(v_bits)
    is_default_scalar = (
        not is_pool
        and not is_batch
        and dtype == mx.float16
        and kb == 6
        and vb == 6
    )
    key = (
        dev_type,
        id(kq),
        int(d),
        bool(multi),
        bool(is_pool),
        kb,
        vb,
        ext_c,
        dtype,
        bool(is_batch),
    )
    legacy_key = (int(d), bool(multi))
    with _tg_lock:
        if not is_pool and legacy_key in _tg_limits:
            return _tg_limits[legacy_key]
        cached = _tg_limits.get(key)
    if cached is not None:
        return cached
    ql = 4 if multi else 1
    if is_pool:
        probed = _probe_pool_tg_limit(
            int(d), ql, kb, vb, ext_c, dtype=dtype, is_batch=bool(is_batch)
        )
    elif is_default_scalar:
        probed = _probe_tg_limit(int(d), ql)
    else:
        probed = _probe_tg_limit_variant(
            int(d), ql, dtype, kb, vb, bool(is_batch)
        )
    if probed is None:
        return 0
    with _tg_lock:
        _tg_limits[key] = probed
    return probed


def _probe_tg_limit(d: int, ql: int) -> int | None:
    if mx.default_device().type != mx.DeviceType.gpu or kvarn_ops_missing():
        return 0
    return _probe_tg_limit_variant(d, ql, mx.float16, 6, 6, False)


def _probe_tg_limit_variant(
    d: int,
    ql: int,
    dtype: mx.Dtype,
    k_bits: int,
    v_bits: int,
    is_batch: bool,
) -> int | None:
    if mx.default_device().type != mx.DeviceType.gpu or kvarn_ops_missing():
        return 0
    from .kvarn_cache import GROUP
    from gmlx.eval_guard import guard

    import mlx_kquant as kq

    b_sz = 2 if is_batch else 1
    if is_batch:
        c_b = BatchKVarNKVCache(
            [0] * b_sz, k_bits=k_bits, v_bits=v_bits, tail_tokens=0
        )
        kv = mx.zeros((b_sz, 1, GROUP + 2 * ql, d), dtype)
        c_b.update_and_fetch(kv, kv)
        starts_b = c_b.starts_mx
        ends_b = c_b.ends_mx
        t_starts = mx.zeros((b_sz,), dtype=mx.int32)
        t_ends = mx.full((b_sz,), kv.shape[2], dtype=mx.int32)

        def body_fn(q):
            return kq.sdpa_decode_gqa_kvarn(
                q,
                c_b.codes_k,
                c_b.axes_k,
                c_b.codes_v,
                c_b.axes_v,
                c_b.stage_k,
                c_b.stage_v,
                c_b._pos,
                1.0,
                k_bits,
                v_bits,
                starts=starts_b,
                ends=ends_b,
            )

        def tail_fn(q):
            return kq.sdpa_decode_gqa(
                q, kv, kv, 1.0, starts=t_starts, ends=t_ends
            )
    else:
        c = KVarNKVCache(k_bits=k_bits, v_bits=v_bits, tail_tokens=0)
        kv = mx.zeros((1, 1, GROUP + 2 * ql, d), dtype)
        c.update_and_fetch(kv, kv)

        def body_fn(q):
            return _decode_vector_one(q, c, 1.0)

        def tail_fn(q):
            return kq.sdpa_decode_gqa(q, kv, kv, 1.0)

    def _probe_one(fn) -> int | None:
        for gqa in (16, 12, 8, 6, 4, 3, 2, 1):
            if gqa * ((ql + 1) // 2) > 32:
                continue
            q = mx.zeros((b_sz, gqa, ql, d), dtype)
            try:
                guard.eval(fn(q), site="kvarn-sdpa-tg-probe", owner="scratch")
            except Exception as exc:
                msg = str(exc)
                parsed = _parse_kvarn_pipeline_limit(msg)
                if parsed is not None:
                    return parsed
                if "threadgroup" in msg.lower() or "pipeline" in msg.lower():
                    continue
                return None
            return _tg_threads(gqa, ql)
        return 0

    lim_body = _probe_one(body_fn)
    if lim_body is None or lim_body <= 0:
        return lim_body
    lim_tail = _probe_one(tail_fn)
    if lim_tail is None:
        return None
    return min(lim_body, lim_tail)


def _probe_pool_tg_limit(
    d: int,
    ql: int,
    k_bits: int,
    v_bits: int,
    ext_class: int,
    *,
    dtype: mx.Dtype = mx.float16,
    is_batch: bool = False,
) -> int | None:
    import mlx_kquant as kq

    if (
        mx.default_device().type != mx.DeviceType.gpu
        or kvarn_ops_missing()
        or not hasattr(kq, "sdpa_decode_gqa_kvarn_pool")
    ):
        return 0
    from gmlx.cache.page_pool import (
        REGION_ALIGN_BYTES,
        _align_up,
        _stream_region_bytes,
    )
    from gmlx.eval_guard import guard

    from .kvarn_cache import GROUP

    slices = d // GROUP
    k_words = slices * 512 * k_bits
    v_words = slices * 512 * v_bits
    ax_w = 3 * d
    streams = [
        kq.KVStream(1, k_words, GROUP, mx.uint32),
        kq.KVStream(1, ax_w, GROUP, mx.float16),
        kq.KVStream(1, v_words, GROUP, mx.uint32),
        kq.KVStream(1, ax_w, GROUP, mx.float16),
    ]
    page_rows = GROUP
    offs_one: list[int] = []
    cur = 0
    for s in streams:
        offs_one.append(cur)
        cur += _stream_region_bytes(s, 1, page_rows)
    tot = _align_up(cur, REGION_ALIGN_BYTES)
    n_ext = 1 if ext_class <= 1 else (4 if ext_class <= 4 else 5)
    b_sz = 2 if is_batch else 1
    slabs = [mx.zeros((tot // 8,), dtype=mx.uint64) for _ in range(n_ext)]
    extent_pages = [1] * n_ext
    offs = offs_one * n_ext
    table = mx.zeros((b_sz, 1), dtype=mx.int32)
    n_tok = GROUP + GROUP + max(ql, 4)
    params = mx.array(list(range(b_sz)) + [n_tok] * b_sz, dtype=mx.int32)
    ref = kq.KVPoolRef(
        slabs, extent_pages, offs, table, page_rows, streams, params, 0, b_sz
    )
    stage = mx.zeros((b_sz, 1, 2 * GROUP, d), mx.float16)
    starts = mx.zeros((b_sz,), dtype=mx.int32)
    ends = mx.full((b_sz,), n_tok, dtype=mx.int32)
    kv_tail = mx.zeros((b_sz, 1, max(ql, 4), d), dtype)
    t_starts = mx.zeros((b_sz,), dtype=mx.int32)
    t_ends = mx.full((b_sz,), max(ql, 4), dtype=mx.int32)

    def _probe_one(fn, site: str) -> int | None:
        for gqa in (16, 12, 8, 6, 4, 3, 2, 1):
            if gqa * ((ql + 1) // 2) > 32:
                continue
            q = mx.zeros((b_sz, gqa, ql, d), dtype)
            try:
                guard.eval(fn(q), site=site, owner="scratch")
            except Exception as exc:
                msg = str(exc)
                parsed = _parse_kvarn_pipeline_limit(msg)
                if parsed is not None:
                    return parsed
                if "threadgroup" in msg.lower() or "pipeline" in msg.lower():
                    continue
                return None
            return _tg_threads(gqa, ql)
        return 0

    if is_batch:
        def body_fn(q):
            return kq.sdpa_decode_gqa_kvarn_pool(
                q,
                ref,
                stage,
                stage,
                1.0,
                k_bits,
                v_bits,
                starts=starts,
                ends=ends,
                max_kv_len=n_tok,
            )
    else:
        def body_fn(q):
            return kq.sdpa_decode_gqa_kvarn_pool(
                q,
                ref,
                stage,
                stage,
                1.0,
                k_bits,
                v_bits,
                max_kv_len=n_tok,
            )

    lim_body = _probe_one(body_fn, "kvarn-pool-sdpa-tg-probe")
    if lim_body is None or lim_body <= 0:
        return lim_body
    if is_batch:
        def tail_fn(q):
            return kq.sdpa_decode_gqa(
                q, kv_tail, kv_tail, 1.0, starts=t_starts, ends=t_ends
            )
    else:
        def tail_fn(q):
            return kq.sdpa_decode_gqa(q, kv_tail, kv_tail, 1.0)
    lim_tail = _probe_one(tail_fn, "kvarn-pool-tail-tg-probe")
    if lim_tail is None:
        return None
    return min(lim_body, lim_tail)


def _tg_threads(gqa: int, qL: int) -> int:
    """Threadgroup width of one fused decode dispatch (kq_sdpa geometry)."""
    return 32 * gqa * ((qL + 1) // 2)


def _vector_chunks(
    gqa: int,
    qL: int,
    d: int,
    *,
    cache=None,
    is_pool: bool = False,
    dtype: mx.Dtype = mx.float16,
    is_batch: bool = False,
):
    """Head chunks per kv head for the vector kernel: the smallest split of
    the GQA group whose threadgroup fits the probed cap, or None when a
    single head does not."""
    kb = int(getattr(cache, "k_bits", 6)) if cache is not None else 6
    vb = int(getattr(cache, "v_bits", 6)) if cache is not None else 6
    if is_pool and cache is not None:
        n_ext = max(
            (
                i + 1
                for i, ext in enumerate(
                    getattr(getattr(cache, "pool", None), "_extents", ())
                )
                if ext is not None
            ),
            default=1,
        )
        limit = _tg_limit(
            d,
            qL > 1,
            is_pool=True,
            k_bits=kb,
            v_bits=vb,
            n_extents=n_ext,
            dtype=dtype,
            is_batch=is_batch,
        )
    else:
        limit = _tg_limit(
            d,
            qL > 1,
            k_bits=kb,
            v_bits=vb,
            dtype=dtype,
            is_batch=is_batch,
        )
    for n in (1, 2, 4, 8, 16):
        if gqa % n == 0 and _tg_threads(gqa // n, qL) <= limit:
            return n
    return None


def _split_heads(q, kvh: int, n: int):
    """The q head axis split into n contiguous GQA sub-groups per kv head."""
    b, hq, qL, d = q.shape
    g = hq // kvh // n
    q5 = q.reshape(b, kvh, n, g, qL, d)
    return [mx.contiguous(q5[:, :, i]).reshape(b, kvh * g, qL, d) for i in range(n)]


def _join_heads(outs, kvh: int, hq: int):
    b, _, qL, d = outs[0].shape
    n = len(outs)
    out = mx.concatenate([o.reshape(b, kvh, 1, hq // kvh // n, qL, d) for o in outs], axis=2)
    return out.reshape(b, hq, qL, d)


def _fa_available() -> bool:
    import mlx_kquant as kq

    return (
        hasattr(kq, "sdpa_fa_verify_kvarn")
        and hasattr(kq, "sdpa_fa_verify")
        and env_bool("GMLX_KVARN_FA", True)
    )


def _kvarn_pool_decode_available() -> bool:
    import mlx_kquant as kq

    return hasattr(kq, "sdpa_decode_gqa_kvarn_pool")


def _kvarn_pool_fa_available() -> bool:
    import mlx_kquant as kq

    return (
        hasattr(kq, "sdpa_fa_verify_kvarn_pool")
        and hasattr(kq, "sdpa_fa_verify")
        and env_bool("GMLX_KVARN_FA", True)
    )


_fa_ok: dict[Any, bool] = {}
_fa_pool_ok: dict[tuple, bool] = {}


def _fa_nax_env_key() -> tuple[str, str, str]:
    return (
        os.environ.get("KQ_DISABLE_NAX", ""),
        os.environ.get("KQ_FA_VERIFY_NAX", ""),
        os.environ.get("KQ_FA_VERIFY_NAX_WN", ""),
    )


def _kvarn_fa_bq(n_rows: int) -> int:
    nr = int(n_rows)
    if nr <= 16:
        return 16
    if nr <= 32:
        return 32
    if nr <= 48:
        return 48
    return 64


def _fa_runs(
    d: int,
    *,
    k_bits: int = 6,
    v_bits: int = 6,
    dtype: mx.Dtype = mx.float16,
    n_rows: int = 2,
) -> bool:
    """Whether this GPU runs the verify kernels at (head_dim, bits, dtype, bq),
    probed once per variant; a pipeline that caps below the tile raises at eval,
    and the verify width then takes the vector route."""
    d_i = int(d)
    with _tg_lock:
        if d_i in _fa_ok:
            return _fa_ok[d_i]
    dev_type = mx.default_device().type
    if dev_type != mx.DeviceType.gpu or kvarn_ops_missing():
        return False
    import mlx_kquant as kq

    if not (
        hasattr(kq, "sdpa_fa_verify_kvarn") and hasattr(kq, "sdpa_fa_verify")
    ):
        return False
    kb, vb, bq = int(k_bits), int(v_bits), _kvarn_fa_bq(n_rows)
    nax_env = _fa_nax_env_key()
    key = (dev_type, id(kq), d_i, kb, vb, dtype, bq, nax_env)
    with _tg_lock:
        cached = _fa_ok.get(key)
    if cached is not None:
        return cached
    if (
        kb == 6
        and vb == 6
        and dtype == mx.float16
        and bq == 16
        and nax_env == ("", "", "")
    ):
        probed = _probe_fa(d_i)
    else:
        probed = _probe_fa_variant(d_i, kb, vb, dtype, bq)
    if probed is None:
        return False
    with _tg_lock:
        _fa_ok[key] = probed
    return probed


def _fa_pool_runs(
    d: int,
    k_bits: int,
    v_bits: int,
    n_extents: int,
    dtype: mx.Dtype,
    *,
    n_rows: int = 2,
    q_chunks: int = 1,
) -> bool:
    dev_type = mx.default_device().type
    if dev_type != mx.DeviceType.gpu or kvarn_ops_missing():
        return False
    import mlx_kquant as kq

    if not (
        hasattr(kq, "sdpa_fa_verify_kvarn_pool")
        and hasattr(kq, "sdpa_fa_verify")
    ):
        return False
    ext_c = _kvarn_ext_class(int(n_extents))
    bq = _kvarn_fa_bq(n_rows)
    qc = max(1, int(q_chunks))
    nax_env = _fa_nax_env_key()
    key = (
        dev_type,
        id(kq),
        int(d),
        int(k_bits),
        int(v_bits),
        ext_c,
        dtype,
        bq,
        qc,
        nax_env,
    )
    with _tg_lock:
        cached = _fa_pool_ok.get(key)
    if cached is not None:
        return cached
    probed = _probe_fa_pool(
        int(d), int(k_bits), int(v_bits), ext_c, dtype, bq=bq, q_chunks=qc
    )
    if probed is None:
        return False
    with _tg_lock:
        _fa_pool_ok[key] = probed
    return probed


def _probe_fa_pool(
    d: int,
    k_bits: int,
    v_bits: int,
    ext_class: int,
    dtype: mx.Dtype,
    *,
    bq: int = 16,
    q_chunks: int = 1,
) -> bool | None:
    import mlx_kquant as kq
    from gmlx.cache.page_pool import (
        REGION_ALIGN_BYTES,
        _align_up,
        _stream_region_bytes,
    )
    from gmlx.eval_guard import guard

    if not (
        hasattr(kq, "sdpa_fa_verify_kvarn_pool")
        and hasattr(kq, "sdpa_fa_verify")
    ):
        return False
    from .kvarn_cache import GROUP

    slices = d // GROUP
    k_words = slices * 512 * k_bits
    v_words = slices * 512 * v_bits
    ax_w = 3 * d
    streams = [
        kq.KVStream(1, k_words, GROUP, mx.uint32),
        kq.KVStream(1, ax_w, GROUP, mx.float16),
        kq.KVStream(1, v_words, GROUP, mx.uint32),
        kq.KVStream(1, ax_w, GROUP, mx.float16),
    ]
    page_rows = GROUP
    offs_one: list[int] = []
    cur = 0
    for s in streams:
        offs_one.append(cur)
        cur += _stream_region_bytes(s, 1, page_rows)
    tot = _align_up(cur, REGION_ALIGN_BYTES)
    n_ext = 1 if ext_class <= 1 else (4 if ext_class <= 4 else 5)
    slabs = [mx.zeros((tot // 8,), dtype=mx.uint64) for _ in range(n_ext)]
    extent_pages = [1] * n_ext
    offs = offs_one * n_ext
    table = mx.zeros((1, 1), dtype=mx.int32)
    n_tok = GROUP + GROUP + 4
    params = mx.array([0, n_tok], dtype=mx.int32)
    ref = kq.KVPoolRef(
        slabs, extent_pages, offs, table, page_rows, streams, params, 0, 1
    )
    stage = mx.zeros((1, 1, 2 * GROUP, d), mx.float16)
    qc = max(1, int(q_chunks))
    probe_rows = max(2, int(bq))
    qf = mx.zeros((1, qc, probe_rows, d), dtype)
    qf_tail = mx.zeros((1, 1, probe_rows, d), dtype)
    tk_tail = mx.zeros((1, 1, 8, d), dtype)
    try:
        guard.eval(
            kq.sdpa_fa_verify_kvarn_pool(
                qf,
                ref,
                stage,
                stage,
                1.0,
                2,
                k_bits,
                v_bits,
                max_kv_len=n_tok,
            ),
            site="kvarn-pool-fa-probe",
            owner="scratch",
        )
        guard.eval(
            kq.sdpa_fa_verify(qf_tail, tk_tail, tk_tail, 1.0, 2),
            site="kvarn-pool-fa-tail-probe",
            owner="scratch",
        )
    except Exception as exc:
        msg = str(exc).lower()
        if "threadgroup" in msg or "pipeline" in msg or "unsupported" in msg:
            return False
        return None
    return True


def _probe_fa(d: int) -> bool | None:
    return _probe_fa_variant(int(d), 6, 6, mx.float16, 16)


def _probe_fa_variant(
    d: int, k_bits: int, v_bits: int, dtype: mx.Dtype, bq: int
) -> bool | None:
    if mx.default_device().type != mx.DeviceType.gpu or kvarn_ops_missing():
        return False
    import mlx_kquant as kq
    from gmlx.eval_guard import guard

    if not (
        hasattr(kq, "sdpa_fa_verify_kvarn") and hasattr(kq, "sdpa_fa_verify")
    ):
        return False
    from .kvarn_cache import GROUP

    c = KVarNKVCache(k_bits=k_bits, v_bits=v_bits, tail_tokens=0)
    kv = mx.zeros((1, 1, GROUP + 4, d), dtype)
    c.update_and_fetch(kv, kv)
    probe_rows = max(2, int(bq))
    qf = mx.zeros((1, 1, probe_rows, d), dtype)
    tk_tail = mx.zeros((1, 1, 8, d), dtype)
    try:
        guard.eval(
            kq.sdpa_fa_verify_kvarn(
                qf,
                c.codes_k,
                c.axes_k,
                c.codes_v,
                c.axes_v,
                c.stage_k,
                c.stage_v,
                c.visible,
                1.0,
                k_bits,
                v_bits,
                2,
            ),
            site="kvarn-sdpa-fa-probe",
            owner="scratch",
        )
        guard.eval(
            kq.sdpa_fa_verify(qf, tk_tail, tk_tail, 1.0, 2),
            site="kvarn-sdpa-fa-tail-probe",
            owner="scratch",
        )
    except Exception as exc:
        msg = str(exc).lower()
        if "threadgroup" in msg or "pipeline" in msg or "unsupported" in msg:
            return False
        return None
    return True


def _fa_row_cap(d: int) -> int:
    """Query rows one FA verify tile holds (the hd512 d-split kernel is
    fixed at 32)."""
    return 32 if d == 512 else 64


def _fa_chunks(gqa: int, qL: int, cap: int):
    """Smallest kv-major split of the GQA group whose fold fits the tile,
    or None. Each chunk re-sweeps the keys, so the split stops at 4."""
    for n in (1, 2, 4):
        if gqa % n == 0 and (gqa // n) * qL <= cap:
            return n
    return None


def _fa_route(q, cache) -> bool:
    """Verify width (qL >= 2) runs on the matrix-unit FA kernels: B=1, the
    op present, and the GQA fold splitting into at most four tiles."""
    if q.shape[2] < 2 or q.shape[0] != 1 or not _fa_available():
        return False
    gqa = q.shape[1] // cache.stage_k.shape[1]
    d = int(q.shape[-1])
    chunks = _fa_chunks(gqa, int(q.shape[2]), _fa_row_cap(d))
    if chunks is None:
        return False
    n_rows = (gqa // chunks) * int(q.shape[2])
    return _fa_runs(
        d,
        k_bits=int(getattr(cache, "k_bits", 6)),
        v_bits=int(getattr(cache, "v_bits", 6)),
        dtype=q.dtype,
        n_rows=n_rows,
    )


def _fa_route_pool(q, cache) -> bool:
    """Verify width (qL >= 2) over split-row PagedKVarNKVCache via pool FA."""
    if q.shape[2] < 2 or q.shape[0] != 1 or not _kvarn_pool_fa_available():
        return False
    gqa = int(q.shape[1]) // int(cache.stage_k.shape[1])
    d = int(q.shape[-1])
    qL = int(q.shape[2])
    chunks = _fa_chunks(gqa, qL, _fa_row_cap(d))
    if chunks is None:
        return False
    n_ext = max(
        (
            i + 1
            for i, ext in enumerate(
                getattr(getattr(cache, "pool", None), "_extents", ())
            )
            if ext is not None
        ),
        default=1,
    )
    n_rows = (gqa // chunks) * qL
    return _fa_pool_runs(
        d,
        int(cache.k_bits),
        int(cache.v_bits),
        n_ext,
        q.dtype,
        n_rows=n_rows,
        q_chunks=chunks,
    )


def _fused_ok(q, cache, *, is_batch: bool = False) -> bool:
    kvh = cache.stage_k.shape[1]
    gqa = q.shape[1] // kvh
    qL = q.shape[2]
    if not (
        q.dtype in (mx.float16, mx.bfloat16)
        and 1 <= gqa <= 16
        and q.shape[1] % kvh == 0
        and _route_enabled()
    ):
        return False
    is_paged_active = bool(
        getattr(cache, "is_paged_kvarn", False)
        and not getattr(cache, "_dense_fallback", False)
        and getattr(cache, "n_sealed", 0) > 0
    )
    is_split_single_paged = bool(
        not is_batch
        and is_paged_active
        and callable(getattr(cache, "single_run_record_views", None))
        and cache.single_run_record_views() is None
    )
    if not is_batch:
        if is_split_single_paged:
            if _fa_route_pool(q, cache):
                return True
        elif _fa_route(q, cache):
            return True
    use_pool_probe = bool((is_batch and is_paged_active) or is_split_single_paged)
    return (
        qL <= 4
        and _vector_chunks(
            gqa,
            qL,
            q.shape[-1],
            cache=cache,
            is_pool=use_pool_probe,
            dtype=q.dtype,
            is_batch=bool(is_batch),
        )
        is not None
    )


def _legs(n: int, tail_len: int, qL: int) -> tuple[int, int]:
    """Body/tail key split for the fused decode. Each leg the merge runs
    needs qL keys (the body's full-visibility clamp and the tail kernel
    both require it). A body sliver widens into the tail when the tail
    can spare qL keys; otherwise the body takes the whole stream, whose
    stage rows are the same values the tail holds."""
    t = min(tail_len, n)
    n_body = n - t
    if 0 < n_body < qL and n >= 2 * qL:
        return qL, n - qL
    if 0 < t < qL or 0 < n_body < qL:
        return n, 0
    return n_body, t


def _lse_merge(out_a, lse_a, out_b, lse_b):
    """Numerically stable two-segment softmax merge in fp32."""
    a = out_a.astype(mx.float32)
    b = out_b.astype(mx.float32)
    m = mx.maximum(lse_a, lse_b)
    wa = mx.exp(lse_a - m)
    wb = mx.exp(lse_b - m)
    return (a * wa[..., None] + b * wb[..., None]) / (wa + wb)[..., None]


def _decode(q, cache, scale):
    if getattr(cache, "is_paged_kvarn", False) and not getattr(
        cache, "_dense_fallback", False
    ):
        return _decode_paged_single(q, cache, scale)
    if _fa_route(q, cache):
        return _decode_fa(q, cache, scale)
    return _decode_vector(q, cache, scale)


def _decode_stage_only(q, cache, scale, n: int, n_body: int, t: int):
    """Exact fused decode/verify when n_sealed == 0 (all body keys sit in
    stage_k/stage_v, zero records exist in kvarn_pool)."""
    import mlx_kquant as kq

    qL = int(q.shape[2])
    kvh = int(cache.stage_k.shape[1])
    gqa = int(q.shape[1]) // kvh
    chunks = (
        _vector_chunks(gqa, 1, int(q.shape[-1]), cache=cache, dtype=q.dtype)
        if qL == 1
        else 1
    )
    if qL == 1 and chunks is None:
        return _prefill(q, cache, scale, "causal")

    def _run_decode_q(q_part, k_part, v_part, return_lse=False):
        return kq.sdpa_decode_gqa(q_part, k_part, v_part, scale, return_lse=return_lse)

    if n_body == 0:
        tk, tv = cache.tail_slices(t)
        tk, tv = tk.astype(q.dtype), tv.astype(q.dtype)
        if qL == 1:
            if chunks == 1:
                return _run_decode_q(q, tk, tv)
            return _join_heads(
                [_run_decode_q(qc, tk, tv) for qc in _split_heads(q, kvh, chunks)],
                kvh,
                int(q.shape[1]),
            )
        return mx.fast.scaled_dot_product_attention(q, tk, tv, scale=scale, mask="causal")
    sk = cache.stage_k[:, :, :n_body].astype(q.dtype)
    sv = cache.stage_v[:, :, :n_body].astype(q.dtype)
    q_rot = kq.kvarn_rotate(q)
    if t == 0:
        if qL == 1:
            if chunks == 1:
                return kq.kvarn_rotate(_run_decode_q(q_rot, sk, sv))
            outs = [
                kq.kvarn_rotate(_run_decode_q(qr, sk, sv))
                for qr in _split_heads(q_rot, kvh, chunks)
            ]
            return _join_heads(outs, kvh, int(q.shape[1]))
        out = mx.fast.scaled_dot_product_attention(
            q_rot, sk, sv, scale=scale, mask="causal"
        )
        return kq.kvarn_rotate(out)
    if qL == 1:
        tk, tv = cache.tail_slices(t)
        tk, tv = tk.astype(q.dtype), tv.astype(q.dtype)
        if chunks == 1:
            body, lse_b = _run_decode_q(q_rot, sk, sv, return_lse=True)
            tail, lse_t = _run_decode_q(q, tk, tv, return_lse=True)
            return _lse_merge(kq.kvarn_rotate(body), lse_b, tail, lse_t).astype(q.dtype)
        outs = []
        for qr, qc in zip(_split_heads(q_rot, kvh, chunks), _split_heads(q, kvh, chunks)):
            body, lse_b = _run_decode_q(qr, sk, sv, return_lse=True)
            tail, lse_t = _run_decode_q(qc, tk, tv, return_lse=True)
            outs.append(_lse_merge(kq.kvarn_rotate(body), lse_b, tail, lse_t).astype(q.dtype))
        return _join_heads(outs, kvh, int(q.shape[1]))
    return _prefill(q, cache, scale, "causal")


def _decode_paged_single(q, cache, scale):
    """Single-row paged KVarN decode/verify: zero-copy single-run slab views
    into stock KVarN kernels, or pool KVarN kernels on split rows."""
    n = cache.visible
    qL = int(q.shape[2])
    n_body, t = _legs(n, cache.tail_len, qL)
    if cache.n_sealed == 0:
        return _decode_stage_only(q, cache, scale, n, n_body, t)
    views = cache.single_run_record_views()
    if views is not None:
        ck, ak, cv, av = views
        if _fa_route(q, cache):
            return _decode_fa_records(q, cache, ck, ak, cv, av, scale)
        return _decode_vector_records(q, cache, ck, ak, cv, av, scale)
    # Split-row paged KVarN: use sdpa_fa_verify_kvarn_pool / sdpa_decode_gqa_kvarn_pool.
    if _fa_route_pool(q, cache):
        return _decode_fa_pool_single(q, cache, scale)
    gqa = int(q.shape[1]) // int(cache.stage_k.shape[1])
    if (
        qL <= 4
        and _kvarn_pool_decode_available()
        and _vector_chunks(
            gqa,
            qL,
            int(q.shape[-1]),
            cache=cache,
            is_pool=True,
            dtype=q.dtype,
        )
        is not None
    ):
        return _decode_vector_pool_single(q, cache, scale)
    return _prefill(q, cache, scale, "causal")


def _decode_fa_records(q, cache, ck, ak, cv, av, scale):
    import mlx_kquant as kq

    _, hq, qL, d = q.shape
    kvh = cache.stage_k.shape[1]
    gqa = hq // kvh
    n = cache.visible
    n_body, t = _legs(n, cache.tail_len, qL)
    g = gqa // _fa_chunks(gqa, qL, _fa_row_cap(d))
    rows = g * qL
    q5 = q.reshape(1, kvh, gqa, qL, d)
    q_rot5 = kq.kvarn_rotate(q).reshape(1, kvh, gqa, qL, d) if n_body else None
    if t:
        tk, tv = cache.tail_slices(t)
        tk, tv = tk.astype(q.dtype), tv.astype(q.dtype)
    outs = []
    for g0 in range(0, gqa, g):
        qf = mx.contiguous(q5[:, :, g0 : g0 + g]).reshape(1, kvh, rows, d)
        if n_body == 0:
            outs.append(kq.sdpa_fa_verify(qf, tk, tv, scale, qL))
            continue
        qf_rot = mx.contiguous(q_rot5[:, :, g0 : g0 + g]).reshape(1, kvh, rows, d)
        body_args = (
            qf_rot,
            ck,
            ak,
            cv,
            av,
            cache.stage_k,
            cache.stage_v,
            n,
            scale,
            cache.k_bits,
            cache.v_bits,
            qL,
        )
        if t == 0:
            outs.append(kq.kvarn_rotate(kq.sdpa_fa_verify_kvarn(*body_args)))
            continue
        body, lse_b = kq.sdpa_fa_verify_kvarn(
            *body_args, n_attend=n_body, full_visibility=True, return_lse=True
        )
        tail, lse_t = kq.sdpa_fa_verify(qf, tk, tv, scale, qL, return_lse=True)
        merged = _lse_merge(kq.kvarn_rotate(body), lse_b, tail, lse_t)
        outs.append(merged.astype(q.dtype))
    if len(outs) == 1:
        return outs[0].reshape(1, hq, qL, d)
    out = mx.concatenate([o.reshape(1, kvh, g, qL, d) for o in outs], axis=2)
    return out.reshape(1, hq, qL, d)


def _decode_vector_records(q, cache, ck, ak, cv, av, scale):
    kvh = cache.stage_k.shape[1]
    n_chunks = _vector_chunks(
        q.shape[1] // kvh, q.shape[2], q.shape[-1], cache=cache, dtype=q.dtype
    )
    if n_chunks is None:
        return _prefill(q, cache, scale, "causal")
    if n_chunks == 1:
        return _decode_vector_records_one(q, cache, ck, ak, cv, av, scale)
    outs = [
        _decode_vector_records_one(qc, cache, ck, ak, cv, av, scale)
        for qc in _split_heads(q, kvh, n_chunks)
    ]
    return _join_heads(outs, kvh, q.shape[1])


def _decode_vector_records_one(q, cache, ck, ak, cv, av, scale):
    import mlx_kquant as kq

    n = cache.visible
    n_body, t = _legs(n, cache.tail_len, q.shape[2])
    if n_body == 0:
        tk, tv = cache.tail_slices(t)
        return kq.sdpa_decode_gqa(q, tk.astype(q.dtype), tv.astype(q.dtype), scale)
    q_rot = kq.kvarn_rotate(q)
    body_args = (
        q_rot,
        ck,
        ak,
        cv,
        av,
        cache.stage_k,
        cache.stage_v,
        n,
        scale,
        cache.k_bits,
        cache.v_bits,
    )
    if t == 0:
        return kq.kvarn_rotate(kq.sdpa_decode_gqa_kvarn(*body_args))
    body, lse_b = kq.sdpa_decode_gqa_kvarn(
        *body_args, n_attend=n_body, full_visibility=True, return_lse=True
    )
    tk, tv = cache.tail_slices(t)
    tail, lse_t = kq.sdpa_decode_gqa(
        q, tk.astype(q.dtype), tv.astype(q.dtype), scale, return_lse=True
    )
    merged = _lse_merge(kq.kvarn_rotate(body), lse_b, tail, lse_t)
    return merged.astype(q.dtype)


def _decode_fa_pool_single(q, cache, scale):
    import mlx_kquant as kq

    _, hq, qL, d = q.shape
    kvh = cache.stage_k.shape[1]
    gqa = hq // kvh
    n = cache.visible
    n_body, t = _legs(n, cache.tail_len, qL)
    if n_body == 0:
        tk, tv = cache.tail_slices(t)
        tk, tv = tk.astype(q.dtype), tv.astype(q.dtype)
        g = gqa // _fa_chunks(gqa, qL, _fa_row_cap(d))
        rows = g * qL
        q5 = q.reshape(1, kvh, gqa, qL, d)
        outs = [
            kq.sdpa_fa_verify(
                mx.contiguous(q5[:, :, g0 : g0 + g]).reshape(1, kvh, rows, d),
                tk,
                tv,
                scale,
                qL,
            )
            for g0 in range(0, gqa, g)
        ]
        if len(outs) == 1:
            return outs[0].reshape(1, hq, qL, d)
        return mx.concatenate(
            [o.reshape(1, kvh, g, qL, d) for o in outs], axis=2
        ).reshape(1, hq, qL, d)
    ref, max_kv_len = cache.pool.make_sdpa_pool_ref(
        [cache.lease],
        cache.layer_idx,
        [n],
        allow_kvarn_sink_cap=cache.sink_cap,
    )
    chunks = _fa_chunks(gqa, qL, _fa_row_cap(d))
    g = gqa // chunks
    rows = g * qL
    qf_rot = mx.contiguous(
        kq.kvarn_rotate(q).reshape(1, kvh * chunks, rows, d)
    )
    if t == 0:
        body = kq.sdpa_fa_verify_kvarn_pool(
            qf_rot,
            ref,
            cache.stage_k,
            cache.stage_v,
            scale,
            qL,
            cache.k_bits,
            cache.v_bits,
            max_kv_len=max(1, max_kv_len),
        )
        return kq.kvarn_rotate(body.reshape(1, hq, qL, d))
    body, lse_b = kq.sdpa_fa_verify_kvarn_pool(
        qf_rot,
        ref,
        cache.stage_k,
        cache.stage_v,
        scale,
        qL,
        cache.k_bits,
        cache.v_bits,
        tail_rows=t,
        full_visibility=True,
        max_kv_len=max(1, max_kv_len),
        return_lse=True,
    )
    tk, tv = cache.tail_slices(t)
    tk, tv = tk.astype(q.dtype), tv.astype(q.dtype)
    q5 = q.reshape(1, kvh, gqa, qL, d)
    tail_outs, lse_outs = [], []
    for g0 in range(0, gqa, g):
        qf = mx.contiguous(q5[:, :, g0 : g0 + g]).reshape(1, kvh, rows, d)
        to, lt = kq.sdpa_fa_verify(qf, tk, tv, scale, qL, return_lse=True)
        tail_outs.append(to.reshape(1, kvh, g, qL, d))
        lse_outs.append(lt.reshape(1, kvh, g, qL))
    tail_full = (
        tail_outs[0].reshape(1, hq, qL, d)
        if len(tail_outs) == 1
        else mx.concatenate(tail_outs, axis=2).reshape(1, hq, qL, d)
    )
    lse_t = (
        lse_outs[0].reshape(1, hq, qL)
        if len(lse_outs) == 1
        else mx.concatenate(lse_outs, axis=2).reshape(1, hq, qL)
    )
    merged = _lse_merge(
        kq.kvarn_rotate(body.reshape(1, hq, qL, d)),
        lse_b.reshape(1, hq, qL),
        tail_full,
        lse_t,
    )
    return merged.astype(q.dtype)


def _decode_vector_pool_single(q, cache, scale):
    kvh = cache.stage_k.shape[1]
    n_chunks = _vector_chunks(
        q.shape[1] // kvh,
        q.shape[2],
        q.shape[-1],
        cache=cache,
        is_pool=True,
        dtype=q.dtype,
    )
    if n_chunks is None:
        return _prefill(q, cache, scale, "causal")
    if n_chunks == 1:
        return _decode_vector_pool_single_one(q, cache, scale)
    outs = [
        _decode_vector_pool_single_one(qc, cache, scale)
        for qc in _split_heads(q, kvh, n_chunks)
    ]
    return _join_heads(outs, kvh, q.shape[1])


def _decode_vector_pool_single_one(q, cache, scale):
    import mlx_kquant as kq

    n = cache.visible
    n_body, t = _legs(n, cache.tail_len, q.shape[2])
    if n_body == 0:
        tk, tv = cache.tail_slices(t)
        return kq.sdpa_decode_gqa(q, tk.astype(q.dtype), tv.astype(q.dtype), scale)
    ref, max_kv_len = cache.pool.make_sdpa_pool_ref(
        [cache.lease],
        cache.layer_idx,
        [n],
        allow_kvarn_sink_cap=cache.sink_cap,
    )
    q_rot = kq.kvarn_rotate(q)
    if t == 0:
        return kq.kvarn_rotate(
            kq.sdpa_decode_gqa_kvarn_pool(
                q_rot,
                ref,
                cache.stage_k,
                cache.stage_v,
                scale,
                cache.k_bits,
                cache.v_bits,
                max_kv_len=max(1, max_kv_len),
            )
        )
    body, lse_b = kq.sdpa_decode_gqa_kvarn_pool(
        q_rot,
        ref,
        cache.stage_k,
        cache.stage_v,
        scale,
        cache.k_bits,
        cache.v_bits,
        tail_rows=t,
        full_visibility=True,
        max_kv_len=max(1, max_kv_len),
        return_lse=True,
    )
    tk, tv = cache.tail_slices(t)
    tail, lse_t = kq.sdpa_decode_gqa(
        q, tk.astype(q.dtype), tv.astype(q.dtype), scale, return_lse=True
    )
    merged = _lse_merge(kq.kvarn_rotate(body), lse_b, tail, lse_t)
    return merged.astype(q.dtype)


def _decode_fa(q, cache, scale):
    """Verify width on the FA kernels over the kv-major GQA fold: the body
    reads records through sdpa_fa_verify_kvarn (clamp lifted at a tail
    boundary), the tail runs sdpa_fa_verify over the fp16 rows with exact
    offset causality, and the two merge through their LSEs. A fold wider
    than the tile splits the GQA group; every chunk re-sweeps the keys."""
    import mlx_kquant as kq

    _, hq, qL, d = q.shape
    kvh = cache.stage_k.shape[1]
    gqa = hq // kvh
    n = cache.visible
    n_body, t = _legs(n, cache.tail_len, qL)
    g = gqa // _fa_chunks(gqa, qL, _fa_row_cap(d))
    rows = g * qL
    q5 = q.reshape(1, kvh, gqa, qL, d)
    q_rot5 = kq.kvarn_rotate(q).reshape(1, kvh, gqa, qL, d) if n_body else None
    if t:
        tk, tv = cache.tail_slices(t)
        tk, tv = tk.astype(q.dtype), tv.astype(q.dtype)
    outs = []
    for g0 in range(0, gqa, g):
        qf = mx.contiguous(q5[:, :, g0 : g0 + g]).reshape(1, kvh, rows, d)
        if n_body == 0:
            outs.append(kq.sdpa_fa_verify(qf, tk, tv, scale, qL))
            continue
        qf_rot = mx.contiguous(q_rot5[:, :, g0 : g0 + g]).reshape(1, kvh, rows, d)
        body_args = (
            qf_rot,
            cache.codes_k,
            cache.axes_k,
            cache.codes_v,
            cache.axes_v,
            cache.stage_k,
            cache.stage_v,
            n,
            scale,
            cache.k_bits,
            cache.v_bits,
            qL,
        )
        if t == 0:
            outs.append(kq.kvarn_rotate(kq.sdpa_fa_verify_kvarn(*body_args)))
            continue
        body, lse_b = kq.sdpa_fa_verify_kvarn(
            *body_args, n_attend=n_body, full_visibility=True, return_lse=True
        )
        tail, lse_t = kq.sdpa_fa_verify(qf, tk, tv, scale, qL, return_lse=True)
        merged = _lse_merge(kq.kvarn_rotate(body), lse_b, tail, lse_t)
        outs.append(merged.astype(q.dtype))
    if len(outs) == 1:
        return outs[0].reshape(1, hq, qL, d)
    out = mx.concatenate([o.reshape(1, kvh, g, qL, d) for o in outs], axis=2)
    return out.reshape(1, hq, qL, d)


def _decode_vector(q, cache, scale):
    kvh = cache.stage_k.shape[1]
    n = _vector_chunks(
        q.shape[1] // kvh, q.shape[2], q.shape[-1], cache=cache, dtype=q.dtype
    )
    if n is None:
        return _prefill(q, cache, scale, "causal")
    if n == 1:
        return _decode_vector_one(q, cache, scale)
    outs = [_decode_vector_one(qc, cache, scale) for qc in _split_heads(q, kvh, n)]
    return _join_heads(outs, kvh, q.shape[1])


def _decode_vector_one(q, cache, scale):
    import mlx_kquant as kq

    n = cache.visible
    n_body, t = _legs(n, cache.tail_len, q.shape[2])
    if n_body == 0:
        tk, tv = cache.tail_slices(t)
        return kq.sdpa_decode_gqa(q, tk.astype(q.dtype), tv.astype(q.dtype), scale)
    q_rot = kq.kvarn_rotate(q)
    body_args = (
        q_rot,
        cache.codes_k,
        cache.axes_k,
        cache.codes_v,
        cache.axes_v,
        cache.stage_k,
        cache.stage_v,
        n,
        scale,
        cache.k_bits,
        cache.v_bits,
    )
    if t == 0:
        return kq.kvarn_rotate(kq.sdpa_decode_gqa_kvarn(*body_args))
    body, lse_b = kq.sdpa_decode_gqa_kvarn(
        *body_args, n_attend=n_body, full_visibility=True, return_lse=True
    )
    tk, tv = cache.tail_slices(t)
    tail, lse_t = kq.sdpa_decode_gqa(
        q, tk.astype(q.dtype), tv.astype(q.dtype), scale, return_lse=True
    )
    merged = _lse_merge(kq.kvarn_rotate(body), lse_b, tail, lse_t)
    return merged.astype(q.dtype)


def _decode_batch(q, cache, scale, starts, ends):
    if getattr(cache, "is_paged_kvarn", False) and not getattr(
        cache, "_dense_fallback", False
    ):
        return _decode_batch_pool(q, cache, scale, starts, ends)
    kvh = cache.stage_k.shape[1]
    n = _vector_chunks(
        q.shape[1] // kvh,
        q.shape[2],
        q.shape[-1],
        cache=cache,
        dtype=q.dtype,
        is_batch=True,
    )
    if n is None:
        return _prefill(q, cache, scale, _ragged_mask(starts, ends, cache._pos, q.shape[2]))
    if n == 1:
        return _decode_batch_one(q, cache, scale, starts, ends)
    outs = [
        _decode_batch_one(qc, cache, scale, starts, ends)
        for qc in _split_heads(q, kvh, n)
    ]
    return _join_heads(outs, kvh, q.shape[1])


def _decode_batch_pool(q, cache, scale, starts, ends):
    kvh = cache.stage_k.shape[1]
    n = _vector_chunks(
        q.shape[1] // kvh,
        q.shape[2],
        q.shape[-1],
        cache=cache,
        is_pool=getattr(cache, "n_sealed", 0) > 0,
        dtype=q.dtype,
        is_batch=True,
    )
    if n is None:
        return _prefill(q, cache, scale, _ragged_mask(starts, ends, cache._pos, q.shape[2]))
    if n == 1:
        return _decode_batch_pool_one(q, cache, scale, starts, ends)
    outs = [
        _decode_batch_pool_one(qc, cache, scale, starts, ends)
        for qc in _split_heads(q, kvh, n)
    ]
    return _join_heads(outs, kvh, q.shape[1])


def _decode_batch_pool_one(q, cache, scale, starts, ends):
    """Batched decode/verify over ``PagedBatchKVarNKVCache`` via
    ``kq.sdpa_decode_gqa_kvarn_pool`` + fp16 tail LSE merge."""
    import mlx_kquant as kq

    own = starts is cache.starts_mx and ends is cache.ends_mx
    if cache.tail_cap > 0 and own and all(
        e - cache.tail_cap <= s for s, e in zip(cache.starts, cache.ends)
    ):
        tail_k = cache.tail_k.astype(q.dtype)
        tail_v = cache.tail_v.astype(q.dtype)
        return kq.sdpa_decode_gqa(
            q,
            tail_k,
            tail_v,
            scale,
            starts=cache.tail_leg_starts_mx,
            ends=cache.tail_ends_mx,
        )
    if cache.n_sealed == 0:
        # No row has sealed any record group yet; stage_k/stage_v hold every key.
        q_rot = kq.kvarn_rotate(q)
        sk = cache.stage_k.astype(q.dtype)
        sv = cache.stage_v.astype(q.dtype)
        if cache.tail_cap == 0:
            return kq.kvarn_rotate(
                kq.sdpa_decode_gqa(q_rot, sk, sv, scale, starts=starts, ends=ends)
            )
        return _prefill(q, cache, scale, _ragged_mask(starts, ends, cache._pos, q.shape[2]))

    if not _kvarn_pool_decode_available():
        return _prefill(q, cache, scale, _ragged_mask(starts, ends, cache._pos, q.shape[2]))

    ref, max_kv_len = cache.pool.make_sdpa_pool_ref(
        cache.leases,
        cache.layer_idx,
        cache.ends,
        allow_kvarn_sink_cap=cache.sink_cap,
    )
    q_rot = kq.kvarn_rotate(q)
    if cache.tail_cap == 0:
        return kq.kvarn_rotate(
            kq.sdpa_decode_gqa_kvarn_pool(
                q_rot,
                ref,
                cache.stage_k,
                cache.stage_v,
                scale,
                cache.k_bits,
                cache.v_bits,
                starts=starts,
                ends=ends,
                max_kv_len=max(1, max_kv_len),
            )
        )
    if own:
        tail_starts = cache.tail_leg_starts_mx
    else:
        tail_starts = cache.tail_ends_mx - mx.minimum(
            mx.maximum(ends - starts, 0), cache.tail_cap
        ).astype(mx.int32)
    tail_k = cache.tail_k.astype(q.dtype)
    tail_v = cache.tail_v.astype(q.dtype)
    body, lse_b = kq.sdpa_decode_gqa_kvarn_pool(
        q_rot,
        ref,
        cache.stage_k,
        cache.stage_v,
        scale,
        cache.k_bits,
        cache.v_bits,
        starts=starts,
        ends=ends,
        tail_rows=cache.tail_cap,
        full_visibility=cache.tail_cap >= q.shape[2],
        max_kv_len=max(1, max_kv_len),
        return_lse=True,
    )
    tail, lse_t = kq.sdpa_decode_gqa(
        q,
        tail_k,
        tail_v,
        scale,
        starts=tail_starts,
        ends=cache.tail_ends_mx,
        return_lse=True,
    )
    merged = _lse_merge(kq.kvarn_rotate(body), lse_b, tail, lse_t)
    return merged.astype(q.dtype)


def _decode_batch_one(q, cache, scale, starts, ends):
    """Batched decode and verify (qL 1 to KVARN_BATCH_QL) with a geometry
    per row. The body leg walks each row's records from its start to
    tail_cap short of its end, every query seeing every body key; the tail
    leg walks each row's last min(ends - starts, tail_cap) tail rows with
    the causal clamp at the row's end; the two merge through their LSEs.
    A row admitted deep into an older batch, or one still shorter than
    the tail, has an empty body: the kernel writes an empty partial that
    carries no weight in the merge. Without a tail the body leg runs
    alone under the per-row causal clamp."""
    import mlx_kquant as kq

    q_rot = kq.kvarn_rotate(q)
    body_args = (
        q_rot,
        cache.codes_k,
        cache.axes_k,
        cache.codes_v,
        cache.axes_v,
        cache.stage_k,
        cache.stage_v,
        cache._pos,
        scale,
        cache.k_bits,
        cache.v_bits,
    )
    if cache.tail_cap == 0:
        return kq.kvarn_rotate(
            kq.sdpa_decode_gqa_kvarn(*body_args, starts=starts, ends=ends)
        )
    own = starts is cache.starts_mx and ends is cache.ends_mx
    if own:
        tail_starts = cache.tail_leg_starts_mx
    else:
        tail_starts = cache.tail_ends_mx - mx.minimum(
            mx.maximum(ends - starts, 0), cache.tail_cap
        ).astype(mx.int32)
    tail_k = cache.tail_k.astype(q.dtype)
    tail_v = cache.tail_v.astype(q.dtype)
    if own and all(
        e - cache.tail_cap <= s for s, e in zip(cache.starts, cache.ends)
    ):
        # Every row sits inside its tail window: no records to read.
        return kq.sdpa_decode_gqa(
            q, tail_k, tail_v, scale, starts=tail_starts, ends=cache.tail_ends_mx
        )
    # With at least qL tail rows every body key precedes every query's
    # causal position; a shorter tail keeps the per-row clamp on the body.
    body, lse_b = kq.sdpa_decode_gqa_kvarn(
        *body_args,
        starts=starts,
        ends=ends,
        tail_rows=cache.tail_cap,
        full_visibility=cache.tail_cap >= q.shape[2],
        return_lse=True,
    )
    tail, lse_t = kq.sdpa_decode_gqa(
        q,
        tail_k,
        tail_v,
        scale,
        starts=tail_starts,
        ends=cache.tail_ends_mx,
        return_lse=True,
    )
    merged = _lse_merge(kq.kvarn_rotate(body), lse_b, tail, lse_t)
    return merged.astype(q.dtype)


def _prefill(q, cache, scale, mask):
    import mlx_kquant as kq

    k, v = cache.materialize(dtype=q.dtype)
    out = mx.fast.scaled_dot_product_attention(
        kq.kvarn_rotate(q), k, v, scale=scale, mask=mask
    )
    return kq.kvarn_rotate(out)


def _ragged_mask(starts, ends, n, qL):
    """Per-row causal bool mask [B, 1, qL, n] over the physical geometry,
    for the materialize fallback: key p is visible to query i of row b
    when starts[b] <= p <= ends[b] - qL + i."""
    t = mx.arange(n, dtype=mx.int32)[None, None, :]
    last = (ends[:, None, None] - qL) + mx.arange(qL, dtype=mx.int32)[None, :, None]
    return ((t >= starts[:, None, None]) & (t <= last))[:, None]


_materialize_noted: set = set()


def _note_materialize(qL: int, cache) -> None:
    """One log line per reason a batched call left the kernel route."""
    if not _route_enabled():
        why = "GMLX_KVARN_SDPA=0"
    elif not kvarn_row_ends_ok():
        why = "mlx-kquant has no per-row ends (0.4.9 or later)"
    elif qL > KVARN_BATCH_QL:
        why = f"{qL} queries (the kernels take up to {KVARN_BATCH_QL})"
    else:
        why = "head geometry outside the fused route"
    if why in _materialize_noted:
        return
    _materialize_noted.add(why)
    _log.info(
        "[kvarn] batched attention over %d rows materializes: %s",
        cache.stage_k.shape[0],
        why,
    )


def kvarn_attention(q, cache, scale, mask, sinks=None, starts=None, ends=None):
    """Attention over a kvarn cache. A batch cache carries its own
    geometry (per-row physical starts and ends as int32 vectors);
    ``starts``/``ends`` may pass those same vectors explicitly, and the
    mask is never consulted for it: the stack's shared mask describes the
    fp16 layers' right-justified shadow, which the physical rows do not
    share. Decode and verify at up to KVARN_BATCH_QL queries run fused;
    anything wider, and the kill switch, materialize under a per-row
    mask."""
    if sinks is not None:
        raise RuntimeError(
            "[kvarn] attention sinks reached the kvarn route; this arch "
            "should have been declined at cache build time."
        )
    if getattr(cache, "_dense_fallback", False) and getattr(cache, "_dense", None) is not None:
        if starts is not None and starts is getattr(cache, "starts_mx", None):
            starts = cache._dense.starts_mx
        if ends is not None and ends is getattr(cache, "ends_mx", None):
            ends = cache._dense.ends_mx
        cache = cache._dense
    if isinstance(cache, BatchKVarNKVCache):
        qL = q.shape[2]
        if starts is None:
            starts = cache.starts_mx
        if ends is None:
            ends = cache.ends_mx
        if (
            1 <= qL <= KVARN_BATCH_QL
            and q.shape[0] == cache.stage_k.shape[0]
            and kvarn_row_ends_ok()
            and _fused_ok(q, cache, is_batch=True)
        ):
            return _decode_batch(q, cache, float(scale), starts, ends)
        _note_materialize(qL, cache)
        return _prefill(
            q, cache, float(scale), _ragged_mask(starts, ends, cache._pos, qL)
        )
    plain_mask = mask is None or (isinstance(mask, str) and mask == "causal")
    if (
        1 <= q.shape[2] <= 8
        and plain_mask
        and q.shape[0] == 1
        and _fused_ok(q, cache)
    ):
        return _decode(q, cache, float(scale))
    return _prefill(q, cache, float(scale), mask)
