# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""mlx-kquant route for the HY4 DSA indexer key selection.

The ops path materializes the [B, 32, L, S] per-head score tensor before
the head reduction: 2.1 GB at a 4096-token chunk against 4096 keys, on a
model that is already streaming its experts through what memory is left.
``kq.dsa_indexer_scores`` reduces the heads inside a steel GEMM and emits
[B, 1, L, S]; ``kq.dsa_topk_indices`` runs a radix select over it. A chunk
off the kernels' 64-row tile, such as a prompt's tail or a chunk after a
prefix-cache hit, is padded to it rather than sent to the ops path.

The selected set is not identical to ``argpartition``'s. Both admit ties at
the threshold in scan order, and the kernel reduces the heads at the score
dtype where the ops path promotes to the fp32 head weights, so the two can
part on keys that sit on the boundary. ``GMLX_HY4_IDX_KERNEL=0`` restores
the ops path.
"""

import os

import mlx.core as mx

try:
    import mlx_kquant as _kq

    _HAVE = hasattr(_kq, "dsa_indexer_scores") and hasattr(
        _kq, "dsa_topk_indices")
except ImportError:  # pragma: no cover - kq is a hard dependency
    _kq = None
    _HAVE = False

# dsa_topk_indices carries a radix select for these widths only.
_TOPK = (512, 2048)
_HEADS = (32, 64)
_TILE = 64
# Query rows the decode-width score kernel takes: a decode step or a verify
# block. It reads any key count, so the key tile applies to chunks alone.
_DECODE_MAX_L = 8


def _enabled() -> bool:
    return os.environ.get("GMLX_HY4_IDX_KERNEL", "1") != "0"


def chunk_route(n_heads, head_dim, topk) -> bool:
    """Whether ``select`` takes a chunk of an indexer of these widths on
    this device, where no per-head score tensor exists."""
    return bool(_HAVE and _enabled() and mx.default_device() == mx.gpu
                and topk in _TOPK and n_heads in _HEADS and head_dim == 128)


def select(q, k, weights, topk, offset, mask):
    """Top-``topk`` key indices per query row, or None to use the ops path.

    ``q`` [B, H, L, 128], ``k`` [B, 1, S, 128], ``weights`` [B, L, H].
    ``mask`` is HY4's plain causal array; the kernels rebuild it from
    ``offset``, so a mask of any other shape declines the route.

    A decode batch passes each row's offset as an array and a [B, 1, L, S]
    mask. Its rows sit left-padded in one key buffer, every row's queries
    in the last L columns, so the kernels take that column as the offset
    and the mask then hides each row's padding.
    """
    B, H, L, hd = q.shape
    S = k.shape[2]
    if (not chunk_route(H, hd, topk)
            or q.dtype not in (mx.float16, mx.bfloat16) or S < topk):
        return None
    if mask is not None and mask.shape[-2:] != (L, S):
        return None
    rows = not isinstance(offset, int)
    if rows:
        if mask is None:
            return None
        offset = S - L

    def hide(scores, mask):
        if not rows:
            return scores
        return mx.where(mask, scores, mx.finfo(scores.dtype).min)

    w = weights.astype(q.dtype)
    is_view = hasattr(k, "materialize")
    if L == 1 or (L <= _DECODE_MAX_L and mask is not None):
        if is_view:
            c = k.cache
            if (
                not rows
                and hasattr(_kq, "dsa_indexer_score_decode_pool")
                and getattr(c, "is_paged", False)
                and not getattr(c, "is_paged_batch", False)
                and not getattr(c, "_dense_fallback", False)
                and c.lease.admitted
                and (streams_c := c.pool.layer_streams(c.layer_idx)) is not None
                and len(streams_c) >= 1
                and streams_c[0].dtype in (mx.float16, mx.bfloat16)
                and streams_c[0].dtype == q.dtype
            ):
                ref, max_kv = c.pool.make_sdpa_pool_ref(
                    [c.lease], c.layer_idx, [S], stream_indices=(0,)
                )
                scores = _kq.dsa_indexer_score_decode_pool(
                    q, ref, w, offset, 1, stream_idx=0, max_kv_len=max_kv
                )
                return mx.stop_gradient(
                    _kq.dsa_topk_indices(hide(scores, mask), topk)
                )
            k = k.materialize()
        scores = _kq.dsa_indexer_score_decode(
            q, k.reshape(B, S, hd), w, offset, 1)
        return mx.stop_gradient(
            _kq.dsa_topk_indices(hide(scores, mask), topk))

    if is_view:
        k = k.materialize()
    if S != offset + L:
        return None
    # The kernels take tile multiples, and the top-k scans row r to its
    # causal prefix K - L + r + 1. Zero rows in front of the queries and
    # behind both the queries and the keys keep K - L at the offset less
    # the front rows, so a real row's prefix still ends at its own key and
    # no padded key is ever scanned. The padded rows are sliced off.
    front = offset % _TILE
    back = -S % _TILE
    if front or back:
        q = mx.pad(q, [(0, 0), (0, 0), (front, back), (0, 0)])
        w = mx.pad(w, [(0, 0), (front, back), (0, 0)])
        k = mx.pad(k, [(0, 0), (0, 0), (0, back), (0, 0)])
    scores = _kq.dsa_indexer_scores(
        q, k, w, True, causal_q_offset=offset - front)
    if rows and (front or back):
        mask = mx.pad(mask, [(0, 0), (0, 0), (front, back), (0, back)])
    sel = mx.stop_gradient(_kq.dsa_topk_indices(
        hide(scores, mask), topk, causal_valid_prefix=True))
    if front or back:
        sel = sel[:, :, front:front + L]
    return sel
