# SPDX-License-Identifier: Apache-2.0
"""DS4PoolingCache + DS4BatchPoolingCache for DeepSeek V4 (vendored).

Copied 1:1 from mlx-lm PR 1192
https://github.com/Blaizzy/mlx-lm/blob/5c10538136b9038b9626c134612b08afc18d697a/mlx_lm/models/cache.py
(lines 903-1447), by way of omlx's ``patches/deepseek_v4/cache_extras.py``
port, where the classes are PoolingCache and BatchPoolingCache. They carry
the DS4 prefix because gmlx.cache.kv_cache holds mlx-vlm's own PoolingCache
under that name. ``deepseek_v4_model.ensure_registered()`` injects both
classes into the cache module namespaces so cache-type resolution by name
keeps working.

Delete this file once installed mlx-lm ships PoolingCache natively.

The one-update undo log (``trim(n)``, n <= 2, after verify writes that may
complete pool windows) is what makes MTP draft rejection correct - see
gmlx/models/deepseek_v4/mtp.py. The rotating cache classes in
gmlx.cache.kv_cache carry the matching undo log (port of omlx
patches/mlx_lm_mtp/cache_rollback.py, extended to 3-wide verifies for S=3
rounds).
"""
from typing import List

import mlx.core as mx

from gmlx.cache.kv_cache import MTP_UNDO_WIDTH, _BaseCache


class PackedPool:
    """Pool rows at rest in the mlx-kquant latent_fp4_pack form: codes
    [B, P, D / 2] and scales [B, P, D / 16], both uint8. Rows on the V4.1
    latent QAT grid pack exactly. The sparse attention kernels read this
    form directly; ``rows()`` unpacks it for everything else."""

    __slots__ = ("codes", "scales", "dtype")

    def __init__(self, codes, scales, dtype=mx.float16):
        self.codes = codes
        self.scales = scales
        self.dtype = dtype

    @property
    def shape(self):
        B, P, C = self.codes.shape
        return (B, P, C * 2)

    @property
    def nbytes(self):
        return self.codes.nbytes + self.scales.nbytes

    def rows(self):
        import mlx_kquant as kq

        return kq.latent_fp4_unpack(self.codes, self.scales, self.dtype)


def pool_rows(pooled):
    """``pooled`` as an array: a PackedPool unpacks, anything else passes."""
    return pooled.rows() if isinstance(pooled, PackedPool) else pooled


def pool_arrays(pooled):
    """The arrays behind ``pooled`` (for mx.eval): a PackedPool's pair,
    anything else as is."""
    if isinstance(pooled, PackedPool):
        return (pooled.codes, pooled.scales)
    return pooled


def dense_pool_keys(cache, pooled):
    """The keys a kernel that needs dense batch rows reads for ``pooled``.

    A batch pool narrowed after a row left is the first columns of its
    buffer, and a kernel that steps batches by the pool's width copies
    such a slice whole on every call. For a batch of two or more rows this
    returns the dense buffer when it is wider than ``pooled``; the caller
    scores it and slices the scores back to ``pooled``'s width. Anything
    else returns ``pooled``."""
    buf = getattr(cache, "buffer", None)
    if (buf is None or not isinstance(pooled, mx.array) or pooled.ndim != 3
            or pooled.shape[0] < 2 or buf.shape[0] != pooled.shape[0]
            or buf.shape[1] <= pooled.shape[1]):
        return pooled
    return buf


class DS4PoolingCache(_BaseCache):
    """Cache for pooled (compressed) KV tokens with a remainder buffer.

    Stores two things:
      1. A growing pool of compressed tokens (step-allocated).
      2. A small remainder buffer of tokens not yet forming a full window.
    """

    POOL_STEP = 1024  # rows per capacity growth of the pooled buffer

    # Eligible for --kv-bits pooled-row storage. The indexer pool opts out at
    # construction: its rows are read in full every step by the indexer score
    # kernel, so at-rest packing buys no resident-memory headroom worth the
    # per-step dequant traffic (see task #38).
    quantizable = True
    fixed_quant: tuple[int, int] | None = None
    _batch_prefill = False

    def __init__(self, ratio: int, lookback: bool = True, *,
                 batch_prefill: bool = False):
        self.ratio = ratio
        self._batch_prefill = bool(batch_prefill)
        # Ratio-4 overlap linkage (the ds4 compressor's cross-window shift).
        # Disjoint-window ratio-4 consumers (glm5_next's pooled indexer)
        # construct with lookback=False: no predecessor window is prepended,
        # completed windows return exactly as accumulated, and the
        # _prev_kv/_prev_gate retention is skipped.
        self.lookback = bool(lookback) and ratio == 4

        self.buf_kv = None
        self.buf_gate = None
        self.remainder = 0

        # Affine-quantized at-rest storage for pooled rows (--kv-bits): the
        # fp16 _pbuf is replaced by packed/scales/biases triples with the
        # same step-allocated watermark discipline. Rows are quantized once
        # on append; fetches dequantize (full pool for prefill/compressed
        # reads, gathered top-k rows for sparse decode). Trim/undo move
        # watermarks only, so they are storage-agnostic.
        self._qbits = None
        self._qgroup = 64

        # FP4 at-rest storage (pack_fp4): _pbuf holds a (codes, scales)
        # pair in the latent_fp4_pack form and ``pooled`` returns a
        # PackedPool the sparse kernels read as is. Exact for rows on the
        # V4.1 latent QAT grid, so the fetch never dequantizes.
        self._fp4 = False
        self._fp4_dtype = mx.float16

        # Pooled rows live in a step-allocated buffer with a valid-length
        # watermark: appends write in place (donation keeps them O(rows
        # appended)), so window completions stop paying a full-pool copy
        # (the old per-completion concatenate was ~19 MB x 21 layers every
        # 4th token at 64k context). Rollback/replay become watermark
        # moves; rows above the watermark stay intact until overwritten.
        self._pbuf = None
        self._plen = 0
        self._undo = None
        # Rows of the undo's update still applied: a trim moves it down and
        # keeps the undo, so a second trim on the same update replays the
        # pre-update state to a shorter prefix.
        self._undo_rows = 0

        # Cross-call linkage for the ratio-4 overlap compressor: the raw
        # kv/gate projections of the last COMPLETED window. accumulate_windows
        # prepends them to the ready windows so the compressor's cross-window
        # shift links each call's first window to its true predecessor (the
        # ds4.c reference carries the same rows in persistent state); the
        # compressor drops the prepended window's recomputed pooled row.
        self._prev_kv = None
        self._prev_gate = None

    def _lookback_rows(self, B, D1, D2, dt_kv, dt_gate):
        if self._prev_kv is not None:
            return self._prev_kv, self._prev_gate
        # No predecessor yet: zero kv with -inf gate reproduces the
        # compressor's first-window masking of the shifted a-half lanes.
        return (
            mx.zeros((B, self.ratio, D1), dtype=dt_kv),
            mx.full((B, self.ratio, D2), -mx.inf, dtype=dt_gate),
        )

    def quantize_storage(self, group_size: int = 64, bits: int = 8):
        """Arm packed at-rest storage. Free on a fresh cache; with pooled
        rows already landed (serve's conversion-at-start hook) the existing
        rows are packed in place. Idempotent once armed; an FP4 pool is
        already smaller and exact, so it stays as it is."""
        if self._qbits is not None or self._fp4:
            return
        if self.fixed_quant is not None:
            group_size, bits = self.fixed_quant
        self._qgroup = int(group_size)
        self._qbits = int(bits)
        if self._plen > 0:
            rows = self._pbuf[:, : self._plen]
            if rows.shape[-1] % self._qgroup != 0 or rows.shape[-1] < 32:
                self._qbits = None  # incompatible width; stay fp16
                return
            self._pbuf = None
            self._plen = 0
            self._undo = None  # replay assumes one storage mode per round
            self.append_pooled(rows)
        else:
            self._pbuf = None

    def pack_fp4(self, dtype=mx.float16):
        """Arm FP4 at-rest storage; rows already landed are repacked.
        ``dtype`` is what the rows unpack to. No-op under --kv-bits."""
        if self._fp4 or self._qbits is not None:
            return
        rows = self.pooled
        self._fp4 = True
        self._fp4_dtype = dtype
        self._pbuf = None
        self._plen = 0
        self._undo = None
        if rows is not None:
            self.append_pooled(rows)

    @property
    def is_quantized(self):
        return self._qbits is not None

    @property
    def is_packed(self):
        return self._fp4

    @property
    def stored_arrays(self):
        """The arrays the cache is stored in, for a graph dependency: the
        remainder buffers and the pooled buffer or its packed parts. None
        for one not allocated. Builds no graph node."""
        return (self.buf_kv, self.buf_gate, self._pbuf)

    @property
    def pooled_rows(self):
        """The pooled rows as an array whatever the storage mode."""
        return pool_rows(self.pooled)

    @property
    def pooled(self):
        if self._plen == 0:
            return None
        if self._fp4:
            codes, scales = self._pbuf
            P = self._plen
            if codes.shape[1] != P:
                codes, scales = codes[:, :P], scales[:, :P]
            return PackedPool(codes, scales, self._fp4_dtype)
        if self._qbits is not None:
            pk, sc, bi = self._pbuf
            B, P = pk.shape[0], self._plen
            # The reshape forces a contiguous copy. mlx < 0.32.2
            # dequantize corrupts strided biases operands (mlx #4381).
            return mx.dequantize(
                pk[:, :P].reshape(B * P, -1),
                sc[:, :P].reshape(B * P, -1),
                bi[:, :P].reshape(B * P, -1),
                group_size=self._qgroup,
                bits=self._qbits,
            ).reshape(B, P, -1)
        if self._pbuf.shape[1] == self._plen:
            return self._pbuf
        return self._pbuf[:, : self._plen]

    @pooled.setter
    def pooled(self, v):
        if v is None:
            self._pbuf = None
            self._plen = 0
        elif self._qbits is not None or self._fp4:
            self._pbuf = None
            self._plen = 0
            self.append_pooled(v)
        else:
            v = pool_rows(v)
            self._pbuf = v
            self._plen = v.shape[1]

    @property
    def offset(self):
        return self._plen

    def accumulate_windows(self, kv: mx.array, gate: mx.array, offset):
        B, L, D1 = kv.shape
        _, _, D2 = gate.shape

        if self.buf_kv is None:
            self.buf_kv = mx.zeros((B, self.ratio, D1), dtype=kv.dtype)
            self.buf_gate = mx.zeros((B, self.ratio, D2), dtype=gate.dtype)

        # One-update undo log for MTP draft rejection: trim() needs the
        # pre-update state plus this update's raw inputs to undo the last
        # token(s) when they completed a pool window. Only decode / MTP-verify
        # sized updates (L <= MTP_UNDO_WIDTH; block-total-B rounds verify
        # B-1+1 wide, the dspark drafter up to 6, and context copy rounds
        # are clamped to it) are ever trimmed; skipping the stash for
        # prompt chunks avoids pinning large prefill projections.
        # Buffer slices are taken before any mutation, so they reference the
        # pre-update array node. update_and_fetch extends the tuple with the
        # post-append pooled tensor so a confirmed-prefix replay that
        # re-completes a window can slice its pooled row back instead of
        # recompressing (the compressor inputs are gone).
        if L <= MTP_UNDO_WIDTH:
            self._undo = (
                self.buf_kv[:, : self.remainder] if self.remainder > 0 else None,
                self.buf_gate[:, : self.remainder] if self.remainder > 0 else None,
                self.remainder,
                self._plen,
                kv,
                gate,
                self._prev_kv,
                self._prev_gate,
            )
            self._undo_rows = L
        else:
            self._undo = None

        # Prompt mode
        if L > 1:
            total = L + self.remainder
            usable = (total // self.ratio) * self.ratio
            new_remainder = total % self.ratio

            if usable > 0:
                r_kv = mx.concatenate(
                    [
                        self.buf_kv[:, : self.remainder],
                        kv[:, : (usable - self.remainder)],
                    ],
                    axis=1,
                )
                r_gate = mx.concatenate(
                    [
                        self.buf_gate[:, : self.remainder],
                        gate[:, : (usable - self.remainder)],
                    ],
                    axis=1,
                )
                r_base = offset - self.remainder
                self.remainder = 0
            else:
                r_kv = mx.zeros((B, 0, D1), dtype=kv.dtype)
                r_gate = mx.zeros((B, 0, D2), dtype=gate.dtype)
                r_base = 0

            if new_remainder > 0:
                self.buf_kv[:, self.remainder : new_remainder] = kv[:, -new_remainder:]
                self.buf_gate[:, self.remainder : new_remainder] = gate[
                    :, -new_remainder:
                ]
            self.remainder = new_remainder

            if self.lookback and r_kv.shape[1] > 0:
                pv_kv, pv_gate = self._lookback_rows(
                    B, D1, D2, kv.dtype, gate.dtype)
                self._prev_kv = r_kv[:, -self.ratio :]
                self._prev_gate = r_gate[:, -self.ratio :]
                r_kv = mx.concatenate([pv_kv, r_kv], axis=1)
                r_gate = mx.concatenate([pv_gate, r_gate], axis=1)
                r_base = r_base - self.ratio

            return r_kv, r_gate, r_base

        # Decode mode
        else:
            self.buf_kv[:, self.remainder : self.remainder + 1] = kv
            self.buf_gate[:, self.remainder : self.remainder + 1] = gate
            self.remainder = (self.remainder + 1) % self.ratio

            if self.remainder == 0:
                r_kv = self.buf_kv
                r_gate = self.buf_gate
                r_base = offset - self.ratio + 1
                if self.lookback:
                    pv_kv, pv_gate = self._lookback_rows(
                        B, D1, D2, kv.dtype, gate.dtype)
                    # Derived nodes, not the buffer object: the next update's
                    # __setitem__ must not mutate the retained window.
                    self._prev_kv = mx.contiguous(self.buf_kv)
                    self._prev_gate = mx.contiguous(self.buf_gate)
                    r_kv = mx.concatenate([pv_kv, r_kv], axis=1)
                    r_gate = mx.concatenate([pv_gate, r_gate], axis=1)
                    r_base = r_base - self.ratio
            else:
                r_kv = mx.zeros((B, 0, D1), dtype=kv.dtype)
                r_gate = mx.zeros((B, 0, D2), dtype=gate.dtype)
                r_base = 0

            return r_kv, r_gate, r_base

    def update_and_fetch(self, px: mx.array):
        if px.shape[1] == 0:
            if self._plen == 0:
                return mx.zeros((px.shape[0], 0, px.shape[-1]), dtype=px.dtype)
            return self.pooled
        self.append_pooled(px)
        return self.pooled

    def append_pooled(self, px):
        """Append pooled rows without the dense fetch. Sparse decode uses
        this directly, then reads back only its top-k rows via
        gather_pooled -- under quantized storage a full-pool dequantize per
        step would otherwise erase the memory win's bandwidth side. Under
        FP4 storage ``px`` may already be a PackedPool."""
        if self._fp4:
            self._append_fp4(px)
            return
        px = pool_rows(px)
        B, n, D = px.shape
        need = self._plen + n
        if self._qbits is not None and self._pbuf is None and (
            D % self._qgroup != 0 or D < 32
        ):
            # Row width incompatible with mx.quantize (group >= 32, dividing
            # D). Disarm before anything lands; the pool stays fp16.
            import sys

            print(
                f"warning: pooled rows ({D}-wide) cannot pack at group size "
                f"{self._qgroup}; pool stays fp16",
                file=sys.stderr,
            )
            self._qbits = None
        if self._qbits is not None:
            pk, sc, bi = mx.quantize(
                px.reshape(B * n, D),
                group_size=self._qgroup,
                bits=self._qbits,
            )
            new = tuple(t.reshape(B, n, -1) for t in (pk, sc, bi))
            cap = 0 if self._pbuf is None else self._pbuf[0].shape[1]
            if need > cap:
                step = self.POOL_STEP
                grow = ((need - cap + step - 1) // step) * step
                # A grown pool keeps its scales' and biases' dtype; the
                # write casts the new rows to it.
                like = new if self._pbuf is None else self._pbuf
                pads = tuple(
                    mx.zeros((B, grow, t.shape[-1]), dtype=b.dtype)
                    for t, b in zip(new, like)
                )
                self._pbuf = (
                    pads
                    if self._pbuf is None
                    else tuple(
                        mx.concatenate([b, p], axis=1)
                        for b, p in zip(self._pbuf, pads)
                    )
                )
            for b, t in zip(self._pbuf, new):
                b[:, self._plen : need] = t
        else:
            cap = 0 if self._pbuf is None else self._pbuf.shape[1]
            if need > cap:
                step = self.POOL_STEP
                grow = ((need - cap + step - 1) // step) * step
                dt = px.dtype if self._pbuf is None else self._pbuf.dtype
                pad = mx.zeros((B, grow, D), dtype=dt)
                self._pbuf = (
                    pad if self._pbuf is None
                    else mx.concatenate([self._pbuf, pad], axis=1)
                )
            self._pbuf[:, self._plen : need] = px
        self._plen = need
        if self._undo is not None and len(self._undo) == 8:
            # Post-append watermark, for undo replays that re-complete a
            # window (see accumulate_windows): the appended rows stay in
            # the buffer through a rollback, so replay is a watermark move.
            self._undo = self._undo + (need,)

    def _append_fp4(self, px):
        if isinstance(px, PackedPool):
            codes, scales = px.codes, px.scales
        else:
            import mlx_kquant as kq

            if px.shape[-1] % 16:
                raise ValueError(
                    f"pooled rows ({px.shape[-1]}-wide) cannot pack to FP4 "
                    "groups of 16"
                )
            if self._plen == 0:
                # The first rows set what the pool unpacks to; a later
                # wider append must not widen every row's read.
                self._fp4_dtype = px.dtype
            codes, scales = kq.latent_fp4_pack(px)
        B, n, _ = codes.shape
        need = self._plen + n
        cap = 0 if self._pbuf is None else self._pbuf[0].shape[1]
        if need > cap:
            step = self.POOL_STEP
            grow = ((need - cap + step - 1) // step) * step
            pads = tuple(
                mx.zeros((B, grow, t.shape[-1]), dtype=mx.uint8)
                for t in (codes, scales)
            )
            self._pbuf = (
                pads
                if self._pbuf is None
                else tuple(
                    mx.concatenate([b, p], axis=1) for b, p in zip(self._pbuf, pads)
                )
            )
        for b, t in zip(self._pbuf, (codes, scales)):
            b[:, self._plen : need] = t
        self._plen = need
        if self._undo is not None and len(self._undo) == 8:
            self._undo = self._undo + (need,)

    def gather_pooled(self, topk: mx.array):
        """Dequantized gather of pooled rows by ``(B, L, K)`` indices,
        shaped ``(B, 1, L, K, D)`` to match _sparse_topk_gather."""
        B, L, K = topk.shape
        idx = topk.reshape(B, L * K)[..., None]
        if self._fp4:
            codes, scales = (
                mx.take_along_axis(
                    t[:, : self._plen],
                    mx.broadcast_to(idx, (B, L * K, t.shape[-1])),
                    axis=1,
                )
                for t in self._pbuf
            )
            rows = PackedPool(codes, scales, self._fp4_dtype).rows()
            return rows.reshape(B, L, K, -1)[:, None]
        pk, sc, bi = self._pbuf
        parts = [
            mx.take_along_axis(
                t[:, : self._plen],
                mx.broadcast_to(idx, (B, L * K, t.shape[-1])),
                axis=1,
            ).reshape(B * L * K, -1)
            for t in (pk, sc, bi)
        ]
        deq = mx.dequantize(
            parts[0],
            parts[1],
            parts[2],
            group_size=self._qgroup,
            bits=self._qbits,
        )
        return deq.reshape(B, L, K, -1)[:, None]

    def make_mask(self, L: int = 1, offset: int = 0):
        """Build a causal validity mask for pooled positions.

        Query at absolute position ``offset + j`` can attend to pooled
        window ``i`` iff ``i < (offset + j + 1) // ratio``: a window is
        visible once its LAST member is causally visible, the query's own
        just-completed window included (the llama.cpp PR-27754 kpool
        ``pool_visible`` predicate; the dsa_indexer_score_decode kernel
        bakes in the same form).

        Returns ``(N, P)`` bool mask, or ``None`` when every pooled position
        is visible to every query (common during decode).
        """
        if self._plen == 0 or L == 1:
            return None

        pool_idx = mx.arange(self._plen)
        query_idx = mx.arange(offset + 1, offset + L + 1)
        return pool_idx < query_idx[:, None] // self.ratio

    @property
    def state(self):
        buf_kv = self.buf_kv[:, : self.remainder] if self.remainder > 0 else None
        buf_gate = self.buf_gate[:, : self.remainder] if self.remainder > 0 else None
        return (buf_kv, buf_gate, self.pooled_rows, self._prev_kv, self._prev_gate)

    @state.setter
    def state(self, v):
        if len(v) == 5:
            buf_kv, buf_gate, pooled, prev_kv, prev_gate = v
        else:  # pre-lookback snapshot
            buf_kv, buf_gate, pooled = v
            prev_kv = prev_gate = None
        self.remainder = 0
        self.buf_kv = self.buf_gate = None
        self._prev_kv = prev_kv
        self._prev_gate = prev_gate
        if buf_kv is not None:
            self.accumulate_windows(buf_kv, buf_gate, 0)
        self.pooled = pooled
        self._undo = None

    @property
    def meta_state(self):
        # Bare ratio while lookback is on (the historical format, so
        # pre-flag snapshots stay readable); (ratio, lookback) otherwise;
        # a third entry names the FP4 unpack dtype when that storage is on.
        if self._fp4:
            return (self.ratio, self.lookback, str(self._fp4_dtype).split(".")[-1])
        return self.ratio if self.lookback else (self.ratio, self.lookback)

    @meta_state.setter
    def meta_state(self, v):
        if isinstance(v, (tuple, list)):
            self.ratio, lb = v[0], v[1]
            self.lookback = bool(lb) and self.ratio == 4
            if len(v) > 2 and not self._fp4:
                self.pack_fp4(getattr(mx, v[2]))
        else:
            self.ratio = v
            self.lookback = self.ratio == 4

    @classmethod
    def from_state(cls, state, meta_state):
        # APC clone path: the state setter needs ratio (buffer alloc), so
        # construct before restoring rather than relying on setter order.
        if isinstance(meta_state, (tuple, list)):
            c = cls(meta_state[0], lookback=meta_state[1])
            c.meta_state = meta_state
        else:
            c = cls(meta_state)
        c.state = state
        return c

    def is_trimmable(self):
        # Trim-by-1 contract (MTP draft rejection): possible while the last
        # token still sits in the remainder buffer, or via the one-update
        # undo log when it completed a pool window.
        if self._plen == 0 or self.remainder >= 1:
            return True
        return self._can_undo(1)

    def _can_trim(self, n):
        """n-aware trimmability probe (MTP rollback two-phase check)."""
        if self._plen == 0 or n <= self.remainder:
            return True
        return self._can_undo(n)

    def _can_undo(self, n):
        undo = self._undo
        if undo is None:
            return False
        k = self._undo_rows - n
        if k < 0:
            return False
        if undo[2] + k < self.ratio:
            # The replayed confirmed prefix stays inside the buffer.
            return True
        # The replay re-completes window(s); their pooled rows are sliced
        # back from the post-append pooled stash (present iff the original
        # update completed at least as many windows, which k < L implies).
        return len(undo) >= 9

    def trim(self, n):
        """Drop the last ``n`` rows. Within the update the undo log holds,
        a trim keeps the log: a later trim of the same update lands where
        one trim of the sum would (a counted round's rollback to the walk's
        count, then a stop's rollback to the rows delivered)."""
        if n <= self.remainder:
            self.remainder -= n
            # Rows of the open group only: the state is the update replayed
            # to a shorter prefix, so the log still undoes it.
            if self._undo is not None and n <= self._undo_rows:
                self._undo_rows -= n
            else:
                self._undo = None
            return n
        if not self._can_undo(n):
            return 0
        undo = self._undo
        buf_kv, buf_gate, rem_prev, plen_prev, kv, gate = undo[:6]
        prev_kv_s, prev_gate_s = undo[6], undo[7]
        k = self._undo_rows - n
        self._undo_rows = k
        total = rem_prev + k
        if total < self.ratio:
            self._plen = plen_prev
            self.remainder = rem_prev
            self._prev_kv = prev_kv_s
            self._prev_gate = prev_gate_s
            if buf_kv is not None:
                self.buf_kv[:, :rem_prev] = buf_kv
                self.buf_gate[:, :rem_prev] = buf_gate
            if k > 0:
                # Replay the confirmed prefix; it stays in the buffer, so no
                # window is recompressed. The replay logs itself: the
                # update's own log goes back.
                self.accumulate_windows(kv[:, :k], gate[:, :k], 0)
                self._undo, self._undo_rows = undo, k
            return n
        # The confirmed prefix re-completes w window(s). Their pooled rows
        # are exactly the first w rows the original update appended
        # (identical inputs) and still sit above the rolled-back watermark,
        # so replay is a watermark move; the remainder buffer is rebuilt
        # from the stashed raw inputs -- no recompression.
        w = total // self.ratio
        self._plen = plen_prev + w
        new_rem = total % self.ratio
        if rem_prev > 0:
            seq_kv = mx.concatenate([buf_kv, kv[:, :k]], axis=1)
            seq_gate = mx.concatenate([buf_gate, gate[:, :k]], axis=1)
        else:
            seq_kv, seq_gate = kv[:, :k], gate[:, :k]
        if self.lookback:
            # The lookback window is the LAST window the replay leaves
            # completed, not the one the undone update installed.
            self._prev_kv = seq_kv[:, (w - 1) * self.ratio : w * self.ratio]
            self._prev_gate = seq_gate[:, (w - 1) * self.ratio : w * self.ratio]
        if new_rem > 0:
            self.buf_kv[:, :new_rem] = seq_kv[:, -new_rem:]
            self.buf_gate[:, :new_rem] = seq_gate[:, -new_rem:]
        self.remainder = new_rem
        return n

    def size(self):
        return self._plen

    def empty(self):
        return self._plen == 0 and self.remainder == 0

    @property
    def nbytes(self):
        total = 0
        if self.buf_kv is not None:
            total += self.buf_kv.nbytes + self.buf_gate.nbytes
        if self._pbuf is not None:
            bufs = self._pbuf if isinstance(self._pbuf, tuple) else (self._pbuf,)
            total += sum(b.nbytes for b in bufs)
        return total

    def admit_bytes(self):
        """Accounting for the serve admission rate model: ``(per_token,
        depth, row_bytes)`` in raw tokens so pooled ratios and step slack
        price accurately without syncing arrays."""
        return _pool_admit_bytes(self, self._pbuf, self._plen, self.ratio)

    def to_batch(self, left_padding):
        if not self._batch_prefill:
            from gmlx.cache import refusals

            return refusals.refuse_batch(self, left_padding)
        bc = DS4BatchPoolingCache(
            self.ratio, left_padding, lookback=self.lookback
        )
        bc._quantizable = bool(self.quantizable)
        bc._fixed_quant = self.fixed_quant
        bc._member_quant = (
            (self._qgroup, self._qbits) if self._qbits is not None else None
        )
        bc._member_batch_prefill = self._batch_prefill
        if self._fp4:
            bc._fp4_dtype = self._fp4_dtype
        return bc

    @classmethod
    def merge(cls, caches):
        return DS4BatchPoolingCache.merge(caches)


class DS4BatchPoolingCache(_BaseCache):
    """Batched pooling cache with per-element variable-length tracking.

    ``pooled`` [B, P, D] is as wide as the longest row's pools. Its buffer
    grows in steps of ``grow_step`` pools (1: to the width, a copy of the
    whole buffer each time the longest row completes a pool past the
    buffer's columns). ``buffer`` is the dense buffer of which ``pooled``
    is the first P columns, for a reader that takes the columns past P as
    hidden. A rollback or a filter narrows ``pooled`` and keeps the
    buffer's columns."""

    grow_step = 1

    def __init__(self, ratio: int, left_padding: List[int],
                 lookback: bool = True):
        self.ratio = ratio
        self.lookback = bool(lookback) and ratio == 4

        lp = [int(p) for p in left_padding]
        if any(p < 0 for p in lp):
            raise ValueError("DS4BatchPoolingCache left_padding must be non-negative")

        batch_size = len(lp)
        self._left_padding = lp
        self._pad_left = list(lp)

        self.buf_kv = None
        self.buf_gate = None
        self.remainder = [0] * batch_size

        self.pooled = None
        self._pool_lengths = [0] * batch_size
        # Rows stay fp16 here; extract re-arms FP4 storage on the members.
        self._fp4_dtype = None
        self._quantizable = True
        self._fixed_quant = None
        self._member_quant = None
        self._member_batch_prefill = False

        self._lengths = [2**31] * batch_size
        self._processed = [0] * batch_size
        self._undo = None
        self._undo_rows = None

        # Per-row lookback window for the ratio-4 overlap compressor (see
        # DS4PoolingCache). Rows that have not completed a window yet hold
        # zero kv with -inf gate (the first-window masking).
        self._prev_kv = None
        self._prev_gate = None

    @property
    def pooled(self):
        buf = self._buf
        if buf is None or self._n == 0:
            return None
        if buf.shape[1] == self._n:
            return buf
        return buf[:, :self._n]

    @pooled.setter
    def pooled(self, v):
        self._buf = v
        self._n = 0 if v is None else v.shape[1]
        self._high_n = self._n

    @property
    def buffer(self):
        """The pool buffer [B, capacity, D], dense, ``pooled`` its first
        columns; None before the first pool."""
        return self._buf

    @property
    def left_padding(self):
        return list(self._left_padding)

    @property
    def batch_size(self) -> int:
        return len(self._left_padding)

    @property
    def offset(self):
        return mx.array(self._pool_lengths, dtype=mx.int32)

    def prepare(self, *, lengths=None, right_padding=None, left_padding=None):
        if left_padding is not None:
            lp = [int(p) for p in left_padding]
            if len(lp) != len(self._left_padding):
                raise ValueError(
                    "DS4BatchPoolingCache left_padding length mismatch: "
                    f"expected {len(self._left_padding)}, got {len(lp)}"
                )
            if any(p < 0 for p in lp):
                raise ValueError(
                    "DS4BatchPoolingCache left_padding must be non-negative"
                )
            self._left_padding = [
                a + b for a, b in zip(self._left_padding, lp)
            ]
            self._pad_left = [a + b for a, b in zip(self._pad_left, lp)]
        if lengths is not None:
            self._lengths = [p + n for p, n in zip(self._processed, lengths)]

    def finalize(self):
        self._lengths = [2**31] * len(self._pool_lengths)
        self._pad_left = [0] * len(self._pool_lengths)

    @property
    def is_quantized(self):
        # Batch pools always hold dense rows: merge/extend read through the
        # scalar caches' dequantizing ``pooled`` property.
        return False

    def accumulate_windows(self, kv: mx.array, gate: mx.array, offset):
        B, L, D1 = kv.shape
        _, _, D2 = gate.shape
        ratio = self.ratio

        if self.buf_kv is None:
            self.buf_kv = mx.zeros((B, ratio, D1), dtype=kv.dtype)
            self.buf_gate = mx.zeros((B, ratio, D2), dtype=gate.dtype)

        # One-update undo log for MTP draft rejection (see DS4PoolingCache).
        # The buffer references are only consulted when a window completed,
        # in which case this method rebinds self.buf_* to fresh arrays and
        # the stashed objects keep the pre-update contents. The pooled
        # tensor needs no snapshot: update_and_fetch only writes beyond the
        # old _pool_lengths, so restoring the length lists is enough.
        # L bound matches the scalar cache: MTP-verify sized updates only
        # (block-total-B rounds verify B-1+1 wide, dspark up to 6).
        skips = [min(p, L) for p in self._pad_left]
        valid_lengths = [
            min(n - proc, L - s)
            for n, proc, s in zip(self._lengths, self._processed, skips)
        ]
        if any(vl < 0 for vl in valid_lengths):
            raise RuntimeError()

        if L <= MTP_UNDO_WIDTH:
            self._undo = (
                self.buf_kv,
                self.buf_gate,
                list(self.remainder),
                list(self._pool_lengths),
                list(self._processed),
                kv,
                gate,
                self._prev_kv,
                self._prev_gate,
                list(self._pad_left),
            )
            self._undo_rows = list(valid_lengths)
        else:
            self._undo = None
            self._undo_rows = None

        for i in range(B):
            self._pad_left[i] -= skips[i]
            self._processed[i] += valid_lengths[i]

        if L == 0 or max(valid_lengths) == 0:
            return (
                mx.zeros((B, 0, D1), dtype=kv.dtype),
                mx.zeros((B, 0, D2), dtype=gate.dtype),
                0,
            )

        totals = [vl + r for vl, r in zip(valid_lengths, self.remainder)]
        usable = [(t // ratio) * ratio for t in totals]
        max_usable = max(usable)
        new_remainder = [t % ratio for t in totals]

        # No sequence produced a full window yet
        if max_usable == 0:
            for i in range(B):
                vl = valid_lengths[i]
                if vl > 0:
                    r = self.remainder[i]
                    s = skips[i]
                    self.buf_kv[i, r : r + vl] = kv[i, s : s + vl]
                    self.buf_gate[i, r : r + vl] = gate[i, s : s + vl]
            self.remainder = new_remainder

            r_kv = mx.zeros((B, 0, D1), dtype=kv.dtype)
            r_gate = mx.zeros((B, 0, D2), dtype=gate.dtype)
            r_base = 0
            return r_kv, r_gate, r_base

        # At least one sequence completed a window
        r_kv = mx.zeros((B, max_usable, D1), dtype=kv.dtype)
        r_gate = mx.zeros((B, max_usable, D2), dtype=gate.dtype)
        r_base = [0] * B

        new_buf_kv = mx.zeros_like(self.buf_kv)
        new_buf_gate = mx.zeros_like(self.buf_gate)

        for i in range(B):
            r = self.remainder[i]
            s = skips[i]
            vl = valid_lengths[i]
            u = usable[i]
            nr = new_remainder[i]

            if u > 0:
                # Tokens from the buffer (the leftover from last call)
                if r > 0:
                    r_kv[i, :r] = self.buf_kv[i, :r]
                    r_gate[i, :r] = self.buf_gate[i, :r]

                # Tokens from the new input that complete full windows
                consume = u - r
                r_kv[i, r : r + consume] = kv[i, s : s + consume]
                r_gate[i, r : r + consume] = gate[i, s : s + consume]

                r_base[i] = (
                    offset[i] + s - r
                    if isinstance(offset, mx.array)
                    else offset + s - r
                )

            # Fill new remainder buffer from the tail of the input
            if nr > 0:
                if u > 0:
                    # Old remainder was consumed into usable output;
                    # new remainder is purely from the tail of new input.
                    new_buf_kv[i, :nr] = kv[i, s + vl - nr : s + vl]
                    new_buf_gate[i, :nr] = gate[i, s + vl - nr : s + vl]
                else:
                    # No full window produced: carry over old buffer and
                    # append any new valid tokens.
                    if r > 0:
                        new_buf_kv[i, :r] = self.buf_kv[i, :r]
                        new_buf_gate[i, :r] = self.buf_gate[i, :r]
                    if vl > 0:
                        new_buf_kv[i, r : r + vl] = kv[i, s : s + vl]
                        new_buf_gate[i, r : r + vl] = gate[i, s : s + vl]

        self.buf_kv = new_buf_kv
        self.buf_gate = new_buf_gate
        self.remainder = new_remainder

        if self.lookback:
            if self._prev_kv is None:
                pv_kv = mx.zeros((B, ratio, D1), dtype=kv.dtype)
                pv_gate = mx.full((B, ratio, D2), -mx.inf, dtype=gate.dtype)
            else:
                pv_kv, pv_gate = self._prev_kv, self._prev_gate
            new_prev_kv = mx.zeros((B, ratio, D1), dtype=pv_kv.dtype)
            new_prev_gate = mx.full((B, ratio, D2), -mx.inf,
                                    dtype=pv_gate.dtype)
            for i in range(B):
                u = usable[i]
                if u > 0:
                    new_prev_kv[i] = r_kv[i, u - ratio : u]
                    new_prev_gate[i] = r_gate[i, u - ratio : u]
                else:
                    new_prev_kv[i] = pv_kv[i]
                    new_prev_gate[i] = pv_gate[i]
            r_kv = mx.concatenate([pv_kv, r_kv], axis=1)
            r_gate = mx.concatenate([pv_gate, r_gate], axis=1)
            r_base = [rb - ratio for rb in r_base]
            self._prev_kv = new_prev_kv
            self._prev_gate = new_prev_gate

        r_base = mx.array(r_base)
        return r_kv, r_gate, r_base

    def update_and_fetch(self, px: mx.array):
        B, N, D = px.shape

        if N == 0:
            if self.pooled is None:
                return mx.zeros((B, 0, D), dtype=px.dtype)
            return self.pooled

        # Derive how many new pooled tokens each sequence actually produced.
        new_counts = [
            (self._processed[i] - self.remainder[i]) // self.ratio
            - self._pool_lengths[i]
            for i in range(B)
        ]
        max_new = max(new_counts)
        if max_new == 0:
            if self.pooled is None:
                return mx.zeros((B, 0, D), dtype=px.dtype)
            return self.pooled

        # The widest row after this update, not the widest row before it
        # plus the most any row added: a shorter row completing a window
        # must not open an empty column past every row's pools.
        max_pool = max(pl + max(nc, 0)
                       for pl, nc in zip(self._pool_lengths, new_counts))
        step = max(1, int(self.grow_step))
        cap = -(-max_pool // step) * step

        buf = self._buf
        if buf is None:
            buf = mx.zeros((B, cap, D), dtype=px.dtype)
        elif buf.shape[1] < max_pool:
            pad = mx.zeros((B, cap - buf.shape[1], D), dtype=buf.dtype)
            buf = mx.concatenate([buf, pad], axis=1)

        for i in range(B):
            nc = new_counts[i]
            if nc > 0:
                pl = self._pool_lengths[i]
                buf[i, pl : pl + nc] = px[i, :nc]
                self._pool_lengths[i] = pl + nc

        self._buf = buf
        self._n = max_pool
        self._high_n = max(self._high_n, max_pool)
        return self.pooled

    def make_mask(self, L: int = 1, offset=0):
        if self.pooled is None:
            return None

        B, P, _ = self.pooled.shape
        if L == 1 and all(pl == P for pl in self._pool_lengths):
            return None
        pool_lengths = mx.array(self._pool_lengths)

        # Length based mask
        pool_idx = mx.arange(P)[None, None, :]
        valid = pool_idx < pool_lengths[:, None, None]

        # Decode so no need for causal masking
        if L == 1:
            return valid

        # Prompt so we need to combine with causal. Clamp negative left-pad
        # positions to 0 so pad queries see zero pooled rows regardless of
        # negative floor-division rules.
        if isinstance(offset, mx.array):
            query_pos = offset[:, None] + mx.arange(1, L + 1)
        else:
            query_pos = offset + mx.arange(1, L + 1)[None]

        causal = pool_idx < (mx.maximum(query_pos, 0)[..., None] // self.ratio)
        mask = causal & valid
        return mask

    @property
    def state(self):
        return (self.buf_kv, self.buf_gate, self.pooled,
                self._prev_kv, self._prev_gate)

    @state.setter
    def state(self, v):
        if len(v) == 5:
            (self.buf_kv, self.buf_gate, self.pooled,
             self._prev_kv, self._prev_gate) = v
        else:  # pre-lookback snapshot
            self.buf_kv, self.buf_gate, self.pooled = v
            self._prev_kv = self._prev_gate = None
        self._undo = None
        self._undo_rows = None

    @property
    def meta_state(self):
        base = (self.ratio, self.remainder, self._pool_lengths,
                self._processed)
        if any(self._left_padding) or any(self._pad_left):
            return base + (self.lookback, self._left_padding, self._pad_left)
        # 4-tuple while lookback is on (the historical format); the flag
        # rides as a 5th element only when it deviates.
        return base if self.lookback else base + (self.lookback,)

    @meta_state.setter
    def meta_state(self, v):
        self.ratio = int(v[0])
        self.remainder = [int(x) for x in v[1]]
        self._pool_lengths = [int(x) for x in v[2]]
        self._processed = [int(x) for x in v[3]]
        lb = v[4] if len(v) > 4 else True
        self.lookback = bool(lb) and self.ratio == 4
        if len(v) > 6:
            self._left_padding = [int(p) for p in v[5]]
            self._pad_left = [int(p) for p in v[6]]
        else:
            self._left_padding = [0] * len(self.remainder)
            self._pad_left = [0] * len(self.remainder)

    @classmethod
    def from_state(cls, state, meta_state):
        c = cls(meta_state[0], [0] * len(meta_state[1]))
        c.meta_state = meta_state
        c.state = state
        return c

    def is_trimmable(self):
        # Trim-by-1 contract (MTP draft rejection): possible while every
        # row's last token still sits in the remainder buffer, or via the
        # one-update undo log when a row completed a pool window.
        if self.pooled is None or min(self.remainder) >= 1:
            return True
        return self._can_undo(1)

    def _can_trim(self, n):
        """n-aware trimmability probe (MTP rollback two-phase check)."""
        return self._can_trim_rows([n] * len(self.remainder))

    def _can_undo(self, n):
        return self._can_undo_rows([n] * len(self.remainder))

    def _can_undo_rows(self, ns):
        undo = self._undo
        uro = self._undo_rows
        if undo is None or uro is None or len(ns) != len(uro):
            return False
        return all(u - n >= 0 for u, n in zip(uro, ns))

    def _can_trim_rows(self, ns):
        """Per-row trimmability probe for ragged speculative rollback."""
        ns = [int(n) for n in ns]
        if len(ns) != len(self.remainder) or any(n < 0 for n in ns):
            return False
        if all(n == 0 for n in ns):
            return True
        if all(n <= r for n, r in zip(ns, self.remainder)):
            return True
        return self._can_undo_rows(ns)

    def trim_rows(self, ns):
        """Drop ``ns[i]`` trailing tokens from row ``i`` (repeatable within
        the stashed update). Returns the list of trimmed counts."""
        ns = [int(n) for n in ns]
        B = len(self.remainder)
        if len(ns) != B or any(n < 0 for n in ns):
            return [0] * B
        if all(n == 0 for n in ns):
            return ns
        if all(n <= r for n, r in zip(ns, self.remainder)):
            for i, n in enumerate(ns):
                self.remainder[i] -= n
                self._processed[i] -= n
            if (
                self._undo is not None
                and self._undo_rows is not None
                and all(n <= u for n, u in zip(ns, self._undo_rows))
            ):
                self._undo_rows = [u - n for u, n in zip(self._undo_rows, ns)]
            else:
                self._undo = None
                self._undo_rows = None
            return ns
        if not self._can_undo_rows(ns):
            return [0] * B
        undo = self._undo
        (buf_kv, buf_gate, remainder, pool_lengths, processed, kv, gate,
         prev_kv, prev_gate, pad_left) = undo
        ks = [u - n for u, n in zip(self._undo_rows, ns)]
        self._undo_rows = list(ks)

        ratio = self.ratio
        self.remainder = list(remainder)
        self._pool_lengths = list(pool_lengths)
        self._processed = list(processed)
        self._pad_left = list(pad_left)

        zero_payload = kv.shape[2] == 0 and gate.shape[2] == 0
        if (zero_payload or ratio == 1) and not self.lookback:
            # Zero-width idx_pool or ratio-1 non-lookback pools carry no
            # active remainder rows or lookback history, so update scalars only.
            for i in range(B):
                r = self.remainder[i]
                s = min(self._pad_left[i], kv.shape[1])
                self._pad_left[i] -= s
                k = ks[i]
                if k <= 0:
                    continue
                total = r + k
                self._pool_lengths[i] += total // ratio
                self.remainder[i] = total % ratio
                self._processed[i] += k
            self.buf_kv = buf_kv
            self.buf_gate = buf_gate
            self._prev_kv = prev_kv
            self._prev_gate = prev_gate
            self._fit_width()
            return ns

        if ratio == 2 and not self.lookback:
            # Common ratio-2 path: new_rem is 0 or 1, so each row needs at most
            # one trailing token copied into slot 0 of buf_kv/buf_gate.
            rem_kv_rows = []
            rem_gate_rows = []
            any_rem = False
            zero_row_kv = None
            zero_row_gate = None
            for i in range(B):
                r = self.remainder[i]
                s = min(self._pad_left[i], kv.shape[1])
                self._pad_left[i] -= s
                k = ks[i]
                if k <= 0:
                    if r > 0:
                        rem_kv_rows.append(buf_kv[i : i + 1, :1])
                        rem_gate_rows.append(buf_gate[i : i + 1, :1])
                        any_rem = True
                    else:
                        rem_kv_rows.append(None)
                        rem_gate_rows.append(None)
                    continue
                total = r + k
                self._pool_lengths[i] += total // 2
                new_rem = total & 1
                self.remainder[i] = new_rem
                self._processed[i] += k
                if new_rem:
                    pos = s + k - 1
                    kv_row = kv[i : i + 1, pos : pos + 1]
                    gate_row = gate[i : i + 1, pos : pos + 1]
                    if kv_row.dtype != buf_kv.dtype:
                        kv_row = kv_row.astype(buf_kv.dtype)
                    if gate_row.dtype != buf_gate.dtype:
                        gate_row = gate_row.astype(buf_gate.dtype)
                    rem_kv_rows.append(kv_row)
                    rem_gate_rows.append(gate_row)
                    any_rem = True
                else:
                    rem_kv_rows.append(None)
                    rem_gate_rows.append(None)
            if any_rem:
                if any(x is None for x in rem_kv_rows):
                    zero_row_kv = mx.zeros((1, 1, kv.shape[2]), dtype=buf_kv.dtype)
                    zero_row_gate = mx.zeros(
                        (1, 1, gate.shape[2]), dtype=buf_gate.dtype
                    )
                    rem_kv_rows = [
                        zero_row_kv if x is None else x for x in rem_kv_rows
                    ]
                    rem_gate_rows = [
                        zero_row_gate if x is None else x for x in rem_gate_rows
                    ]
                pad_kv = mx.zeros((B, 1, kv.shape[2]), dtype=buf_kv.dtype)
                pad_gate = mx.zeros((B, 1, gate.shape[2]), dtype=buf_gate.dtype)
                self.buf_kv = mx.concatenate(
                    [mx.concatenate(rem_kv_rows, axis=0), pad_kv], axis=1
                )
                self.buf_gate = mx.concatenate(
                    [mx.concatenate(rem_gate_rows, axis=0), pad_gate], axis=1
                )
            else:
                self.buf_kv = mx.zeros_like(buf_kv)
                self.buf_gate = mx.zeros_like(buf_gate)
            self._prev_kv = prev_kv
            self._prev_gate = prev_gate
            self._fit_width()
            return ns

        new_buf_kv = mx.zeros_like(buf_kv)
        new_buf_gate = mx.zeros_like(buf_gate)
        new_prev_kv = None if prev_kv is None else mx.array(prev_kv)
        new_prev_gate = None if prev_gate is None else mx.array(prev_gate)
        for i in range(B):
            r = self.remainder[i]
            s = min(self._pad_left[i], kv.shape[1])
            self._pad_left[i] -= s
            k = ks[i]
            if k <= 0:
                if r > 0:
                    new_buf_kv[i, :r] = buf_kv[i, :r]
                    new_buf_gate[i, :r] = buf_gate[i, :r]
                continue
            total = r + k
            w = total // ratio
            new_rem = total % ratio
            if r > 0:
                seq_kv = mx.concatenate(
                    [buf_kv[i : i + 1, :r], kv[i : i + 1, s : s + k]], axis=1
                )
                seq_gate = mx.concatenate(
                    [buf_gate[i : i + 1, :r], gate[i : i + 1, s : s + k]],
                    axis=1,
                )
            else:
                seq_kv = kv[i : i + 1, s : s + k]
                seq_gate = gate[i : i + 1, s : s + k]
            if w > 0:
                self._pool_lengths[i] += w
                if self.lookback:
                    if new_prev_kv is None:
                        new_prev_kv = mx.zeros(
                            (B, ratio, kv.shape[2]), dtype=kv.dtype
                        )
                        new_prev_gate = mx.full(
                            (B, ratio, gate.shape[2]), -mx.inf,
                            dtype=gate.dtype,
                        )
                    new_prev_kv[i] = seq_kv[0, (w - 1) * ratio : w * ratio]
                    new_prev_gate[i] = seq_gate[0, (w - 1) * ratio : w * ratio]
            if new_rem > 0:
                new_buf_kv[i, :new_rem] = seq_kv[0, -new_rem:]
                new_buf_gate[i, :new_rem] = seq_gate[0, -new_rem:]
            self.remainder[i] = new_rem
            self._processed[i] += k
        self.buf_kv = new_buf_kv
        self.buf_gate = new_buf_gate
        self._prev_kv = new_prev_kv
        self._prev_gate = new_prev_gate
        self._fit_width()
        return ns

    def trim(self, n):
        if not self.remainder:
            return 0
        return self.trim_rows([int(n)] * len(self.remainder))[0]

    def _fit_width(self):
        # pooled is as wide as the widest row present. The columns past it
        # stay in the buffer: a trim replay moves watermarks over them.
        P = max(self._pool_lengths, default=0)
        if P == 0:
            self.pooled = None
        elif self._buf is not None:
            self._n = min(P, self._buf.shape[1])

    def size(self):
        return 0 if self.pooled is None else self.pooled.shape[1]

    def empty(self):
        return self.pooled is None and all(r == 0 for r in self.remainder)

    @property
    def nbytes(self):
        total = 0
        if self.buf_kv is not None:
            total += self.buf_kv.nbytes + self.buf_gate.nbytes
        if self._buf is not None:
            total += self._buf.nbytes
        return total

    def filter(self, batch_indices):
        if isinstance(batch_indices, mx.array):
            idx_list = batch_indices.tolist()
        else:
            idx_list = list(batch_indices)

        if self.buf_kv is not None:
            self.buf_kv = self.buf_kv[batch_indices]
            self.buf_gate = self.buf_gate[batch_indices]
        self._pool_lengths = [self._pool_lengths[i] for i in idx_list]
        if self._buf is not None:
            # Narrow to the widest row left: a departed row's columns would
            # keep every row on the masked route and steer the dense or
            # top-k choice for the rest of the batch. The buffer keeps its
            # columns, so the rows left grow into them without a copy.
            P = max(self._pool_lengths, default=0)
            if P > 0:
                self._buf = self._buf[batch_indices]
                self._n = min(P, self._buf.shape[1])
            else:
                self.pooled = None
        if self._prev_kv is not None:
            self._prev_kv = self._prev_kv[batch_indices]
            self._prev_gate = self._prev_gate[batch_indices]

        self.remainder = [self.remainder[i] for i in idx_list]
        self._lengths = [self._lengths[i] for i in idx_list]
        self._processed = [self._processed[i] for i in idx_list]
        self._left_padding = [self._left_padding[i] for i in idx_list]
        self._pad_left = [self._pad_left[i] for i in idx_list]
        self._undo = None
        self._undo_rows = None

    def extend(self, other):
        # Merge the remainder buffers
        if self.buf_kv is None and other.buf_kv is None:
            pass
        elif self.buf_kv is not None and other.buf_kv is not None:
            # The join keeps this cache's dtypes.
            self.buf_kv = mx.concatenate(
                [self.buf_kv, other.buf_kv.astype(self.buf_kv.dtype)], axis=0)
            self.buf_gate = mx.concatenate(
                [self.buf_gate, other.buf_gate.astype(self.buf_gate.dtype)],
                axis=0)
        elif self.buf_kv is None:
            B = len(self.remainder)
            D1 = other.buf_kv.shape[2]
            D2 = other.buf_gate.shape[2]
            self.buf_kv = mx.concatenate(
                [mx.zeros((B, self.ratio, D1), dtype=other.buf_kv.dtype), other.buf_kv],
                axis=0,
            )
            self.buf_gate = mx.concatenate(
                [
                    mx.zeros((B, self.ratio, D2), dtype=other.buf_gate.dtype),
                    other.buf_gate,
                ],
                axis=0,
            )
        else:
            B2 = len(other.remainder)
            D1 = self.buf_kv.shape[2]
            D2 = self.buf_gate.shape[2]
            self.buf_kv = mx.concatenate(
                [self.buf_kv, mx.zeros((B2, self.ratio, D1), dtype=self.buf_kv.dtype)],
                axis=0,
            )
            self.buf_gate = mx.concatenate(
                [
                    self.buf_gate,
                    mx.zeros((B2, self.ratio, D2), dtype=self.buf_gate.dtype),
                ],
                axis=0,
            )

        # Merge the pooled buffers
        if self.pooled is None and other.pooled is None:
            self.pooled = None
        else:
            B1 = len(self.remainder)
            B2 = len(other.remainder)
            P1 = 0 if self.pooled is None else self.pooled.shape[1]
            P2 = 0 if other.pooled is None else other.pooled.shape[1]
            max_P = max(P1, P2)

            if max_P > 0:
                if self.pooled is not None:
                    D = self.pooled.shape[2]
                else:
                    D = other.pooled.shape[2]
                dt = (self.pooled if self.pooled is not None else other.pooled).dtype

                def pad_pool(pooled, B, P):
                    if pooled is None:
                        return mx.zeros((B, max_P, D), dtype=dt)
                    if pooled.dtype != dt:
                        pooled = pooled.astype(dt)
                    if P < max_P:
                        pad = mx.zeros((pooled.shape[0], max_P - P, D), dtype=dt)
                        return mx.concatenate([pooled, pad], axis=1)
                    return pooled

                self.pooled = mx.concatenate(
                    [pad_pool(self.pooled, B1, P1), pad_pool(other.pooled, B2, P2)],
                    axis=0,
                )

        # Merge the lookback windows (rows without one hold the zero-kv /
        # -inf-gate first-window masking).
        if self._prev_kv is not None or other._prev_kv is not None:
            B1 = len(self.remainder)
            B2 = len(other.remainder)
            src = self._prev_kv if self._prev_kv is not None else other._prev_kv
            src_g = (self._prev_gate if self._prev_gate is not None
                     else other._prev_gate)

            def pad_prev(prev, prev_gate, B):
                if prev is not None:
                    return prev.astype(src.dtype), prev_gate.astype(src_g.dtype)
                return (
                    mx.zeros((B,) + src.shape[1:], dtype=src.dtype),
                    mx.full((B,) + src_g.shape[1:], -mx.inf, dtype=src_g.dtype),
                )

            pk1, pg1 = pad_prev(self._prev_kv, self._prev_gate, B1)
            pk2, pg2 = pad_prev(other._prev_kv, other._prev_gate, B2)
            self._prev_kv = mx.concatenate([pk1, pk2], axis=0)
            self._prev_gate = mx.concatenate([pg1, pg2], axis=0)

        self.remainder = self.remainder + other.remainder
        self._pool_lengths = self._pool_lengths + other._pool_lengths
        self._lengths = self._lengths + other._lengths
        self._processed = self._processed + other._processed
        self._left_padding = self._left_padding + other._left_padding
        self._pad_left = self._pad_left + other._pad_left
        self._quantizable = bool(self._quantizable and other._quantizable)
        self._member_batch_prefill = bool(
            self._member_batch_prefill and other._member_batch_prefill
        )
        if self._fp4_dtype != other._fp4_dtype:
            self._fp4_dtype = None
        if self._fixed_quant != other._fixed_quant:
            if self._fixed_quant is not None or other._fixed_quant is not None:
                self._quantizable = False
            self._fixed_quant = None
        if self._member_quant != other._member_quant:
            self._member_quant = None
        self._undo = None
        self._undo_rows = None

    def extract(self, idx):
        cache = DS4PoolingCache(
            self.ratio, lookback=self.lookback,
            batch_prefill=self._member_batch_prefill,
        )
        cache.quantizable = self._quantizable
        cache.fixed_quant = self._fixed_quant
        pl = self._pool_lengths[idx]
        r = self.remainder[idx]

        if self._fp4_dtype is not None:
            cache.pack_fp4(self._fp4_dtype)
        elif self._member_quant is not None:
            cache.quantize_storage(*self._member_quant)
        if self.pooled is not None and pl > 0:
            cache.pooled = mx.contiguous(self.pooled[idx : idx + 1, :pl])

        if self.buf_kv is not None and r > 0:
            cache.buf_kv = mx.contiguous(self.buf_kv[idx : idx + 1])
            cache.buf_gate = mx.contiguous(self.buf_gate[idx : idx + 1])
            cache.remainder = r

        if self._prev_kv is not None and pl > 0:
            cache._prev_kv = mx.contiguous(self._prev_kv[idx : idx + 1])
            cache._prev_gate = mx.contiguous(self._prev_gate[idx : idx + 1])

        return cache

    @classmethod
    def merge(cls, caches):
        """Merge a list of DS4PoolingCache instances into a DS4BatchPoolingCache."""
        B = len(caches)
        if not all(c.ratio == caches[0].ratio for c in caches):
            raise ValueError(
                "DS4BatchPoolingCache can only merge caches with the same ratio"
            )
        ratio = caches[0].ratio
        batch_cache = cls(ratio, [0] * B,
                          lookback=getattr(caches[0], "lookback", True))
        batch_cache._quantizable = all(
            bool(getattr(c, "quantizable", True)) for c in caches
        )
        fqs = {getattr(c, "fixed_quant", None) for c in caches}
        if len(fqs) == 1:
            batch_cache._fixed_quant = next(iter(fqs))
        else:
            batch_cache._fixed_quant = None
            batch_cache._quantizable = False
        mq0 = (caches[0]._qgroup, caches[0]._qbits) if caches[0]._qbits is not None else None
        if mq0 is not None and all(
            (c._qgroup, c._qbits) == mq0 for c in caches
        ):
            batch_cache._member_quant = mq0
        batch_cache._member_batch_prefill = all(
            bool(getattr(c, "_batch_prefill", False)) for c in caches
        )
        if all(getattr(c, "_fp4", False) for c in caches):
            batch_cache._fp4_dtype = caches[0]._fp4_dtype

        # Check if all caches are empty
        if all(c.empty() for c in caches):
            return batch_cache

        # Merge pooled buffers
        pool_sizes = [c.size() for c in caches]
        max_pool = max(pool_sizes)
        if max_pool > 0:
            rows = [c.pooled_rows for c in caches]
            D = next(r.shape[2] for r in rows if r is not None)
            dt = next(r.dtype for r in rows if r is not None)
            pooled = mx.zeros((B, max_pool, D), dtype=dt)
            for i, r in enumerate(rows):
                if r is not None:
                    pooled[i, : r.shape[1]] = r[0]
            batch_cache.pooled = pooled

        batch_cache._pool_lengths = pool_sizes
        batch_cache.remainder = [c.remainder for c in caches]
        batch_cache._processed = [
            c.remainder + ps * ratio for c, ps in zip(caches, pool_sizes)
        ]

        # Merge remainder buffers
        has_buf = any(c.buf_kv is not None for c in caches)
        if has_buf:
            D1 = next(c.buf_kv.shape[2] for c in caches if c.buf_kv is not None)
            D2 = next(c.buf_gate.shape[2] for c in caches if c.buf_gate is not None)
            dt = next(c.buf_kv.dtype for c in caches if c.buf_kv is not None)
            buf_kv = mx.zeros((B, ratio, D1), dtype=dt)
            buf_gate = mx.zeros((B, ratio, D2), dtype=dt)
            for i, c in enumerate(caches):
                if c.buf_kv is not None and c.remainder > 0:
                    buf_kv[i, : c.remainder] = c.buf_kv[0, : c.remainder]
                    buf_gate[i, : c.remainder] = c.buf_gate[0, : c.remainder]
            batch_cache.buf_kv = buf_kv
            batch_cache.buf_gate = buf_gate

        # Merge lookback windows
        if any(c._prev_kv is not None for c in caches):
            src = next(c._prev_kv for c in caches if c._prev_kv is not None)
            src_g = next(c._prev_gate for c in caches if c._prev_gate is not None)
            prev_kv = mx.zeros((B,) + src.shape[1:], dtype=src.dtype)
            prev_gate = mx.full((B,) + src_g.shape[1:], -mx.inf,
                                dtype=src_g.dtype)
            for i, c in enumerate(caches):
                if c._prev_kv is not None:
                    prev_kv[i] = c._prev_kv[0]
                    prev_gate[i] = c._prev_gate[0]
            batch_cache._prev_kv = prev_kv
            batch_cache._prev_gate = prev_gate

        return batch_cache

    def admit_bytes(self):
        """Accounting for the serve admission rate model: ``(per_token,
        depth, row_bytes)`` in raw tokens summed over batch rows."""
        plen = max(self._high_n, self._n, max(self._pool_lengths, default=0))
        return _pool_admit_bytes(self, self._buf, plen, self.ratio)


def _walk_arrays(v, depth: int = 2):
    if isinstance(v, mx.array):
        yield v
    elif depth > 0 and isinstance(v, (list, tuple)):
        for item in v:
            yield from _walk_arrays(item, depth - 1)
    elif depth > 0 and isinstance(v, dict):
        for item in v.values():
            yield from _walk_arrays(item, depth - 1)


def _pool_admit_bytes(cache, pbuf, plen: int, ratio: int):
    """Shared raw-token admission accounting for DS4PoolingCache and
    DS4BatchPoolingCache. Reproduces total allocated bytes with zero syncs."""
    seen = set()
    pool_bytes = 0.0
    cap = 0
    if pbuf is not None:
        bufs = pbuf if isinstance(pbuf, (tuple, list)) else (pbuf,)
        for a in bufs:
            if isinstance(a, mx.array) and id(a) not in seen:
                seen.add(id(a))
                pool_bytes += float(a.nbytes)
                if cap == 0 and a.ndim >= 2:
                    cap = int(a.shape[1])
    other_bytes = 0.0
    for v in vars(cache).values():
        for a in _walk_arrays(v):
            if id(a) not in seen:
                seen.add(id(a))
                other_bytes += float(a.nbytes)
    r = max(1, int(ratio))
    used_pools = max(0, min(int(plen), cap))
    if cap <= 0 or pool_bytes <= 0.0 or used_pools <= 0:
        return 0.0, 0, other_bytes + pool_bytes
    per_token = pool_bytes / (cap * r)
    depth = used_pools * r
    used = per_token * depth
    slack = max(0.0, pool_bytes - used)
    return per_token, depth, other_bytes + slack
