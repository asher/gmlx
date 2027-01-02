# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Two-segment (base, tail) MQA + Lightning-indexer key cache for NemoChonk.

Each sparse-attention layer stores K ``[B, 1, cap, 256]``, V ``[B, 1, cap, 256]``,
and the per-token 128-dim Lightning indexer keys ``ik [B, cap, 128]``.

Decode and verify writes land in a small fixed-capacity tail segment via
``kq.kv_append`` / ``kq.kv_append_batch`` while earlier command buffers may
still read the base segment, avoiding whole-cache copy-on-write during
pipelined serving. Continuous batching joins per-request ``NemochonkAttnCache``
instances into ``BatchNemochonkAttnCache`` without copying or left-padding.
"""

from __future__ import annotations

from typing import List, Optional

import mlx.core as mx

from gmlx._vendor.mlx_lm.models.cache import _BaseCache
from gmlx.cache import refusals

_TAIL_CAP = 64
_GROW_STEP = 256


class NemochonkAttnCache(_BaseCache):
    """Single-sequence two-segment MQA + indexer key cache."""

    kv_quant_unsupported = True
    holds_config_pools = True
    preserve_auxiliary_kv_state = True
    row_batch_merge = True
    to_batch = refusals.refuse_batch
    extract = refusals.no_extract

    def __init__(self, tail_cap: int = _TAIL_CAP):
        self._kb: Optional[mx.array] = None
        self._vb: Optional[mx.array] = None
        self._ib: Optional[mx.array] = None
        self._kt: Optional[mx.array] = None
        self._vt: Optional[mx.array] = None
        self._it: Optional[mx.array] = None
        self._tail_cap = int(tail_cap)
        self._tl = 0
        self._tail_own = None
        self._tail_hw = 0
        self.offset = 0

    @staticmethod
    def _owned(v: Optional[mx.array]) -> Optional[mx.array]:
        if v is None:
            return None
        v = mx.contiguous(v)
        mx.eval(v)
        return v

    @staticmethod
    def _cap_for(need: int) -> int:
        spare = min(16384, max(_GROW_STEP, need // 16))
        return -(-(need + spare) // _GROW_STEP) * _GROW_STEP

    @classmethod
    def _write_base(cls, base: Optional[mx.array], start: int, rows: mx.array) -> mx.array:
        n = rows.shape[-2]
        if base is None or start + n > base.shape[-2]:
            dt = rows.dtype if base is None else base.dtype
            pad_n = cls._cap_for(start + n) - (start + n)
            pad_shape = list(rows.shape)
            pad_shape[-2] = pad_n
            parts = [rows.astype(dt)]
            if pad_n > 0:
                parts.append(mx.zeros(pad_shape, dt))
            if base is not None and start > 0:
                parts.insert(0, base[..., :start, :])
            return mx.concatenate(parts, axis=-2)
        base = base.__copy__()
        base[..., start : start + n, :] = rows.astype(base.dtype)
        return base

    def _fold(self) -> None:
        """Fold any live tail rows into the base segment."""
        tl = self._tl
        if not tl:
            return
        bl = self.offset - tl
        if mx.default_device() == mx.gpu and mx.metal.is_available():
            mx.synchronize()
        self._kb = self._write_base(self._kb, bl, self._kt[..., :tl, :])
        self._vb = self._write_base(self._vb, bl, self._vt[..., :tl, :])
        self._ib = self._write_base(self._ib, bl, self._it[:, :tl, :])
        self._tl = 0
        self._tail_own = None

    def ensure_tail(self, k_shape, v_shape, ik_dim: int, dtype: mx.Dtype) -> None:
        """Ensure tail buffers exist and have room for at least ``k_shape[2]`` rows."""
        n = k_shape[2]
        cap = self._tail_cap
        kdt = dtype if self._kb is None else self._kb.dtype
        vdt = dtype if self._vb is None else self._vb.dtype
        idt = dtype if self._ib is None else self._ib.dtype
        if (
            self._kt is None
            or self._kt.shape[0] != k_shape[0]
            or self._kt.dtype != kdt
        ):
            self._fold()
            self._kt = mx.zeros((k_shape[0], k_shape[1], cap, k_shape[3]), kdt)
            self._vt = mx.zeros((v_shape[0], v_shape[1], cap, v_shape[3]), vdt)
            self._it = mx.zeros((k_shape[0], cap, ik_dim), idt)
            self._tail_own = (id(self), self._kt, self._vt, self._it)
            self._tail_hw = 0
        if self._tl + n > cap:
            self._fold()

    def append(self, keys: mx.array, values: mx.array, ik: mx.array) -> bool:
        """Append ``keys, values [B, Hkv, L, D]`` and ``ik [B, L, D_idx]``."""
        prev = self.offset
        B, _, n, _ = keys.shape
        cap = self._tail_cap
        use_tail = self._kb is not None and n <= min(8, cap)
        if use_tail:
            self.ensure_tail(keys.shape, values.shape, ik.shape[2], keys.dtype)
            tl = self._tl
            kt, vt, it = self._kt, self._vt, self._it
            own = self._tail_own
            from gmlx.cache import kv_append as _kva

            if (
                _kva.INPLACE
                and own is not None
                and own[0] == id(self)
                and own[1] is kt
                and own[2] is vt
                and own[3] is it
                and self._tail_hw == tl
                and mx.default_device() == mx.gpu
            ):
                k_in = keys if keys.dtype == kt.dtype else keys.astype(kt.dtype)
                v_in = values if values.dtype == vt.dtype else values.astype(vt.dtype)
                i_in = ik if ik.dtype == it.dtype else ik.astype(it.dtype)
                kt = _kva._kq.kv_append(kt, k_in, tl)
                vt = _kva._kq.kv_append(vt, v_in, tl)
                it = _kva._kq.kv_append(
                    it.reshape(B, 1, it.shape[1], it.shape[2]),
                    i_in.reshape(B, 1, n, -1),
                    tl,
                ).reshape(it.shape)
            else:
                kt, vt, it = kt.__copy__(), vt.__copy__(), it.__copy__()
                kt[..., tl : tl + n, :] = keys.astype(kt.dtype)
                vt[..., tl : tl + n, :] = values.astype(vt.dtype)
                it[:, tl : tl + n, :] = ik.astype(it.dtype)
            self._kt, self._vt, self._it = kt, vt, it
            self._tail_own = (id(self), kt, vt, it)
            self._tail_hw = tl + n
            self._tl = tl + n
        else:
            self._fold()
            self._kb = self._write_base(self._kb, prev, keys)
            self._vb = self._write_base(self._vb, prev, values)
            self._ib = self._write_base(self._ib, prev, ik)
        self.offset = prev + n
        return use_tail

    @property
    def base_len(self) -> int:
        return self.offset - self._tl

    @property
    def tail_len(self) -> int:
        return self._tl

    @property
    def keys(self) -> Optional[mx.array]:
        self._fold()
        return self._kb

    @keys.setter
    def keys(self, v: Optional[mx.array]) -> None:
        self._kb = self._owned(v)
        self._kt = None
        self._tl = 0
        self._tail_own = None

    @property
    def values(self) -> Optional[mx.array]:
        self._fold()
        return self._vb

    @values.setter
    def values(self, v: Optional[mx.array]) -> None:
        self._vb = self._owned(v)
        self._vt = None
        self._tl = 0
        self._tail_own = None

    @property
    def ik(self) -> Optional[mx.array]:
        self._fold()
        return self._ib

    @ik.setter
    def ik(self, v: Optional[mx.array]) -> None:
        self._ib = self._owned(v)
        self._it = None
        self._tl = 0
        self._tail_own = None

    def kv_full(self):
        """Return ``(K, V)`` over all ``offset`` tokens without folding the tail."""
        tl = self._tl
        bl = self.offset - tl
        k = self._kb[..., :bl, :]
        v = self._vb[..., :bl, :]
        if tl:
            k = mx.concatenate([k, self._kt[..., :tl, :]], axis=2)
            v = mx.concatenate([v, self._vt[..., :tl, :]], axis=2)
        return k, v

    def ik_full(self) -> mx.array:
        """Return ``ik [B, offset, D_idx]`` without folding the tail."""
        tl = self._tl
        bl = self.offset - tl
        ib = self._ib[:, :bl, :]
        if tl:
            ib = mx.concatenate([ib, self._it[:, :tl, :]], axis=1)
        return ib

    def kv_segments(self):
        """Return ``(kb, kt, vb, vt, bl, offset)`` with 4-D segments for ``kq.qsa_batch_*``."""
        tl = self._tl
        bl = self.offset - tl
        kb = self._kb
        vb = self._vb
        if tl and self._kt is not None:
            kt = self._kt
            vt = self._vt
        else:
            kt = kb[..., :0, :]
            vt = vb[..., :0, :]
        return kb, kt, vb, vt, bl, self.offset

    def ik_segments(self, dtype: mx.Dtype):
        """Return ``(bb [1, bl, D_idx], bt [1, tl, D_idx])`` sliced to live rows."""
        tl = self._tl
        bl = self.offset - tl
        bb = self._ib[:, :bl, :]
        if bb.dtype != dtype:
            bb = bb.astype(dtype)
        if tl and self._it is not None:
            bt = self._it[:, :tl, :]
            if bt.dtype != dtype:
                bt = bt.astype(dtype)
        else:
            bt = bb[:, :0, :]
        return bb, bt

    def lazy_arrays(self) -> list:
        return [
            a
            for a in (self._kb, self._vb, self._ib, self._kt, self._vt, self._it)
            if a is not None
        ]

    @property
    def state(self):
        k, v, ik = self.keys, self.values, self.ik
        n = self.offset
        if k is not None and n != k.shape[2]:
            k, v = k[..., :n, :], v[..., :n, :]
        return (k, v, None if ik is None else ik[:, :n, :])

    @state.setter
    def state(self, v):
        self.keys, self.values, self.ik = v[:3]
        rows = self._kb if self._kb is not None else self._ib
        self.offset = 0 if rows is None else int(rows.shape[-2])

    @property
    def meta_state(self):
        return "1"

    @meta_state.setter
    def meta_state(self, v):
        pass

    @classmethod
    def from_state(cls, state, meta_state):
        c = cls()
        c.meta_state = meta_state
        c.state = state
        return c

    @classmethod
    def merge(cls, entries, prefix_lens=None):
        if prefix_lens is None:
            return BatchNemochonkAttnCache.merge(entries)
        if len(entries) != 1:
            return None
        e, p = entries[0], int(prefix_lens[0])
        st = e.state
        if p < e.offset:
            st = (
                None if st[0] is None else st[0][..., :p, :],
                None if st[1] is None else st[1][..., :p, :],
                None if st[2] is None else st[2][:, :p, :],
            )
        return cls.from_state(st, e.meta_state)

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        self._tail_own = None
        n = max(0, min(self.offset, int(n)))
        self.offset -= n
        self._tl = max(0, self._tl - n)
        return n

    def memory_profile(self, token_count=None):
        return None

    def make_mask(self, N: int, return_array: bool = False, window_size: Optional[int] = None, **kwargs):
        from gmlx._vendor.mlx_lm.models.cache import create_causal_mask

        if N == 1:
            return None
        if return_array or (self.offset > 0 and window_size is not None):
            return create_causal_mask(N, offset=self.offset, window_size=window_size)
        return "causal"

    def empty(self) -> bool:
        return self.offset == 0

    def size(self) -> int:
        return self.offset

    @property
    def nbytes(self) -> int:
        return sum(
            a.nbytes
            for a in (self._kb, self._vb, self._ib, self._kt, self._vt, self._it)
            if a is not None
        )

    def to_quantized(self, group_size: int = 64, bits: int = 4):
        raise NotImplementedError(
            "NemochonkAttnCache cannot quantize: the Lightning indexer key "
            "stream has no quantized form (drop --kv-bits for nemochonk)"
        )


class BatchNemochonkAttnCache(_BaseCache):
    """Ragged batch wrapper over per-sequence ``NemochonkAttnCache`` rows."""

    kv_quant_unsupported = True
    holds_config_pools = True
    preserve_auxiliary_kv_state = True
    holds_row_caches = True

    def __init__(self, rows: List[NemochonkAttnCache] | tuple = ()):
        self.rows: List[NemochonkAttnCache] = list(rows)

    def is_single_row(self) -> bool:
        return len(self.rows) == 1

    @property
    def left_padding(self) -> mx.array:
        return mx.zeros((len(self.rows),), mx.int32)

    @property
    def offset(self) -> mx.array:
        return mx.array([r.offset for r in self.rows], mx.int32)

    @classmethod
    def merge(cls, caches) -> "BatchNemochonkAttnCache":
        rows: List[NemochonkAttnCache] = []
        for c in caches:
            if isinstance(c, BatchNemochonkAttnCache):
                rows.extend(c.rows)
            else:
                rows.append(c)
        return cls(rows)

    def extend(self, other) -> None:
        if isinstance(other, BatchNemochonkAttnCache):
            self.rows.extend(other.rows)
            other.rows.clear()
        else:
            self.rows.append(other)

    def filter(self, batch_indices) -> None:
        keep_raw = (
            batch_indices.tolist()
            if isinstance(batch_indices, mx.array)
            else list(batch_indices)
        )
        n = len(self.rows)
        keep = [int(i) + n if int(i) < 0 else int(i) for i in keep_raw]
        keep_set = set(keep)
        dropped = [r for idx, r in enumerate(self.rows) if idx not in keep_set]
        self.rows = [self.rows[i] for i in keep]
        if dropped:
            from gmlx.cache.kv_cache import release_prompt_cache

            release_prompt_cache(dropped, exclude=self.rows)

    def row_cache(self, idx: int) -> NemochonkAttnCache:
        return self.rows[int(idx)]

    def extract(self, idx: int) -> NemochonkAttnCache:
        """Return row ``idx`` as a standalone cache with detached array handles.

        The row's tail folds first so both caches hold independent handles over
        the base buffers; ``_write_base`` copies its handle before slice
        assignment, so later folds on either cache trigger copy-on-write
        without mutating the other's rows.
        """
        row = self.rows[idx]
        if getattr(row, "is_paged", False):
            det = getattr(row, "_detached_dense_copy", None)
            if callable(det):
                return det()
        row._fold()
        out = NemochonkAttnCache(row._tail_cap)
        out._kb, out._vb, out._ib = (
            None if a is None else mx.contiguous(a).__copy__()
            for a in (row._kb, row._vb, row._ib)
        )
        out.offset = row.offset
        return out

    def append_batch(self, keys: mx.array, values: mx.array, ik: mx.array) -> None:
        """Append ``[B, Hkv, L, D]`` K/V and ``[B, L, D_idx]`` ik across ``rows``."""
        B, Hkv, L, D = keys.shape
        ik_dim = ik.shape[2]
        if len(self.rows) != B:
            raise ValueError(
                f"BatchNemochonkAttnCache holds {len(self.rows)} rows, got batch {B}"
            )
        from gmlx.cache import kv_append as _kva

        can_batch_tail = (
            _kva.INPLACE
            and hasattr(_kva._kq, "kv_append_batch")
            and mx.default_device() == mx.gpu
            and L <= 8
            and all(
                not getattr(r, "is_paged", False)
                and r._kb is not None
                and L <= r._tail_cap
                for r in self.rows
            )
        )
        if can_batch_tail:
            for r in self.rows:
                r.ensure_tail((1, Hkv, L, D), (1, Hkv, L, values.shape[3]), ik_dim, keys.dtype)
            if all(
                r._tail_own is not None
                and r._tail_own[0] == id(r)
                and r._tail_own[1] is r._kt
                and r._tail_own[2] is r._vt
                and r._tail_own[3] is r._it
                and r._tail_hw == r._tl
                and r._kt.dtype == self.rows[0]._kt.dtype
                and r._vt.dtype == self.rows[0]._vt.dtype
                and r._it.dtype == self.rows[0]._it.dtype
                for r in self.rows
            ):
                tls = [r._tl for r in self.rows]
                kdt = self.rows[0]._kt.dtype
                vdt = self.rows[0]._vt.dtype
                idt = self.rows[0]._it.dtype
                k_in = keys if keys.dtype == kdt else keys.astype(kdt)
                v_in = values if values.dtype == vdt else values.astype(vdt)
                i_in = (ik if ik.dtype == idt else ik.astype(idt)).reshape(B, 1, L, ik_dim)
                kts = _kva._kq.kv_append_batch([r._kt for r in self.rows], k_in, tls)
                vts = _kva._kq.kv_append_batch([r._vt for r in self.rows], v_in, tls)
                its = _kva._kq.kv_append_batch(
                    [r._it.reshape(1, 1, r._it.shape[1], ik_dim) for r in self.rows],
                    i_in,
                    tls,
                )
                for idx, r in enumerate(self.rows):
                    kt_i = kts[idx]
                    vt_i = vts[idx]
                    it_i = its[idx].reshape(r._it.shape)
                    r._kt, r._vt, r._it = kt_i, vt_i, it_i
                    r._tail_own = (id(r), kt_i, vt_i, it_i)
                    r._tl += L
                    r._tail_hw = r._tl
                    r.offset += L
                return

        for idx, r in enumerate(self.rows):
            r.append(keys[idx : idx + 1], values[idx : idx + 1], ik[idx : idx + 1])

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = max(0, min([int(n)] + [r.offset for r in self.rows]))
        for r in self.rows:
            r.trim(n)
        return n

    def trim_rows(self, counts) -> List[int]:
        if len(counts) != len(self.rows):
            raise ValueError(
                f"trim_rows: {len(counts)} counts for {len(self.rows)} rows"
            )
        return [r.trim(int(c)) for r, c in zip(self.rows, counts)]

    def make_mask(self, N: int, return_array: bool = False, window_size: Optional[int] = None, **kwargs):
        return None if N == 1 else "causal"

    @property
    def state(self):
        return [tuple(r.lazy_arrays()) for r in self.rows]

    def size(self) -> int:
        return max((r.offset for r in self.rows), default=0)

    def empty(self) -> bool:
        return all(r.offset == 0 for r in self.rows)

    @property
    def nbytes(self) -> int:
        return sum(r.nbytes for r in self.rows)

    def to_quantized(self, group_size: int = 64, bits: int = 4):
        raise NotImplementedError(
            "BatchNemochonkAttnCache cannot quantize: the Lightning indexer "
            "key stream has no quantized form (drop --kv-bits for nemochonk)"
        )


def install_nemochonk_apc_support() -> None:
    """Register ``NemochonkAttnCache`` with mlx-vlm's disk APC store."""
    import importlib

    from gmlx.upstream.patching import link

    apc = importlib.import_module("gmlx._vendor.mlx_vlm.apc")
    if getattr(apc, "_kq_nemochonk_apc", False):
        return
    disk_cls = apc.DiskBlockStore
    stock_snap = disk_cls._snapshot_exact_cache_entry
    stock_load = disk_cls._load_exact_cache_entry
    read_tensor = apc._read_safetensors_tensor

    def snap_entry(self, c, prefix, arrays, metadata):
        if not isinstance(c, NemochonkAttnCache):
            return stock_snap(self, c, prefix, arrays, metadata)
        from gmlx.cache.paged_base import TEMPLATE_POLICY_FLAGS

        off = int(getattr(c, "offset", 0) or 0)
        metadata[f"{prefix}_kind"] = "kq_nemochonk"
        metadata[f"{prefix}_offset"] = str(off)
        for _flag in TEMPLATE_POLICY_FLAGS:
            if getattr(c, _flag, False):
                metadata[f"{prefix}_{_flag}"] = "1"
        if c.ik is None or off <= 0:
            metadata[f"{prefix}_empty"] = "1"
            return True
        if c.keys is not None and c.keys.shape[2] > 0:
            kw = min(off, int(c.keys.shape[2]))
            arrays[f"{prefix}_k"] = c.keys[..., :kw, :]
            arrays[f"{prefix}_v"] = c.values[..., :kw, :]
        arrays[f"{prefix}_ik"] = c.ik[:, : min(off, int(c.ik.shape[1])), :]
        return True

    def load_entry(
        self,
        path,
        tensor_entries,
        metadata,
        data_start,
        prefix,
        *,
        min_capacity_tokens,
        eval_targets,
        prefix_len=None,
    ):
        if metadata.get(f"{prefix}_kind") != "kq_nemochonk":
            return stock_load(
                self,
                path,
                tensor_entries,
                metadata,
                data_start,
                prefix,
                min_capacity_tokens=min_capacity_tokens,
                eval_targets=eval_targets,
                prefix_len=prefix_len,
            )
        from gmlx.cache.paged_base import TEMPLATE_POLICY_FLAGS

        out = NemochonkAttnCache()
        for _flag in TEMPLATE_POLICY_FLAGS:
            if metadata.get(f"{prefix}_{_flag}") == "1" and not getattr(
                type(out), _flag, False
            ):
                setattr(out, _flag, True)
        if metadata.get(f"{prefix}_empty") == "1":
            return out
        ik_ent = tensor_entries.get(f"{prefix}_ik")
        if ik_ent is None:
            return None
        ik = read_tensor(path, data_start, ik_ent)
        if ik is None:
            return None
        try:
            off = int(metadata.get(f"{prefix}_offset", "-1"))
        except (TypeError, ValueError):
            off = -1
        k_ent = tensor_entries.get(f"{prefix}_k")
        v_ent = tensor_entries.get(f"{prefix}_v")
        k = v = None
        if k_ent is not None and v_ent is not None:
            k = read_tensor(path, data_start, k_ent)
            v = read_tensor(path, data_start, v_ent)
            if k is None or v is None:
                return None
        if off < 0:
            off = int(k.shape[2]) if k is not None else int(ik.shape[1])
        if prefix_len is not None:
            keep = max(0, min(off, int(prefix_len)))
            ik = ik[:, :keep, :]
            if k is not None and v is not None:
                k = k[..., :keep, :]
                v = v[..., :keep, :]
            off = keep
        out._ib = mx.contiguous(ik)
        loaded = [out._ib]
        if k is not None and v is not None:
            out._kb = mx.contiguous(k)
            out._vb = mx.contiguous(v)
            loaded.extend([out._kb, out._vb])
        out._kt = out._vt = out._it = None
        out._tl = 0
        out._tail_own = None
        out.offset = off
        eval_targets.extend(loaded)
        return out

    disk_cls._snapshot_exact_cache_entry = link(snap_entry, stock_snap)
    disk_cls._load_exact_cache_entry = link(load_entry, stock_load)
    apc._kq_nemochonk_apc = True

