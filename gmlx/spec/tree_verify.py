# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Lossless 2-branch micro-tree verification for speculative decoding.

Verifies a main draft chain [d0, ..., d_{k-1}] together with a position-0
runner-up branch [alt0] (or [alt0, alt1]) in a single target forward pass of
width L = 1 + k + len(alt) <= 8.

Only pure-attention, MLA, and sliding-window targets with plain KVCache or
RotatingKVCache stacks are eligible (see ``supports_tree_verify``). Targets
with recurrent layers (GDN, Mamba2, ShortConv) or multi-token pooling caches
(DeepSeek-V4/V4.1) are excluded because a single forward pass cannot branch a
sequential recurrence or paired pool window.

Both greedy and stochastic acceptance preserve the exact target distribution:
- Greedy accepts the alt branch iff target argmax at pos 0 equals alt0.
- Stochastic uses exact SpecInfer sequential rejection sampling: if d0 rejects
  against (p0, q0), alt0 is tested against the normalized residual
  p1 = norm(max(0, p0 - q0)) and its proposal q1 (either without-replacement
  q0 without d0, or point mass on alt0), with exact second residual
  p2 = norm(max(0, p1 - q1)) on rejection.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import mlx.core as mx

from gmlx.cache.kv_cache import KVCache, RotatingKVCache, TREE_UNDO_WIDTH

MAX_TREE_WIDTH = TREE_UNDO_WIDTH


def tree_verify_enabled() -> bool:
    """Return True when GMLX_SPEC_TREE_VERIFY is enabled (default on)."""
    return os.environ.get("GMLX_SPEC_TREE_VERIFY", "1").strip() != "0"


def supports_tree_verify(lm: Any, prompt_cache: Sequence[Any]) -> bool:
    """Return True when ``lm`` and ``prompt_cache`` can safely run a single-row
    2-branch micro-tree verification pass.

    Excludes recurrent architectures (GDN, Mamba2, ShortConv), pooling caches
    (DS4PoolingCache / CacheList), batched caches, and quantized KV caches.
    """
    if not tree_verify_enabled() or not prompt_cache:
        return False
    if getattr(lm, "has_recurrent_layers", False):
        return False
    if getattr(lm, "_dspark_capture", None) is not None:
        return False
    for entry in prompt_cache:
        if type(entry) is KVCache:
            continue
        if type(entry) is RotatingKVCache:
            if int(getattr(entry, "keep", 0) or 0) != 0:
                return False
            continue
        return False
    return True


@dataclass(frozen=True)
class TwoBranchTree:
    """Two-branch micro-tree rooted at the round's bonus token (slot 0).

    Slot layout:
      slot 0         : bonus token (logical pos past_len + 0)
      slots 1..k     : main_tokens[0..k-1] (logical pos past_len + 1..k)
      slot k + 1     : alt_tokens[0] (logical pos past_len + 1, parent slot 0)
      slot k + 2     : optional alt_tokens[1] (logical pos past_len + 2, parent k + 1)
    """

    main_tokens: Tuple[int, ...]
    alt_tokens: Tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.main_tokens:
            raise ValueError("TwoBranchTree requires at least one main draft token")
        if not 1 <= len(self.alt_tokens) <= 2:
            raise ValueError(
                f"TwoBranchTree expects 1 or 2 alt tokens, got {len(self.alt_tokens)}"
            )
        if self.alt_tokens[0] == self.main_tokens[0]:
            raise ValueError("alt_tokens[0] must differ from main_tokens[0]")
        if self.width > MAX_TREE_WIDTH:
            raise ValueError(
                f"TwoBranchTree width {self.width} exceeds MAX_TREE_WIDTH={MAX_TREE_WIDTH}"
            )

    @property
    def main_len(self) -> int:
        return len(self.main_tokens)

    @property
    def alt_len(self) -> int:
        return len(self.alt_tokens)

    @property
    def width(self) -> int:
        return 1 + len(self.main_tokens) + len(self.alt_tokens)

    def verify_tokens(
        self, bonus_token: int, dtype: mx.Dtype = mx.int32
    ) -> mx.array:
        """Return [1, L] verify input ids."""
        seq = [int(bonus_token), *self.main_tokens, *self.alt_tokens]
        return mx.array([seq], dtype=dtype)

    def tree_positions(self, past_len: int) -> mx.array:
        """Return [L] int32 absolute RoPE positions for each tree slot."""
        p = int(past_len)
        pos = [p + j for j in range(1 + self.main_len)]
        for a in range(self.alt_len):
            pos.append(p + 1 + a)
        return mx.array(pos, dtype=mx.int32)

    def tree_mask(
        self, past_len: int, window_size: Optional[int] = None
    ) -> mx.array:
        """Return [1, 1, L, past_len + L] bool attention mask.

        Past keys sit in columns [0, past_len) and new tree slots sit in
        [past_len, past_len + L). When ``window_size`` is set, each slot's
        attention to past keys respects its logical distance from past keys.
        """
        p = int(past_len)
        k = self.main_len
        L = self.width
        S = p + L
        rows: List[List[bool]] = []
        # Slot 0 and main chain slots 1..k
        for j in range(1 + k):
            row = [False] * S
            # Logical distance from past column c to slot j is (p + j) - c.
            lo = 0 if window_size is None else max(0, p + j - window_size + 1)
            for c in range(lo, p):
                row[c] = True
            for c in range(j + 1):
                row[p + c] = True
            rows.append(row)
        # Alt branch slots k+1 (and optional k+2)
        for a in range(self.alt_len):
            logical_j = 1 + a
            row = [False] * S
            lo = (
                0
                if window_size is None
                else max(0, p + logical_j - window_size + 1)
            )
            for c in range(lo, p):
                row[c] = True
            row[p] = True  # root bonus slot 0
            for prev_a in range(a + 1):
                row[p + 1 + k + prev_a] = True
            rows.append(row)
        return mx.array(rows, dtype=mx.bool_).reshape(1, 1, L, S)


def build_two_branch_tree(
    main_tokens: Sequence[int],
    alt0: int,
    alt1: Optional[int] = None,
    *,
    max_width: int = MAX_TREE_WIDTH,
) -> Optional[TwoBranchTree]:
    """Build a TwoBranchTree fitting within ``max_width``, trimming the main
    tail if needed. Returns None when ``alt0`` duplicates ``main_tokens[0]``
    or no main token fits beside the alt branch."""
    main = [int(t) for t in main_tokens]
    if not main or int(alt0) == main[0]:
        return None
    alt = (int(alt0),) if alt1 is None else (int(alt0), int(alt1))
    room = min(int(max_width), MAX_TREE_WIDTH) - 1 - len(alt)
    if room < 1:
        return None
    return TwoBranchTree(tuple(main[:room]), alt)


def tree_accept_greedy(
    target_tokens: Sequence[int],
    tree: TwoBranchTree,
    budget: int,
) -> Tuple[List[int], List[int], bool]:
    """Exact greedy tree verification.

    ``target_tokens`` holds length ``tree.width`` argmax token ids for each
    slot in ``tree``. Returns ``(emitted_tokens, keep_slots, used_alt)`` where
    ``keep_slots`` lists the verify-slot indices whose KV entries belong to the
    accepted path (excluding the newly emitted bonus token, which has not yet
    entered the cache).
    """
    k = tree.main_len
    if len(target_tokens) != tree.width:
        raise ValueError(
            f"expected {tree.width} target tokens, got {len(target_tokens)}"
        )
    if budget <= 0:
        return [], [], False

    t0 = int(target_tokens[0])
    if t0 == tree.main_tokens[0]:
        acc = 1
        while acc < k and int(target_tokens[acc]) == tree.main_tokens[acc]:
            acc += 1
        emitted = list(tree.main_tokens[:acc]) + [int(target_tokens[acc])]
        emitted = emitted[:budget]
        return emitted, list(range(len(emitted))), False

    if t0 == tree.alt_tokens[0]:
        alt_base = 1 + k
        if (
            tree.alt_len == 2
            and int(target_tokens[alt_base]) == tree.alt_tokens[1]
        ):
            emitted = [
                tree.alt_tokens[0],
                tree.alt_tokens[1],
                int(target_tokens[alt_base + 1]),
            ][:budget]
            all_slots = [0, alt_base, alt_base + 1]
        else:
            emitted = [tree.alt_tokens[0], int(target_tokens[alt_base])][:budget]
            all_slots = [0, alt_base]
        return emitted, all_slots[: len(emitted)], True

    return [t0][:budget], [0], False


def _dense_prob(row: Optional[mx.array], vocab: int) -> Optional[mx.array]:
    if row is None:
        return None
    if hasattr(row, "to_dense"):
        return row.to_dense(mx.float32)
    return row.astype(mx.float32)


def _point_mass(tok: int, vocab: int) -> mx.array:
    return (mx.arange(vocab, dtype=mx.int32) == int(tok)).astype(mx.float32)


def _norm_residual(p: mx.array, q: mx.array) -> mx.array:
    res = mx.maximum(p - q, 0.0)
    z = mx.sum(res)
    return mx.where(z > 0, res / z, p)


def _sample_from_prob(prob: mx.array) -> int:
    # Clamp tiny negative zeros and sample in float32 log-domain.
    safe = mx.maximum(prob, 0.0)
    logp = mx.where(safe > 0, mx.log(safe), mx.array(-1e30, dtype=mx.float32))
    return int(mx.random.categorical(logp).item())


def without_replacement_q(q0: mx.array, dropped_tok: int) -> mx.array:
    """Return q0 conditioned on token != dropped_tok (normalized float32)."""
    qf = q0.to_dense(mx.float32) if hasattr(q0, "to_dense") else q0.astype(mx.float32)
    V = int(qf.shape[-1])
    mask = mx.arange(V, dtype=mx.int32) != int(dropped_tok)
    rem = mx.where(mask, qf, 0.0)
    z = mx.sum(rem)
    fallback = 1 if int(dropped_tok) == 0 and V > 1 else 0
    return mx.where(z > 0, rem / z, _point_mass(fallback, V))


def tree_accept_stochastic(
    sampler: Any,
    logits: mx.array,
    tree: TwoBranchTree,
    main_q: Sequence[Optional[mx.array]],
    *,
    alt_q0: Optional[mx.array] = None,
    alt_q1: Optional[mx.array] = None,
    budget: int = 8,
) -> Tuple[List[int], List[int], bool]:
    """Exact lossless SpecInfer stochastic tree rejection sampling.

    ``logits`` has shape [L, V] (or [1, L, V]) with L == tree.width.
    ``main_q[j]`` is the proposal distribution for ``tree.main_tokens[j]``
    (None means point mass on that token).
    ``alt_q0`` is the proposal distribution from which ``tree.alt_tokens[0]``
    was drawn (None means point mass on ``alt_tokens[0]``, which is also exact
    for deterministic top-2 selection).
    ``alt_q1`` is the proposal distribution for ``tree.alt_tokens[1]`` when
    ``tree.alt_len == 2``.

    Returns ``(emitted_tokens, keep_slots, used_alt)``.
    """
    from .speculative import _stoch_target_probs

    if logits.ndim == 3:
        logits = logits[0]
    L, V = int(logits.shape[0]), int(logits.shape[1])
    if L != tree.width:
        raise ValueError(f"expected logits width {tree.width}, got {L}")
    if budget <= 0:
        return [], [], False

    p = _stoch_target_probs(sampler, logits)  # [L, V] float32
    k = tree.main_len

    # Position 0: test main_tokens[0] against (p[0], q0).
    d0 = tree.main_tokens[0]
    q0 = _dense_prob(main_q[0], V) if main_q and main_q[0] is not None else _point_mass(d0, V)
    u0 = float(mx.random.uniform().item())
    p0_d0 = float(p[0, d0].item())
    q0_d0 = float(q0[d0].item())

    if u0 * q0_d0 < p0_d0:
        # Accepted d0: walk the remaining main chain with standard Leviathan steps.
        emitted = [d0]
        acc = 1
        for j in range(1, k):
            dj = tree.main_tokens[j]
            qj = (
                _dense_prob(main_q[j], V)
                if j < len(main_q) and main_q[j] is not None
                else _point_mass(dj, V)
            )
            uj = float(mx.random.uniform().item())
            if uj * float(qj[dj].item()) < float(p[j, dj].item()):
                emitted.append(dj)
                acc += 1
            else:
                res_j = _norm_residual(p[j], qj)
                emitted.append(_sample_from_prob(res_j))
                emitted = emitted[:budget]
                return emitted, list(range(min(len(emitted), acc + 1))), False
        # All main drafts accepted: draw bonus from p[k].
        emitted.append(_sample_from_prob(p[k]))
        emitted = emitted[:budget]
        return emitted, list(range(min(len(emitted), k + 1))), False

    # Rejected d0: form exact normalized residual p1 = norm(max(0, p[0] - q0)).
    p1 = _norm_residual(p[0], q0)
    a0 = tree.alt_tokens[0]
    qa0 = _dense_prob(alt_q0, V) if alt_q0 is not None else _point_mass(a0, V)
    u1 = float(mx.random.uniform().item())
    if u1 * float(qa0[a0].item()) < float(p1[a0].item()):
        # Rescued by alt0.
        alt_base = 1 + k
        if tree.alt_len == 2:
            a1 = tree.alt_tokens[1]
            qa1 = _dense_prob(alt_q1, V) if alt_q1 is not None else _point_mass(a1, V)
            u2 = float(mx.random.uniform().item())
            if u2 * float(qa1[a1].item()) < float(p[alt_base, a1].item()):
                bonus = _sample_from_prob(p[alt_base + 1])
                emitted = [a0, a1, bonus][:budget]
                all_slots = [0, alt_base, alt_base + 1]
                return emitted, all_slots[: len(emitted)], True
            res_a1 = _norm_residual(p[alt_base], qa1)
            emitted = [a0, _sample_from_prob(res_a1)][:budget]
            return emitted, [0, alt_base][: len(emitted)], True
        bonus = _sample_from_prob(p[alt_base])
        emitted = [a0, bonus][:budget]
        return emitted, [0, alt_base][: len(emitted)], True

    # Both d0 and alt0 rejected: draw from exact second residual p2.
    p2 = _norm_residual(p1, qa0)
    return [_sample_from_prob(p2)][:budget], [0], False


def compact_tree_kv_cache(
    prompt_cache: Sequence[Any],
    keep_slots: Sequence[int],
    total_len: int,
) -> None:
    """Compact each cache layer after a width-``total_len`` tree verify so only
    ``keep_slots`` remain appended after the pre-verify state.

    When ``keep_slots`` is a contiguous prefix ``[0, ..., m-1]``, delegates to
    standard ``trim(total_len - m)``. When the alt branch won (non-contiguous
    slots like ``[0, k+1]``), compacts ``KVCache`` in place and replays the
    selected slots through ``RotatingKVCache``'s undo stash (exact past
    ``sliding_window`` wrap).
    """
    keep = [int(s) for s in keep_slots]
    L = int(total_len)
    if keep == list(range(len(keep))):
        drop = L - len(keep)
        if drop > 0:
            for c in prompt_cache:
                if c.trim(drop) != drop:
                    raise RuntimeError(
                        f"tree verify rollback: {type(c).__name__}.trim({drop}) refused"
                    )
        return

    from gmlx.cache import kv_append
    from gmlx.cache.kv_cache import _UNDO_ARMED, set_undo_armed

    idx = mx.array(keep, dtype=mx.int32)
    for c in prompt_cache:
        if type(c) is KVCache:
            past = int(c.offset) - L
            if past < 0:
                raise RuntimeError(
                    f"KVCache offset {c.offset} smaller than tree width {L}"
                )
            sel_k = mx.take(c.keys[..., past : past + L, :], idx, axis=2)
            sel_v = mx.take(c.values[..., past : past + L, :], idx, axis=2)
            # Copy array handles before slice assign so any external holder of
            # the old arrays keeps its view via MLX CoW, and release _kv_own.
            kv_append.release(c)
            c.keys = c.keys.__copy__()
            c.values = c.values.__copy__()
            c.keys[..., past : past + len(keep), :] = sel_k
            c.values[..., past : past + len(keep), :] = sel_v
            c.offset = past + len(keep)
        elif type(c) is RotatingKVCache:
            undo = getattr(c, "_mtp_undo", None)
            if undo is None:
                raise RuntimeError(
                    "RotatingKVCache tree compaction requires an armed undo "
                    "stash (call set_undo_armed(True, max_width=TREE_UNDO_WIDTH) "
                    "around the verify forward)"
                )
            snap, stashed_k, stashed_v = undo
            kv_append.release_ring(c)
            for field_name, val in snap.items():
                if isinstance(val, mx.array):
                    val = val.__copy__()
                setattr(c, field_name, val)
            c._mtp_undo = None
            sel_k = mx.take(stashed_k, idx, axis=2)
            sel_v = mx.take(stashed_v, idx, axis=2)
            was_armed = bool(getattr(_UNDO_ARMED, "value", False))
            prev_w = getattr(_UNDO_ARMED, "max_width", TREE_UNDO_WIDTH)
            if was_armed:
                set_undo_armed(False)
            try:
                RotatingKVCache.update_and_fetch(c, sel_k, sel_v)
            finally:
                if was_armed:
                    set_undo_armed(True, max_width=prev_w)
        else:
            raise TypeError(
                f"compact_tree_kv_cache only supports KVCache and RotatingKVCache, "
                f"got {type(c).__name__}"
            )
