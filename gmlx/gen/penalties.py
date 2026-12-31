"""Presence and frequency penalties over the generated tokens.

The OpenAI ``presence_penalty`` subtracts the penalty once from every token
the response holds, and ``frequency_penalty`` subtracts it once per
occurrence. vLLM and SGLang count every token generated so far and never
the prompt, and model cards tune their values for that. The copied mlx-lm
and mlx-vlm samplers return :class:`OutputPenalty` for both.

A processor takes the decode loop's ``(tokens, logits)``: ``tokens`` is
the row's history, which ends with the last sampled token. ``context_size``
None or 0 counts the whole output in a count per vocab entry. A positive
``context_size`` counts only the last N generated tokens.

A caller that knows what it committed says so. ``anchor(n)`` marks the
history before index n as accounted for, and ``commit(ids)`` counts the
ids generated after it. A call then counts the history past the anchor for
that call only, as the speculative verify rounds need for their drafts.
``resumed(ids)`` gives a fresh processor for a row replayed as its prompt
plus ``ids``.

A caller that only passes a history gets a rule from history lengths. The
history at the first call is context, since that call scores the first
generated token. A longer history adds the tokens past the last one. A
history no longer than the last one is a rollback of drafts: the history
before its last token is unchanged, and the tokens counted after that
point are taken back out.

Counts are indexed by token id and sized to the widest logits seen, so a
drafter with a narrower vocab than its target shares the processor.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import mlx.core as mx

DEFAULT_DRY_BASE: float = 1.75
DEFAULT_DRY_ALLOWED_LENGTH: int = 2
DEFAULT_DRY_PENALTY_LAST_N: int = -1
DEFAULT_DRY_SEQUENCE_BREAKERS: tuple[str, ...] = ("\n", ":", '"', "*")
_DRY_MAX_PENALTY: float = 1e6


class OutputPenalty:
    """A presence penalty, or a frequency penalty with ``frequency=True``,
    over one row's generated tokens. ``clone`` gives a fresh processor for
    another row."""

    def __init__(self, penalty: float, context_size: int | None = None, *,
                 frequency: bool = False):
        if context_size is not None and context_size < 0:
            raise ValueError(
                f"context_size must be None or at least 0, got {context_size}")
        self.penalty = penalty
        self.context_size = context_size or None
        self.frequency = frequency
        self.reset()

    def reset(self) -> None:
        self._anchor = None     # history length accounted for, when told
        self._base = None       # otherwise the history length at the first call
        self._seen = 0          # and the history length at the last call
        self._hist = None       # and the last call's history
        self._counts = None     # [width] int32 counts of the generated tokens
        self._width = 0
        self._tail = []         # window: last generated ids outside the history
        self._seeded = []       # ids counted via _take() before _roll()

    def clone(self) -> OutputPenalty:
        return OutputPenalty(self.penalty, self.context_size,
                             frequency=self.frequency)

    def resumed(self, generated) -> OutputPenalty:
        """A fresh processor for a row replayed as its prompt followed by
        ``generated``. Its first call scores the token after the replay,
        so that history is all context, and ``generated`` is counted."""
        out = self.clone()
        out._take([int(t) for t in generated])
        return out

    def anchor(self, n: int) -> None:
        """The history before index ``n`` is accounted for. Calls count the
        history past it for that call only, until ``commit``."""
        self._anchor = n

    def commit(self, ids) -> None:
        """Count ``ids``, generated right after the anchor, and move the
        anchor past them."""
        if self._anchor is None:
            raise RuntimeError("commit before anchor")
        ids = [int(t) for t in ids]
        self._take(ids)
        self._anchor += len(ids)

    def _take(self, ids) -> None:
        if not ids:
            return
        if self.context_size is not None:
            self._tail = (self._tail + ids)[-self.context_size:]
            return
        self._seeded.extend(ids)
        self._fit(max(ids) + 1)
        self._counts = self._counts.at[mx.array(ids, dtype=mx.int32)].add(1)

    def _fit(self, width: int) -> None:
        if width <= self._width:
            return
        grow = mx.zeros((width - self._width,), dtype=mx.int32)
        self._counts = (grow if self._counts is None
                        else mx.concatenate([self._counts, grow]))
        self._width = width

    def __call__(self, tokens, logits: mx.array) -> mx.array:
        if not isinstance(tokens, mx.array):
            tokens = mx.array(tokens, dtype=mx.int32)
        tokens = tokens.reshape(-1)
        n = tokens.shape[0]
        self._fit(logits.shape[-1])
        if self._anchor is not None:
            start = self._anchor
        else:
            if self._base is None:
                self._base = n
            start = self._base
        if self.context_size is not None:
            return self._apply(logits, self._window(tokens, n, start))
        if self._anchor is None:
            self._roll(tokens, n)
            return self._apply(logits, self._counts)
        counts = self._counts
        if n > start:
            counts = counts.at[tokens[start:n]].add(1)
        return self._apply(logits, counts)

    def can_step_array(self) -> bool:
        """Whether ``step_array`` can advance this processor lazily on a
        single-token GPU array without host synchronization."""
        return (self.context_size is None
                and self._anchor is None
                and self._base is not None)

    def step_array(self, last_token: mx.array,
                   logits: mx.array) -> tuple[mx.array, mx.array]:
        """Count one lazy token array and apply the penalty without syncing
        to the host. Returns ``(penalized_logits, updated_counts)`` so the
        caller can evaluate ``updated_counts`` with the step's async eval."""
        self._fit(logits.shape[-1])
        tok = last_token.reshape((1,)).astype(mx.int32)
        counts = self._counts.at[tok].add(1)
        self._counts = counts
        self._seen += 1
        self._hist = None
        return self._apply(logits, counts), counts

    def apply_only(self, logits: mx.array) -> mx.array:
        """Apply current counts to ``logits`` without recording a new token."""
        self._fit(logits.shape[-1])
        return self._apply(logits, self._counts)

    def _roll(self, tokens, n) -> None:
        lo = max(self._base, self._seen if n > self._seen else n - 1)
        counts = self._counts
        if lo < self._seen:
            if self._hist is None:
                counts = mx.zeros((self._width,), dtype=mx.int32)
                if self._seeded:
                    counts = counts.at[mx.array(self._seeded, dtype=mx.int32)].add(1)
                if n > self._base:
                    counts = counts.at[tokens[self._base:n].astype(mx.int32)].add(1)
                self._counts, self._seen, self._hist = counts, n, tokens
                return
            counts = counts.at[self._hist[lo:self._seen]].add(-1)
        if lo < n:
            counts = counts.at[tokens[lo:n]].add(1)
        self._counts, self._seen, self._hist = counts, n, tokens

    def _window(self, tokens, n, start):
        size = self.context_size
        t = max(n - start, 0)
        parts = []
        if t < size and self._tail:
            parts.append(mx.array(self._tail[-(size - t):], dtype=mx.int32))
        if t:
            parts.append(tokens[max(start, n - size):n].astype(mx.int32))
        if not parts:
            return None
        recent = parts[0] if len(parts) == 1 else mx.concatenate(parts)
        return mx.zeros((self._width,), dtype=mx.int32).at[recent].add(1)

    def _apply(self, logits, counts):
        if counts is None:
            return logits
        counts = counts[:logits.shape[-1]]
        hits = counts if self.frequency else counts > 0
        return logits - hits.astype(logits.dtype) * self.penalty


def validate_dry_params(
    *,
    dry_multiplier: Any = 0.0,
    dry_base: Any = DEFAULT_DRY_BASE,
    dry_allowed_length: Any = DEFAULT_DRY_ALLOWED_LENGTH,
    dry_penalty_last_n: Any = DEFAULT_DRY_PENALTY_LAST_N,
    dry_sequence_breakers: Any = None,
) -> tuple[float, float, int, int, tuple[str, ...]]:
    """Validate DRY repetition penalty knobs and return normalized values."""
    if (
        isinstance(dry_multiplier, bool)
        or not isinstance(dry_multiplier, (int, float))
        or not math.isfinite(float(dry_multiplier))
        or float(dry_multiplier) < 0.0
    ):
        raise ValueError(
            f"dry_multiplier must be a finite number >= 0, got {dry_multiplier!r}"
        )
    mult = float(dry_multiplier)

    if (
        isinstance(dry_base, bool)
        or not isinstance(dry_base, (int, float))
        or not math.isfinite(float(dry_base))
        or float(dry_base) < 1.0
    ):
        raise ValueError(
            f"dry_base must be a finite number >= 1.0, got {dry_base!r}"
        )
    base = float(dry_base)

    if (
        isinstance(dry_allowed_length, bool)
        or not isinstance(dry_allowed_length, int)
        or dry_allowed_length < 1
    ):
        raise ValueError(
            "dry_allowed_length must be an integer >= 1, got "
            f"{dry_allowed_length!r}"
        )

    if (
        isinstance(dry_penalty_last_n, bool)
        or not isinstance(dry_penalty_last_n, int)
        or dry_penalty_last_n < -1
    ):
        raise ValueError(
            "dry_penalty_last_n must be an integer >= -1, got "
            f"{dry_penalty_last_n!r}"
        )

    if dry_sequence_breakers is None:
        breakers = DEFAULT_DRY_SEQUENCE_BREAKERS
    elif isinstance(dry_sequence_breakers, Sequence) and not isinstance(
        dry_sequence_breakers, (str, bytes, bytearray)
    ):
        items: list[str] = []
        for i, b in enumerate(dry_sequence_breakers):
            if not isinstance(b, str) or not b:
                raise ValueError(
                    f"dry_sequence_breakers[{i}] must be a non-empty string, "
                    f"got {b!r}"
                )
            items.append(b)
        breakers = tuple(items)
    else:
        raise ValueError(
            "dry_sequence_breakers must be a list of non-empty strings, got "
            f"{type(dry_sequence_breakers).__name__}"
        )

    return mult, base, int(dry_allowed_length), int(dry_penalty_last_n), breakers


def resolve_dry_breakers(
    tokenizer: Any,
    sequence_breakers: Sequence[str] = DEFAULT_DRY_SEQUENCE_BREAKERS,
) -> frozenset[int]:
    """Resolve DRY sequence-breaker strings onto ``tokenizer``'s token ids,
    cached per tokenizer and breaker tuple."""
    if tokenizer is None:
        return frozenset()
    from .bias_rules import _VOCAB_LOCK, vocab_table

    tbl = vocab_table(tokenizer)
    cache_key = tuple(sequence_breakers)
    with _VOCAB_LOCK:
        cached = tbl._dry_breaker_cache.get(cache_key)
        if cached is not None:
            return cached

    ids: set[int] = set(tbl.special_ids)
    breaker_set = set(sequence_breakers)
    has_newline = "\n" in breaker_set

    for b in sequence_breakers:
        for probe in (b, " " + b):
            try:
                enc = tokenizer.encode(probe, add_special_tokens=False)
            except TypeError:
                enc = tokenizer.encode(probe)
            except Exception:  # noqa: BLE001 - best-effort encode
                enc = []
            if len(enc) == 1:
                tid = int(enc[0])
                piece = tbl.texts.get(tid, "")
                # Guard against dropped/normalized characters collapsing " " + b
                # onto the bare space token.
                if piece == b or (probe != b and piece.lstrip(" ") == b):
                    ids.add(tid)

    for tid, text in tbl.texts.items():
        if not text:
            continue
        if has_newline and "\n" in text:
            ids.add(tid)
            continue
        stripped = text.lstrip(" ")
        if text in breaker_set or stripped in breaker_set:
            ids.add(tid)
    res = frozenset(ids)
    with _VOCAB_LOCK:
        if len(tbl._dry_breaker_cache) >= 64:
            tbl._dry_breaker_cache.clear()
        tbl._dry_breaker_cache[cache_key] = res
    return res


def _coerce_prompt_ids(prompt_ids: Any) -> tuple[int, ...]:
    if prompt_ids is None:
        return ()
    if hasattr(prompt_ids, "reshape") and hasattr(prompt_ids, "tolist"):
        raw = prompt_ids.reshape(-1).tolist()
        if isinstance(raw, list):
            return tuple(int(t) for t in raw)
        return (int(raw),)
    return tuple(int(t) for t in prompt_ids)


class DRYPenalty:
    """Don't Repeat Yourself (DRY) n-gram repetition penalty.

    Penalizes only tokens that would extend a repeated suffix of length
    ``>= allowed_length`` within the recent ``penalty_last_n`` tokens, stopping
    matches at ``breaker_ids``. The penalty grows exponentially as
    ``multiplier * base ** (match_len - allowed_length)``.

    Uses an incrementally maintained token buffer and 2-gram (or 1-gram when
    ``allowed_length == 1``) posting index with O(rollback) tail pops, so long
    contexts and MTP verify rounds run in O(occurrences) rather than rescanning
    the full history on every step. Assumes a single-branch append or
    tail-rollback token stream; callers switching between unrelated long
    histories should ``clone()`` a fresh instance.
    """

    def __init__(
        self,
        multiplier: float,
        base: float = DEFAULT_DRY_BASE,
        allowed_length: int = DEFAULT_DRY_ALLOWED_LENGTH,
        penalty_last_n: int = DEFAULT_DRY_PENALTY_LAST_N,
        breaker_ids: Sequence[int] | frozenset[int] = (),
        prompt_ids: Any = None,
        history_prefix: Any = None,
    ):
        mult, b, alen, last_n, _ = validate_dry_params(
            dry_multiplier=multiplier,
            dry_base=base,
            dry_allowed_length=allowed_length,
            dry_penalty_last_n=penalty_last_n,
        )
        self.multiplier = mult
        self.base = b
        self.allowed_length = alen
        self.penalty_last_n = last_n
        self.breaker_ids: frozenset[int] = frozenset(int(t) for t in breaker_ids)
        self._init_prompt_ids: tuple[int, ...] = _coerce_prompt_ids(prompt_ids)
        self._init_history_prefix: tuple[int, ...] = _coerce_prompt_ids(history_prefix)
        # Bound backward match length so worst-case work is strictly bounded
        # with identical penalty values (exponents past saturation yield
        # _DRY_MAX_PENALTY).
        if mult <= 0.0 or b <= 1.0:
            max_exp = 0
        else:
            ratio = _DRY_MAX_PENALTY / max(mult, 1e-12)
            max_exp = min(64, max(0, math.ceil(math.log(max(1.0, ratio), b))))
        self._max_match_len = alen + max_exp
        # Incremental history + inverted occurrence index.
        self._init_done: bool = False
        self._prefix: list[int] = []
        self._seq: list[int] = []
        self._occ: dict[int, list[int]] = {}
        self._pair_occ: dict[tuple[int, int], list[int]] = {}
        self._last_tokens_obj: Any = None

    def clone(self) -> DRYPenalty:
        return DRYPenalty(
            self.multiplier,
            self.base,
            self.allowed_length,
            self.penalty_last_n,
            self.breaker_ids,
            prompt_ids=self._init_prompt_ids or None,
            history_prefix=self._init_history_prefix or None,
        )

    def _push_tokens(self, new_tokens: Sequence[int]) -> None:
        seq = self._seq
        breakers = self.breaker_ids
        if self.allowed_length >= 2:
            pair_occ = self._pair_occ
            prev = seq[-1] if seq else None
            idx = len(seq)
            for tid in new_tokens:
                seq.append(tid)
                if prev is not None and prev not in breakers and tid not in breakers:
                    bucket = pair_occ.get((prev, tid))
                    if bucket is None:
                        pair_occ[(prev, tid)] = [idx]
                    else:
                        bucket.append(idx)
                prev = tid
                idx += 1
        else:
            occ = self._occ
            idx = len(seq)
            for tid in new_tokens:
                seq.append(tid)
                if tid not in breakers:
                    bucket = occ.get(tid)
                    if bucket is None:
                        occ[tid] = [idx]
                    else:
                        bucket.append(idx)
                idx += 1

    def _pop_to(self, target_len: int) -> None:
        seq = self._seq
        breakers = self.breaker_ids
        if self.allowed_length >= 2:
            pair_occ = self._pair_occ
            while len(seq) > target_len:
                idx = len(seq) - 1
                tid = seq.pop()
                if idx >= 1:
                    prev = seq[idx - 1]
                    if prev not in breakers and tid not in breakers:
                        key = (prev, tid)
                        bucket = pair_occ.get(key)
                        if bucket:
                            bucket.pop()
                            if not bucket:
                                del pair_occ[key]
        else:
            occ = self._occ
            while len(seq) > target_len:
                seq_idx = len(seq) - 1
                tid = seq.pop()
                if tid not in breakers:
                    bucket = occ.get(tid)
                    if bucket:
                        bucket.pop()
                        if not bucket:
                            del occ[tid]
                _ = seq_idx

    def _sync(self, tokens: Any) -> None:
        from .bias_rules import _seq_len, _slice_range

        is_mx = isinstance(tokens, mx.array)
        if is_mx and tokens is self._last_tokens_obj and self._init_done:
            return

        raw_len = _seq_len(tokens)
        if not self._init_done:
            # Callers such as speak.stream_speech start with an empty token list,
            # chunked-prefill callers (mlx_lm.generate_step, single-stream VLM)
            # pass only [prompt_ids[-1]] on step 0, and serve/MTP pass the full
            # turn prompt. On multi-turn cached chat, history_prefix holds the
            # earlier turns missing from the current turn's input_ids.
            if self._init_prompt_ids and raw_len == 0:
                pref = self._init_prompt_ids
                if self.penalty_last_n > 0 and len(pref) > self.penalty_last_n:
                    pref = pref[-self.penalty_last_n :]
                self._prefix = list(pref)
                self._push_tokens(self._prefix)
            elif len(self._init_prompt_ids) >= 2 and raw_len == 1:
                first = _slice_range(tokens, 0, 1)
                if first and first[0] == self._init_prompt_ids[-1]:
                    pref = self._init_prompt_ids[:-1]
                    if self.penalty_last_n > 0 and len(pref) > self.penalty_last_n:
                        pref = pref[-self.penalty_last_n :]
                    self._prefix = list(pref)
                    self._push_tokens(self._prefix)
            elif self._init_history_prefix and self._init_prompt_ids:
                hist_len = len(self._init_history_prefix)
                turn_len = len(self._init_prompt_ids) - hist_len
                if turn_len > 0 and raw_len >= turn_len:
                    already_full = (
                        raw_len >= len(self._init_prompt_ids)
                        and tuple(_slice_range(tokens, 0, len(self._init_prompt_ids)))
                        == self._init_prompt_ids
                    )
                    if not already_full:
                        head = _slice_range(tokens, 0, turn_len)
                        if head and tuple(head) == self._init_prompt_ids[hist_len:]:
                            pref = self._init_history_prefix
                            if self.penalty_last_n > 0 and len(pref) > self.penalty_last_n:
                                pref = pref[-self.penalty_last_n :]
                            self._prefix = list(pref)
                            self._push_tokens(self._prefix)
            self._init_done = True

        pref_len = len(self._prefix)
        raw_cur = len(self._seq) - pref_len

        if raw_cur == 0:
            common_raw = 0
            added = _slice_range(tokens, 0, raw_len)
        elif raw_len <= 128 and raw_cur <= 128:
            raw_seq = _slice_range(tokens, 0, raw_len)
            lim = min(raw_cur, len(raw_seq))
            common_raw = 0
            while (
                common_raw < lim
                and self._seq[pref_len + common_raw] == raw_seq[common_raw]
            ):
                common_raw += 1
            added = raw_seq[common_raw:]
        elif raw_len >= raw_cur:
            w = min(8, raw_cur)
            probe = _slice_range(tokens, raw_cur - w, raw_len)
            if probe[:w] == self._seq[pref_len + raw_cur - w : pref_len + raw_cur]:
                common_raw = raw_cur
                added = probe[w:]
            else:
                common_raw, added = self._find_rollback(tokens, pref_len, raw_cur, raw_len)
        else:
            common_raw, added = self._find_rollback(tokens, pref_len, raw_cur, raw_len)

        if common_raw < raw_cur:
            self._pop_to(pref_len + common_raw)
        if added:
            self._push_tokens(added)
        self._last_tokens_obj = tokens if is_mx else None

    def _find_rollback(
        self, tokens: Any, pref_len: int, raw_cur: int, raw_len: int
    ) -> tuple[int, list[int]]:
        from .bias_rules import _slice_range

        hi = min(raw_cur, raw_len)
        step = 16
        common_raw = 0
        while hi > 0:
            lo = max(0, hi - step)
            seg = _slice_range(tokens, lo, hi)
            ref = self._seq[pref_len + lo : pref_len + hi]
            if seg == ref:
                common_raw = hi
                break
            first_bad = next(
                (idx for idx, (a, b) in enumerate(zip(seg, ref)) if a != b),
                len(seg),
            )
            if lo == 0 or first_bad >= 8:
                common_raw = lo + first_bad
                break
            hi = lo + first_bad
            step = min(step * 2, 4096)
        return common_raw, _slice_range(tokens, common_raw, raw_len)

    def __call__(self, tokens: Any, logits: mx.array) -> mx.array:
        if self.multiplier == 0.0 or self.penalty_last_n == 0 or tokens is None:
            return logits
        self._sync(tokens)

        seq = self._seq
        n = len(seq)
        window_start = max(0, n - self.penalty_last_n) if self.penalty_last_n > 0 else 0
        allowed = self.allowed_length
        if n - window_start <= allowed:
            return logits
        end = n - 1
        last_tok = seq[end]
        breakers = self.breaker_ids
        if last_tok in breakers:
            return logits

        if allowed >= 2:
            prev_tok = seq[end - 1]
            if prev_tok in breakers:
                return logits
            positions = self._pair_occ.get((prev_tok, last_tok))
            min_i = window_start + 1
            init_m = 2
        else:
            positions = self._occ.get(last_tok)
            min_i = window_start
            init_m = 1

        if not positions:
            return logits

        max_match: dict[int, int] = {}
        max_len = self._max_match_len
        for p_idx in range(len(positions) - 1, -1, -1):
            i = positions[p_idx]
            if i >= end:
                continue
            if i < min_i:
                break
            next_tok = seq[i + 1]
            if next_tok in breakers:
                continue
            prev_best = max_match.get(next_tok, 0)
            if prev_best >= max_len:
                continue
            m = init_m
            while (
                m < max_len
                and i - m >= window_start
                and seq[i - m] == seq[end - m]
                and seq[i - m] not in breakers
            ):
                m += 1
            if m >= allowed and m > prev_best:
                max_match[next_tok] = m

        if not max_match:
            return logits

        vocab = logits.shape[-1]
        cap = 1e4 if logits.dtype == mx.float16 else _DRY_MAX_PENALTY
        indices: list[int] = []
        penalties: list[float] = []
        for tid, m in sorted(max_match.items()):
            if not (0 <= tid < vocab):
                continue
            exp = m - allowed
            try:
                pen = self.multiplier * (self.base ** min(exp, 64))
            except OverflowError:
                pen = cap
            if not math.isfinite(pen) or pen > cap:
                pen = cap
            indices.append(tid)
            penalties.append(-pen)

        if not indices:
            return logits
        idx_arr = mx.array(indices, dtype=mx.int32)
        val_arr = mx.array(penalties, dtype=logits.dtype)
        return logits.at[..., idx_arr].add(val_arr)


def make_dry_penalty(
    tokenizer: Any,
    *,
    dry_multiplier: float = 0.0,
    dry_base: float = DEFAULT_DRY_BASE,
    dry_allowed_length: int = DEFAULT_DRY_ALLOWED_LENGTH,
    dry_penalty_last_n: int = DEFAULT_DRY_PENALTY_LAST_N,
    dry_sequence_breakers: Sequence[str] | None = None,
    prompt_ids: Any = None,
    history_prefix: Any = None,
) -> DRYPenalty | None:
    """Build a :class:`DRYPenalty` processor, or ``None`` when disabled."""
    mult, base, alen, last_n, breakers = validate_dry_params(
        dry_multiplier=dry_multiplier,
        dry_base=dry_base,
        dry_allowed_length=dry_allowed_length,
        dry_penalty_last_n=dry_penalty_last_n,
        dry_sequence_breakers=dry_sequence_breakers,
    )
    if mult == 0.0 or last_n == 0:
        return None
    breaker_ids = resolve_dry_breakers(tokenizer, breakers)
    return DRYPenalty(
        multiplier=mult,
        base=base,
        allowed_length=alen,
        penalty_last_n=last_n,
        breaker_ids=breaker_ids,
        prompt_ids=prompt_ids,
        history_prefix=history_prefix,
    )
