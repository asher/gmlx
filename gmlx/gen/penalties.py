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
    """Resolve DRY sequence-breaker strings onto ``tokenizer``'s token ids."""
    if tokenizer is None:
        return frozenset()
    from .bias_rules import vocab_table

    tbl = vocab_table(tokenizer)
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
                ids.add(int(enc[0]))

    for tid, text in tbl.texts.items():
        if not text:
            continue
        if has_newline and "\n" in text:
            ids.add(tid)
            continue
        stripped = text.lstrip(" ")
        if text in breaker_set or stripped in breaker_set:
            ids.add(tid)
    return frozenset(ids)


class DRYPenalty:
    """Don't Repeat Yourself (DRY) n-gram repetition penalty.

    Penalizes only tokens that would extend a repeated suffix of length
    ``>= allowed_length`` within the recent ``penalty_last_n`` tokens, stopping
    matches at ``breaker_ids``. The penalty grows exponentially as
    ``multiplier * base ** (match_len - allowed_length)``.

    Purely stateless over the passed ``tokens`` history, so it works identically
    on plain decode, batched serving, and MTP speculative verify rounds.
    """

    def __init__(
        self,
        multiplier: float,
        base: float = DEFAULT_DRY_BASE,
        allowed_length: int = DEFAULT_DRY_ALLOWED_LENGTH,
        penalty_last_n: int = DEFAULT_DRY_PENALTY_LAST_N,
        breaker_ids: Sequence[int] | frozenset[int] = (),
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
        # Bound backward match length so worst-case work is strictly O(L) with
        # identical penalty values (exponents past saturation yield _DRY_MAX_PENALTY).
        if mult <= 0.0 or b <= 1.0:
            max_exp = 0
        else:
            ratio = _DRY_MAX_PENALTY / max(mult, 1e-12)
            max_exp = min(64, max(0, math.ceil(math.log(max(1.0, ratio), b))))
        self._max_match_len = alen + max_exp

    def clone(self) -> DRYPenalty:
        return DRYPenalty(
            self.multiplier,
            self.base,
            self.allowed_length,
            self.penalty_last_n,
            self.breaker_ids,
        )

    def __call__(self, tokens: Any, logits: mx.array) -> mx.array:
        if self.multiplier == 0.0 or self.penalty_last_n == 0 or tokens is None:
            return logits
        if isinstance(tokens, mx.array):
            flat = tokens.reshape(-1)
            n_total = flat.shape[0]
            if n_total <= self.allowed_length:
                return logits
            if self.penalty_last_n > 0 and n_total > self.penalty_last_n:
                flat = flat[n_total - self.penalty_last_n :]
            raw_list: Any = flat.tolist()
            seq = (
                [int(t) for t in raw_list]
                if isinstance(raw_list, list)
                else [int(raw_list)]
            )
        else:
            seq = [int(t) for t in tokens]
            if self.penalty_last_n > 0 and len(seq) > self.penalty_last_n:
                seq = seq[-self.penalty_last_n :]

        n = len(seq)
        if n <= self.allowed_length:
            return logits
        end = n - 1
        last_tok = seq[end]
        breakers = self.breaker_ids
        if last_tok in breakers:
            return logits

        max_match: dict[int, int] = {}
        allowed = self.allowed_length
        max_len = self._max_match_len
        for i in range(end - 1, -1, -1):
            if seq[i] != last_tok:
                continue
            next_tok = seq[i + 1]
            if next_tok in breakers:
                continue
            m = 1
            while (
                m < max_len
                and i - m >= 0
                and seq[i - m] == seq[end - m]
                and seq[i - m] not in breakers
            ):
                m += 1
            if m >= allowed:
                prev = max_match.get(next_tok, 0)
                if m > prev:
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
    )
