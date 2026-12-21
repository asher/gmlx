"""Context copy: speculative drafts taken from the prompt.

When the newest tokens of a generation also occur in the prompt, the prompt
tokens that follow that occurrence are a cheap draft. A round that copies
them verifies the copied run in place of the drafter's block, with the same
acceptance rule: an exact match at temperature 0, and under the stochastic
walk a copied token is a proposal with all its mass on one token. The
drafter still ingests the committed positions, so it drafts the next round
from full context.

The prompt index (``PromptIndex``) hashes every ``KEY``-token run of the
prompt in one vectorized pass, built while the prefill runs. A lookup takes
the generation's last ``KEY`` tokens and prefers the candidate whose
agreement with the generation runs furthest back, then the latest one.

A copy can run longer than the drafter's block. A verify wider than a
drafter round runs other kernels, whose rounding can pick a different
token where the target's top two candidates nearly tie, so the output can
differ from a run without copies from there on. ``GMLX_CONTEXT_COPY_MAX``
at a block drafter's draft length keeps it token-identical on most targets,
not on Qwen4. A copy is never wider than the target can roll back
(``spec_rollback_width``) and, unless ``GMLX_CONTEXT_COPY_MAX`` is set,
verifies within the rows the target runs at its narrow cost
(``spec_copy_rows``). Where the cap or the rollback leaves less than
``SHORTEST_USEFUL`` tokens, the request does not copy.

Copy length adapts per request. At temperature 0, a copy round that is
accepted whole doubles the next copy, up to the longest, and a copy round
can add at least twice the tokens of an average drafter round. When
sampling, a copied token survives with the target's probability of it, so
whole accepts come in shorter runs. The copy stops where the chance that a
copied token survives falls under ``KEEP``, and runs only when the tokens
it is expected to add reach ``SAMPLED_MARGIN`` times a drafter round's.
The chance comes from the request's copy rounds, whose record fades as
drafter rounds pass, and, at each lookup, from how far back the generated
tokens already repeat the prompt before the match: a sampled token that
equals the prompt's is the same event as a copied token that survives. A drafter that adds many tokens a round therefore
still copies verbatim text, which no prior alone would let it try.

A round that keeps under a quarter of its copy, or that yields fewer tokens
per second than the request's drafter rounds, is a misfire: copying pauses
for a number of tokens that doubles with each misfire in a row, and at
temperature 0 the length starts over. The rate test and the floors matter for block
drafters, whose rounds verify a nearly accepted block for one drafter pass:
a wide copy verify that keeps a few tokens costs more than it saves.
"""

from __future__ import annotations

import math
import os
from collections import deque
from collections.abc import Sequence

import numpy as np

KEY = 6             # tokens that must match to propose a copy
REACH = 16          # tokens compared when ranking candidates
EVIDENCE = 64       # tokens compared to measure a match (sampling)
START = 8           # first copy length
LONGEST = 24        # default longest copy
# Upper bound of GMLX_CONTEXT_COPY_MAX. A target's rollback width
# (copy_limit) can bind first.
CEILING = 31
SHORTEST_USEFUL = 4  # copies shorter than this are not worth a round
CANDIDATES = 32     # latest candidate positions ranked per lookup
PAUSE = 16          # tokens without copies after a first misfire
PAUSE_MAX = 1024
RATE_WEIGHT = 0.25  # weight of the newest drafter round in its averages
# Sampling only.
KEEP = 0.3          # least survival chance worth a copied position
PRIOR_KEPT = 14.0   # prior of the per-token copy accept rate, 7 in 8
PRIOR_LOST = 2.0
DECAY = 0.9         # weight of older copy rounds in the accept rate
FORGET = 0.98       # weight the copy rounds keep per drafter round
SAMPLED_MARGIN = 1.5

_MUL = np.uint64(0x9E3779B97F4A7C15)


def context_copy_enabled(drafter) -> bool:
    """GMLX_CONTEXT_COPY ``1`` or ``0`` sets it for every model; unset, the
    model's ``context_copy`` config key decides (stamped on the drafter at
    load)."""
    raw = os.environ.get("GMLX_CONTEXT_COPY", "").strip().lower()
    if raw in ("1", "on", "true", "yes"):
        return True
    if raw in ("0", "off", "false", "no"):
        return False
    return bool(getattr(drafter, "context_copy", False))


def _copy_max_env() -> int | None:
    """GMLX_CONTEXT_COPY_MAX, or None when it is unset or not a number."""
    try:
        return int(os.environ["GMLX_CONTEXT_COPY_MAX"])
    except (KeyError, ValueError):
        return None


def longest_copy() -> int:
    """GMLX_CONTEXT_COPY_MAX, clamped to 2..CEILING."""
    n = _copy_max_env()
    return max(2, min(LONGEST if n is None else n, CEILING))


def target_copy_limit(lm) -> int | None:
    """Longest copy the target's rollback can undo after a partial accept:
    ``spec_rollback_width`` less the bonus position, or None for a target
    that undoes any width."""
    width = getattr(lm, "spec_rollback_width", None)
    return None if width is None else int(width) - 1


def target_copy_rows(lm) -> int | None:
    """Rows a verify of the target runs at its narrow cost
    (``spec_copy_rows``), which a copy verifies within unless
    GMLX_CONTEXT_COPY_MAX is set, or None when the target declares none."""
    rows = getattr(lm, "spec_copy_rows", None)
    return None if rows is None else int(rows)


def copy_limit(lm) -> int | None:
    """The longest copy for this target, or None when its rollback, its
    narrow verify rows or GMLX_CONTEXT_COPY_MAX leave no useful copy."""
    cap = longest_copy()
    rows = target_copy_rows(lm)
    if rows is not None and _copy_max_env() is None:
        cap = min(cap, rows - 1)
    rollback = target_copy_limit(lm)
    if rollback is not None:
        cap = min(cap, rollback)
    return cap if cap >= SHORTEST_USEFUL else None


def copy_off_reason(lm) -> str | None:
    """Why ``copy_limit`` turns copying off for this target, or None."""
    if longest_copy() < SHORTEST_USEFUL:
        return f"GMLX_CONTEXT_COPY_MAX is under {SHORTEST_USEFUL}"
    if copy_limit(lm) is None:
        rollback = target_copy_limit(lm)
        if rollback is not None and rollback < SHORTEST_USEFUL:
            return (f"the model cannot roll back a copy of "
                    f"{SHORTEST_USEFUL} tokens")
        return (f"the model verifies fewer than {SHORTEST_USEFUL + 1} rows "
                "at its narrow cost")
    return None


def _hash_rows(ids: np.ndarray, n_rows: int, key_len: int = KEY) -> np.ndarray:
    h = np.zeros(n_rows, dtype=np.uint64)
    for j in range(key_len):
        h = h * _MUL + ids[j:j + n_rows].astype(np.uint64)
    return h


class PromptIndex:
    """Hashes of every ``KEY``-token run of a prompt that a token follows,
    built in one vectorized pass."""

    def __init__(self, prompt):
        self.ids = np.asarray(prompt, dtype=np.int64).reshape(-1)
        n_rows = max(len(self.ids) - KEY, 0)
        self._hash = _hash_rows(self.ids, n_rows)

    def __len__(self) -> int:
        return len(self.ids)

    def candidates(self, key: Sequence[int]) -> np.ndarray:
        """End positions of the prompt's runs equal to ``key``, latest
        last, at most ``CANDIDATES``."""
        if not len(self._hash):
            return np.zeros(0, dtype=np.int64)
        k = np.asarray(key, dtype=np.int64)
        rows = np.flatnonzero(self._hash == _hash_rows(k, 1)[0])
        if not len(rows):
            return rows
        rows = rows[-CANDIDATES:]
        same = (self.ids[rows[:, None] + np.arange(KEY)] == k).all(axis=1)
        return rows[same] + KEY


class PromptCopy:
    """Per-request prompt lookup state. ``extend`` takes every emitted
    token, ``propose`` returns a copy or an empty list, ``record`` takes the
    outcome of each copy round and ``drafted`` that of each drafter
    round."""

    def __init__(self, prompt, *, longest: int | None = None,
                 sampled: bool = False):
        self._index = (prompt if isinstance(prompt, PromptIndex)
                       else PromptIndex(prompt))
        ids = self._index.ids
        self._tail: deque[int] = deque(ids[-EVIDENCE:].tolist(),
                                       maxlen=EVIDENCE)
        self.longest = longest if longest is not None else longest_copy()
        self.sampled = sampled
        self.length = min(START, self.longest)
        self._wait = 0
        self._pause = PAUSE
        self._draft_rate: float | None = None
        self._draft_yield = 0.0
        self._kept = 0.0
        self._lost = 0.0
        self._generated = 0
        self.rounds = 0
        self.copied = 0
        self.accepted = 0

    def extend(self, tokens: Sequence[int]) -> None:
        for t in tokens:
            self._tail.append(int(t))
        self._wait -= len(tokens)
        self._generated += len(tokens)

    def _lookup(self) -> int | None:
        tail = list(self._tail)[-REACH:]
        if len(tail) < KEY:
            return None
        cands = self._index.candidates(tail[-KEY:])
        if not len(cands):
            return None
        ids = self._index.ids
        best, best_run = None, -1
        for pos in reversed(cands.tolist()):
            lo = max(pos - KEY - (len(tail) - KEY), 0)
            before = ids[lo:pos - KEY].tolist()
            run = 0
            while (run < len(before)
                   and before[-1 - run] == tail[-KEY - 1 - run]):
                run += 1
            if run > best_run:
                best, best_run = pos, run
        return best

    def _agreement(self, pos: int) -> tuple[int, int]:
        """Generated tokens before the key match at ``pos`` that equal the
        prompt's, and 1 when a differing token ends the run (0 when the
        compared window, the generation start or the prompt start ends
        it). The tail starts with the prompt's own last tokens, which were
        never sampled, so they are no evidence."""
        tail = list(self._tail)
        ids = self._index.ids
        limit = max(min(len(tail), self._generated) - KEY, 0)
        limit = min(limit, pos - KEY)
        run = 0
        while run < limit and ids[pos - KEY - 1 - run] == tail[-KEY - 1 - run]:
            run += 1
        return run, int(run < limit)

    def accept_rate(self, matched: int = 0, missed: int = 0) -> float:
        """Chance that a copied token survives (sampling), from this
        request's copy rounds and, for one lookup, the tokens before the
        match that the generation sampled the same as the prompt."""
        return ((self._kept + PRIOR_KEPT + matched)
                / (self._kept + self._lost + PRIOR_KEPT + PRIOR_LOST
                   + matched + missed))

    def _sampled_cap(self, r: float) -> int:
        if r >= 1.0:
            return self.longest
        return max(1, min(self.longest, int(math.log(KEEP) / math.log(r))))

    def propose(self, shortest: int, budget: int) -> list[int]:
        """A copy of at least ``shortest`` and at most ``budget`` tokens, or
        an empty list."""
        shortest = max(shortest, 1)
        if not self.sampled:
            shortest = max(shortest, math.ceil(2 * self._draft_yield) - 1)
        if self._wait > 0 or budget < shortest or shortest > self.longest:
            return []
        pos = self._lookup()
        if pos is None:
            return []
        end = len(self._index) - pos
        if self.sampled:
            r = self.accept_rate(*self._agreement(pos))
            n = min(self._sampled_cap(r), budget, end)
            expected = 1 + (n if r >= 1.0 else r * (1 - r ** n) / (1 - r))
            if (n >= shortest and self._draft_yield
                    and expected < SAMPLED_MARGIN * self._draft_yield):
                return []
        else:
            n = min(max(self.length, shortest), budget, end)
        if n < shortest:
            return []
        return self._index.ids[pos:pos + n].tolist()

    def drafted(self, tokens: int, seconds: float) -> None:
        """Take a drafter round's committed tokens and wall time."""
        if seconds <= 0:
            return
        # The copy rounds' record fades as drafter rounds pass, so a run
        # of misfires that stopped copying does not stop it for good.
        self._kept *= FORGET
        self._lost *= FORGET
        rate = tokens / seconds
        if self._draft_rate is None:
            self._draft_rate, self._draft_yield = rate, float(tokens)
            return
        self._draft_rate += RATE_WEIGHT * (rate - self._draft_rate)
        self._draft_yield += RATE_WEIGHT * (tokens - self._draft_yield)

    def record(self, copied: int, accepted: int,
               seconds: float | None = None) -> None:
        """Take a copy round's outcome: drafts copied, drafts accepted and,
        when known, the round's wall time."""
        self.rounds += 1
        self.copied += copied
        self.accepted += accepted
        self._kept = self._kept * DECAY + accepted
        self._lost = self._lost * DECAY + (1 if accepted < copied else 0)
        slow = (seconds is not None and seconds > 0
                and self._draft_rate is not None
                and (accepted + 1) / seconds < self._draft_rate)
        if accepted * 4 < copied or slow:
            self._wait = self._pause
            self._pause = min(self._pause * 2, PAUSE_MAX)
            self.length = min(START, self.longest)
        elif accepted >= copied:
            self.length = min(max(self.length, copied) * 2, self.longest)
            self._pause = PAUSE


class RollingSuffixCopy:
    """O(1) rolling suffix lookup over both prompt and generated tokens.

    Mirrors ``PromptCopy``'s public interface (``extend``, ``propose``,
    ``record``, ``drafted``). Uses a vectorized NumPy hash table for the prompt
    (zero Python loop at prefill/decode start even at long context) and an O(1)
    per-bucket bounded hash map (up to ``CANDIDATES`` latest occurrences per
    key) for newly generated tokens and the prompt/output boundary.
    """

    def __init__(
        self,
        prompt,
        *,
        longest: int | None = None,
        sampled: bool = False,
        key_len: int = KEY,
        shortest_min: int = SHORTEST_USEFUL,
        fixed_min: bool = False,
    ):
        self.key_len = max(2, int(key_len))
        self.longest = longest if longest is not None else longest_copy()
        self.sampled = sampled
        self.shortest_min = max(1, int(shortest_min))
        self.fixed_min = bool(fixed_min)
        self.length = min(START, self.longest)
        if isinstance(prompt, PromptIndex):
            self._p_ids = prompt.ids
            if self.key_len == KEY:
                self._p_hash = prompt._hash
            else:
                n_p = max(len(self._p_ids) - self.key_len, 0)
                self._p_hash = _hash_rows(self._p_ids, n_p, self.key_len)
        else:
            self._p_ids = np.asarray(prompt, dtype=np.int64).reshape(-1)
            n_p = max(len(self._p_ids) - self.key_len, 0)
            self._p_hash = _hash_rows(self._p_ids, n_p, self.key_len)
        self._p_len = len(self._p_ids)
        self._ov_start = max(self._p_len - self.key_len, 0)
        self._buf: list[int] = self._p_ids[self._ov_start:].tolist()
        self._table: dict[int, deque[int]] = {}
        self._indexed = 0
        self._generated = 0
        self._wait = 0
        self._pause = PAUSE
        self._draft_rate: float | None = None
        self._draft_yield = 0.0
        self._kept = 0.0
        self._lost = 0.0
        self.rounds = 0
        self.copied = 0
        self.accepted = 0

    def _tok_at(self, gpos: int) -> int:
        if gpos < self._p_len:
            return int(self._p_ids[gpos])
        return self._buf[gpos - self._ov_start]

    def _hash_buf(self, start: int) -> int:
        k = self.key_len
        h = 0
        buf = self._buf
        for j in range(k):
            h = (h * 0x9E3779B97F4A7C15 + (buf[start + j] & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        return h

    def _index_new(self) -> None:
        k = self.key_len
        end = len(self._buf) - k
        if end <= self._indexed:
            return
        tab = self._table
        ov = self._ov_start
        for start in range(self._indexed, end):
            h = self._hash_buf(start)
            dq = tab.get(h)
            if dq is None:
                dq = deque(maxlen=CANDIDATES)
                tab[h] = dq
            dq.append(ov + start + k)
        self._indexed = end

    def extend(self, tokens: Sequence[int]) -> None:
        for t in tokens:
            self._buf.append(int(t))
        self._index_new()
        self._generated += len(tokens)
        self._wait -= len(tokens)

    def _total_len(self) -> int:
        return self._ov_start + len(self._buf)

    def _lookup(self) -> int | None:
        k = self.key_len
        n = self._total_len()
        if n < k + 1:
            return None
        cur_start = n - k
        key_list = [self._tok_at(cur_start + j) for j in range(k)]
        best, best_run = None, -1

        def _score(gpos: int) -> None:
            nonlocal best, best_run
            lim = min(REACH, gpos - k, cur_start)
            run = 0
            while run < lim and self._tok_at(gpos - k - 1 - run) == self._tok_at(cur_start - 1 - run):
                run += 1
            if run > best_run or (run == best_run and best is not None and gpos > best):
                best, best_run = gpos, run

        # Check generated/boundary table first (latest positions win ties).
        h_py = 0
        for val in key_list:
            h_py = (h_py * 0x9E3779B97F4A7C15 + (val & 0xFFFFFFFFFFFFFFFF)) & 0xFFFFFFFFFFFFFFFF
        dq = self._table.get(h_py)
        if dq:
            for gpos in reversed(dq):
                if gpos >= n or gpos < k:
                    continue
                if [self._tok_at(gpos - k + j) for j in range(k)] == key_list:
                    _score(gpos)

        # Check vectorized prompt hash table.
        if len(self._p_hash):
            k_arr = np.asarray(key_list, dtype=np.int64)
            rows = np.flatnonzero(self._p_hash == _hash_rows(k_arr, 1, k)[0])
            if len(rows):
                rows = rows[-CANDIDATES:]
                same = (self._p_ids[rows[:, None] + np.arange(k)] == k_arr).all(axis=1)
                for gpos in reversed((rows[same] + k).tolist()):
                    _score(int(gpos))
        return best

    def _agreement(self, pos: int) -> tuple[int, int]:
        k = self.key_len
        cur_start = self._total_len() - k
        limit = max(min(EVIDENCE, self._generated) - k, 0)
        limit = min(limit, pos - k, cur_start)
        run = 0
        while run < limit and self._tok_at(pos - k - 1 - run) == self._tok_at(cur_start - 1 - run):
            run += 1
        return run, int(run < limit)

    def accept_rate(self, matched: int = 0, missed: int = 0) -> float:
        return (
            (self._kept + PRIOR_KEPT + matched)
            / (self._kept + self._lost + PRIOR_KEPT + PRIOR_LOST + matched + missed)
        )

    def _sampled_cap(self, r: float) -> int:
        if r >= 1.0:
            return self.longest
        return max(1, min(self.longest, int(math.log(KEEP) / math.log(r))))

    def propose(self, shortest: int, budget: int) -> list[int]:
        s_min = self.shortest_min if self.fixed_min else max(shortest, self.shortest_min)
        if not self.sampled and not self.fixed_min:
            s_min = max(s_min, math.ceil(2 * self._draft_yield) - 1)
        if self._wait > 0 or budget < s_min or s_min > self.longest:
            return []
        pos = self._lookup()
        if pos is None:
            return []
        end = self._total_len() - pos
        if self.sampled:
            r = self.accept_rate(*self._agreement(pos))
            n = min(self._sampled_cap(r), budget, end)
            expected = 1 + (n if r >= 1.0 else r * (1 - r ** n) / (1 - r))
            if (
                n >= s_min
                and self._draft_yield
                and expected < SAMPLED_MARGIN * self._draft_yield
            ):
                return []
        else:
            n = min(max(self.length, s_min), budget, end)
        if n < s_min:
            return []
        return [self._tok_at(pos + j) for j in range(n)]

    def drafted(self, tokens: int, seconds: float) -> None:
        if seconds <= 0:
            return
        self._kept *= FORGET
        self._lost *= FORGET
        rate = tokens / seconds
        if self._draft_rate is None:
            self._draft_rate, self._draft_yield = rate, float(tokens)
            return
        self._draft_rate += RATE_WEIGHT * (rate - self._draft_rate)
        self._draft_yield += RATE_WEIGHT * (tokens - self._draft_yield)

    def record(self, copied: int, accepted: int, seconds: float | None = None) -> None:
        self.rounds += 1
        self.copied += copied
        self.accepted += accepted
        self._kept = self._kept * DECAY + accepted
        self._lost = self._lost * DECAY + (1 if accepted < copied else 0)
        slow = (
            seconds is not None
            and seconds > 0
            and self._draft_rate is not None
            and (accepted + 1) / seconds < self._draft_rate
        )
        if accepted * 4 < copied or slow:
            self._wait = self._pause
            self._pause = min(self._pause * 2, PAUSE_MAX)
            self.length = min(START, self.longest)
        elif accepted >= copied:
            self.length = min(max(self.length, copied) * 2, self.longest)
            self._pause = PAUSE
