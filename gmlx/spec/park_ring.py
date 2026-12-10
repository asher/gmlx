"""The last positions a parked batch decodes, kept to re-arm its drafter.

A parked batch (speculative._BatchPark) decodes plain. On a target whose
plain step can return the capture a verify returns (``plain_step_capture``
on the target), each parked step keeps that capture and the token it fed,
for the last ``size`` positions of each row. A re-arm seeds the drafter
from those positions and the capture round's own, where it would seed from
the capture round's one position.

The ring is one array a field with a row per batch row, written in place at
one slot a step. A row that leaves is dropped from it at once; it holds
nothing between parks.
"""

from __future__ import annotations

import mlx.core as mx


class ParkRing:
    """Each row's last ``size`` (token fed, target capture) positions."""

    def __init__(self, size: int):
        self.size = int(size)
        self.clear()

    def clear(self) -> None:
        """Drop every position and free the arrays."""
        self.tok: mx.array | None = None
        self.cap: mx.array | None = None
        self.slot = 0
        self.fill: list[int] = []

    def arrays(self) -> list[mx.array]:
        """The arrays a step's write updates, to evaluate with the step."""
        return [] if self.cap is None else [self.tok, self.cap]

    def nbytes(self) -> int:
        return 0 if self.cap is None else int(self.tok.nbytes + self.cap.nbytes)

    def write(self, tokens: mx.array, capture: mx.array) -> None:
        """One step of every row: ``tokens`` [B] fed, ``capture`` [B, 1, ...]
        the target returned for them."""
        if self.cap is None:
            B = int(tokens.shape[0])
            self.tok = mx.zeros((B, self.size), dtype=tokens.dtype)
            self.cap = mx.zeros((B, self.size) + tuple(capture.shape[2:]),
                                dtype=capture.dtype)
            self.slot, self.fill = 0, [0] * B
        self.tok[:, self.slot] = tokens
        self.cap[:, self.slot] = capture[:, 0]
        self.slot = (self.slot + 1) % self.size
        self.fill = [min(self.size, f + 1) for f in self.fill]

    def keep_rows(self, keep: list[int]) -> None:
        """Keep the rows at ``keep``, in that order (the batch's filter)."""
        if self.cap is None:
            return
        if not keep:
            self.clear()
            return
        idx = mx.array(keep, dtype=mx.int32)
        self.tok, self.cap = self.tok[idx], self.cap[idx]
        self.fill = [self.fill[i] for i in keep]

    def add_row(self, tokens: mx.array | None,
                capture: mx.array | None) -> None:
        """A row joins the ring's batch with the trailing positions of its
        prompt: ``tokens`` [n] and ``capture`` [n, ...], or None for none.
        A ring that holds nothing yet takes no row: its first step starts
        every row."""
        if self.cap is None:
            return
        m = 0
        if tokens is not None and capture is not None:
            m = min(self.size, int(tokens.shape[0]), int(capture.shape[0]))
        tok = mx.zeros((1, self.size), dtype=self.tok.dtype)
        cap = mx.zeros((1,) + tuple(self.cap.shape[1:]), dtype=self.cap.dtype)
        if m:
            idx = mx.array([(self.slot - m + j) % self.size for j in range(m)],
                           dtype=mx.int32)
            tok[0, idx] = tokens[-m:].astype(tok.dtype)
            cap[0, idx] = capture[-m:].astype(cap.dtype)
        self.tok = mx.concatenate([self.tok, tok], axis=0)
        self.cap = mx.concatenate([self.cap, cap], axis=0)
        self.fill.append(m)

    def held(self) -> int:
        """Positions every row holds."""
        return min(self.fill) if self.cap is not None and self.fill else 0

    def window(self, k: int) -> tuple[mx.array, mx.array]:
        """The last ``k`` positions of every row, oldest first: tokens
        [B, k] and captures [B, k, ...]."""
        idx = mx.array([(self.slot - k + j) % self.size for j in range(k)],
                       dtype=mx.int32)
        return (mx.take(self.tok, idx, axis=1),
                mx.take(self.cap, idx, axis=1))
