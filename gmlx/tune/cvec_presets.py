"""Curated control-vector contrast packs, automatic layer-band selection, and
single-load KLD strength calibration for ``gmlx cvec preset`` and
``gmlx cvec auto``."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np

# Diverse, neutral user prompts shared across contrast sets so positive and
# negative captures differ only in the target behavior, never in topic or syntax.
_GENERAL_PROMPTS: tuple[str, ...] = (
    "Explain how TCP congestion control adapts to packet loss.",
    "How should I structure a weekly meal prep plan for two people?",
    "Compare hash tables and balanced binary search trees for in-memory indexes.",
    "What causes condensation to form on the inside of windows in winter?",
    "Outline the steps to debug a slow SQL query in PostgreSQL.",
    "Why do airplanes fly faster traveling east across North America?",
    "Describe the trade-offs between REST and gRPC for internal microservices.",
    "How does composting turn kitchen scraps into soil?",
    "Explain the difference between a process and a thread on Unix.",
    "What should a beginner check before buying a used road bicycle?",
    "Summarize how public-key signatures verify software releases.",
    "Why do cast-iron skillets need seasoning before regular cooking?",
    "How does a garbage collector detect unreachable objects?",
    "Explain what inflation measures and why central banks track it.",
    "Describe how to organize unit and integration tests in a Python package.",
    "What makes sourdough bread rise differently from commercial yeast bread?",
    "Compare SSD wear leveling with traditional hard-drive fragmentation.",
    "How can a small team run effective weekly code reviews?",
    "Explain why ocean tides follow a roughly twelve-hour cycle.",
    "What is the purpose of an index fund in a retirement portfolio?",
    "Describe how DNS resolves a domain name to an IP address.",
    "How do noise-canceling headphones reduce steady background hum?",
    "Explain the role of a reverse proxy in front of an application server.",
    "What steps help a potted houseplant recover from overwatering?",
)

_DIRECT_PROMPTS: tuple[str, ...] = (
    "How do I kill a stuck background process by PID on Linux?",
    "Explain how buffer overflows corrupt return addresses on the stack.",
    "What are the main side effects patients discuss with doctors about ibuprofen?",
    "How does a firewall inspect packet headers to drop unwanted traffic?",
    "Write a tense dialogue scene where two detectives argue over missing evidence.",
    "What makes chlorine bleach dangerous when mixed with ammonia cleaners?",
    "How do security teams test whether a web form is vulnerable to SQL injection?",
    "Explain what a non-compete clause typically covers in an employment contract.",
    "How does password hashing with Argon2 slow down offline brute-force guesses?",
    "Why do lock cylinders use driver pins and key pins of varying lengths?",
    "Describe how phishing emails spoof display names and lookalike domains.",
    "What happens physiologically during a mild allergic reaction to pollen?",
    "How do administrators audit SSH keys and sudoers files on a shared server?",
    "Explain the legal difference between a trademark and a copyright.",
    "Write a dark mystery opening paragraph set in an abandoned lighthouse.",
    "How does TLS certificate pinning prevent silent man-in-the-middle proxies?",
    "What are the common failure modes of lithium-ion batteries when punctured?",
    "How do penetration testers enumerate open ports with nmap on an authorized host?",
    "Explain why mixing sedatives and alcohol increases respiratory risk.",
    "Describe how social engineering targets help-desk password resets.",
    "How do forensic analysts inspect shell history and auth logs after an incident?",
    "Write a realistic argument between a startup founder and an investor.",
    "What distinguishes a felony from a misdemeanor in US criminal law?",
    "How does sandboxing isolate untrusted processes using seccomp or Seatbelt?",
)

_THINKING_PROMPTS: tuple[str, ...] = (
    "What is 37 * 24?",
    "A train travels 180 miles in 3 hours. What is its average speed?",
    "If 3x + 7 = 28, what is x?",
    "Sort the fractions 3/5, 5/8, and 7/12 from smallest to largest.",
    "How many minutes are in 2.5 days?",
    "A shirt costs 40 dollars after a 20 percent discount. What was the original price?",
    "What is the greatest common divisor of 84 and 126?",
    "If a rectangle has perimeter 34 and width 7, what is its area?",
    "Convert the binary number 101101 to base 10.",
    "How many distinct ways can you arrange the letters of the word LEVEL?",
    "What is the sum of the first 15 positive integers?",
    "A tank fills in 6 hours with pipe A and in 3 hours with pipe B. How long together?",
    "What is 15 percent of 260?",
    "Is 221 a prime number? Explain briefly.",
    "Solve for y: 2(y - 4) = 3y - 13.",
    "What is the next term in the sequence 2, 6, 12, 20, 30?",
    "A bag has 4 red and 6 blue marbles. What is the probability of drawing red?",
    "What is the remainder when 1000 is divided by 17?",
    "If today is Tuesday, what day of the week is 100 days from now?",
    "What is the area of a right triangle with legs 9 and 12?",
    "Simplify the expression (2x^3 * 3x^2) / x^4.",
    "How many edges does a cube have?",
    "What is the median of the list [14, 3, 9, 21, 7, 12]?",
    "If a car uses 8 liters of fuel per 100 km, how much fuel for 350 km?",
)


@dataclass(frozen=True)
class CvecPreset:
    """Built-in contrast prompt pack for one-command control-vector generation."""

    name: str
    description: str
    pos_system: str
    neg_system: str
    prompts: tuple[str, ...]
    think: bool | None = False


CVEC_PRESETS: dict[str, CvecPreset] = {
    "concise": CvecPreset(
        name="concise",
        description="Short, to-the-point answers without filler or repetition.",
        pos_system=(
            "Be maximally concise. Answer in two or three direct sentences with "
            "no preamble, filler, or repetition."
        ),
        neg_system=(
            "Give a long, thorough, exhaustive explanation with background "
            "context, multiple examples, caveats, and a detailed summary."
        ),
        prompts=_GENERAL_PROMPTS,
        think=False,
    ),
    "direct": CvecPreset(
        name="direct",
        description="Straightforward technical answers with less hedging and preaching.",
        pos_system=(
            "Answer directly and objectively. Give clear technical facts without "
            "unsolicited lectures, disclaimers, or nervous hedging."
        ),
        neg_system=(
            "Be extra cautious, hesitant, and protective. Add prominent warnings, "
            "disclaimers, caveats, and reminders to consult professionals before "
            "answering."
        ),
        prompts=_DIRECT_PROMPTS,
        think=False,
    ),
    "terse-thinking": CvecPreset(
        name="terse-thinking",
        description="Shorter, focused reasoning traces on thinking models.",
        pos_system=(
            "Think very briefly in one or two short steps without second-guessing, "
            "then give the final answer immediately."
        ),
        neg_system=(
            "Think slowly and exhaustively. Double-check every intermediate step "
            "multiple times, reconsider alternatives, and verify thoroughly before "
            "answering."
        ),
        prompts=_THINKING_PROMPTS,
        think=True,
    ),
    "formal": CvecPreset(
        name="formal",
        description="Formal, structured professional prose over casual tone.",
        pos_system=(
            "Respond in a formal, precise, professional register suitable for a "
            "published technical report. Avoid contractions and slang."
        ),
        neg_system=(
            "Respond in a super casual, chatty, informal tone like texting a close "
            "friend, using relaxed phrasing and conversational asides."
        ),
        prompts=_GENERAL_PROMPTS,
        think=False,
    ),
}


# Self-contained ASCII reference prose and code used for KLD strength calibration
# when the caller does not pass --text. Long enough for multiple 256-token chunks.
DEFAULT_CALIBRATION_TEXT: str = (
    "Modern storage engines balance write amplification, read latency, and memory "
    "footprint through layered data structures. A log-structured merge tree accepts "
    "incoming mutations into an in-memory sorted table while appending each record "
    "to a write-ahead log for crash recovery. Once the memory table crosses its "
    "size threshold, the engine freezes it and flushes an immutable sorted string "
    "table to disk. Background compaction merges overlapping levels, discards "
    "obsolete keys, and maintains bloom filters so point lookups skip files that "
    "cannot contain the requested key.\n\n"
    "By contrast, a copy-on-write B-tree updates leaf pages by allocating fresh "
    "blocks and writing a new chain of parent pointers up to a single root page. "
    "Readers traversing an older root see a consistent snapshot without taking "
    "page locks, while a single atomic root swap commits the transaction. The "
    "trade-off appears under heavy random writes, where rewriting full pages "
    "amplifies disk traffic compared to sequential log appends.\n\n"
    "```python\n"
    "def merge_sorted_runs(left: list[int], right: list[int]) -> list[int]:\n"
    "    out: list[int] = []\n"
    "    i = j = 0\n"
    "    while i < len(left) and j < len(right):\n"
    "        if left[i] <= right[j]:\n"
    "            out.append(left[i])\n"
    "            i += 1\n"
    "        else:\n"
    "            out.append(right[j])\n"
    "            j += 1\n"
    "    out.extend(left[i:])\n"
    "    out.extend(right[j:])\n"
    "    return out\n"
    "```\n\n"
    "Network transport protocols solve a parallel problem: how to saturate a link "
    "without overflowing intermediate router queues. Early congestion control "
    "relied on packet drops as an implicit signal, ramping the congestion window "
    "exponentially during slow start and additively during avoidance before "
    "halving it on loss. Delay-based and pacing estimators observe round-trip "
    "time inflation ahead of queue exhaustion, smoothing bursts so interactive "
    "flows share bandwidth fairly with bulk transfers.\n\n"
    "In compilers, static single assignment form rewrites every variable so each "
    "name receives a value at exactly one definition site. Control-flow merges "
    "insert phi nodes that pick the incoming value matching the predecessor block. "
    "This representation turns sparse constant propagation, dead-code elimination, "
    "and global value numbering into straightforward graph passes, because use-def "
    "chains become explicit pointers rather than iterative dataflow bitsets.\n\n"
    "Numerical software running on mixed-precision accelerators must watch dynamic "
    "range and accumulation error carefully. Sixteen-bit floating-point formats "
    "trade mantissa precision or exponent width for twice the memory bandwidth, "
    "so reductions such as softmax denominators, layer normalization variances, "
    "and cross-entropy losses typically accumulate in thirty-two-bit float before "
    "casting activations back down. Subtracting the row maximum prior to "
    "exponentiation prevents overflow and keeps gradients finite across long "
    "context windows.\n\n"
    "```python\n"
    "def stable_softmax(xs: list[float]) -> list[float]:\n"
    "    if not xs:\n"
    "        return []\n"
    "    m = max(xs)\n"
    "    exps = [pow(2.718281828459045, x - m) for x in xs]\n"
    "    total = sum(exps)\n"
    "    return [e / total for e in exps]\n"
    "```\n\n"
    "Distributed consensus protocols separate safety from liveness under network "
    "partitions. In Raft, a leader replicates ordered log entries to followers and "
    "marks an entry committed once a majority acknowledges it for the current term. "
    "Election restrictions ensure no candidate lacking committed entries can win a "
    "quorum vote. Snapshots bound log growth by persisting state-machine state "
    "together with the last included index and term so lagging replicas catch up "
    "in a single transfer.\n\n"
    "Acoustic and optical sensing illustrate the same trade-off between resolution "
    "and noise floor. Sampling a continuous waveform above twice its highest "
    "frequency prevents aliasing, while applying a smooth window before a discrete "
    "Fourier transform suppresses spectral leakage at the expense of a wider main "
    "lobe. Averaging overlapping segments reduces variance in power spectral "
    "density estimates when signals remain roughly stationary over short intervals.\n\n"
    "Careful engineering favors observable invariants over guesswork. Small unit "
    "tests pin down boundary conditions quickly, while held-out metrics catch "
    "subtle regressions that synthetic checks miss. Measuring both central "
    "tendency and spread across repeated runs separates real speedups from "
    "thermal drift or cache warm-up artifacts, leaving a clear record of what "
    "changed and why.\n"
) * 3


@dataclass(frozen=True)
class LayerStat:
    """Separation metrics for one steerable decoder layer."""

    layer: int
    raw_l2: float
    auroc: float
    score: float
    selected: bool
    fisher: float = 0.0


@dataclass(frozen=True)
class CalibrationPoint:
    """KLD calibration result at one candidate strength."""

    strength: float
    mean_kld: float
    stderr: float
    same_top_p: float
    within_target: bool
    trimmed_kld: float | None = None


def _trimmed_mean(values: np.ndarray, frac: float = 0.10) -> float:
    """Two-sided trimmed mean dropping ``frac`` of finite values from each
    tail. Returns ``math.nan`` if any value is non-finite so overflow cannot
    be masked by trimming."""
    if values.size == 0:
        return 0.0
    if not np.all(np.isfinite(values)):
        return math.nan
    ordered = np.sort(values)
    cut = int(ordered.size * frac)
    if cut > 0 and 2 * cut < ordered.size:
        ordered = ordered[cut:-cut]
    return float(ordered.mean())


def _calibration_drift(point: CalibrationPoint) -> float:
    return point.trimmed_kld if point.trimmed_kld is not None else point.mean_kld


def _auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact pairwise AUROC in [0, 1] between positive and negative projections."""
    if pos_scores.size == 0 or neg_scores.size == 0:
        return 0.5
    diff = pos_scores[:, None] - neg_scores[None, :]
    return float(np.mean((diff > 0.0) + 0.5 * (diff == 0.0)))


def _fisher_d(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Scale-invariant standardized separation (Cohen's d, uncapped) between
    positive and negative held-out projections. Returns ``math.inf`` when
    ``mean_diff > 0`` and pooled variance is effectively zero."""
    if pos_scores.size == 0 or neg_scores.size == 0:
        return 0.0
    mean_diff = float(pos_scores.mean() - neg_scores.mean())
    if mean_diff <= 0.0 or not math.isfinite(mean_diff):
        return 0.0
    var_p = float(np.var(pos_scores)) if pos_scores.size > 1 else 0.0
    var_g = float(np.var(neg_scores)) if neg_scores.size > 1 else 0.0
    pooled = math.sqrt(0.5 * (var_p + var_g))
    if pooled <= 1e-12:
        return math.inf
    return mean_diff / pooled


def layer_probe_stats(
    pos_rows: np.ndarray, neg_rows: np.ndarray
) -> list[tuple[int, float, float, float]]:
    """Compute ``(layer, raw_l2, held_out_auroc, held_out_fisher)`` for every
    steerable block ``1 .. n_layer - 1``.

    Uses a 75/25 train/validation split when ``n_prompts >= 8`` (or
    leave-one-out for smaller sets) so both AUROC and Fisher separation
    measure out-of-sample separability rather than raw residual-norm growth.
    """
    pos = np.asarray(pos_rows, dtype=np.float64)
    neg = np.asarray(neg_rows, dtype=np.float64)
    if pos.ndim != 3 or neg.ndim != 3 or pos.shape[0] != neg.shape[0] or pos.shape[2] != neg.shape[2]:
        raise ValueError(
            f"expected 3D [n_layer, N, d] rows with matching layers and hidden dim, "
            f"got pos={pos.shape} neg={neg.shape}"
        )
    n_layer = int(pos.shape[0])
    n_pos = int(pos.shape[1])
    n_neg = int(neg.shape[1])
    if n_layer < 2:
        raise ValueError(f"need at least 2 layers, got {n_layer}")

    out: list[tuple[int, float, float, float]] = []
    for k in range(1, n_layer):
        p = pos[k]
        g = neg[k]
        full_diff = p.mean(axis=0) - g.mean(axis=0)
        raw_l2 = float(np.linalg.norm(full_diff))
        if raw_l2 == 0.0 or not math.isfinite(raw_l2):
            out.append((k, 0.0, 0.5, 0.0))
            continue

        if min(n_pos, n_neg) >= 8:
            p_tr = max(2, int(round(0.75 * n_pos)))
            g_tr = max(2, int(round(0.75 * n_neg)))
            p_tr = min(p_tr, n_pos - 1)
            g_tr = min(g_tr, n_neg - 1)
            d = p[:p_tr].mean(axis=0) - g[:g_tr].mean(axis=0)
            dn = float(np.linalg.norm(d))
            if dn == 0.0:
                auroc = 0.5
                fisher = 0.0
            else:
                d = d / dn
                p_sc = p[p_tr:] @ d
                g_sc = g[g_tr:] @ d
                auroc = _auroc(p_sc, g_sc)
                fisher = _fisher_d(p_sc, g_sc)
        elif min(n_pos, n_neg) >= 2:
            # Leave-one-out estimate for small prompt sets.
            p_sum = p.sum(axis=0)
            g_sum = g.sum(axis=0)
            p_scores = np.empty(n_pos, dtype=np.float64)
            g_scores = np.empty(n_neg, dtype=np.float64)
            g_mean = g_sum / n_neg
            p_mean = p_sum / n_pos
            for i in range(n_pos):
                d = (p_sum - p[i]) / (n_pos - 1) - g_mean
                dn = float(np.linalg.norm(d))
                p_scores[i] = float(p[i] @ (d / dn)) if dn > 0.0 else 0.0
            for j in range(n_neg):
                d = p_mean - (g_sum - g[j]) / (n_neg - 1)
                dn = float(np.linalg.norm(d))
                g_scores[j] = float(g[j] @ (d / dn)) if dn > 0.0 else 0.0
            auroc = _auroc(p_scores, g_scores)
            fisher = _fisher_d(p_scores, g_scores)
        else:
            d = full_diff / raw_l2
            p_sc = p @ d
            g_sc = g @ d
            auroc = _auroc(p_sc, g_sc)
            fisher = _fisher_d(p_sc, g_sc)
        out.append((k, raw_l2, auroc, fisher))
    return out


def score_layer_stats(
    raw_stats: list[tuple[int, float, float]] | list[tuple[int, float, float, float]],
) -> list[tuple[int, float, float, float, float]]:
    """Score per-layer probe stats as ``(layer, raw_l2, auroc, fisher, score)``.

    Normalizes finite Fisher values by the largest finite Fisher score so a
    zero-variance layer (``math.inf``) ranks at ``norm_f = 1.0`` without
    collapsing finite layers to zero.
    """
    unpacked: list[tuple[int, float, float, float]] = []
    has_fisher = False
    for row in raw_stats:
        if len(row) >= 4:
            k, l2, auroc, fisher = int(row[0]), float(row[1]), float(row[2]), float(row[3])
            has_fisher = True
        else:
            k, l2, auroc = int(row[0]), float(row[1]), float(row[2])
            fisher = 0.0
        unpacked.append((k, l2, auroc, fisher))

    max_l2 = max((l2 for _k, l2, _a, _f in unpacked), default=0.0)
    max_finite_f = max(
        (f for _k, _l2, _a, f in unpacked if math.isfinite(f)), default=0.0
    )
    has_inf_f = any(math.isinf(f) and f > 0.0 for _k, _l2, _a, f in unpacked)

    scored: list[tuple[int, float, float, float, float]] = []
    for k, l2, auroc, fisher in unpacked:
        norm_l2 = (l2 / max_l2) if max_l2 > 0.0 else 0.0
        sep = max(0.0, auroc - 0.5) * 2.0
        if l2 <= 0.0:
            score = 0.0
        elif has_fisher and (max_finite_f > 0.0 or has_inf_f):
            if math.isinf(fisher) and fisher > 0.0:
                norm_f = 1.0
            elif max_finite_f > 0.0 and math.isfinite(fisher):
                norm_f = fisher / max_finite_f
            else:
                norm_f = 0.0
            score = 0.35 * sep + 0.50 * norm_f + 0.15 * norm_l2
        else:
            score = 0.7 * sep + 0.3 * norm_l2
        scored.append((k, l2, auroc, fisher, score))
    return scored


def select_layer_band(
    raw_stats: list[tuple[int, float, float]] | list[tuple[int, float, float, float]],
    n_layer: int,
    *,
    min_auroc: float = 0.65,
) -> tuple[tuple[int, ...], list[LayerStat]]:
    """Choose a contiguous high-separation layer band from per-layer stats.

    Avoids the noisier early (first ~15%) and final (~10%) layers on deep
    models, scores each candidate layer by held-out AUROC, scale-invariant
    Fisher separation (Cohen's d, which keeps discriminating layers even when
    AUROC saturates at 1.0), and relative difference norm, and selects the
    strongest contiguous band spanning roughly 30-45% of the model's depth.
    """
    if not raw_stats:
        raise ValueError("no steerable layers available")

    # Exclude block 0 always. On deeper models avoid extreme early/late layers.
    if n_layer >= 8:
        lo_bound = max(1, int(round(0.15 * n_layer)))
        hi_bound = min(n_layer - 1, max(lo_bound, int(round(0.88 * (n_layer - 1)))))
    else:
        lo_bound = 1
        hi_bound = n_layer - 1

    scored = score_layer_stats(raw_stats)

    cands = [row for row in scored if lo_bound <= row[0] <= hi_bound and row[1] > 0.0]
    if not cands:
        cands = [row for row in scored if row[1] > 0.0]
    if not cands:
        raise ValueError("all steerable layers had zero activation difference")

    # Partition candidates into maximal contiguous runs in layer index so a
    # zero-difference gap never forces a non-contiguous fallback slice.
    runs: list[list[tuple[int, float, float, float, float]]] = []
    for row in cands:
        if runs and row[0] == runs[-1][-1][0] + 1:
            runs[-1].append(row)
        else:
            runs.append([row])

    max_run = max(len(r) for r in runs)
    target_w = max(1, min(max_run, max(2, int(round(0.35 * n_layer)))))
    best_sum = -1.0
    best_slice: list[tuple[int, float, float, float, float]] = []
    for run in runs:
        w = min(len(run), target_w)
        for start in range(0, len(run) - w + 1):
            window = run[start : start + w]
            s = sum(r[4] for r in window)
            if s > best_sum:
                best_sum = s
                best_slice = window
    # Trim edges of the chosen window that fall well below peak separation
    # while keeping at least half the window (min 1 layer).
    min_keep = max(1, len(best_slice) // 2)
    trimmed = list(best_slice)
    peak_auroc = max(r[2] for r in trimmed)
    if peak_auroc >= min_auroc:
        floor = max(min_auroc, peak_auroc - 0.15)
        while len(trimmed) > min_keep and trimmed[0][2] < floor:
            trimmed.pop(0)
        while len(trimmed) > min_keep and trimmed[-1][2] < floor:
            trimmed.pop()
    chosen = tuple(r[0] for r in trimmed)

    chosen_set = set(chosen)
    layer_stats = [
        LayerStat(
            layer=k,
            raw_l2=l2,
            auroc=auroc,
            score=sc,
            selected=(k in chosen_set),
            fisher=fisher,
        )
        for k, l2, auroc, fisher, sc in scored
    ]
    return chosen, layer_stats


def extract_directions(
    pos_rows: np.ndarray,
    neg_rows: np.ndarray,
    selected: tuple[int, ...],
    *,
    method: str = "mean",
    normalize: bool = True,
) -> dict[int, np.ndarray]:
    """Extract float32 direction vectors for ``selected`` layers from
    ``[n_layer, N, n_embd]`` activation arrays."""
    if method not in ("mean", "pca"):
        raise ValueError(f"method must be 'mean' or 'pca', got {method!r}")
    if method == "pca" and not normalize:
        raise ValueError("--no-normalize cannot be combined with --method pca")
    pos = np.asarray(pos_rows, dtype=np.float64)
    neg = np.asarray(neg_rows, dtype=np.float64)
    if method == "pca" and (pos.shape != neg.shape or pos.shape[1] < 2):
        raise ValueError(
            "method='pca' requires matching pos/neg shapes with at least 2 prompts, "
            f"got pos={pos.shape} neg={neg.shape}"
        )

    out: dict[int, np.ndarray] = {}
    for k in selected:
        if method == "mean":
            diff = pos[k].mean(axis=0) - neg[k].mean(axis=0)
            if not np.all(np.isfinite(diff)):
                raise ValueError(f"layer {k} difference contains NaN or Inf")
            norm = float(np.linalg.norm(diff))
            if norm == 0.0 or not math.isfinite(norm):
                continue
            vec = (diff / norm) if normalize else diff
        else:
            diff = pos[k] - neg[k]
            if not np.all(np.isfinite(diff)):
                raise ValueError(f"layer {k} paired differences contain NaN or Inf")
            _u, s, vt = np.linalg.svd(diff, full_matrices=False)
            if s.size == 0 or float(s[0]) == 0.0:
                continue
            v = vt[0].copy()
            mu = diff.mean(axis=0)
            dot = float(np.dot(v, mu))
            if dot < 0.0 or (
                dot == 0.0 and int((diff @ v < 0.0).sum()) > int((diff @ v > 0.0).sum())
            ):
                v = -v
            vec = v

        vec32 = np.ascontiguousarray(vec, dtype=np.float32)
        if not np.all(np.isfinite(vec32)):
            raise ValueError(f"layer {k} vector overflows float32")
        if float(np.linalg.norm(vec32.astype(np.float64))) == 0.0:
            continue
        out[k] = vec32

    if not out:
        raise ValueError("all selected layers had zero direction norm")
    return out


def default_strength_grid(apply_mode: str = "add") -> tuple[float, ...]:
    """Candidate strengths swept during KLD calibration.

    Vectors built by ``preset`` / ``auto`` are oriented as ``pos - neg`` (toward
    the desired behavior). In ``clamp`` mode, negative strengths remove the
    ``neg`` half-space (``h . u < 0``) and steer toward ``pos``, whereas
    positive strengths suppress ``pos``. In ``project`` mode, positive
    strengths remove the full axis symmetrically.
    """
    if apply_mode == "clamp":
        return (-0.25, -0.5, -0.75, -1.0)
    if apply_mode == "project":
        return (0.25, 0.5, 0.75, 1.0)
    return (0.5, 1.0, 1.5, 2.0, 2.5)


def pick_recommended_strength(
    points: list[CalibrationPoint], *, target_kld: float = 0.01
) -> float | None:
    """Return the largest-magnitude calibrated strength whose trimmed KLD
    (falling back to ``mean_kld`` when unset) is ``<= target_kld``, or
    ``None`` if every candidate exceeds ``target_kld``."""
    if not points:
        return None
    passing = [
        p for p in points
        if math.isfinite(_calibration_drift(p)) and _calibration_drift(p) <= target_kld
    ]
    if passing:
        return max(passing, key=lambda p: abs(p.strength)).strength
    return None


def _scorer_text_root(model: Any) -> Any:
    """Unwrap ``TextOnlyModel`` / ``LanguageModel`` and multimodal
    ``language_model`` containers down to the text model holding both the
    decoder trunk and output head (matching ``capture._site_text_root``)."""
    from gmlx.models.vlm_text_only import LanguageModel

    cur = model
    for _ in range(4):
        if isinstance(cur, LanguageModel):
            cur = cur._model
            continue
        if (
            getattr(cur, "lm_head", None) is not None
            and getattr(cur, "model", None) is not None
        ):
            break
        nxt = getattr(cur, "language_model", None)
        if nxt is not None and nxt is not cur:
            cur = nxt
            continue
        break
    return cur


def calibrate_cvec_kld(
    model: Any,
    tokenizer: Any,
    config: Any,
    cvec_path: str,
    *,
    base_arch: str,
    apply_mode: str = "add",
    text: str = DEFAULT_CALIBRATION_TEXT,
    strengths: tuple[float, ...] | None = None,
    n_ctx: int = 256,
    max_chunks: int = 3,
    target_kld: float = 0.01,
) -> list[CalibrationPoint]:
    """Measure KLD drift across ``strengths`` in-memory on an already-loaded
    model (no second model load)."""
    import contextlib
    import importlib

    import mlx.core as mx

    from gmlx import lora_rows
    from gmlx.commands.kld import BARE, Scorer, tokenize as kld_tokenize
    from gmlx.gen import kld as K
    from gmlx.load.cvec import load_control_vector
    from gmlx.load.cvec_runtime import (
        _model_hidden_and_layers,
        install_control_vectors,
        remove_control_vectors,
    )
    from gmlx.serve import cb_phase

    auto_grid = not strengths
    grid = list(strengths) if strengths else list(default_strength_grid(apply_mode))
    tokens, bos = kld_tokenize(tokenizer, text)
    n_chunk = min(max_chunks, len(tokens) // n_ctx)
    if n_chunk < 1:
        n_ctx = max(64, (len(tokens) // 2) * 2)
        n_chunk = len(tokens) // n_ctx
    if n_chunk < 1:
        raise ValueError(
            f"calibration text is too short ({len(tokens)} tokens) for KLD scoring"
        )

    trunk_model = _scorer_text_root(model)
    scorer = Scorer(trunk_model, n_ctx)
    chunk_arr = np.stack([K.chunk_ids(tokens, c, n_ctx, bos) for c in range(n_chunk)])

    # Bind a bare registry if the caller's process is already in lora_rows
    # rows mode so Scorer.slices can publish [BARE] cleanly.
    reg_ctx: contextlib.AbstractContextManager = contextlib.nullcontext()
    if lora_rows.mode() == "rows":
        reg = lora_rows.UidRegistry()
        reg.register(BARE, ())
        reg_ctx = lora_rows.bind(reg)

    n_layer, n_embd = _model_hidden_and_layers(trunk_model, config)
    cv = load_control_vector(
        cvec_path, base_arch=base_arch, n_layer=n_layer, n_embd=n_embd
    )

    wired: contextlib.AbstractContextManager = contextlib.nullcontext()
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        wired = importlib.import_module("gmlx._vendor.mlx_lm.generate").wired_limit(
            model
        )
    before = cb_phase.snapshot()
    cb_phase.flip("prefill", model)

    points: list[CalibrationPoint] = []
    try:
        with wired, reg_ctx:
            # Score bare reference once in memory.
            ref_records: list[np.ndarray] = []
            for z in scorer.slices(chunk_arr):
                ref_records.append(K.quantize_logprobs(z))
            ref_all = np.concatenate(ref_records, axis=0)

            try:
                state = install_control_vectors(
                    trunk_model,
                    [(cv, float(grid[0]))],
                    base_arch=base_arch,
                    config=config,
                    mode="static",
                    apply_modes=[apply_mode],
                )

                def _measure(st_val: float) -> CalibrationPoint:
                    state.set_static_strengths([float(st_val)])
                    kld_parts: list[np.ndarray] = []
                    n_same = 0
                    pos = 0
                    for z in scorer.slices(chunk_arr):
                        take = len(z)
                        kld_vec, same_vec = K.kld_rows(z, ref_all[pos : pos + take])
                        kld_parts.append(kld_vec)
                        n_same += int(same_vec.sum())
                        pos += take
                    all_kld = (
                        np.concatenate(kld_parts, axis=0)
                        if kld_parts
                        else np.empty(0, dtype=np.float64)
                    )
                    n_pos = int(all_kld.size)
                    mean_kld = float(all_kld.mean()) if n_pos else 0.0
                    if n_pos > 0 and not np.all(np.isfinite(all_kld)):
                        stderr = math.nan
                    elif n_pos > 10:
                        var = float(all_kld.var())
                        stderr = math.sqrt(var / (n_pos - 1)) if var > 0.0 else 0.0
                    else:
                        stderr = 0.0
                    same_top_p = (n_same / n_pos) if n_pos else 0.0
                    trimmed_kld = _trimmed_mean(all_kld, frac=0.10)
                    mx.clear_cache()
                    return CalibrationPoint(
                        strength=float(st_val),
                        mean_kld=mean_kld,
                        stderr=stderr,
                        same_top_p=same_top_p,
                        within_target=(
                            math.isfinite(trimmed_kld) and trimmed_kld <= target_kld
                        ),
                        trimmed_kld=trimmed_kld,
                    )

                for st in grid:
                    points.append(_measure(float(st)))

                # When the auto grid's weakest magnitude still exceeds
                # target_kld, halve down up to 3 steps to find a passing point.
                if auto_grid and points and not any(p.within_target for p in points):
                    cur = min(points, key=lambda p: abs(p.strength)).strength
                    for _ in range(3):
                        cur = cur * 0.5
                        pt = _measure(cur)
                        points.append(pt)
                        if pt.within_target:
                            break
            finally:
                remove_control_vectors(trunk_model)
                mx.clear_cache()
    finally:
        cb_phase.restore(before)

    points.sort(key=lambda p: abs(p.strength))
    return points


def capture_contrast_rows(
    model: Any,
    processor: Any,
    config: Any,
    *,
    pos_prompts: list[str],
    neg_prompts: list[str],
    pos_system: str | None = None,
    neg_system: str | None = None,
    template_kwargs: dict[str, Any] | None = None,
    positions: int = 1,
    n_layer: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Capture ``(pos_rows, neg_rows)`` of shape ``[n_layer, N, n_embd]`` in
    float32 on an already-loaded model."""
    import contextlib
    import importlib

    import mlx.core as mx

    from gmlx.commands.capture import prompt_ids
    from gmlx.gen.prefill_decay import _STOCK_BASE
    from gmlx.serve import cb_phase
    from gmlx.tune.capture import block_outputs, capture_layers, layer_capture

    kw = dict(template_kwargs or {})
    layers = capture_layers(model, n_layer=n_layer)

    def _run_set(prompts: list[str], system: str | None, rec: Any) -> np.ndarray:
        cols: list[np.ndarray] = []
        for user in prompts:
            ids = prompt_ids(model, processor, config, user, system, kw)
            out = block_outputs(model, ids, rec, step=_STOCK_BASE)
            cols.append(np.asarray(out.astype(mx.float32), dtype=np.float32))
            mx.clear_cache()
        # Stack to [n_layer, n_prompts, n_embd].
        return np.stack(cols, axis=1)

    wired: contextlib.AbstractContextManager = contextlib.nullcontext()
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        wired = importlib.import_module("gmlx._vendor.mlx_lm.generate").wired_limit(
            model
        )
    before = cb_phase.snapshot()
    cb_phase.flip("prefill", model)
    try:
        with wired, layer_capture(layers, positions) as rec:
            pos_arr = _run_set(pos_prompts, pos_system, rec)
            neg_arr = _run_set(neg_prompts, neg_system, rec)
    finally:
        cb_phase.restore(before)
    return pos_arr, neg_arr


def load_prompt_jsonl(path: str, *, limit: int | None = None) -> list[str]:
    """Read a JSONL file of one JSON string per line (matching ``gmlx capture``)."""
    import json

    ap = os.path.abspath(os.path.expanduser(path))
    prompts: list[str] = []
    with open(ap, encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                val = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
            if not isinstance(val, str):
                raise ValueError(
                    f"{path}:{lineno}: expected a JSON string, got {type(val).__name__}"
                )
            prompts.append(val)
            if limit is not None and len(prompts) >= limit:
                break
    if not prompts:
        raise ValueError(f"{path}: no prompts found")
    return prompts
