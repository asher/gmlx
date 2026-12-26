# SPDX-License-Identifier: Apache-2.0
# Ported from openjev/openjev helper/shim.py at revision 0b6bb6e (the text
# lane of the targeted readout) and modified for gmlx (Apache-2.0; see
# licenses/openjev-LICENSE).
"""The letter readout: OpenJev's decision protocol for autoregressive models.

Each question becomes one user prompt that lists its options under letters.
The answer is the model's score for each of those letters at the first
output position, divided by a temperature and normalized over the letters.
OpenJev was trained on options written ``[A] name: text``; a stock chat
model given that form tends to answer ``[`` first, leaving the letters a
sliver of the first position, so every other model gets ``A) name: text``
(``option_style`` chooses).
A question with more than 52 options reads each chunk of at most 52, then
the chunk winners, and composes one distribution over all options.

This module is pure Python: the request fields, the prompt text of every
pass, and the answers. A format object (``LetterFormat`` here,
``model_template.TemplateFormat`` for a model's own decision template)
writes the passes and turns their scores into probabilities; the
chunking, orderings and stages are shared. Each question is a generator that yields the passes
it needs and receives their candidate scores, so a reader can batch the
passes of many questions into one forward. ``ar_reader`` runs the passes."""

from __future__ import annotations

import itertools
import json
import math
import random
from dataclasses import dataclass
from typing import Any, Generator

from .decide import answer_name
from .schema import Limits, SchemaError, jev_schema, schedule

LETTERS = [chr(65 + i) for i in range(26)] + [chr(97 + i) for i in range(26)]
# The settings OpenJev's measurements used (serve/SERVE.md).
T = 0.85
NOUL_T = 1.829074
NOUL_BIAS = 0.0
NOUL_TRUE = "The statement is true."
NOUL_FALSE = "The statement is false."
SCORE_SUFFIX = " Rate along the ordered levels below (lowest first)."
ANSWER_LINE = "Answer with the letter of the best option only."
# How an option line opens: OpenJev's trained form, and the plain form for
# every other model.
BRACKET = "[A]"
PLAIN = "A)"

# Request fields the letter readout does not use, top level and per question.
IGNORED = ("instructions", "auto_max", "auto_threshold", "steps", "think",
           "think_threshold", "think_budget", "chunk_rows", "chunk_prompt",
           "sequential", "seed")
IGNORED_PER_QUESTION = ("depends_on", "alone")


class ReadoutIncomplete(RuntimeError):
    """A candidate score came back missing or not finite."""


@dataclass(frozen=True)
class Pass:
    """One prompt to read: the user message and how many letters it lists."""
    text: str
    letters: int


Read = Generator[list[Pass], list[list[float]], Any]


def has_image(state) -> bool:
    """True when the helper would send part of ``state`` as an image."""
    if not isinstance(state, dict):
        return False
    for key in ("screenshot", "image"):
        v = state.get(key)
        if isinstance(v, str) and (v.startswith("data:image") or len(v) > 2000):
            return True
    return False


def state_text(body) -> str:
    """The state as prompt text: an object as JSON with its characters kept,
    anything else as its string."""
    state = body.get("state")
    if state is None:
        raise SchemaError("state: required")
    if isinstance(state, dict):
        return json.dumps(state, ensure_ascii=False)
    return str(state)


def prefix_text(state: str) -> str:
    """The user message up to the state's end, the part every pass shares."""
    return f"State:\n{state}"


def option_style(*names) -> str:
    """``BRACKET`` when any of ``names`` (a model's path, id or alias)
    says OpenJev, else ``PLAIN``. OpenJev's header carries no name of its
    own, so the file and the entry are what identify it."""
    if any(isinstance(n, str) and "openjev" in n.lower() for n in names):
        return BRACKET
    return PLAIN


def _option_line(i: int, name: str, desc: str, style: str) -> str:
    if style == BRACKET:
        return f"[{LETTERS[i]}] {name}: {desc}"
    return f"{LETTERS[i]}) {name}: {desc}"


def prompt_text(state: str, instructions: str, options, style: str = BRACKET) -> str:
    lines = "\n".join(_option_line(i, k, d, style) for i, (k, d) in enumerate(options))
    return (prefix_text(state)
            + f"\n\nQuestion: {instructions}\nOptions:\n{lines}\n\n{ANSWER_LINE}")


def asked_text(q) -> str:
    """A question's instructions as a letter pass words them."""
    return q["instructions"] + (SCORE_SUFFIX if q["type"] == "score" else "")


class LetterFormat:
    """The letter prompt: options under letters in ``style``, scores at
    ``T``, and the noul answer recalibrated."""

    name = "letters"
    max_options = 52

    def __init__(self, style: str = BRACKET):
        self.style = style

    def options(self, q):
        return q["options"]

    def orderings(self, q, orderings: int) -> int:
        """How many option orders a question reads."""
        return orderings

    def prompt(self, state: str, q, options) -> str:
        return prompt_text(state, asked_text(q), options, self.style)

    def size(self, option) -> int:
        return len(option[0]) + len(option[1])

    def probs(self, scores: list[float], q, n: int) -> list[float]:
        return _probs(scores)

    def noul(self, p: list[float]) -> float:
        py = min(max(p[0], 1e-4), 1 - 1e-4)
        z = math.log(py / (1 - py)) / NOUL_T + NOUL_BIAS
        return 1 / (1 + math.exp(-z))

    def prefix_text(self, state: str) -> str:
        return prefix_text(state)

    def split(self, tokens, state: str) -> tuple[list[int], int]:
        """The prefix ids every pass on ``state`` shares, and their length:
        the common start of the prompt that ends at the state and of a pass
        prompt. Every pass continues the state with the same text, so any
        pass gives the same split. Tokens that merge across the state's end
        stay in the tails."""
        head = tokens.ids(prefix_text(state))
        full = tokens.ids(prompt_text(state, "", [], self.style))
        n = 0
        for a, b in zip(head, full):
            if a != b:
                break
            n += 1
        return full[:n], n


def as_format(style):
    """``style`` as a format: a letter style string, or a format as is."""
    return LetterFormat(style) if isinstance(style, str) else style


def _instructions(q) -> str:
    i = q.get("instructions")
    return i if isinstance(i, str) else str(i)


def _desc(v) -> str:
    if v is None:
        return ""
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def parse(body, limits: Limits = Limits()) -> dict:
    """The letter schema of a Jev request body. The structural rules are the
    Jev ones, without a cap on options. Each question needs ``instructions``.
    ``samples`` is the number of option orders to average. Each question
    keeps its request form as ``raw``."""
    raw = body.get("questions")
    trimmed = {}
    if isinstance(raw, dict):
        trimmed = {
            qid: ({k: v for k, v in q.items() if k not in IGNORED_PER_QUESTION}
                  if isinstance(q, dict) else q)
            for qid, q in raw.items()}
    shared = {"questions": trimmed if isinstance(raw, dict) else raw}
    if "ask" in body:
        shared["ask"] = body["ask"]
    checked = jev_schema(shared, limits, max_alternatives=None)
    questions = []
    for q in checked["questions"]:
        src = raw[q["id"]]
        if src.get("instructions") is None:
            raise SchemaError(f"question {q['id']!r}: instructions is required")
        instructions = _instructions(src)
        crit = src.get("criteria")
        if q["type"] == "choice":
            options = [(k, _desc(v)) for k, v in crit.items()]
        elif q["type"] == "score":
            options = [(str(i), _desc(level)) for i, level in enumerate(crit)]
        else:
            crit = crit or {}
            options = [("yes", _desc(crit.get("true")) or NOUL_TRUE),
                       ("no", _desc(crit.get("false")) or NOUL_FALSE)]
        questions.append({**q, "instructions": instructions, "options": options,
                          "raw": src})
    samples = body.get("samples", "auto")
    if samples == "auto":
        orderings = 1
    elif isinstance(samples, int) and not isinstance(samples, bool) and samples >= 1:
        orderings = min(samples, limits.max_samples)
    else:
        raise SchemaError('schema: samples must be a positive count or "auto"')
    return {"questions": questions, "ask": checked["ask"], "orderings": orderings}


def ignored(body) -> set:
    """The request fields this readout ignores, per-question ones by name."""
    out = set(body) & set(IGNORED)
    for q in (body.get("questions") or {}).values():
        if isinstance(q, dict):
            out |= set(q) & set(IGNORED_PER_QUESTION)
    return out


def softmax(z: list[float]) -> list[float]:
    m = max(z)
    e = [math.exp(v - m) for v in z]
    s = sum(e)
    return [v / s for v in e]


def check_finite(scores: list[float]) -> None:
    if any(not math.isfinite(v) for v in scores):
        bad = sum(not math.isfinite(v) for v in scores)
        raise ReadoutIncomplete(f"{bad} of {len(scores)} candidate scores not finite")


def _probs(scores: list[float]) -> list[float]:
    """Letter scores to probabilities: divided by ``T``, then normalized.
    Log-probabilities and raw logits give the same result."""
    check_finite(scores)
    return softmax([v / T for v in scores])


def _orders(n: int, orderings: int) -> list[list[int]]:
    """Each lettering of ``n`` options as indices: the given order alone,
    evenly spaced rotations for ``orderings <= n`` so no option repeats a
    letter, all ``n`` forward rotations plus evenly spaced reversed rotations
    up to ``2 * n`` (for ``n >= 3``), then distinct seeded shuffles up to
    ``n!`` and cycling past ``n!``."""
    if orderings <= 1:
        return [list(range(n))]
    if n <= 1:
        return [list(range(n)) for _ in range(orderings)]
    if orderings <= n:
        return [
            [(i + (j * n) // orderings) % n for i in range(n)]
            for j in range(orderings)
        ]
    pool = [[(i + s) % n for i in range(n)] for s in range(n)]
    if n >= 3:
        if orderings <= 2 * n:
            rem = orderings - n
            pool.extend([
                [(n - 1 - i + (j * n) // rem) % n for i in range(n)]
                for j in range(rem)
            ])
        else:
            pool.extend([[(n - 1 - i + s) % n for i in range(n)] for s in range(n)])
            limit = min(orderings, math.factorial(n))
            if len(pool) < limit:
                used = {tuple(order) for order in pool}
                if n <= 5:
                    rest = [
                        list(p) for p in itertools.permutations(range(n))
                        if p not in used
                    ]
                    random.Random(0).shuffle(rest)
                    pool.extend(rest)
                else:
                    rng = random.Random(0)
                    while len(pool) < limit:
                        order = list(range(n))
                        rng.shuffle(order)
                        key = tuple(order)
                        if key not in used:
                            used.add(key)
                            pool.append(order)
    return [list(pool[j % len(pool)]) for j in range(orderings)]


def _chunks(options, most: int = 52) -> list:
    """The options in near-equal chunks of at most ``most``."""
    if len(options) <= most:
        return [options]
    k = -(-len(options) // most)
    size = -(-len(options) // k)
    return [options[i:i + size] for i in range(0, len(options), size)]


def _readout(state: str, q, options, orderings: int, fmt, n: int) -> Read:
    """Probabilities aligned with ``options``, averaged over ``orderings``
    letterings. ``n`` is the question's whole option count."""
    orders = _orders(len(options), orderings)
    got = yield [Pass(fmt.prompt(state, q, [options[i] for i in order]), len(options))
                 for order in orders]
    if len(orders) == 1:
        return fmt.probs(got[0], q, n)
    acc = [0.0] * len(options)
    for order, scores in zip(orders, got):
        p = fmt.probs(scores, q, n)
        for pos, i in enumerate(order):
            acc[i] += p[pos] / orderings
    return acc


def gather(reads: list[Read]) -> Read:
    """Run reads side by side: each round yields every pending pass of every
    read, and the result lists each read's value."""
    values: list[Any] = [None] * len(reads)
    pending: dict[int, list[Pass]] = {}
    for i, r in enumerate(reads):
        try:
            pending[i] = next(r)
        except StopIteration as e:
            values[i] = e.value
    while pending:
        order = list(pending)
        got = yield [p for i in order for p in pending[i]]
        pos, nxt = 0, {}
        for i in order:
            n = len(pending[i])
            part, pos = got[pos:pos + n], pos + n
            try:
                nxt[i] = reads[i].send(part)
            except StopIteration as e:
                values[i] = e.value
        pending = nxt
    return values


def distribution(state: str, q, orderings: int, style=BRACKET) -> Read:
    """The option distribution. Above the format's option limit (52 letters)
    each near-equal chunk within it is read, then the chunk winners, and the
    two compose as
    p(i) ~ p_final(chunk of i) * p_chunk(i) / p_chunk(winner of that chunk)."""
    fmt = as_format(style)
    options = fmt.options(q)
    orderings = fmt.orderings(q, orderings)
    n = len(options)
    if n <= fmt.max_options:
        return (yield from _readout(state, q, options, orderings, fmt, n))
    chunks = _chunks(options, fmt.max_options)
    parts = yield from gather(
        [_readout(state, q, c, orderings, fmt, n) for c in chunks])
    wins = [max(range(len(p)), key=p.__getitem__) for p in parts]
    final = yield from _readout(
        state, q, [c[w] for c, w in zip(chunks, wins)], orderings, fmt, n)
    raw = [final[c] * pi / p[w] for c, (p, w) in enumerate(zip(parts, wins))
           for pi in p]
    s = sum(raw)
    return [v / s for v in raw]


def answer(state: str, q, orderings: int, style=BRACKET) -> Read:
    """One question's internal answer: the chosen label, the probabilities by
    option name and the chosen probability."""
    fmt = as_format(style)
    p = yield from distribution(state, q, orderings, fmt)
    names = [c[0] for c in q["choices"]]
    if q["type"] == "noul":
        yes = fmt.noul(p)
        return {"type": "noul", "label": "yes" if yes >= 0.5 else "no",
                "noul": yes, "probabilities": {"yes": yes, "no": 1 - yes},
                "chosen_probability": max(yes, 1 - yes)}
    top = max(range(len(p)), key=p.__getitem__)
    a = {"type": q["type"], "label": names[top],
         "probabilities": dict(zip(names, p)), "chosen_probability": p[top]}
    a["choice" if q["type"] == "choice" else "level"] = names[top]
    return a


def _asked(schema) -> list:
    return [q for q in schema["questions"]
            if not schema.get("ask") or q["id"] in schema["ask"]]


def pass_texts(schema, state: str, style=BRACKET) -> list[str]:
    """The text of every pass the decision can send before any answer is
    known: each ordering of each chunk of each asked question."""
    fmt = as_format(style)
    out = []
    for q in _asked(schema):
        for c in _chunks(fmt.options(q), fmt.max_options):
            out += [fmt.prompt(state, q, [c[i] for i in order])
                    for order in _orders(len(c), fmt.orderings(q, schema["orderings"]))]
    return out


def winner_bounds(schema, state: str, style=BRACKET) -> list[str]:
    """For each asked question past the option limit, a text at least as
    long as its winners pass: the longest option of each chunk."""
    fmt = as_format(style)
    return [fmt.prompt(state, q, [max(c, key=fmt.size)
                                  for c in _chunks(fmt.options(q), fmt.max_options)])
            for q in _asked(schema) if len(fmt.options(q)) > fmt.max_options]


def decision(schema, state: str, style=BRACKET) -> Read:
    """The whole request: the questions in stages by their ``ask_if``
    dependencies, every question of a stage read side by side. Returns the
    answers, the stages and the skipped questions."""
    fmt = as_format(style)
    qs = _asked(schema)
    by_id = {q["id"]: q for q in qs}
    answered: dict[str, Any] = {}
    stages, skipped = [], {}
    for level in schedule(qs):
        asked = []
        for q in level:
            failed = next(((dep, vals) for dep, vals in q["ask_if"].items()
                           if answer_name(by_id[dep], answered.get(dep)) not in vals),
                          None)
            if failed:
                answered[q["id"]] = None
                skipped[q["id"]] = {
                    "because": failed[0],
                    "was": answer_name(by_id[failed[0]], answered.get(failed[0])),
                    "wanted": failed[1],
                }
                continue
            asked.append(q)
        if not asked:
            continue
        stages.append([q["id"] for q in asked])
        got = yield from gather([answer(state, q, schema["orderings"], fmt) for q in asked])
        answered.update({q["id"]: a for q, a in zip(asked, got)})
    return {"answers": answered, "stages": stages, "skipped": skipped}
