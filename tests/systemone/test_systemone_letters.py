"""The letter readout matches OpenJev's helper on the same letter scores.

The helper runs with the settings of its serving guide and a fake client
that scores each option letter by a hash of the prompt. ``letters`` runs its
decision generator on the same scores. Both must send the same prompts and
return the same answers, up to the helper's rounding to 4 decimals."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import types
from pathlib import Path

import pytest

from gmlx.systemone import letters
from gmlx.systemone.contract import jev_answers
from gmlx.systemone.schema import Limits, SchemaError

REF = Path(__file__).with_name("_openjev_helper_ref.py")
SETTINGS = {"READOUT_T": "0.85", "READOUT_NOUL_T": "1.829074",
            "READOUT_NOUL_BIAS": "0", "READOUT_TARGETED": "1",
            "READOUT_INSTR_STYLE": "pyrepr"}
LETTER_BASE = 1000


def score(text: str, i: int) -> float:
    """A log-probability-like score for letter ``i`` in prompt ``text``."""
    h = hashlib.sha256(f"{text}\0{i}".encode()).digest()
    return -8.0 * int.from_bytes(h[:4], "big") / 2**32


@pytest.fixture
def helper(monkeypatch):
    for k, v in SETTINGS.items():
        monkeypatch.setenv(k, v)
    openai = types.ModuleType("openai")
    openai.OpenAI = lambda base_url, api_key: types.SimpleNamespace(base_url=base_url)
    monkeypatch.setitem(sys.modules, "openai", openai)
    monkeypatch.setitem(sys.modules, "transformers", types.ModuleType("transformers"))
    spec = importlib.util.spec_from_file_location("_openjev_helper_ref", REF)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._ids.update({L: LETTER_BASE + i for i, L in enumerate(mod.LETTERS)})
    sent = []

    def create(messages, extra_body, **kw):
        content = messages[0]["content"]
        sent.append(content)
        top = [types.SimpleNamespace(token=f"token_id:{t}",
                                     logprob=score(content, t - LETTER_BASE))
               for t in extra_body["logprob_token_ids"]]
        choice = types.SimpleNamespace(logprobs=types.SimpleNamespace(
            content=[types.SimpleNamespace(top_logprobs=top)]))
        return types.SimpleNamespace(choices=[choice], usage=types.SimpleNamespace(
            prompt_tokens=len(content)))

    mod.client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    mod.sent = sent
    return mod


def _helper_body(helper, body, orderings=1):
    helper.PERMS = orderings
    state = helper.with_image(body["state"])
    answers, tokens = {}, 0
    for qid, q in body["questions"].items():
        a, t = helper.ANSWER[q["type"]](state, q)
        answers[qid], tokens = a, tokens + t
    return answers, tokens


def _gmlx_body(body):
    schema = letters.parse(body, Limits(max_samples=8))
    read = letters.decision(schema, letters.state_text(body))
    texts = []
    try:
        batch = next(read)
        while True:
            texts += [p.text for p in batch]
            batch = read.send([[score(p.text, i) for i in range(p.letters)]
                               for p in batch])
    except StopIteration as stop:
        out = stop.value
    return jev_answers(schema, out), texts, out


def _close(got, want):
    if isinstance(want, dict):
        assert set(got) == set(want)
        for k in want:
            _close(got[k], want[k])
    elif isinstance(want, float):
        assert got == pytest.approx(want, abs=6e-5)
    else:
        assert got == want


TICKET = "Customer message: I was charged twice for my order last week and nobody has replied."
SERVE_EXAMPLE = {
    "route": {"type": "choice", "instructions": "Which team should handle this message?",
              "criteria": {"billing": "charges, refunds, invoices",
                           "shipping": "delivery and tracking",
                           "technical": "bugs and login problems"}},
    "angry": {"type": "noul", "instructions": "Is the customer angry?"},
    "urgency": {"type": "score", "instructions": "How urgent is this message?",
                "criteria": ["can wait", "should be handled today",
                             "needs an immediate reply"]},
}


def _options(n):
    return {f"opt{i}": (f"option number {i}" if i % 3 else None) for i in range(n)}


CASES = [
    ("serve_example", {"state": TICKET, "questions": SERVE_EXAMPLE}, 1),
    ("dict_state_non_ascii", {
        "state": {"page": "Caf\u00e9 m\u00fcnchen", "city": "\u6771\u4eac",
                  "items": [1, 2]},
        "questions": {
            "open": {"type": "noul", "instructions": {"goal": "is it open?"},
                     "criteria": {"true": "open now", "false": {"why": "closed"}}},
            "pick": {"type": "choice", "instructions": ["pick", "one"],
                     "criteria": {"a": {"k": "\u00e9"}, "b": None}},
        }}, 1),
    ("list_state", {"state": ["a", "b"], "questions": {"q": SERVE_EXAMPLE["angry"]}}, 1),
    ("samples_3", {"state": TICKET, "questions": SERVE_EXAMPLE}, 3),
    ("letters_52", {"state": TICKET, "questions": {"q": {
        "type": "choice", "instructions": "Which one?", "criteria": _options(52)}}}, 1),
    ("composed_60", {"state": TICKET, "questions": {"q": {
        "type": "choice", "instructions": "Which one?", "criteria": _options(60)}}}, 1),
    ("composed_120_samples_2", {"state": TICKET, "questions": {"q": {
        "type": "choice", "instructions": "Which one?", "criteria": _options(120)}}}, 2),
    ("score_long", {"state": TICKET, "questions": {"q": {
        "type": "score", "instructions": "How bad?",
        "criteria": [f"level {i}" for i in range(12)]}}}, 1),
]


@pytest.mark.parametrize("name,body,orderings", CASES, ids=[c[0] for c in CASES])
def test_answers_match_the_helper(helper, monkeypatch, name, body, orderings):
    if orderings > 1:
        # Keep parity checks against the vendored helper's original RNG loop.
        import random

        def _legacy_orders(n: int, count: int) -> list[list[int]]:
            out = []
            for j in range(count):
                order = list(range(n))
                random.Random(j).shuffle(order)
                out.append(order)
            return out

        monkeypatch.setattr(letters, "_orders", _legacy_orders)
    body = dict(body, samples=orderings)
    want, want_tokens = _helper_body(helper, body, orderings)
    got, texts, _ = _gmlx_body(body)
    assert sorted(texts) == sorted(helper.sent)
    assert sum(len(t) for t in texts) == want_tokens
    for qid in want:
        _close(got[qid], want[qid])


def test_orders_are_distinct_and_position_balanced():
    import math
    from collections import Counter

    assert letters._orders(3, 1) == [[0, 1, 2]]
    assert letters._orders(1, 3) == [[0], [0], [0]]
    assert letters._orders(2, 2) == [[0, 1], [1, 0]]

    for n, count in ((3, 3), (3, 6), (4, 4), (4, 8), (4, 24), (5, 5), (5, 10), (5, 32)):
        orders = letters._orders(n, count)
        assert len(orders) == count
        assert len({tuple(o) for o in orders}) == min(count, math.factorial(n))
        for o in orders:
            assert sorted(o) == list(range(n))
        if count % n == 0 and count <= 2 * n:
            for pos in range(n):
                assert Counter(o[pos] for o in orders) == {i: count // n for i in range(n)}

    orders_2_3 = letters._orders(2, 3)
    assert orders_2_3 == [[0, 1], [1, 0], [0, 1]]
    orders_2_3[0][0] = 99
    assert orders_2_3[2] == [0, 1]

    orders_3_8 = letters._orders(3, 8)
    counts_3_8 = Counter(tuple(o) for o in orders_3_8)
    assert len(counts_3_8) == 6
    assert max(counts_3_8.values()) - min(counts_3_8.values()) <= 1
    orders_3_8[0][0] = 99
    assert orders_3_8[6] != orders_3_8[0]

    for n, count in ((6, 6), (8, 3), (8, 11), (8, 16), (6, 14), (52, 8)):
        orders = letters._orders(n, count)
        assert len(orders) == count
        assert len({tuple(o) for o in orders}) == count
        assert all(sorted(o) == list(range(n)) for o in orders)
        if count <= n:
            for opt in range(n):
                assert len({o.index(opt) for o in orders}) == count
        elif count <= 2 * n:
            for opt in range(n):
                assert len({o.index(opt) for o in orders[:n]}) == n
                assert len({o.index(opt) for o in orders[n:]}) == count - n
                if count == 2 * n:
                    assert Counter(o.index(opt) for o in orders) == {
                        pos: 2 for pos in range(n)
                    }

    assert letters._orders(3, 6) == [
        [0, 1, 2], [1, 2, 0], [2, 0, 1],
        [2, 1, 0], [0, 2, 1], [1, 0, 2],
    ]


def test_samples_3_sends_distinct_balanced_prompts_for_three_options():
    from collections import Counter

    body = {"state": TICKET, "questions": {"route": SERVE_EXAMPLE["route"]}, "samples": 3}
    schema = letters.parse(body, Limits(max_samples=8))
    texts = letters.pass_texts(schema, letters.state_text(body), letters.PLAIN)
    assert len(texts) == 3
    assert len(set(texts)) == 3
    keys = list(SERVE_EXAMPLE["route"]["criteria"].keys())
    pos_counts = {pos: Counter() for pos in ("A", "B", "C")}
    for text in texts:
        opts = text.split("Options:\n", 1)[1].split("\n\n", 1)[0].splitlines()
        assert len(opts) == 3
        for line in opts:
            letter = line[0]
            key = line.split(") ", 1)[1].split(":", 1)[0]
            pos_counts[letter][key] += 1
    for letter in ("A", "B", "C"):
        assert pos_counts[letter] == {k: 1 for k in keys}


def test_a_dict_state_keeps_its_characters():
    text = letters.state_text({"state": {"city": "\u6771\u4eac"}})
    assert text == '{"city": "\u6771\u4eac"}'


def test_ask_if_skips_a_question_on_the_earlier_answer():
    body = {"state": TICKET, "questions": {
        "angry": SERVE_EXAMPLE["angry"],
        "calm_down": {"type": "noul", "instructions": "Offer a coupon?",
                      "ask_if": {"angry": ["yes"]}},
    }}
    _, texts, out = _gmlx_body(body)
    first = out["answers"]["angry"]["label"]
    if first == "yes":
        assert out["stages"] == [["angry"], ["calm_down"]] and len(texts) == 2
    else:
        assert out["skipped"] == {"calm_down": {"because": "angry", "was": "no",
                                                "wanted": ["yes"]}}
        assert out["answers"]["calm_down"] is None and len(texts) == 1


def test_ask_answers_only_the_asked_questions():
    body = {"state": TICKET, "questions": SERVE_EXAMPLE, "ask": ["route"]}
    _, texts, out = _gmlx_body(body)
    assert list(out["answers"]) == ["route"] and len(texts) == 1


@pytest.mark.parametrize("questions,message", [
    ({"q": {"type": "noul"}}, "instructions is required"),
    ({"q": {"type": "noul", "instructions": "x", "criteria": ["a"]}}, "noul criteria"),
    ({"q": {"type": "maybe", "instructions": "x"}}, "unknown type"),
    ({"q": {"type": "score", "instructions": "x", "criteria": ["only"]}},
     "at least two"),
    ({}, "non-empty map"),
])
def test_bad_questions_are_schema_errors(questions, message):
    with pytest.raises(SchemaError, match=message):
        letters.parse({"state": "s", "questions": questions})


def test_many_options_parse_without_a_cap():
    schema = letters.parse({"state": "s", "questions": {"q": {
        "type": "choice", "instructions": "x", "criteria": _options(200)}}})
    assert len(schema["questions"][0]["options"]) == 200


@pytest.mark.parametrize("samples,orderings", [("auto", 1), (1, 1), (4, 4), (99, 8)])
def test_samples_count_the_orderings(samples, orderings):
    body = {"state": "s", "questions": {"q": SERVE_EXAMPLE["angry"]}, "samples": samples}
    assert letters.parse(body, Limits(max_samples=8))["orderings"] == orderings


@pytest.mark.parametrize("samples", [0, True, "four", 1.5])
def test_bad_samples_are_schema_errors(samples):
    body = {"state": "s", "questions": {"q": SERVE_EXAMPLE["angry"]}, "samples": samples}
    with pytest.raises(SchemaError, match="samples"):
        letters.parse(body)


def test_ignored_fields_name_the_unused_settings():
    body = {"state": "s", "steps": 2, "think": "auto", "seed": 3, "samples": 2,
            "questions": {"a": {"type": "noul", "instructions": "x", "alone": True},
                          "b": {"type": "noul", "instructions": "y",
                                "depends_on": ["a"]}}}
    assert letters.ignored(body) == {"steps", "think", "seed", "alone", "depends_on"}
    schema = letters.parse(body)
    assert [q["depends_on"] for q in schema["questions"]] == [[], []]


def test_image_states_are_recognized():
    assert letters.has_image({"screenshot": "data:image/png;base64,AAAA"})
    assert letters.has_image({"image": "x" * 2001})
    assert not letters.has_image({"image": "a caption"})
    assert not letters.has_image("data:image/png;base64,AAAA")


def test_a_non_finite_score_fails_the_read():
    read = letters.decision(letters.parse(
        {"state": "s", "questions": {"q": SERVE_EXAMPLE["angry"]}}), "s")
    next(read)
    with pytest.raises(letters.ReadoutIncomplete):
        read.send([[0.0, float("nan")]])


# the option form: OpenJev's brackets, plain letters for every other model

def test_the_plain_style_letters_options_without_brackets():
    options = [("billing", "charges"), ("shipping", "delivery")]
    plain = letters.prompt_text("s", "Which?", options, letters.PLAIN)
    assert "\nA) billing: charges\nB) shipping: delivery\n" in plain
    assert "[" not in plain
    bracket = letters.prompt_text("s", "Which?", options, letters.BRACKET)
    assert "\n[A] billing: charges\n[B] shipping: delivery\n" in bracket
    assert letters.prompt_text("s", "Which?", options) == bracket
    assert plain.endswith(letters.ANSWER_LINE) and bracket.endswith(letters.ANSWER_LINE)


@pytest.mark.parametrize("names,style", [
    (("/models/OpenJev-Q4_K_M.gguf",), letters.BRACKET),
    (("/models/openjev__openjev-GGUF/OpenJev-Flash-9B-Q6_K.gguf",), letters.BRACKET),
    (("/models/decider.gguf", "openjev"), letters.BRACKET),
    (("/models/gemma-4-12b-it-Q4_K_M.gguf", "gemma"), letters.PLAIN),
    (("/models/Qwen3.8-27B-UD-Q6_K_XL.gguf", None), letters.PLAIN),
    ((None, ""), letters.PLAIN),
])
def test_only_openjev_keeps_its_bracket_form(names, style):
    assert letters.option_style(*names) == style


def test_the_style_reaches_every_pass_of_a_decision():
    body = {"state": TICKET, "questions": {
        "q": {"type": "choice", "instructions": "Which one?", "criteria": _options(60)},
        "angry": SERVE_EXAMPLE["angry"],
        "urgency": SERVE_EXAMPLE["urgency"]}, "samples": 2}
    schema = letters.parse(body, Limits(max_samples=8))
    state = letters.state_text(body)
    read = letters.decision(schema, state, letters.PLAIN)
    texts = []
    try:
        batch = next(read)
        while True:
            texts += [p.text for p in batch]
            batch = read.send([[score(p.text, i) for i in range(p.letters)]
                               for p in batch])
    except StopIteration:
        pass
    assert texts and all("[" not in t.split("Options:\n", 1)[1] for t in texts)
    assert all("\nA) " in t for t in texts)
    planned = letters.pass_texts(schema, state, letters.PLAIN)
    assert set(planned) <= set(texts)
    bounds = letters.winner_bounds(schema, state, letters.PLAIN)
    assert len(bounds) == 1 and "\nA) " in bounds[0] and "[" not in bounds[0].split("Options:\n", 1)[1]
    assert all("\n[A] " in t for t in letters.pass_texts(schema, state))
