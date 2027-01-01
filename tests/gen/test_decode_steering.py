"""Tests for tokenizer-agnostic bias rules, DRY repetition penalty,
thinking-loop damping, soft thinking budget, config/serve wiring, and MTP
SpecRowProcessors parity."""

from __future__ import annotations

import importlib
from types import SimpleNamespace

import mlx.core as mx
import pytest

from gmlx import config
from gmlx.gen.bias_rules import (
    BAN_BIAS,
    PrefixTrieBiasProcessor,
    StaticBiasProcessor,
    Utf8ByteGuardProcessor,
    compile_text_rule,
    make_bias_rule_processors,
    normalize_bias_rules,
    parse_bias_rule,
    preview_bias_rule,
    vocab_table,
)
from gmlx.gen.generation import build_steering_processors
from gmlx.gen.penalties import (
    DRYPenalty,
    make_dry_penalty,
    resolve_dry_breakers,
    validate_dry_params,
)
from gmlx.gen.thinking_budget import (
    make_thinking_budget_processor,
    make_thinking_steering_processor,
    validate_thinking_steering,
)
from gmlx.spec.row_procs import SpecRowProcessors


class _FakeTokenizer:
    """Minimal vocabulary-backed tokenizer supporting both ByteLevel BPE and
    SentencePiece byte-fallback layouts for deterministic unit tests."""

    def __init__(
        self,
        id_to_piece: dict[int, str],
        *,
        special_ids: set[int] | None = None,
        eos_token_ids: set[int] | None = None,
        chat_template: str | None = None,
    ):
        self._id_to_piece = dict(id_to_piece)
        self._piece_to_id = {v: k for k, v in id_to_piece.items()}
        self.all_special_ids = sorted(special_ids or set())
        self.eos_token_ids = set(eos_token_ids or set())
        self.eos_token_id = next(iter(self.eos_token_ids), None)
        self.chat_template = chat_template
        self.vocab_size = max(id_to_piece) + 1

    def __len__(self) -> int:
        return self.vocab_size

    def get_vocab(self) -> dict[str, int]:
        return dict(self._piece_to_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._piece_to_id:
            return [self._piece_to_id[text]]
        # Greedy longest-piece match for deterministic multi-token encoding.
        out: list[int] = []
        i = 0
        n = len(text)
        keys = sorted(self._piece_to_id.keys(), key=len, reverse=True)
        while i < n:
            matched = False
            for k in keys:
                if k and text.startswith(k, i):
                    out.append(self._piece_to_id[k])
                    i += len(k)
                    matched = True
                    break
            if not matched:
                return []
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        parts = []
        for tid in ids:
            if skip_special_tokens and tid in self.all_special_ids:
                continue
            parts.append(self._id_to_piece.get(int(tid), ""))
        return "".join(parts)


def _spm_vocab_tokenizer() -> _FakeTokenizer:
    """SPM-style vocab with emoji, CJK, punctuation, raw byte tokens, and
    <think> / </think> markers."""
    vocab = {
        0: "<eos>",
        1: "<think>",
        2: "</think>",
        3: "\u2581Hello",
        4: "\u2581world",
        5: ".",
        6: "\n",
        7: "\U0001F600",       # grinning face emoji
        8: "\u2728",           # sparkles
        9: "\uFE0F",           # variation selector-16
        10: "\u200D",          # zero-width joiner
        11: "\u2014",          # em-dash (must NOT be banned by no_emoji)
        12: "\u4e2d\u6587",    # CJK text
        13: "\u3042",          # Hiragana
        14: "\u00e9",          # Latin accented e (non-ASCII, non-CJK, non-emoji)
        15: "<0xF0>",          # astral UTF-8 lead byte
        16: "<0x9F>",          # continuation byte -> U+1F000..U+1FFFF (emoji!)
        17: "<0x9D>",          # continuation byte -> U+1D000..U+1DFFF (math, safe!)
        18: "<0xE2>",          # 3-byte UTF-8 lead
        19: "<0x98>",          # 0xE2 0x98 -> U+2600..U+263F (misc symbols)
        20: "<0x80>",          # 0xE2 0x80 -> general punctuation (safe until 0x8D)
        21: "<0x8D>",          # 0xE2 0x80 0x8D -> ZWJ (blocked after E2 80!)
        22: "<0x94>",          # 0xE2 0x80 0x94 -> em-dash (safe!)
        23: "<0xEF>",          # 3-byte lead for FE0F
        24: "<0xB8>",          # 0xEF 0xB8
        25: "<0x8F>",          # 0xEF 0xB8 0x8F -> VS16 (blocked!)
        26: "<0xE4>",          # CJK lead byte
        27: "<0xB9>",          # 0xE4 0xB9 -> CJK
        28: "Wait",
        29: "\u2581Wait",
        30: "wait",
        31: "\u2581wait",
        32: "\u2581awaiting",
        33: "As",
        34: " an",
        35: " AI",
        36: "Hmm",
        37: "Actually",
        38: "Let",
        39: " me",
        40: " double",
        41: " check",
        42: ":",
        43: "foo",
        44: "bar",
        45: "baz",
        46: "?",
    }
    return _FakeTokenizer(
        vocab,
        special_ids={0, 1, 2},
        eos_token_ids={0},
        chat_template="<think>...</think>",
    )


def _bytelevel_tokenizer() -> _FakeTokenizer:
    """GPT-2 ByteLevel BPE vocab with partial 2-byte UTF-8 emoji prefix."""
    from gmlx.gen.bias_rules import _GPT2_U2B

    b2u = {v: k for k, v in _GPT2_U2B.items()}

    def _bl(raw: bytes) -> str:
        return "".join(b2u[b] for b in raw)

    vocab = {
        0: "<|endoftext|>",
        1: _bl(b" Hello"),
        2: _bl(b"\n"),
        3: _bl("\U0001F525".encode("utf-8")),     # fire emoji
        4: _bl(b"\xf0\x9f"),                      # 2-byte partial emoji prefix!
        5: _bl(b"\xf0"),                          # raw 0xF0 byte
        6: _bl(b"\x9f"),                          # raw 0x9F byte
        7: _bl(b"\x9d"),                          # raw 0x9D byte (math)
        8: _bl("\u2014".encode("utf-8")),         # em-dash
        9: _bl(" As".encode("utf-8")),
        10: _bl(" an".encode("utf-8")),
        11: _bl(" AI".encode("utf-8")),
    }
    return _FakeTokenizer(vocab, special_ids={0}, eos_token_ids={0})


# ---------------------------------------------------------------------------
# 1. Tokenizer-agnostic bias rules
# ---------------------------------------------------------------------------


def test_no_emoji_static_and_utf8_byte_guard_spm():
    tok = _spm_vocab_tokenizer()
    procs = make_bias_rule_processors(tok, bias_rules=["no_emoji"])
    assert len(procs) == 2  # StaticBiasProcessor + Utf8ByteGuardProcessor

    V = len(tok)
    # Plain ASCII tail: static emoji tokens banned, punctuation/math/special/ZWJ safe.
    logits = mx.zeros((1, V))
    for p in procs:
        logits = p(mx.array([3, 4]), logits)
    vals = logits.reshape(-1).tolist()
    for banned in (7, 8, 9):
        assert vals[banned] <= BAN_BIAS / 2
    for safe in (0, 1, 2, 3, 4, 10, 11, 12, 14, 15, 16, 17, 18, 20, 22):
        assert vals[safe] == 0.0

    # After raw 0xF0 (token 15): 0x9F (16) is blocked, 0x9D (17, math) stays 0!
    logits_f0 = mx.zeros((1, V))
    for p in procs:
        logits_f0 = p(mx.array([3, 15]), logits_f0)
    vals_f0 = logits_f0.reshape(-1).tolist()
    assert vals_f0[16] <= BAN_BIAS / 2
    assert vals_f0[17] == 0.0

    # After raw 0xE2 (token 18): 0x98 (19, misc symbols) blocked, 0x80 (20) safe!
    logits_e2 = mx.zeros((1, V))
    for p in procs:
        logits_e2 = p(mx.array([3, 18]), logits_e2)
    vals_e2 = logits_e2.reshape(-1).tolist()
    assert vals_e2[19] <= BAN_BIAS / 2
    assert vals_e2[20] == 0.0

    # After 0xE2 0x80 (tokens 18, 20): 0x8D (21, ZWJ for Indic conjuncts) and
    # 0x94 (22, em-dash) both stay safe!
    logits_e280 = mx.zeros((1, V))
    for p in procs:
        logits_e280 = p(mx.array([3, 18, 20]), logits_e280)
    vals_e280 = logits_e280.reshape(-1).tolist()
    assert vals_e280[21] == 0.0
    assert vals_e280[22] == 0.0

    # After 0xEF 0xB8 (tokens 23, 24): 0x8F (25, VS16) blocked!
    logits_vs = mx.zeros((1, V))
    for p in procs:
        logits_vs = p(mx.array([3, 23, 24]), logits_vs)
    assert logits_vs.reshape(-1).tolist()[25] <= BAN_BIAS / 2


def test_no_emoji_bytelevel_partial_prefix_and_guard():
    tok = _bytelevel_tokenizer()
    procs = make_bias_rule_processors(tok, bias_rules=["no_emoji"])
    V = len(tok)

    # Whole fire emoji (3) AND 2-byte prefix \xf0\x9f (4) are statically banned.
    logits = mx.zeros((1, V))
    for p in procs:
        logits = p(mx.array([1]), logits)
    vals = logits.reshape(-1).tolist()
    assert vals[3] <= BAN_BIAS / 2
    assert vals[4] <= BAN_BIAS / 2
    assert vals[8] == 0.0  # em-dash safe
    assert vals[0] == 0.0  # special EOS safe

    # Raw 0xF0 (5) followed by 0x9F (6) blocked, 0x9D (7) safe.
    logits_f0 = mx.zeros((1, V))
    for p in procs:
        logits_f0 = p(mx.array([1, 5]), logits_f0)
    vals_f0 = logits_f0.reshape(-1).tolist()
    assert vals_f0[6] <= BAN_BIAS / 2
    assert vals_f0[7] == 0.0


def test_ascii_only_and_no_cjk_presets():
    tok = _spm_vocab_tokenizer()
    V = len(tok)

    # ascii_only bans emoji, em-dash, CJK, accented Latin, and raw >=0x80 bytes,
    # while leaving ASCII and special tokens untouched.
    ascii_procs = make_bias_rule_processors(tok, bias_rules=["ascii_only"])
    logits = mx.zeros((1, V))
    for p in ascii_procs:
        logits = p(mx.array([3]), logits)
    vals = logits.reshape(-1).tolist()
    for banned in (7, 8, 11, 12, 13, 14, 15, 18, 26):
        assert vals[banned] <= BAN_BIAS / 2
    for safe in (0, 1, 2, 3, 4, 5, 6, 28, 32):
        assert vals[safe] == 0.0

    # no_cjk bans CJK + Kana statically and guards <0xE4> -> <0xB9> while
    # preserving emoji, accented Latin, and ASCII.
    cjk_procs = make_bias_rule_processors(tok, bias_rules=["no_cjk"])
    logits_cjk = mx.zeros((1, V))
    for p in cjk_procs:
        logits_cjk = p(mx.array([3]), logits_cjk)
    vc = logits_cjk.reshape(-1).tolist()
    assert vc[12] <= BAN_BIAS / 2
    assert vc[13] <= BAN_BIAS / 2
    assert vc[3] == 0.0
    assert vc[14] == 0.0  # accented Latin preserved
    assert vc[7] == 0.0   # emoji preserved

    # After raw <0xE4> (26), CJK continuation <0xB9> (27) is blocked by byte guard.
    logits_e4 = mx.zeros((1, V))
    for p in cjk_procs:
        logits_e4 = p(mx.array([3, 26]), logits_e4)
    assert logits_e4.reshape(-1).tolist()[27] <= BAN_BIAS / 2


def test_text_bias_word_expansion_and_phrase_trie_no_collateral():
    tok = _spm_vocab_tokenizer()
    V = len(tok)
    procs = make_bias_rule_processors(
        tok, text_bias={"Wait": -2.5, "As an AI": -50.0}
    )

    # After ["Hello", " world"] (ends in word char 'd'): space-prefixed "Wait"
    # variants (29, 31) are penalized, bare "Wait"/"wait" (28, 30) survive
    # mid-word boundary check, and "awaiting"/"As"/" an"/" AI" are untouched.
    logits = mx.zeros((1, V))
    for p in procs:
        logits = p(mx.array([3, 4]), logits)
    vals = logits.reshape(-1).tolist()
    assert vals[28] == 0.0
    assert vals[30] == 0.0
    for tid in (29, 31):
        assert vals[tid] == pytest.approx(-2.5)
    assert vals[32] == 0.0  # "awaiting" NOT poisoned
    assert vals[33] == 0.0  # "As" NOT poisoned
    assert vals[34] == 0.0  # " an" NOT poisoned
    assert vals[35] == 0.0  # " AI" NOT poisoned out of context

    # After punctuation "." (5): all four "Wait" variants (28..31) penalized.
    logits_punct = mx.zeros((1, V))
    for p in procs:
        logits_punct = p(mx.array([3, 4, 5]), logits_punct)
    vp = logits_punct.reshape(-1).tolist()
    for tid in (28, 29, 30, 31):
        assert vp[tid] == pytest.approx(-2.5)

    # Mid-word ["\u2581Hello", "As", " an"] has no leading boundary before "As".
    # After "\n" (6) -> ["\u2581Hello", "\n", "As", " an"], " AI" (35) gets -50.0.
    logits_mid = mx.zeros((1, V))
    for p in procs:
        logits_mid = p(mx.array([3, 33, 34]), logits_mid)
    assert logits_mid.reshape(-1).tolist()[35] == 0.0
    logits_phrase = mx.zeros((1, V))
    for p in procs:
        logits_phrase = p(mx.array([3, 6, 33, 34]), logits_phrase)
    assert logits_phrase.reshape(-1).tolist()[35] == pytest.approx(-50.0)


def test_scoped_bias_rules_thinking_vs_answer_and_mtp_parity():
    tok = _spm_vocab_tokenizer()
    V = len(tok)
    procs = make_bias_rule_processors(
        tok,
        bias_rules=[
            {"preset": "no_emoji", "scope": "answer"},
            {"text": "Wait", "bias": -3.0, "scope": "thinking"},
        ],
        start_in_thinking=True,
    )

    prompt = [3, 1]  # prompt ends with <think>
    # Step 0 (inside thinking): Wait penalized, emoji allowed.
    out0 = mx.zeros((1, V))
    for p in procs:
        out0 = p(mx.array(prompt), out0)
    assert out0.reshape(-1).tolist()[28] == pytest.approx(-3.0)
    assert out0.reshape(-1).tolist()[7] == 0.0

    # Step 1 (still inside thinking after token 4, "\u2581world"): space-prefixed
    # Wait (29) is penalized. Bare Wait (28) is skipped after word char 'd'.
    out1 = mx.zeros((1, V))
    for p in procs:
        out1 = p(mx.array(prompt + [4]), out1)
    assert out1.reshape(-1).tolist()[28] == 0.0
    assert out1.reshape(-1).tolist()[29] == pytest.approx(-3.0)
    assert out1.reshape(-1).tolist()[7] == 0.0

    # Step 2 (after </think>, token 2 -> in answer): Wait restored, emoji banned!
    out2 = mx.zeros((1, V))
    for p in procs:
        out2 = p(mx.array(prompt + [4, 2]), out2)
    assert out2.reshape(-1).tolist()[28] == 0.0
    assert out2.reshape(-1).tolist()[29] == 0.0
    assert out2.reshape(-1).tolist()[7] <= BAN_BIAS / 2

    # MTP SpecRowProcessors parity with a rejected draft that crosses </think>!
    mtp_procs = make_bias_rule_processors(
        tok,
        bias_rules=[
            {"preset": "no_emoji", "scope": "answer"},
            {"text": "Wait", "bias": -3.0, "scope": "thinking"},
        ],
        start_in_thinking=True,
    )
    # Prefill sets baseline on prompt.
    z = mx.zeros((1, V))
    for p in mtp_procs:
        z = p(mx.array(prompt), z)
    rows = SpecRowProcessors.from_processors(mtp_procs, prompt)
    assert rows is not None
    rows.start(4)  # committed inside thinking
    # Drafts: [2 (</think>), 3 (answer)] -> pos 0 inside thinking, pos 1 & 2 in answer!
    plan = rows.plan([2, 3])
    assert plan is not None
    ver = rows.apply(mx.zeros((3, V)), plan)
    assert ver[0, 28].item() == 0.0
    assert ver[0, 29].item() == pytest.approx(-3.0)
    assert ver[0, 7].item() == 0.0
    assert ver[1, 28].item() == 0.0
    assert ver[1, 29].item() == 0.0
    assert ver[1, 7].item() <= BAN_BIAS / 2
    assert ver[2, 28].item() == 0.0
    assert ver[2, 29].item() == 0.0
    assert ver[2, 7].item() <= BAN_BIAS / 2

    # Reject draft 2 (</think>) and commit 5 (".", still inside thinking!): must roll back cleanly!
    rows.commit([5])
    plan2 = rows.plan([])
    assert plan2 is not None
    ver2 = rows.apply(mx.zeros((1, V)), plan2)
    assert ver2[0, 28].item() == pytest.approx(-3.0)
    assert ver2[0, 29].item() == pytest.approx(-3.0)
    assert ver2[0, 7].item() == 0.0


def test_bias_rule_validation_and_preview():
    with pytest.raises(ValueError, match="unknown bias preset"):
        parse_bias_rule("bogus_preset")
    with pytest.raises(ValueError, match="scope"):
        parse_bias_rule("no_emoji:everywhere")
    with pytest.raises(ValueError, match="finite number"):
        normalize_bias_rules(None, {"Wait": float("nan")})

    tok = _spm_vocab_tokenizer()
    pv = preview_bias_rule(tok, "no_emoji:answer")
    assert pv.rule.preset == "no_emoji"
    assert pv.rule.scope == "answer"
    assert pv.has_utf8_guard is True
    assert any(tid == 7 for tid, _tx, _b in pv.static_tokens)


# ---------------------------------------------------------------------------
# 2. DRY repetition penalty
# ---------------------------------------------------------------------------


def test_dry_penalty_exponential_scaling_breakers_and_window():
    tok = _spm_vocab_tokenizer()
    V = len(tok)
    dry = make_dry_penalty(
        tok,
        dry_multiplier=0.8,
        dry_base=2.0,
        dry_allowed_length=2,
        dry_penalty_last_n=-1,
    )
    assert isinstance(dry, DRYPenalty)

    # Sequence [43, 44, 45, 3, 43, 44]: suffix [43, 44] length 2 repeats -> penalizes 45 by 0.8 * 2^0 = 0.8.
    out = dry(mx.array([43, 44, 45, 3, 43, 44]), mx.zeros((1, V)))
    assert out[0, 45].item() == pytest.approx(-0.8)
    assert out[0, 43].item() == 0.0

    # Length 3 match [43, 44, 45] -> penalizes 3 by 0.8 * 2^1 = 1.6.
    out3 = dry(mx.array([43, 44, 45, 3, 4, 43, 44, 45]), mx.zeros((1, V)))
    assert out3[0, 3].item() == pytest.approx(-1.6)

    # Length 1 match (< allowed_length=2): no penalty.
    out1 = dry(mx.array([43, 44, 45, 3, 44]), mx.zeros((1, V)))
    assert float(mx.abs(out1).max().item()) == 0.0

    # Sequence breaker (newline=6, colon=42) stops match extension!
    out_brk = dry(mx.array([43, 6, 44, 45, 3, 43, 6, 44]), mx.zeros((1, V)))
    assert float(mx.abs(out_brk).max().item()) == 0.0  # match stops at newline -> len 1 < 2

    # Continuation token being a breaker is never penalized.
    out_brk_next = dry(mx.array([43, 44, 6, 3, 43, 44]), mx.zeros((1, V)))
    assert out_brk_next[0, 6].item() == 0.0

    # Window truncation: dry_penalty_last_n=5 drops the earlier occurrence.
    dry_win = DRYPenalty(0.8, base=2.0, allowed_length=2, penalty_last_n=5)
    out_win = dry_win(mx.array([43, 44, 45, 3, 4, 5, 43, 44]), mx.zeros((1, V)))
    assert float(mx.abs(out_win).max().item()) == 0.0

    # Disabled when multiplier=0 or last_n=0.
    assert make_dry_penalty(tok, dry_multiplier=0.0) is None
    assert make_dry_penalty(tok, dry_multiplier=0.8, dry_penalty_last_n=0) is None

    # Huge repeat never overflows to inf/nan.
    huge = [43, 44] * 100
    out_huge = dry(mx.array(huge), mx.zeros((1, V)))
    assert bool(mx.all(mx.isfinite(out_huge)).item())

    # Validation checks.
    with pytest.raises(ValueError, match="dry_multiplier"):
        validate_dry_params(dry_multiplier=-0.5)
    with pytest.raises(ValueError, match="dry_base"):
        validate_dry_params(dry_multiplier=0.8, dry_base=0.5)
    with pytest.raises(ValueError, match="dry_allowed_length"):
        validate_dry_params(dry_multiplier=0.8, dry_allowed_length=0)


def test_dry_penalty_mtp_spec_row_processors_parity():
    dry = DRYPenalty(0.5, base=2.0, allowed_length=2)
    V = 64
    prompt = [10, 11, 12, 13]
    rows = SpecRowProcessors.from_processors([dry], prompt)
    assert rows is not None
    rows.start(10)  # committed: [10, 11, 12, 13, 10]
    # Drafts [11, 12]: pos 0 ends [10] (len 1 -> no pen), pos 1 ends [10, 11] (pen 12 by -0.5),
    # pos 2 ends [10, 11, 12] (pen 13 by -1.0).
    plan = rows.plan([11, 12])
    assert plan is not None
    out = rows.apply(mx.zeros((3, V)), plan)
    assert out[0, 11].item() == 0.0
    assert out[1, 12].item() == pytest.approx(-0.5)
    assert out[2, 13].item() == pytest.approx(-1.0)


# ---------------------------------------------------------------------------
# 3. Thinking-loop damping & soft thinking budget
# ---------------------------------------------------------------------------


def test_thinking_loop_damping_grace_escalation_and_scope():
    tok = _spm_vocab_tokenizer()
    V = len(tok)
    tsp = make_thinking_steering_processor(
        tok,
        thinking_loop_damping=1.0,
        start_in_thinking=True,
        grace=2,
    )
    assert tsp is not None

    prompt = [3, 1]  # ends with <think>
    # First call sets baseline (block_count=0 -> 0 penalty).
    z0 = tsp(mx.array(prompt), mx.zeros((1, V)))
    assert z0[0, 28].item() == 0.0

    # After 1st pivot ("\n", "Wait") + newline -> hits=1 < grace(2) -> still 0!
    seq1 = prompt + [6, 28, 4, 6]
    z1 = tsp(mx.array(seq1), mx.zeros((1, V)))
    assert z1[0, 28].item() == 0.0

    # After 2nd pivot ("Hmm") + newline -> hits=2 == grace(2) -> next boundary damped by -1.0!
    seq2 = seq1 + [36, 4, 6]
    z2 = tsp(mx.array(seq2), mx.zeros((1, V)))
    assert z2[0, 28].item() == pytest.approx(-1.0)
    assert z2[0, 36].item() == pytest.approx(-1.0)
    assert z2[0, 37].item() == pytest.approx(-1.0)

    # Mid-sentence (last token is "world"=4, NOT a boundary): single-word pivots NOT penalized!
    z2_mid = tsp(mx.array(seq1 + [36, 4]), mx.zeros((1, V)))
    assert z2_mid[0, 28].item() == 0.0

    # Multi-token backtrack phrase ("Let me double" -> " check") IS damped once past grace!
    z2_phrase = tsp(mx.array(seq2 + [38, 39, 40]), mx.zeros((1, V)))
    assert z2_phrase[0, 41].item() == pytest.approx(-1.0)

    # After 3rd pivot ("Actually") + newline -> hits=3 -> escalated to -1.75!
    seq3 = seq2 + [37, 4, 6]
    z3 = tsp(mx.array(seq3), mx.zeros((1, V)))
    assert z3[0, 28].item() == pytest.approx(-1.75)

    # Once </think> (2) closes the block -> completely inactive in the answer!
    seq_ans = seq3 + [2, 6]
    z_ans = tsp(mx.array(seq_ans), mx.zeros((1, V)))
    assert z_ans[0, 28].item() == 0.0
    assert z_ans[0, 36].item() == 0.0


def test_soft_thinking_budget_boundary_ramp_and_hard_backstop():
    tok = _spm_vocab_tokenizer()
    V = len(tok)
    tsp = make_thinking_steering_processor(
        tok,
        thinking_soft_budget=4,
        thinking_budget=8,
        start_in_thinking=True,
    )
    tbp = make_thinking_budget_processor(
        tok, 8, start_in_thinking=True, interruptible=False
    )
    assert tsp is not None and tbp is not None

    prompt = [3, 1]
    # Baseline call.
    tsp(mx.array(prompt), mx.zeros((1, V)))

    # 3 tokens (< soft_budget=4): no boost on </think> (2).
    z_pre = tsp(mx.array(prompt + [4, 4, 6]), mx.zeros((1, V)))
    assert z_pre[0, 2].item() == 0.0

    # 4 tokens (== soft_budget) at boundary (newline=6): boost == +0.5, pivot damped by -0.5.
    z_start = tsp(mx.array(prompt + [4, 4, 4, 6]), mx.zeros((1, V)))
    assert z_start[0, 2].item() == pytest.approx(0.5)
    assert z_start[0, 28].item() == pytest.approx(-0.5)

    # 6 tokens (halfway to hard budget 8) mid-sentence (token 4): NO close boost!
    z_mid_nobreak = tsp(mx.array(prompt + [4] * 6), mx.zeros((1, V)))
    assert z_mid_nobreak[0, 2].item() == 0.0

    # 6 tokens at boundary (period=5): boost == +2.5!
    z_mid_break = tsp(mx.array(prompt + [4] * 5 + [5]), mx.zeros((1, V)))
    assert z_mid_break[0, 2].item() == pytest.approx(2.5)

    # 8 tokens at boundary: boost reaches max +4.5.
    z_top = tsp(mx.array(prompt + [4] * 7 + [6]), mx.zeros((1, V)))
    assert z_top[0, 2].item() == pytest.approx(4.5)

    # Once </think> closes, boost disappears.
    z_closed = tsp(mx.array(prompt + [4] * 7 + [6, 2, 6]), mx.zeros((1, V)))
    assert z_closed[0, 2].item() == 0.0

    with pytest.raises(ValueError, match="thinking_loop_damping"):
        validate_thinking_steering(thinking_loop_damping=-1.0)
    with pytest.raises(ValueError, match="thinking_soft_budget"):
        validate_thinking_steering(thinking_soft_budget=-2)


def test_soft_thinking_budget_multi_token_end_seq():
    # Multi-token close delimiter (Kimi XTML style).
    vocab = {
        0: "<eos>",
        1: "<|open|>",
        2: "think",
        3: "<|sep|>",
        4: "<|close|>",
        5: "hello",
        6: ".",
    }
    tok = _FakeTokenizer(
        vocab,
        special_ids={0},
        eos_token_ids={0},
        chat_template="<|open|>think<|sep|>...<|close|>think<|sep|>",
    )
    tsp = make_thinking_steering_processor(
        tok,
        thinking_soft_budget=2,
        thinking_budget=4,
        start_in_thinking=True,
        start_token="<|open|>think<|sep|>",
        end_token="<|close|>think<|sep|>",
    )
    assert tsp is not None
    prompt = [1, 2, 3]
    tsp(mx.array(prompt), mx.zeros((1, len(tok))))

    # At boundary (period=6), count=2: boosts end_seq[0] (<|close|>=4).
    z0 = tsp(mx.array(prompt + [5, 6]), mx.zeros((1, len(tok))))
    assert z0[0, 4].item() == pytest.approx(0.5)
    assert z0[0, 2].item() == 0.0

    # Once model picks <|close|> (4), next step boosts end_seq[1] (think=2) to finish close!
    z1 = tsp(mx.array(prompt + [5, 6, 4]), mx.zeros((1, len(tok))))
    assert z1[0, 2].item() > 0.5


# ---------------------------------------------------------------------------
# 4. Config profiles + serve patch wiring
# ---------------------------------------------------------------------------


def test_config_profile_accepts_and_validates_steering_keys():
    cfg = config.build_config({
        "profiles": {
            "clean": {
                "sampling": {
                    "bias_rules": [
                        "no_emoji",
                        {"preset": "no_cjk", "scope": "answer"},
                        {"text": "As an AI", "bias": -100, "scope": "answer"},
                    ],
                    "text_bias": {"delve": -4.0},
                    "dry_multiplier": 0.8,
                    "dry_base": 1.75,
                    "dry_allowed_length": 2,
                    "dry_penalty_last_n": 1024,
                    "dry_sequence_breakers": ["\n", ":"],
                    "thinking_loop_damping": 1.0,
                    "thinking_soft_budget": 512,
                }
            }
        }
    })
    s = cfg.profiles["clean"].sampling
    assert s["dry_multiplier"] == 0.8
    assert s["thinking_loop_damping"] == 1.0
    assert s["thinking_soft_budget"] == 512
    assert len(s["bias_rules"]) == 3

    with pytest.raises(config.ConfigError, match="unknown bias preset"):
        config.build_config({
            "profiles": {"bad": {"sampling": {"bias_rules": ["no_such_preset"]}}}
        })
    with pytest.raises(config.ConfigError, match="dry_base"):
        config.build_config({
            "profiles": {"bad": {"sampling": {"dry_base": 0.5}}}
        })
    with pytest.raises(config.ConfigError, match="thinking_loop_damping"):
        config.build_config({
            "profiles": {"bad": {"sampling": {"thinking_loop_damping": -1}}}
        })


def test_serve_steering_patch_stash_and_validation(monkeypatch):
    from fastapi import HTTPException

    import gmlx.serve.bridge_vlm as serving
    from gmlx.serve.patches.sampling import _stash_decode_steering

    spec = SimpleNamespace(
        sampling={
            "bias_rules": ["no_emoji"],
            "dry_multiplier": 0.6,
            "thinking_loop_damping": 1.0,
        }
    )
    monkeypatch.setattr(serving, "get_active_spec", lambda: spec)

    args = SimpleNamespace(logits_processors=None)
    req = SimpleNamespace()
    out = _stash_decode_steering(args, req, None)
    assert out is args
    # Must NOT attach to args.logits_processors (that gets wrapped in
    # ThinkingAwareLogitsProcessor and disabled inside <think>).
    assert args.logits_processors is None
    assert hasattr(args, "_kq_decode_steering")
    st = args._kq_decode_steering
    assert st["dry_multiplier"] == 0.6
    assert st["thinking_loop_damping"] == 1.0
    assert len(st["bias_rules"]) == 1

    # Bad request field raises HTTP 400.
    bad_req = SimpleNamespace(bias_rules=["invalid_preset"])
    with pytest.raises(HTTPException) as exc_info:
        _stash_decode_steering(SimpleNamespace(), bad_req, None)
    assert exc_info.value.status_code == 400


def test_build_steering_processors_smoke():
    tok = _spm_vocab_tokenizer()
    procs = build_steering_processors(
        tok,
        bias_rules=["no_emoji:answer"],
        text_bias={"Wait": -2.0},
        dry_multiplier=0.5,
        thinking_loop_damping=1.0,
        thinking_soft_budget=16,
        thinking_budget=32,
        start_in_thinking=True,
    )
    assert len(procs) >= 4
    # Confirm none carries process_last_token -> compatible with SpecRowProcessors.
    from gmlx.spec.row_procs import supported

    assert supported(procs)
    # Smoke prefix trie directly on 1D logits too.
    trie = PrefixTrieBiasProcessor([((33, 34), 35, -10.0)])
    logits_1d = mx.zeros((len(tok),))
    out_1d = trie([33, 34], logits_1d)
    assert out_1d[35].item() == pytest.approx(-10.0)
    # Ensure patches module imports cleanly with install_decode_steering exported.
    patches = importlib.import_module("gmlx.serve.patches")
    assert hasattr(patches, "install_decode_steering")


def test_narrow_vocab_and_float16_finite_logits():
    """All four processors handle narrower logits heads (vocab < max_id) without
    boolean-index crashes, and float16 logits never overflow to +/-inf or NaN."""
    tok = _spm_vocab_tokenizer()
    narrow_v = 20  # strictly smaller than emoji/pivot/phrase ids (20..41)

    static_p = StaticBiasProcessor({5: -1e9, 10: 1e9, 30: -1e9, 40: 5.0})
    out_s = static_p([3], mx.zeros((1, narrow_v), dtype=mx.float16))
    assert out_s.dtype == mx.float16
    assert bool(mx.all(mx.isfinite(out_s)).item())
    assert float(out_s[0, 5].item()) <= -1e4
    assert float(out_s[0, 10].item()) >= 1e4
    # Log-softmax on float16 logits with large positive bias must stay finite.
    lsm = out_s - mx.logsumexp(out_s, axis=-1, keepdims=True)
    assert bool(mx.all(mx.isfinite(lsm)).item())

    # Empty slice (all ids >= vocab) is a clean no-op.
    static_hi = StaticBiasProcessor({30: -5.0, 35: -5.0})
    out_hi = static_hi([3], mx.zeros((1, narrow_v), dtype=mx.float16))
    assert float(mx.abs(out_hi).max().item()) == 0.0

    # Utf8ByteGuardProcessor on narrow vocab + float16.
    guard_p = Utf8ByteGuardProcessor(
        {7: b"\xf0"}, {b"\xf0": (8, 35, 40)}, bias=-1e9
    )
    out_g = guard_p([7], mx.zeros((1, narrow_v), dtype=mx.float16))
    assert bool(mx.all(mx.isfinite(out_g)).item())
    assert float(out_g[0, 8].item()) <= -1e4

    # PrefixTrieBiasProcessor on narrow vocab + float16.
    trie_p = PrefixTrieBiasProcessor([((3, 4), 12, -1e9), ((3, 4), 35, 1e9)])
    out_t = trie_p([3, 4], mx.zeros((1, narrow_v), dtype=mx.float16))
    assert bool(mx.all(mx.isfinite(out_t)).item())
    assert float(out_t[0, 12].item()) <= -1e4

    # ThinkingSteeringProcessor on narrow vocab + float16.
    tsp = make_thinking_steering_processor(
        tok,
        thinking_loop_damping=1.5,
        thinking_soft_budget=2,
        thinking_budget=4,
        start_in_thinking=True,
        grace=0,
    )
    assert tsp is not None
    tsp(mx.array([3, 1]), mx.zeros((1, narrow_v), dtype=mx.float16))
    out_tsp = tsp(mx.array([3, 1, 4, 6]), mx.zeros((1, narrow_v), dtype=mx.float16))
    assert bool(mx.all(mx.isfinite(out_tsp)).item())
    assert float(out_tsp[0, 2].item()) > 0.0

    # DRYPenalty on float16 with high exponent stays strictly finite.
    dry = DRYPenalty(multiplier=10.0, base=2.0, allowed_length=2)
    rep_seq = [4, 5, 6] * 40
    out_dry = dry(mx.array(rep_seq[:-1]), mx.zeros((1, narrow_v), dtype=mx.float16))
    assert out_dry.dtype == mx.float16
    assert bool(mx.all(mx.isfinite(out_dry)).item())
    assert float(out_dry[0, 6].item()) <= -1e4


def test_added_special_tokens_preserved_and_utf8_byte_guard_edge_cases():
    """Real PreTrainedTokenizerFast added special tokens (e.g. DeepSeek
    fullwidth U+FF5C control tokens) are never banned by no_cjk/ascii_only,
    and UTF-8 guards cover U+3E00, U+2B50, U+231A, and 2-byte continuations
    while keeping U+FFFD unblocked."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {
        "<|eos|>": 0,
        "hello": 1,
        "\u3e00": 2,  # CJK Ext A (E3 B8 80)
        "\ufffd": 3,  # Replacement char (EF BF BD) - must NOT be banned
        "\u2b50": 4,  # Star emoji (E2 AD 90)
        "\u231a": 5,  # Watch emoji (E2 8C 9A)
    }
    tok_rs = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|eos|>"))
    tok_rs.pre_tokenizer = pre_tokenizers.Whitespace()
    tok_rs.decoder = decoders.ByteLevel()
    # Register a DeepSeek-style fullwidth special control token.
    tok_rs.add_special_tokens([
        AddedToken("<\uff5cend\u2581of\u2581sentence\uff5c>", special=True),
    ])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok_rs, eos_token="<|eos|>")
    ds_special_id = fast.convert_tokens_to_ids("<\uff5cend\u2581of\u2581sentence\uff5c>")
    assert ds_special_id not in fast.all_special_ids  # HF misses added specials

    tbl = vocab_table(fast)
    assert ds_special_id in tbl.special_ids

    cjk_ids, _ = tbl.preset_matches("no_cjk")
    assert ds_special_id not in cjk_ids
    assert 2 in cjk_ids
    assert 3 not in cjk_ids

    ascii_ids, _ = tbl.preset_matches("ascii_only")
    assert ds_special_id not in ascii_ids

    emoji_ids, _ = tbl.preset_matches("no_emoji")
    assert 4 in emoji_ids
    assert 5 in emoji_ids

    # DRY sequence breakers also include added special tokens.
    breakers = resolve_dry_breakers(fast)
    assert ds_special_id in breakers

    # Merged 2-byte continuation guards for ZWJ (E2 + 80 8D) and VS16 (EF + B8 8F)
    # plus CJK Ext A (E3 + B8) and U+FFFD preservation (EF + BF BD).
    from gmlx.gen.bias_rules import _GPT2_U2B

    b2u = {v: k for k, v in _GPT2_U2B.items()}

    def _bl(raw: bytes) -> str:
        return "".join(b2u[b] for b in raw)

    bvocab = {
        0: "<eos>",
        1: _bl(b"\xe2"),
        2: _bl(b"\x83\xa3"),   # merged 2-byte combining keycap tail (U+20E3)
        3: _bl(b"\x80\x8d"),   # merged 2-byte ZWJ tail (Indic conjunct, must stay allowed!)
        4: _bl(b"\xef"),
        5: _bl(b"\xb8\x8f"),   # merged 2-byte VS16 tail
        6: _bl(b"\xe3"),
        7: _bl(b"\xb8"),       # U+3E00 middle byte (CJK Ext A)
        8: _bl(b"\xbf\x80"),   # U+FFC0 tail (CJK halfwidth)
        9: _bl(b"\xbf\xbd"),   # U+FFFD tail (replacement char, must stay allowed!)
        10: _bl(b"\x20"),
        11: _bl(b"\x0a"),
        12: _bl(b"\x09"),
        13: _bl(b"\xe4"),
        14: _bl(b"\xb7"),      # U+4DC0..U+4DFF Yijing hexagram (must stay allowed!)
        15: _bl(b"\xb9"),      # U+4E00+ CJK (must be blocked after 0xE4!)
        16: _bl(b"\xed"),
        17: _bl(b"\x9e\xaf"),  # U+D7AF Hangul Syllables end (must be blocked!)
        18: _bl(b"\x9e\xb0"),  # U+D7B0 Hangul Jamo Ext-B (must stay allowed!)
    }
    btok = _FakeTokenizer(bvocab, special_ids={0}, eos_token_ids={0})
    btbl = vocab_table(btok)
    _, emoji_guard = btbl.preset_matches("no_emoji")
    assert 2 in emoji_guard.get(b"\xe2", ())
    assert 3 not in emoji_guard.get(b"\xe2", ())
    assert 5 in emoji_guard.get(b"\xef", ())

    _, cjk_guard = btbl.preset_matches("no_cjk")
    assert 7 in cjk_guard.get(b"\xe3", ())
    assert 8 in cjk_guard.get(b"\xef", ())
    assert 9 not in cjk_guard.get(b"\xef", ())
    assert 14 not in cjk_guard.get(b"\xe4", ())
    assert 15 in cjk_guard.get(b"\xe4", ())
    assert 17 in cjk_guard.get(b"\xed", ())
    assert 18 not in cjk_guard.get(b"\xed", ())

    # Whitespace-only text_bias in auto mode must NOT ban newline/tab!
    ws_tok = _FakeTokenizer(
        {0: "<eos>", 1: " ", 2: "\n", 3: "\t", 4: "hello"},
        special_ids={0},
        eos_token_ids={0},
    )
    s_ws, _ = compile_text_rule(ws_tok, " ", -5.0, match="auto")
    assert 1 in s_ws
    assert 2 not in s_ws
    assert 3 not in s_ws


def test_thinking_steering_phrase_grace_whitespace_boundary_and_clone():
    """Multi-token backtrack phrases count toward grace, separate space tokens
    preserve boundary detection, and .clone() isolates tracker state."""
    vocab = {
        0: "<eos>",
        1: "<think>",
        2: "</think>",
        3: "hello",
        4: ".",
        5: " ",
        6: "Wait",
        7: "Hold",
        8: " on",
    }
    tok = _FakeTokenizer(
        vocab, special_ids={0, 1, 2}, eos_token_ids={0}, chat_template="<think></think>"
    )
    tsp = make_thinking_steering_processor(
        tok,
        thinking_loop_damping=1.0,
        thinking_soft_budget=3,
        thinking_budget=6,
        start_in_thinking=True,
        grace=1,
    )
    assert tsp is not None
    # Clone before first call -> completely independent tracker state.
    tsp_clone = tsp.clone()

    prompt = [3, 1]
    tsp(mx.array(prompt), mx.zeros((1, len(tok))))

    # Emit multi-token phrase "Hold" (7) + " on" (8), then "." (4) + " " (5).
    # Phrase counts as exactly 1 hit (== grace, NOT double-counted!), and
    # separate " " preserves boundary!
    seq = prompt + [7, 8, 4, 5]
    z = tsp(mx.array(seq), mx.zeros((1, len(tok))))
    assert z[0, 6].item() == pytest.approx(-1.0)  # exactly 1 hit -> -1.0
    assert z[0, 2].item() > 0.0                   # </think> boosted across [., " "]

    # Mid-sentence "hello Hold" must NOT suppress " on" (8) or increment hits.
    seq_mid = prompt + [7, 8, 4, 5, 3, 7]
    z_mid = tsp(mx.array(seq_mid), mx.zeros((1, len(tok))))
    assert z_mid[0, 8].item() == 0.0

    # Comma-split "Wait," and "Wait, let me" never turn "," into a phrase rule
    # and never double-count hits.
    vocab2 = {
        0: "<eos>",
        1: "<think>",
        2: "</think>",
        3: "hello",
        4: ".",
        5: "Wait",
        6: ",",
        7: " let",
        8: " me",
        9: " wait",
    }
    tok2 = _FakeTokenizer(
        vocab2, special_ids={0, 1, 2}, eos_token_ids={0}, chat_template="<think></think>"
    )
    tsp2 = make_thinking_steering_processor(
        tok2,
        thinking_loop_damping=1.0,
        start_in_thinking=True,
        grace=2,
    )
    assert tsp2 is not None
    p2 = [3, 1]
    tsp2(mx.array(p2), mx.zeros((1, len(tok2))))
    # Single "Wait, let me." counts as 1 hit (< grace=2) -> zero damping yet.
    z_one = tsp2(mx.array(p2 + [5, 6, 7, 8, 4]), mx.zeros((1, len(tok2))))
    assert z_one[0, 5].item() == 0.0
    # Second "Wait," reaches grace=2 -> damps "Wait" by -1.0, NOT comma after mid-sentence "wait".
    z_two = tsp2(mx.array(p2 + [5, 6, 7, 8, 4, 5, 6, 4]), mx.zeros((1, len(tok2))))
    assert z_two[0, 5].item() == pytest.approx(-1.0)
    z_comma = tsp2(mx.array(p2 + [5, 6, 7, 8, 4, 5, 6, 4, 3, 9]), mx.zeros((1, len(tok2))))
    assert z_comma[0, 6].item() == 0.0

    # spec_sampling forwards prompt_ids to seed thinking_soft_budget count_seed.
    from gmlx.gen.generation import spec_sampling

    _s, spec_procs = spec_sampling(
        tok2,
        temp=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        thinking_soft_budget=3,
        thinking_budget=6,
        start_in_thinking=True,
        prompt=None,
        prompt_ids=[3, 1, 3, 3, 4],  # 3 prefilled thinking tokens ending in "."
    )
    assert len(spec_procs) == 1
    z_seeded = spec_procs[0](mx.array([3, 1, 3, 3, 4]), mx.zeros((1, len(tok2))))
    assert z_seeded[0, 2].item() > 0.0  # count_seed=3 >= soft_budget=3 at "." boundary!

    # count_seed > 0 ending mid-sentence ("<think>hello"): gen[0]="Wait" and
    # gen[:2]=["Hold", " on"] must NOT count as boundary pivot hits or suppress " on".
    tsp_mid = make_thinking_steering_processor(
        tok,
        thinking_loop_damping=1.0,
        start_in_thinking=True,
        prompt_ids=[3, 1, 3],  # ends mid-sentence on "hello" (3), count_seed=1
        grace=0,
    )
    assert tsp_mid is not None
    tsp_mid(mx.array([3, 1, 3]), mx.zeros((1, len(tok))))
    # After prompt "<think>hello", generating "Hold" (7) is mid-sentence -> no penalty on " on" (8)!
    z_mid_seed = tsp_mid(mx.array([3, 1, 3, 7]), mx.zeros((1, len(tok))))
    assert z_mid_seed[0, 8].item() == 0.0
    # Leading whitespace after fresh <think> still allows phrase start!
    tsp_ws = make_thinking_steering_processor(
        tok,
        thinking_loop_damping=1.0,
        start_in_thinking=True,
        grace=0,
    )
    assert tsp_ws is not None
    tsp_ws(mx.array([3, 1]), mx.zeros((1, len(tok))))
    z_ws = tsp_ws(mx.array([3, 1, 5, 7]), mx.zeros((1, len(tok))))  # " " + "Hold"
    assert z_ws[0, 8].item() == pytest.approx(-1.0)

    # prompt_opens_thinking_any handles 2D MLX arrays with >64 prefilled reasoning tokens.
    from gmlx.gen.thinking_budget import prompt_opens_thinking_any

    long_open = mx.array([[3, 1] + [3] * 80], dtype=mx.int32)
    long_closed = mx.array([[3, 1] + [3] * 80 + [2, 3]], dtype=mx.int32)
    assert prompt_opens_thinking_any(long_open, long_open, tokenizer=tok) is True
    assert prompt_opens_thinking_any(long_closed, long_closed, tokenizer=tok) is False

    # Cloned processor was never advanced and starts fresh on its own prompt.
    z_fresh = tsp_clone(mx.array([3, 1]), mx.zeros((1, len(tok))))
    assert z_fresh[0, 6].item() == 0.0

    # ScopedLogitsProcessor.clone() also isolates tracker state.
    procs = make_bias_rule_processors(
        tok, bias_rules=[{"text": "hello", "bias": -3.0, "scope": "answer"}],
        start_in_thinking=True,
    )
    assert len(procs) == 1
    p_orig = procs[0]
    p_copy = p_orig.clone()
    p_orig(mx.array([3, 1]), mx.zeros((1, len(tok))))
    # Close thinking on p_orig only.
    assert p_orig(mx.array([3, 1, 2]), mx.zeros((1, len(tok))))[0, 3].item() == pytest.approx(-3.0)
    # p_copy is still inside thinking on its own prompt!
    assert p_copy(mx.array([3, 1]), mx.zeros((1, len(tok))))[0, 3].item() == 0.0


def test_serve_steering_bool_and_orphan_dry_params_return_400(monkeypatch):
    from fastapi import HTTPException

    import gmlx.serve.bridge_vlm as serving
    from gmlx.serve.patches.sampling import _stash_decode_steering

    monkeypatch.setattr(serving, "get_active_spec", lambda: None)

    for bad_kwargs in (
        {"dry_multiplier": False},
        {"thinking_loop_damping": False},
        {"dry_base": -5.0},
        {"dry_allowed_length": 0},
        {"dry_sequence_breakers": [123]},
    ):
        with pytest.raises(HTTPException) as exc_info:
            _stash_decode_steering(SimpleNamespace(), SimpleNamespace(**bad_kwargs), None)
        assert exc_info.value.status_code == 400


def test_dry_penalty_linear_bound_on_long_loop():
    """DRYPenalty caps backward match scanning once penalty saturates, staying
    exact and linear-time on long repeating sequences."""
    dry = DRYPenalty(multiplier=0.8, base=1.75, allowed_length=2)
    seq = [10, 11] * 1000 + [10]
    z = dry(mx.array(seq), mx.zeros((1, 32)))
    assert z[0, 11].item() == pytest.approx(-1e6)
    assert z[0, 10].item() == 0.0


def test_phrase_first_letter_lowercase_mid_sentence_and_zero_bias_guard():
    """Mixed-case phrase rules like {'As an AI': -100} also catch mid-sentence
    'as an AI', and zero-bias presets skip constructing a UTF-8 byte guard."""
    vocab = {
        0: "<eos>",
        1: "As",
        2: "as",
        3: " as",
        4: " an",
        5: " AI",
        6: "Hello",
        7: "\U0001F600",
        8: "<0xF0>",
        9: "<0x9F>",
    }
    tok = _FakeTokenizer(vocab, special_ids={0}, eos_token_ids={0})
    procs = make_bias_rule_processors(tok, text_bias={"As an AI": -100.0})
    V = len(tok)

    # Sentence-initial "As an" -> penalizes " AI".
    z1 = mx.zeros((1, V))
    for p in procs:
        z1 = p(mx.array([1, 4]), z1)
    assert z1[0, 5].item() == pytest.approx(-100.0)

    # Mid-sentence " as an" -> ALSO penalizes " AI"!
    z2 = mx.zeros((1, V))
    for p in procs:
        z2 = p(mx.array([6, 3, 4]), z2)
    assert z2[0, 5].item() == pytest.approx(-100.0)

    # Bare "as an" -> ALSO penalizes " AI"!
    z3 = mx.zeros((1, V))
    for p in procs:
        z3 = p(mx.array([2, 4]), z3)
    assert z3[0, 5].item() == pytest.approx(-100.0)

    # Zero-bias preset produces no StaticBiasProcessor and no Utf8ByteGuardProcessor.
    zero_procs = make_bias_rule_processors(
        tok, bias_rules=[{"preset": "no_emoji", "bias": 0}]
    )
    assert zero_procs == []


def test_inner_tokenizer_preserves_backend_and_fallback_cache_no_aba():
    """PreTrainedTokenizerFast and a TokenizerWrapper around it share one
    VocabTable and preserve backend_tokenizer ByteLevel introspection even when
    an added token contains U+2581; non-weakrefable stubs avoid ABA reuse."""
    from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    from gmlx.gen.bias_rules import _GPT2_U2B, _inner_tokenizer

    b2u = {v: k for k, v in _GPT2_U2B.items()}
    bl_hi = "".join(b2u[b] for b in b" hi")
    vocab = {"<|eos|>": 0, bl_hi: 1, b2u[0x20]: 2}
    tok_rs = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<|eos|>"))
    tok_rs.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok_rs.decoder = decoders.ByteLevel()
    # Non-special added token containing U+2581 would fool the heuristic fallback
    # if _inner_tokenizer stripped PreTrainedTokenizerFast down to Rust.
    tok_rs.add_tokens([AddedToken("\u2581literal", special=False)])
    fast = PreTrainedTokenizerFast(tokenizer_object=tok_rs, eos_token="<|eos|>")

    class _Wrapper:
        def __init__(self, inner):
            self._tokenizer = inner

        def __getattr__(self, name):
            return getattr(self._tokenizer, name)

    wrapped = _Wrapper(fast)
    assert _inner_tokenizer(fast) is fast
    assert _inner_tokenizer(wrapped) is fast

    t_fast = vocab_table(fast)
    t_wrap = vocab_table(wrapped)
    assert t_fast is t_wrap
    # ByteLevel decoding decoded bl_hi -> " hi" (not raw GPT-2 U+0120 glyph).
    assert t_fast.texts[1] == " hi"

    # Non-weakrefable __slots__ stubs never suffer id() ABA collisions.
    class _NoWeakrefTok:
        __slots__ = ("_vocab",)

        def __init__(self, word: str):
            self._vocab = {"<eos>": 0, word: 1}

        def get_vocab(self):
            return self._vocab

    t1 = vocab_table(_NoWeakrefTok("alpha"))
    t2 = vocab_table(_NoWeakrefTok("beta"))
    assert t1 is not t2
    assert t1.texts[1] == "alpha"
    assert t2.texts[1] == "beta"


def test_per_request_steering_tables_cached_on_vocab_table():
    """Repeated requests reuse cached thinking-steering tables, DRY breakers,
    and compiled text rules on VocabTable without rescanning the vocabulary."""
    tok = _spm_vocab_tokenizer()
    tbl = vocab_table(tok)

    tsp1 = make_thinking_steering_processor(
        tok, thinking_loop_damping=1.0, thinking_soft_budget=16, start_in_thinking=True
    )
    tsp2 = make_thinking_steering_processor(
        tok, thinking_loop_damping=1.5, thinking_soft_budget=32, start_in_thinking=True
    )
    assert tsp1 is not None and tsp2 is not None
    assert tsp1.boundary_ids is tsp2.boundary_ids
    assert tsp1.pivot_ids is tsp2.pivot_ids
    assert tsp1.pivot_phrases is tsp2.pivot_phrases

    b1 = resolve_dry_breakers(tok)
    b2 = resolve_dry_breakers(tok)
    assert b1 is b2

    s1, p1 = compile_text_rule(tok, "As an AI", -10.0, table=tbl)
    s2, p2 = compile_text_rule(tok, "As an AI", -25.0, table=tbl)
    assert set(s1) == set(s2)
    assert [(a, b) for a, b, _ in p1] == [(a, b) for a, b, _ in p2]
    assert ("As an AI", "auto") in tbl._text_rule_cache


def test_tracker_short_prompt_mutable_numpy_chunked_prefill_and_mtp_rollback():
    """Covers four ThinkingStateTracker edge cases:
    1) short prompt [seq[1]] never fabricates 3-token start_seq[:2];
    2) mutable np.ndarray edited in place is not short-circuited;
    3) chunked-prefill 1-token step-0 restores multi-token prompt tail from prompt_ids;
    4) long-context MTP rollback matches fresh-from-scratch counts bit-for-bit."""
    import numpy as np

    from gmlx.gen.bias_rules import ThinkingStateTracker

    # 1. Short 1-token prompt [11] must NOT match interior of start_seq=(10, 11, 12).
    tr = ThinkingStateTracker(
        start_seq=(10, 11, 12), end_seq=(99,), start_in_thinking=False
    )
    assert tr.state([11])[0] is False
    assert tr.state([11, 12])[0] is False
    # True full prefix [10, 11] followed by [12] DOES enter thinking.
    tr2 = ThinkingStateTracker(
        start_seq=(10, 11, 12), end_seq=(99,), start_in_thinking=False
    )
    assert tr2.state([10, 11])[0] is False
    assert tr2.state([10, 11, 12])[0] is True

    # 2. Mutable np.ndarray edited in place is never treated as immutable mx.array.
    tr_np = ThinkingStateTracker(
        start_seq=(1,), end_seq=(2,), start_in_thinking=True
    )
    arr = np.array([3, 1, 4], dtype=np.int32)
    assert tr_np.state(arr)[0] is True
    arr = np.array([3, 1, 4, 4], dtype=np.int32)
    assert tr_np.state(arr)[0] is True
    arr[-1] = 2  # in-place mutation to </think> on the SAME ndarray object!
    assert tr_np.state(arr)[0] is False

    # 3. Chunked prefill (step 0 passes only [prompt_ids[-1]]): prompt_ids restores
    # multi-token partial start marker [10, 11] so next token [12] enters thinking!
    tr_chunk = ThinkingStateTracker(
        start_seq=(10, 11, 12),
        end_seq=(99,),
        start_in_thinking=False,
        prompt_ids=[5, 6, 10, 11],
    )
    assert tr_chunk.state(mx.array([11]))[0] is False
    assert tr_chunk.state(mx.array([11, 12]))[0] is True

    # 4. Long-context MTP rollback parity for ThinkingStateTracker + ThinkingSteeringProcessor.
    tok = _spm_vocab_tokenizer()
    V = len(tok)
    tsp = make_thinking_steering_processor(
        tok, thinking_loop_damping=1.0, start_in_thinking=True, grace=2
    )
    assert tsp is not None
    prompt = [3, 1]
    tsp(mx.array(prompt), mx.zeros((1, V)))
    # Generate 600 tokens with periodic pivots, then simulate MTP draft + rejection.
    gen = [4, 5] * 290 + [6, 28, 4, 6, 36, 4, 6]  # 2 pivots (hits=2 -> -1.0)
    z_base = tsp(mx.array(prompt + gen), mx.zeros((1, V)))
    assert z_base[0, 28].item() == pytest.approx(-1.0)
    # Speculative drafts add a 3rd pivot + </think>, then reject back to gen + [4, 6].
    tsp(mx.array(prompt + gen + [37, 4, 6, 2, 3]), mx.zeros((1, V)))
    z_after_reject = tsp(mx.array(prompt + gen + [4, 6]), mx.zeros((1, V)))
    assert z_after_reject[0, 28].item() == pytest.approx(-1.0)
    # Compare against a brand-new processor with no prior rollback history.
    tsp_fresh = make_thinking_steering_processor(
        tok, thinking_loop_damping=1.0, start_in_thinking=True, grace=2
    )
    assert tsp_fresh is not None
    tsp_fresh(mx.array(prompt), mx.zeros((1, V)))
    z_fresh = tsp_fresh(mx.array(prompt + gen + [4, 6]), mx.zeros((1, V)))
    assert z_after_reject[0, 28].item() == pytest.approx(z_fresh[0, 28].item())

    # 5. Rollback through an intermediate in_thinking=False step must invalidate
    # cached pivot hits from the discarded branch (Finding #2).
    tsp_branch = make_thinking_steering_processor(
        tok, thinking_loop_damping=1.0, start_in_thinking=True, grace=1
    )
    assert tsp_branch is not None
    tsp_branch(mx.array(prompt), mx.zeros((1, V)))
    # Branch A: has a pivot (28="Wait") -> hits=1.
    tsp_branch(mx.array(prompt + [6, 28, 4, 4]), mx.zeros((1, V)))
    # Branch B: rolls back past pivot and closes thinking (2="</think>") -> early return.
    tsp_branch(mx.array(prompt + [6, 4, 4, 2]), mx.zeros((1, V)))
    # Branch C: rolls back close marker to boundary (6="\n") with 0 pivots -> 0 penalty!
    z_zero = tsp_branch(mx.array(prompt + [6, 4, 4, 6]), mx.zeros((1, V)))
    assert z_zero[0, 28].item() == 0.0


def test_dry_prompt_parity_dropped_breaker_and_indexed_mtp_equivalence():
    """Verifies:
    1) dropped chars in dry_sequence_breakers never mark bare space as breaker;
    2) chunked-prefill CLI (prompt_ids + [prompt[-1], gen...]) matches full-history serve;
    3) indexed DRYPenalty matches a naive reference scan across allowed_length=1 & 2,
       windows, and MTP rollbacks."""
    # 1. Tokenizer that drops unknown char '\x00' so " \x00" encodes to bare space (id 1).
    class _DropTok:
        all_special_ids = [0]

        def get_vocab(self):
            return {"<eos>": 0, " ": 1, "foo": 2, ":": 3}

        def encode(self, text: str, add_special_tokens: bool = False):
            cleaned = text.replace("\x00", "")
            if cleaned == " ":
                return [1]
            if cleaned == ":":
                return [3]
            return []

    breakers = resolve_dry_breakers(_DropTok(), ["\x00", ":"])
    assert 3 in breakers
    assert 1 not in breakers  # bare space MUST NOT be marked as a breaker!

    # 2. Chunked-prefill CLI vs full-history serve DRY parity.
    prompt = [10, 11, 12, 13, 14]
    V = 32
    dry_serve = DRYPenalty(0.8, base=2.0, allowed_length=2, penalty_last_n=-1)
    dry_cli = DRYPenalty(
        0.8, base=2.0, allowed_length=2, penalty_last_n=-1, prompt_ids=prompt
    )
    # Serve sees full [prompt + gen]; CLI sees [prompt[-1] + gen].
    for gen in ([], [10], [10, 11], [10, 11, 12]):
        z_s = dry_serve(mx.array(prompt + gen), mx.zeros((1, V)))
        z_c = dry_cli(mx.array([prompt[-1]] + gen), mx.zeros((1, V)))
        assert float(mx.abs(z_s - z_c).max().item()) == 0.0

    # 3. Indexed DRYPenalty vs naive reference across forward + MTP rollback.
    def _naive_dry(seq, mult, base, alen, last_n, brks, V):
        s = seq[-last_n:] if last_n > 0 else list(seq)
        out = [0.0] * V
        n = len(s)
        if n <= alen or s[-1] in brks:
            return out
        end = n - 1
        max_m: dict[int, int] = {}
        for i in range(end - 1, -1, -1):
            if s[i] != s[end] or s[i + 1] in brks:
                continue
            m = 1
            while i - m >= 0 and s[i - m] == s[end - m] and s[i - m] not in brks:
                m += 1
            if m >= alen:
                max_m[s[i + 1]] = max(max_m.get(s[i + 1], 0), m)
        for tid, m in max_m.items():
            out[tid] = -min(1e6, mult * (base ** min(m - alen, 64)))
        return out

    import random

    rng = random.Random(123)
    for alen in (1, 2, 3):
        for last_n in (-1, 40):
            brks = frozenset({0, 1})
            proc = DRYPenalty(0.6, base=1.75, allowed_length=alen, penalty_last_n=last_n, breaker_ids=brks)
            hist = [rng.randint(0, 12) for _ in range(180)]
            for step in range(40):
                # Alternate forward append and MTP-style rollback + rewrite.
                if step % 5 == 3 and len(hist) > 10:
                    hist = hist[:-4] + [rng.randint(0, 12)]
                else:
                    hist = hist + [rng.randint(0, 12)]
                got = proc(mx.array(hist), mx.zeros((1, V))).reshape(-1).tolist()
                exp = _naive_dry(hist, 0.6, 1.75, alen, last_n, brks, V)
                assert got == pytest.approx(exp, abs=1e-4)


def test_soft_thinking_budget_gap_aware_closes_large_margin():
    """On models where </think> sits 20-25 logits behind the top token, the
    gap-aware soft ramp stays gentle at soft_budget start and overtakes the
    top logit at a sentence boundary as progress reaches 1.0."""
    tok = _spm_vocab_tokenizer()
    V = len(tok)
    tsp = make_thinking_steering_processor(
        tok, thinking_soft_budget=4, thinking_budget=8, start_in_thinking=True
    )
    assert tsp is not None
    prompt = [3, 1]
    tsp(mx.array(prompt), mx.zeros((1, V)))

    # Construct logits with a realistic 25-logit margin: token 4 at +22, </think> (2) at -3.
    base_logits = mx.full((1, V), -3.0, dtype=mx.float32)
    base_logits = base_logits.at[0, 4].add(25.0)  # top = +22.0, </think> = -3.0

    # At start of ramp (progress=0.0): still gentle, </think> remains well below top.
    z_start = tsp(mx.array(prompt + [4, 4, 4, 6]), base_logits)
    assert float(z_start[0, 2].item()) < float(z_start[0, 4].item()) - 20.0

    # Mid-sentence at progress=1.0: untouched (no mid-sentence cut).
    z_mid = tsp(mx.array(prompt + [4] * 8), base_logits)
    assert float(z_mid[0, 2].item()) == pytest.approx(-3.0)

    # At sentence boundary near/at progress=1.0: </think> overtakes top logit (+22)!
    z_end = tsp(mx.array(prompt + [4] * 7 + [6]), base_logits)
    assert float(z_end[0, 2].item()) > float(z_end[0, 4].item())

    # Float16 with large margin remains finite and still overtakes top.
    z_f16 = tsp(mx.array(prompt + [4] * 7 + [6]), base_logits.astype(mx.float16))
    assert bool(mx.all(mx.isfinite(z_f16)).item())
    assert float(z_f16[0, 2].item()) > float(z_f16[0, 4].item())


def test_serve_steering_runs_before_xtc(monkeypatch):
    """In serve's _make_logits_processors wrapper, steering processors run
    BEFORE XTC (both bare and ThinkingAware-wrapped) so banned tokens never
    cause XTC to mask legitimate candidates."""
    from gmlx.serve.patches import sampling as sp

    tok = _spm_vocab_tokenizer()

    def _xtc(_tokens, logits):
        return logits

    _xtc._kq_is_xtc = True

    class _WrappedXtc:
        def __init__(self, inner):
            self.processor = inner

        def __call__(self, tokens, logits):
            return self.processor(tokens, logits)

    class _DummyRG:
        def __init__(self, procs):
            self.tokenizer = tok
            self._procs = procs

        def _make_logits_processors(self, args, input_ids=None):
            return list(self._procs)

    # Test both bare XTC and ThinkingAware-wrapped XTC without mutating real app module.
    monkeypatch.setattr(sp, "_install_gen_args_transform", lambda *a, **kw: None)
    for xtc_entry in (_xtc, _WrappedXtc(_xtc)):
        fake_mod = SimpleNamespace(ResponseGenerator=_DummyRG)
        orig_import = sp.importlib.import_module
        monkeypatch.setattr(
            sp.importlib,
            "import_module",
            lambda name, _orig=orig_import, _fm=fake_mod: (
                _fm if name == "gmlx._vendor.mlx_vlm.server.generation" else _orig(name)
            ),
        )
        # Re-bind _make_logits_processors fresh on _DummyRG for each sub-case.
        _DummyRG._make_logits_processors = lambda self, args, input_ids=None: list(self._procs)
        sp.install_decode_steering()
        rg = _DummyRG([xtc_entry])
        args = SimpleNamespace(
            _kq_decode_steering={
                "bias_rules": normalize_bias_rules(["no_emoji"]),
                "dry_multiplier": 0.0,
                "dry_base": 1.75,
                "dry_allowed_length": 2,
                "dry_penalty_last_n": -1,
                "dry_sequence_breakers": ("\n", ":", '"', "*"),
                "thinking_loop_damping": 0.0,
                "thinking_soft_budget": None,
            },
            thinking_budget=None,
            thinking_start_token=None,
            thinking_end_token=None,
        )
        chain = rg._make_logits_processors(args, input_ids=None)
        assert chain[-1] is xtc_entry
        assert any(isinstance(p, StaticBiasProcessor) for p in chain[:-1])


def test_chat_assistant_rejects_cvec_mode_and_forwards_explicit_disable(monkeypatch):
    """chat --server/--assistant rejects --control-vector-mode, blocks
    _auto_server when it is set, and forwards explicit disable overrides
    (--dry-multiplier 0, --thinking-loop-damping 0, --thinking-soft-budget -1)."""
    from gmlx.tui import chat as chat_mod

    parser = chat_mod._build_parser("gmlx chat")
    args_cv = parser.parse_args(["--server", "m", "--control-vector-mode", "clamp"])
    assert chat_mod._assistant_flag_gate(args_cv, parser) == 2

    args_auto = parser.parse_args(["m", "--control-vector-mode", "clamp"])
    assert chat_mod._auto_server(args_auto, parser) is False

    # Capture assistant_extra built when explicit disable flags are passed.
    captured: dict = {}

    def _fake_load(*_a, **_kw):
        raise SystemExit(0)

    def _setup_and_capture(_args):
        extra: dict = {}
        captured["extra"] = extra
        return (None, "m", "http://127.0.0.1:8080", extra)

    monkeypatch.setattr(chat_mod, "_setup_assistant", _setup_and_capture)
    monkeypatch.setattr(chat_mod, "_load_chat_backend", _fake_load)
    with pytest.raises(SystemExit):
        chat_mod.cmd_chat([
            "--server", "m",
            "--dry-multiplier", "0",
            "--dry-base", "2.0",
            "--dry-penalty-last-n", "0",
            "--thinking-loop-damping", "0",
            "--thinking-soft-budget", "-1",
        ])
    ex = captured["extra"]
    assert ex["dry_multiplier"] == 0.0
    assert ex["dry_base"] == 2.0
    assert ex["dry_penalty_last_n"] == 0
    assert ex["thinking_loop_damping"] == 0.0
    assert ex["thinking_soft_budget"] == -1


def test_soft_budget_skips_decimal_and_mid_sentence_partial_close():
    """Soft thinking budget keeps strict close boundaries (skipping decimals,
    times/ratios, and factorials) while loop damping keeps loose boundaries
    (counting pivots after digits and '!' as well), and partial multi-token
    close prefixes mid-sentence are not forced before progress reaches 1.0."""
    from gmlx.gen.thinking_budget import make_thinking_steering_processor

    pieces = [
        "<think>", "</", "think", ">",
        "37.", "3", "7", ".", ". ", ".)", ".\n",
        "6:", "6: ", "6", ":", ": ", ":)", ":\n",
        "8!", "8", "n!", "(n-k)!", "!", "!\n",
        " ", "foo", "done", "Note", "div", "Wait", "?", "\n",
    ]
    id_of = {p: i for i, p in enumerate(pieces)}

    class _SplitTok:
        all_special_ids = []
        eos_token_ids = []
        chat_template = ""

        def get_vocab(self):
            return {p: i for i, p in enumerate(pieces)}

        def convert_ids_to_tokens(self, ids):
            return [pieces[i] for i in ids]

        def encode(self, text, add_special_tokens=False):
            if text == "<think>":
                return [id_of["<think>"]]
            if text == "</think>":
                return [id_of["</"], id_of["think"], id_of[">"]]
            return [id_of[text]] if text in id_of else [id_of["foo"]]

        def decode(self, ids):
            return "".join(pieces[i] for i in ids)

    tok = _SplitTok()
    proc = make_thinking_steering_processor(
        tok,
        thinking_soft_budget=2,
        thinking_budget=12,
        start_in_thinking=True,
        start_token="<think>",
        end_token="</think>",
    )
    assert proc is not None
    vocab = len(pieces)
    base = mx.zeros((1, vocab), dtype=mx.float32)
    base = base.at[0, id_of["div"]].add(12.0)

    # Decimal points, colons after digits, and factorials ("8!", "n!",
    # "(n-k)!", split "!") must not boost "</".
    for seq in (
        [id_of["foo"], id_of["37."]],
        [id_of["3"], id_of["7"], id_of["."]],
        [id_of["3"], id_of["7"], id_of[".)"]],
        [id_of["3"], id_of["7"], id_of[". "]],
        [id_of["3"], id_of["7"], id_of["."], id_of[" "]],
        [id_of["foo"], id_of["6:"]],
        [id_of["foo"], id_of["6: "]],
        [id_of["6"], id_of[":"]],
        [id_of["6"], id_of[":)"]],
        [id_of["6"], id_of[": "]],
        [id_of["6"], id_of[":"], id_of[" "]],
        [id_of["foo"], id_of["8!"]],
        [id_of["foo"], id_of["8"], id_of["!"]],
        [id_of["foo"], id_of["n!"]],
        [id_of["foo"], id_of["(n-k)!"]],
        [id_of["foo"], id_of["!"]],
        [id_of["foo"], id_of["!"], id_of[" "]],
    ):
        p = proc.clone()
        # Seed baseline with empty prompt ([<think>]) then feed seq as generated tokens.
        p(mx.array([[id_of["<think>"]]], dtype=mx.int32), base)
        out = p(mx.array([[id_of["<think>"]] + seq], dtype=mx.int32), base)
        assert float(out[0, id_of["</"]].item()) == 0.0

    # Non-digit sentence ends ("done.", "Note:", "done?") and newlines after
    # digits or "!" remain valid strict close boundaries.
    for seq in (
        [id_of["done"], id_of["."]],
        [id_of["3"], id_of["7"], id_of[".\n"]],
        [id_of["Note"], id_of[":"]],
        [id_of["6"], id_of[":\n"]],
        [id_of["done"], id_of["?"]],
        [id_of["foo"], id_of["!\n"]],
    ):
        p = proc.clone()
        p(mx.array([[id_of["<think>"]]], dtype=mx.int32), base)
        out = p(mx.array([[id_of["<think>"]] + seq], dtype=mx.int32), base)
        assert float(out[0, id_of["</"]].item()) > 0.0

    # Partial multi-token close prefix "</" after "foo" or factorial "!" at
    # progress == 0.0 or 0.5 must NOT force "think".
    for seq in (
        [id_of["foo"], id_of["</"]],
        [id_of["foo"], id_of["8!"], id_of[" "], id_of["</"]],
        [id_of["foo"]] * 6 + [id_of["</"]],
    ):
        p = proc.clone()
        p(mx.array([[id_of["<think>"]]], dtype=mx.int32), base)
        out = p(mx.array([[id_of["<think>"]] + seq], dtype=mx.int32), base)
        assert float(out[0, id_of["think"]].item()) == 0.0

    # Prefix "</" started right after a boundary at progress == 0.0, or at
    # block start (with leading horizontal whitespace), or mid-sentence at
    # progress == 1.0, DOES complete "think" -> ">".
    for seq in (
        [id_of["done"], id_of["."], id_of[" "], id_of["</"]],
        [id_of["foo"]] * 11 + [id_of["</"]],
    ):
        p = proc.clone()
        p(mx.array([[id_of["<think>"]]], dtype=mx.int32), base)
        out = p(mx.array([[id_of["<think>"]] + seq], dtype=mx.int32), base)
        assert float(out[0, id_of["think"]].item()) > 12.0

    # Block-start completion with leading horizontal whitespace at soft_budget=0.
    p_blk = make_thinking_steering_processor(
        tok,
        thinking_soft_budget=0,
        thinking_budget=12,
        start_in_thinking=True,
        start_token="<think>",
        end_token="</think>",
    )
    assert p_blk is not None
    p_blk(mx.array([[id_of["<think>"]]], dtype=mx.int32), base)
    out_blk = p_blk(
        mx.array([[id_of["<think>"], id_of[" "], id_of["</"]]], dtype=mx.int32), base
    )
    assert float(out_blk[0, id_of["think"]].item()) > 12.0

    # prompt_tail ending in a digit suppresses "</" under the strict close rule
    # while keeping _hits_prev_boundary True under the loose damping rule.
    for tail_toks, sep in (
        ([id_of["<think>"], id_of["3"], id_of["7"]], id_of["."]),
        ([id_of["<think>"], id_of["6"]], id_of[":"]),
    ):
        p_seed = make_thinking_steering_processor(
            tok,
            thinking_loop_damping=1.0,
            thinking_soft_budget=1,
            thinking_budget=12,
            start_in_thinking=True,
            start_token="<think>",
            end_token="</think>",
            prompt_ids=tail_toks,
        )
        assert p_seed is not None
        p_seed(mx.array([tail_toks], dtype=mx.int32), base)
        out_seed = p_seed(mx.array([tail_toks + [sep]], dtype=mx.int32), base)
        assert float(out_seed[0, id_of["</"]].item()) == 0.0
        assert p_seed._hits_prev_boundary is True

    # Loop damping counts and penalizes "Wait" after both digit+"." and "!".
    for sep_seq in (
        [id_of["3"], id_of["7"], id_of["."], id_of[" "]],
        [id_of["done"], id_of["!"], id_of[" "]],
    ):
        p_damp = make_thinking_steering_processor(
            tok,
            thinking_loop_damping=1.0,
            thinking_soft_budget=2,
            thinking_budget=50,
            start_in_thinking=True,
            start_token="<think>",
            end_token="</think>",
        )
        assert p_damp is not None
        p_damp(mx.array([[id_of["<think>"]]], dtype=mx.int32), base)
        stream = [id_of["<think>"]]
        for _ in range(6):
            stream.extend(sep_seq)
            stream.append(id_of["Wait"])
        stream.extend(sep_seq)
        out_damp = p_damp(mx.array([stream], dtype=mx.int32), base)
        assert p_damp._hits_count == 6
        # With hits=6, grace=2, damping=1.0, damping applies -4.0 (past soft_pivot max -2.0).
        assert float(out_damp[0, id_of["Wait"]].item()) == pytest.approx(-4.0)
        assert float(out_damp[0, id_of["</"]].item()) == 0.0


def test_dry_prompt_ids_separates_dry_history_from_thinking_prompt():
    """build_steering_processors passes dry_prompt_ids to DRYPenalty while
    keeping prompt_ids scoped to the current turn for thinking steering."""
    from gmlx.gen.bias_rules import preview_bias_rule
    from gmlx.gen.generation import build_steering_processors

    pieces = [
        "<think>", "</think>", "alpha", "beta", "gamma", "delta", ".", " ", "\n",
    ]
    tok = _FakeTokenizer({i: p for i, p in enumerate(pieces)})
    t = {p: i for i, p in enumerate(pieces)}
    prev_turn = [t["alpha"], t["beta"], t["gamma"], t["delta"]]
    cur_turn = [t["alpha"], t["beta"], t["gamma"]]
    procs = build_steering_processors(
        tok,
        dry_multiplier=2.0,
        dry_allowed_length=2,
        thinking_soft_budget=5,
        start_in_thinking=False,
        thinking_start_token="<think>",
        thinking_end_token="</think>",
        prompt_ids=cur_turn,
        dry_prompt_ids=prev_turn + cur_turn,
    )
    dry_proc = next(p for p in procs if hasattr(p, "multiplier"))
    think_proc = next(p for p in procs if hasattr(p, "soft_budget"))
    assert dry_proc._init_prompt_ids == tuple(prev_turn + cur_turn)
    assert think_proc.tracker._init_prompt_tail == cur_turn

    logits = mx.zeros((1, len(pieces)), dtype=mx.float32)
    out = dry_proc(mx.array([cur_turn], dtype=mx.int32), logits)
    assert float(out[0, t["delta"]].item()) < 0.0

    # Zero-bias preset preview must not advertise an active UTF-8 guard.
    pv = preview_bias_rule(tok, {"preset": "no_emoji", "bias": 0.0})
    assert pv.has_utf8_guard is False
    assert pv.utf8_guard_prefixes == 0


def test_chat_dry_history_spans_turns_and_steers_spoken(tmp_path, monkeypatch, capsys):
    """Multi-turn cached chat keeps prior turns in dry_prompt_ids across turns
    (including in-place /undo, /reset, and enabling /dry mid-session) and
    passes steering processors to speak.stream_speech on spoken replies."""
    from types import SimpleNamespace

    from gmlx.commands import cli as cli_mod
    from gmlx.gen import generation as gen_mod
    from gmlx.gen import thinking_budget as tb_mod
    from gmlx.tui import chat as chat_mod

    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")

    pieces = ["<eos>", "u1", "a1", "u2", "a2", " ", "\n", ".", "?"]
    tok = _FakeTokenizer({i: p for i, p in enumerate(pieces)}, eos_token_ids={0})
    t = {p: i for i, p in enumerate(pieces)}

    def _encode_words(text, add_special_tokens=False):
        return [t[p] for p in text.replace("\n", " \n ").split() if p in t]

    tok.encode = _encode_words

    seen_dry: list[list[int] | None] = []
    orig_build = gen_mod.build_steering_processors

    def _spy_build(*args, **kwargs):
        seen_dry.append(kwargs.get("dry_prompt_ids"))
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(gen_mod, "build_steering_processors", _spy_build)
    import importlib

    lm_gen = importlib.import_module("gmlx._vendor.mlx_lm.generate")

    def _fake_stream(_model, _tok, _prompt, **kwargs):
        txt = "a1" if len(seen_dry) == 1 else "a2"
        pc = kwargs.get("prompt_cache")
        if isinstance(pc, list):
            pc.extend([1, 2])
        yield SimpleNamespace(
            text=txt,
            prompt_tokens=1,
            prompt_tps=10.0,
            generation_tokens=1,
            generation_tps=10.0,
            finish_reason="stop",
        )

    monkeypatch.setattr(lm_gen, "stream_generate", _fake_stream)
    monkeypatch.setattr(cli_mod, "pair_speech_encoder", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "_decide_table_cap", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "preload_wire_check", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "_ensure_stream_cb_caps", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "apply_family_defaults", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "print_family_note", lambda *_a, **_kw: None)
    monkeypatch.setattr(tb_mod, "install_finish_thinking_key", lambda: None)
    monkeypatch.setattr(chat_mod, "_build_model_info", lambda *_a, **_kw: {})

    class _FakeBackend:
        model = object()
        config = {}
        processor = None
        drafter = None
        model_type = ""
        load_pending = False

        def __init__(self):
            self.tok = tok

        def new_text_cache(self):
            return []

        def join(self):
            return False

    trimmed: list[int] = []

    def _fake_trim(cache, n, **_kw):
        trimmed.append(n)
        del cache[n:]
        return True

    monkeypatch.setattr(chat_mod, "_load_chat_backend", lambda *_a, **_kw: _FakeBackend())
    monkeypatch.setattr(chat_mod, "_trim_to", _fake_trim)
    monkeypatch.setattr(chat_mod, "_cache_tokens", lambda c: len(c) if isinstance(c, list) else 0)
    inputs = iter(["u1", "/dry 1.0", "u2", "/undo", "u2", "/reset", "u1", "/quit"])
    monkeypatch.setattr(chat_mod, "_read_input", lambda *_a, **_kw: next(inputs))
    rc = chat_mod.cmd_chat([str(gguf), "--no-chat-template"])
    assert rc == 0
    assert trimmed == [2]
    assert seen_dry == [
        None,
        [t["u1"], t["a1"], t["u2"]],
        [t["u1"], t["a1"], t["u2"]],
        [t["u1"]],
    ]
    _ = capsys.readouterr()

    # Verify spoken VLM replies pass steering processors to speak.stream_speech
    # (text slots only) with no ignore warning.
    import gmlx._vendor.mlx_vlm.prompt_utils as vlm_pu
    import gmlx.models.lfm3.speak as speak_mod

    monkeypatch.setattr(
        vlm_pu, "get_chat_template", lambda _proc, history, **_kw: str(history)
    )
    monkeypatch.setattr(speak_mod, "INTERLEAVED_SYSTEM", "speak", raising=False)
    monkeypatch.setattr(chat_mod, "_speech_context", lambda *_a, **_kw: 0)
    seen_spoken_procs: list = []

    def _fake_stream_speech(*_a, **kwargs):
        seen_spoken_procs.append(kwargs.get("logits_processors") or [])
        return iter([])

    monkeypatch.setattr(speak_mod, "stream_speech", _fake_stream_speech)
    monkeypatch.setattr(chat_mod, "_stream_reply", lambda *_a, **_kw: ("hi", False))

    class _FakeVlmBackend(_FakeBackend):
        class _CapModel:
            def speech_capabilities(self):
                return {"sample_rate": 16000}

        model = _CapModel()
        processor = SimpleNamespace(tokenizer=tok)
        model_type = "lfm3"

    # Force state.vlm=True and speaking=True via /speak on.
    from gmlx.tui import chat_speech

    monkeypatch.setattr(chat_speech, "open_player", lambda: None)
    monkeypatch.setattr(
        chat_mod, "_load_chat_backend", lambda *_a, **_kw: _FakeVlmBackend()
    )
    monkeypatch.setattr(
        chat_speech,
        "command",
        lambda _arg, st: setattr(st, "speak_dir", str(tmp_path)),
    )
    vlm_inputs = iter(["/speak on", "hello", "/quit"])
    monkeypatch.setattr(chat_mod, "_read_input", lambda *_a, **_kw: next(vlm_inputs))
    rc2 = chat_mod.cmd_chat([
        str(gguf), "--mmproj", str(gguf), "--dry-multiplier", "1.0",
    ])
    assert rc2 == 0
    assert seen_spoken_procs and any(
        hasattr(p, "multiplier") for p in seen_spoken_procs[0]
    )
    assert "spoken replies ignore" not in capsys.readouterr().err


def test_dry_history_passthrough_on_drafter_paths(tmp_path, monkeypatch):
    """All three drafter DRY pass-through seams (text MTP chat, VLM+MTP chat,
    and stream_generate_speculative -> spec_sampling) preserve prior turns."""
    from types import SimpleNamespace

    from gmlx.commands import cli as cli_mod
    from gmlx.gen import generation as gen_mod
    from gmlx.gen import thinking_budget as tb_mod
    from gmlx.spec import helpers as spec_helpers
    from gmlx.spec import speculative as spec_mod
    from gmlx.tui import chat as chat_mod

    pieces = ["<eos>", "u1", "a1", "u2", "a2", " ", "\n", "."]
    tok = _FakeTokenizer({i: p for i, p in enumerate(pieces)}, eos_token_ids={0})
    t = {p: i for i, p in enumerate(pieces)}

    def _encode_words(text, add_special_tokens=False):
        return [t[p] for p in text.replace("\n", " \n ").split() if p in t]

    tok.encode = _encode_words
    tok.apply_chat_template = (
        lambda msgs, tokenize=False, add_generation_prompt=True, **_kw: " ".join(
            str(m.get("content", "")) for m in msgs
        )
    )
    tok.detokenizer = SimpleNamespace(
        reset=lambda: None,
        add_token=lambda _id: None,
        finalize=lambda: None,
        last_segment="a1",
    )

    # 1. generation.py: stream_generate_speculative -> spec_sampling -> DRYPenalty.
    captured_procs: list = []
    monkeypatch.setattr(spec_helpers, "_resolve_block_total", lambda *_a, **_kw: 2)
    monkeypatch.setattr(gen_mod, "_rows_chunk", lambda *_a, **_kw: {})
    monkeypatch.setattr(tb_mod, "make_mtp_finish_hook", lambda *_a, **_kw: None)

    def _fake_stream_spec(*_a, **kwargs):
        captured_procs.append(kwargs.get("logits_processors") or [])
        return iter([])

    monkeypatch.setattr(spec_mod, "stream_speculative", _fake_stream_spec)
    monkeypatch.setattr(spec_mod, "use_owned_engine", lambda *_a, **_kw: True)
    list(
        gen_mod.stream_generate_speculative(
            object(),
            object(),
            tok,
            [t["u2"]],
            prompt_cache=[],
            max_tokens=4,
            dry_multiplier=1.0,
            dry_prompt_ids=[t["u1"], t["a1"], t["u2"]],
        )
    )
    dry_proc = next(p for p in captured_procs[0] if hasattr(p, "multiplier"))
    assert dry_proc._init_prompt_ids == (t["u1"], t["a1"], t["u2"])
    assert dry_proc._init_history_prefix == (t["u1"], t["a1"])

    # 2. chat.py text MTP drafter path forwards dry_prompt_ids across turns.
    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    seen_mtp_dry: list[list[int] | None] = []

    def _spy_spec(*_a, **kwargs):
        seen_mtp_dry.append(kwargs.get("dry_prompt_ids"))
        pc = kwargs.get("prompt_cache")
        if isinstance(pc, list):
            pc.extend([1, 2])
        txt = "a1" if len(seen_mtp_dry) == 1 else "a2"
        yield SimpleNamespace(
            text=txt,
            prompt_tokens=1,
            prompt_tps=10.0,
            generation_tokens=1,
            generation_tps=10.0,
            finish_reason="stop",
        )

    monkeypatch.setattr(gen_mod, "stream_generate_speculative", _spy_spec)
    monkeypatch.setattr(cli_mod, "pair_speech_encoder", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "_decide_table_cap", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "preload_wire_check", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "_ensure_stream_cb_caps", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "apply_family_defaults", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "print_family_note", lambda *_a, **_kw: None)
    monkeypatch.setattr(tb_mod, "install_finish_thinking_key", lambda: None)
    monkeypatch.setattr(chat_mod, "_build_model_info", lambda *_a, **_kw: {})
    monkeypatch.setattr(chat_mod, "_cache_tokens", lambda c: len(c) if isinstance(c, list) else 0)
    monkeypatch.setattr(
        chat_mod,
        "_trim_to",
        lambda cache, n, **_kw: (cache.__delitem__(slice(n, None)) or True),
    )

    class _FakeMtpBackend:
        model = object()
        config = {}
        processor = None
        drafter = object()
        model_type = ""
        load_pending = False

        def __init__(self):
            self.tok = tok

        def new_text_cache(self):
            return []

        def join(self):
            return False

    monkeypatch.setattr(chat_mod, "_load_chat_backend", lambda *_a, **_kw: _FakeMtpBackend())
    inputs = iter(["u1", "u2", "/undo", "u2", "/reset", "u1", "/quit"])
    monkeypatch.setattr(chat_mod, "_read_input", lambda *_a, **_kw: next(inputs))
    rc = chat_mod.cmd_chat([
        str(gguf), "--draft-gguf", str(gguf), "--dry-multiplier", "1.0",
    ])
    assert rc == 0
    assert seen_mtp_dry == [
        [t["u1"]],
        [t["u1"], t["a1"], t["u2"]],
        [t["u1"], t["a1"], t["u2"]],
        [t["u1"]],
    ]

    # 3. chat.py VLM+MTP path forwards dry_prompt_ids across turns.
    seen_vlm_mtp_dry: list[list[int] | None] = []

    def _spy_vlm_spec(*_a, **kwargs):
        seen_vlm_mtp_dry.append(kwargs.get("dry_prompt_ids"))
        txt = "a1" if len(seen_vlm_mtp_dry) == 1 else "a2"
        yield SimpleNamespace(
            text=txt,
            prompt_tokens=1,
            prompt_tps=10.0,
            generation_tokens=1,
            generation_tps=10.0,
            finish_reason="stop",
        )

    class _FakeVlmMtpBackend(_FakeMtpBackend):
        processor = SimpleNamespace(tokenizer=tok)
        model_type = "qwen3_vl"

    monkeypatch.setattr(gen_mod, "stream_generate_speculative", _spy_vlm_spec)
    monkeypatch.setattr(chat_mod, "_speech_context", lambda *_a, **_kw: 0)
    monkeypatch.setattr(
        chat_mod, "_load_chat_backend", lambda *_a, **_kw: _FakeVlmMtpBackend()
    )
    monkeypatch.setattr(
        chat_mod,
        "_vlm_message",
        lambda _mt, content, role, *_a: {"role": role, "content": content},
    )
    vlm_inputs = iter(["u1", "u2", "/quit"])
    monkeypatch.setattr(chat_mod, "_read_input", lambda *_a, **_kw: next(vlm_inputs))
    rc2 = chat_mod.cmd_chat([
        str(gguf), "--mmproj", str(gguf), "--draft-gguf", str(gguf),
        "--dry-multiplier", "1.0",
    ])
    assert rc2 == 0
    assert seen_vlm_mtp_dry == [
        [t["u1"]],
        [t["u1"], t["a1"], t["u2"]],
    ]


def test_speech_run_wires_text_slot_steering_processors(tmp_path, monkeypatch, capsys):
    """gmlx run --speech-out passes steering processors into speak.stream_speech
    (which runs logits_processors only on text slots) and stays silent for
    zero-bias rules."""
    from types import SimpleNamespace

    from gmlx.commands import cli as cli_mod
    from gmlx.commands import speech_run
    from gmlx.load import loadlog, vlm
    from gmlx.models.lfm3 import speak
    from gmlx.stream import expert_streaming

    class _FakeSpeechModel:
        def speech_capabilities(self):
            return {"sample_rate": 16000}

    import contextlib

    tok = _FakeTokenizer({0: "<eos>", 1: "a", 2: "\u2600", 3: ";", 4: "\n"})
    seen_procs: list = []

    monkeypatch.setattr(loadlog, "load_ui", lambda *_a, **_kw: contextlib.nullcontext())
    monkeypatch.setattr(
        vlm,
        "load_vlm_model",
        lambda *_a, **_kw: (_FakeSpeechModel(), {}, SimpleNamespace(tokenizer=tok)),
    )
    monkeypatch.setattr(cli_mod, "print_family_note", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "_apply_placement", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "unfit_request", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "max_tokens_label", lambda *_a, **_kw: "4")
    monkeypatch.setattr(cli_mod, "rope_override_from_args", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "_media_inputs", lambda *_a, **_kw: ([], []))
    monkeypatch.setattr(expert_streaming, "_resolve_prefill_step", lambda *_a, **_kw: (16, True))
    monkeypatch.setattr(speech_run, "_prompt", lambda *_a, **_kw: ("hi", "interleaved"))

    def _fake_stream(*_a, **kwargs):
        seen_procs.append(kwargs.get("logits_processors") or [])
        return iter([
            SimpleNamespace(
                text="",
                audio=None,
                prompt_tokens=1,
                prompt_seconds=0.1,
                text_tokens=0,
                frames=0,
                generation_seconds=0.1,
                first_audio_seconds=0.0,
                peak_memory_gb=0.0,
                finish_reason="stop",
            )
        ])

    monkeypatch.setattr(speak, "stream_speech", _fake_stream)
    import gmlx._vendor.mlx_lm.sample_utils as su

    monkeypatch.setattr(su, "make_sampler", lambda **_kw: None)
    monkeypatch.setattr(su, "make_logits_processors", lambda **_kw: [])

    dry_sequence_breakers = [";"]
    base_ns = dict(
        gguf=str(tmp_path / "m.gguf"),
        mmproj=str(tmp_path / "p.gguf"),
        hf_source=None,
        arch=None,
        no_zero_copy=False,
        verbose=False,
        logit_bias=None,
        prefill_step_size=None,
        max_tokens=4,
        repetition_penalty=0.0,
        repetition_context_size=20,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        temp=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        seed=None,
        tts=False,
        max_kv_size=None,
        speech_out=str(tmp_path / "out.wav"),
        bias_rules=["no_emoji"],
        text_bias=None,
        dry_multiplier=1.0,
        dry_sequence_breakers=dry_sequence_breakers,
        thinking_loop_damping=0.0,
        thinking_soft_budget=None,
    )
    assert speech_run.run(SimpleNamespace(**base_ns)) == 0
    assert "--speech-out ignores" not in capsys.readouterr().err
    assert any(isinstance(p, StaticBiasProcessor) for p in seen_procs[0])
    dry_p = next(p for p in seen_procs[0] if hasattr(p, "multiplier"))
    assert 3 in dry_p.breaker_ids and 4 not in dry_p.breaker_ids

    # Invalid steering flags fail before load_vlm_model runs.
    def _boom_load(*_a, **_kw):
        raise AssertionError("load_vlm_model must not run on invalid flags")

    monkeypatch.setattr(vlm, "load_vlm_model", _boom_load)
    bad_ns = dict(base_ns, dry_multiplier=-1.0)
    assert speech_run.run(SimpleNamespace(**bad_ns)) == 2
    monkeypatch.setattr(
        vlm,
        "load_vlm_model",
        lambda *_a, **_kw: (_FakeSpeechModel(), {}, SimpleNamespace(tokenizer=tok)),
    )

    quiet_ns = dict(
        base_ns,
        bias_rules=['{"preset":"no_emoji","bias":0}'],
        dry_multiplier=0.0,
    )
    assert speech_run.run(SimpleNamespace(**quiet_ns)) == 0
    assert seen_procs[1] == []


def test_non_ascii_punctuation_strict_and_loose_boundaries():
    """CJK/fullwidth sentence punctuation obeys strict close vs loose damping
    rules (including fullwidth digits before fullwidth colon)."""
    from gmlx.gen.thinking_budget import make_thinking_steering_processor

    pieces = [
        "<think>", "</think>",
        "foo", "Wait", " ", "\n",
        "\u3002", "\uff01", "\uff1f", "\uff1a",
        "\uff16", "\uff16\uff1a", "foo\u3002", "foo\uff01\u300d",
    ]
    id_of = {p: i for i, p in enumerate(pieces)}
    tok = _FakeTokenizer({i: p for i, p in enumerate(pieces)})
    proc = make_thinking_steering_processor(
        tok,
        thinking_loop_damping=1.0,
        thinking_soft_budget=1,
        thinking_budget=20,
        start_in_thinking=True,
        start_token="<think>",
        end_token="</think>",
    )
    assert proc is not None
    base = mx.zeros((1, len(pieces)), dtype=mx.float32)

    # CJK full stop and fullwidth question mark are strict close boundaries.
    for seq in ([id_of["foo"], id_of["\u3002"]], [id_of["foo\u3002"]], [id_of["foo"], id_of["\uff1f"]]):
        p = proc.clone()
        p(mx.array([[id_of["<think>"]]], dtype=mx.int32), base)
        out = p(mx.array([[id_of["<think>"]] + seq], dtype=mx.int32), base)
        assert float(out[0, id_of["</think>"]].item()) > 0.0

    # Fullwidth exclamation (with or without closing bracket) and fullwidth
    # colon after a fullwidth digit do NOT trigger soft close, while keeping
    # loose damping active.
    for seq in (
        [id_of["foo"], id_of["\uff01"]],
        [id_of["foo\uff01\u300d"]],
        [id_of["foo"], id_of["\uff16\uff1a"]],
        [id_of["\uff16"], id_of["\uff1a"]],
    ):
        p = proc.clone()
        p(mx.array([[id_of["<think>"]]], dtype=mx.int32), base)
        out = p(mx.array([[id_of["<think>"]] + seq], dtype=mx.int32), base)
        assert float(out[0, id_of["</think>"]].item()) == 0.0
        assert p._hits_prev_boundary is True


def test_harmony_soft_close_steers_to_final_channel_when_no_tools():
    """On Harmony models, closing thinking at or past soft_budget steers the
    next tokens into <|start|>assistant<|channel|>final<|message|> when
    steer_answer=True, skips steering on short natural closes, and disables
    steering when steer_answer=False (tool-calling requests)."""
    from gmlx.gen.thinking_budget import make_thinking_steering_processor

    pieces = [
        "<|channel|>", "analysis", "<|message|>", "<|end|>",
        "<|start|>", "assistant", "final", "body", "other",
    ]
    id_of = {p: i for i, p in enumerate(pieces)}
    tok = _FakeTokenizer({i: p for i, p in enumerate(pieces)})
    hdr = [id_of["<|channel|>"], id_of["analysis"], id_of["<|message|>"]]
    steer_seq = [
        id_of["<|start|>"], id_of["assistant"], id_of["<|channel|>"],
        id_of["final"], id_of["<|message|>"],
    ]
    base = mx.zeros((1, len(pieces)), dtype=mx.float32)
    base = base.at[0, id_of["other"]].add(10.0)

    proc = make_thinking_steering_processor(
        tok,
        thinking_soft_budget=2,
        thinking_budget=10,
        start_in_thinking=True,
        start_token="<|channel|>analysis<|message|>",
        end_token="<|end|>",
        steer_answer=True,
    )
    assert proc is not None
    assert proc.answer_steer_seq == tuple(steer_seq)

    # Short natural close (< soft_budget) must NOT force <|start|>.
    p_short = proc.clone()
    p_short(mx.array([hdr], dtype=mx.int32), base)
    out_short = p_short(
        mx.array([hdr + [id_of["body"], id_of["<|end|>"]]], dtype=mx.int32), base
    )
    assert float(out_short[0, id_of["<|start|>"]].item()) == 0.0

    # Close at >= soft_budget walks through all 5 final-channel header tokens.
    p_long = proc.clone()
    p_long(mx.array([hdr], dtype=mx.int32), base)
    seq = list(hdr) + [id_of["body"], id_of["body"], id_of["<|end|>"]]
    for expected in steer_seq:
        out = p_long(mx.array([seq], dtype=mx.int32), base)
        assert int(mx.argmax(out[0]).item()) == expected
        seq.append(expected)
    # Once the full answer header is emitted, steering stops.
    out_done = p_long(mx.array([seq], dtype=mx.int32), base)
    assert int(mx.argmax(out_done[0]).item()) == id_of["other"]

    # Rollback across the close boundary restores pre-close state cleanly.
    out_rb = p_long(
        mx.array([hdr + [id_of["body"]]], dtype=mx.int32), base
    )
    assert int(mx.argmax(out_rb[0]).item()) == id_of["other"]
    out_short_after = p_long(
        mx.array([hdr + [id_of["body"], id_of["<|end|>"]]], dtype=mx.int32), base
    )
    assert float(out_short_after[0, id_of["<|start|>"]].item()) == 0.0

    # Tool-calling requests (steer_answer=False) skip answer-header steering.
    p_tools = make_thinking_steering_processor(
        tok,
        thinking_soft_budget=2,
        thinking_budget=10,
        start_in_thinking=True,
        start_token="<|channel|>analysis<|message|>",
        end_token="<|end|>",
        steer_answer=False,
    )
    assert p_tools is not None
    assert p_tools.answer_steer_seq == ()


def test_surgical_bias_rule_clear_and_chat_slash_commands():
    """Zero-bias --bias-rule surgically clears only matching profile rules,
    non-zero CLI rules still replace, and chat slash commands update state and
    server assistant_extra cleanly."""
    from types import SimpleNamespace
    import math

    from gmlx.commands import cli as cli_mod
    from gmlx.gen.bias_rules import merge_bias_rule_overrides
    from gmlx.tui import chat as chat_mod

    merged = merge_bias_rule_overrides(
        ["no_emoji", "no_cjk"],
        ['{"preset":"no_emoji","bias":0}'],
    )
    assert merged == [{"preset": "no_cjk"}]

    # Scoped clear removes only that scope.
    scoped = merge_bias_rule_overrides(
        ["no_emoji:answer", "no_emoji:thinking"],
        ['{"preset":"no_emoji","scope":"answer","bias":0}'],
    )
    assert scoped == [{"preset": "no_emoji", "scope": "thinking"}]

    # _apply_sampling_to_args keeps no_cjk when clearing no_emoji.
    ns = SimpleNamespace(bias_rules=['{"preset":"no_emoji","bias":0}'])
    cli_mod._apply_sampling_to_args(
        ns,
        {"bias_rules": ["no_emoji", "no_cjk"]},
        explicit={"bias_rules"},
    )
    assert ns.bias_rules == [{"preset": "no_cjk"}]

    # Non-zero CLI --bias-rule replaces the profile list as before.
    ns_rep = SimpleNamespace(bias_rules=["ascii_only"])
    cli_mod._apply_sampling_to_args(
        ns_rep,
        {"bias_rules": ["no_emoji", "no_cjk"]},
        explicit={"bias_rules"},
    )
    assert ns_rep.bias_rules == ["ascii_only"]

    # Live chat slash commands mutate both local state and assistant_extra.
    st = chat_mod.ChatState()
    st.assistant_brain = object()
    st.assistant_extra = {}
    chat_mod._handle_slash("/bias-rule no_emoji", st)
    chat_mod._handle_slash("/bias-rule no_cjk", st)
    assert [r.preset for r in st.bias_rules] == ["no_emoji", "no_cjk"]
    chat_mod._handle_slash('/bias-rule {"preset":"no_emoji","bias":0}', st)
    assert [r.preset for r in st.bias_rules] == ["no_cjk"]
    assert st.assistant_extra["bias_rules"] == [{"preset": "no_cjk"}]
    chat_mod._handle_slash("/bias-rule clear", st)
    assert st.bias_rules == ()
    assert st.assistant_extra["bias_rules"] == []
    assert st.assistant_extra["text_bias"] == {}
    # Refuses clearing a single server-profile rule without local rules.
    st.assistant_extra.pop("bias_rules", None)
    st.assistant_extra.pop("text_bias", None)
    chat_mod._handle_slash('/bias-rule {"preset":"no_emoji","bias":0}', st)
    assert "bias_rules" not in st.assistant_extra

    chat_mod._handle_slash("/dry 0.8", st)
    assert st.dry_mult == 0.8
    assert st.assistant_extra["dry_multiplier"] == 0.8
    chat_mod._handle_slash("/dry 1_0", st)
    assert st.dry_mult == 0.8
    chat_mod._handle_slash("/dry -0.0", st)
    assert st.dry_mult == 0.0 and math.copysign(1.0, st.dry_mult) > 0.0
    chat_mod._handle_slash("/dry off", st)
    assert st.dry_mult == 0.0
    assert st.assistant_extra["dry_multiplier"] == 0.0

    chat_mod._handle_slash("/thinking-loop-damping 1.5", st)
    assert st.loop_damping == 1.5
    assert st.assistant_extra["thinking_loop_damping"] == 1.5
    chat_mod._handle_slash("/thinking-loop-damping 0_5", st)
    assert st.loop_damping == 1.5
    chat_mod._handle_slash("/thinking-loop-damping -0.0", st)
    assert st.loop_damping == 0.0 and math.copysign(1.0, st.loop_damping) > 0.0
    chat_mod._handle_slash("/thinking-loop-damping off", st)
    assert st.loop_damping == 0.0
    assert st.assistant_extra["thinking_loop_damping"] == 0.0

    chat_mod._handle_slash("/thinking-soft-budget 200", st)
    assert st.soft_budget == 200
    assert st.assistant_extra["thinking_soft_budget"] == 200
    chat_mod._handle_slash("/thinking-soft-budget 1_00", st)
    assert st.soft_budget == 200
    chat_mod._handle_slash("/thinking-soft-budget off", st)
    assert st.soft_budget is None
    assert st.assistant_extra["thinking_soft_budget"] == -1


def test_spec_row_processors_incremental_context_compaction():
    """SpecRowProcessors preserves exact context + drafts slices across pending
    commits and threshold compaction without rebuilding the full array."""
    from gmlx.spec.row_procs import SpecRowProcessors, _CONTEXT_COMPACT_THRESHOLD

    def _noop(_tokens, logits):
        return logits

    rp = SpecRowProcessors.from_processors([_noop], [10, 11, 12])
    assert rp is not None
    # First plan materializes base context.
    p0 = rp.plan([20, 21])
    assert p0 is not None and p0.seq is not None
    assert p0.seq.tolist() == [10, 11, 12, 20, 21]
    base_arr = rp._context_arr

    # Small commit stays in _pending without discarding base _context_arr.
    rp.commit([20, 21])
    assert rp._context_arr is base_arr
    p1 = rp.plan([22])
    assert p1 is not None and p1.seq is not None
    assert p1.seq.tolist() == [10, 11, 12, 20, 21, 22]

    # Crossing compaction threshold folds _pending into _context_arr cleanly.
    extra = list(range(100, 100 + _CONTEXT_COMPACT_THRESHOLD))
    rp.commit(extra)
    p2 = rp.plan([999])
    assert p2 is not None and p2.seq is not None
    assert rp._pending == []
    assert p2.seq.tolist() == [10, 11, 12, 20, 21] + extra + [999]


def test_inkling_same_end_marker_does_not_reopen_answer():
    """Formats like Inkling reuse <|end_message|> for both thinking and the
    answer. After the answer closes with <|end_message|>, answer steering must
    clear _last_closed_count and must not reopen another answer."""
    from gmlx.gen.thinking_budget import make_thinking_steering_processor

    pieces = [
        "<|message_model|>", "<|content_thinking|>", "<|content_text|>",
        "<|end_message|>", "thought", "Paris", "other",
    ]
    id_of = {p: i for i, p in enumerate(pieces)}
    tok = _FakeTokenizer({i: p for i, p in enumerate(pieces)})
    start = [id_of["<|message_model|>"], id_of["<|content_thinking|>"]]
    steer = [id_of["<|message_model|>"], id_of["<|content_text|>"]]
    end_id = id_of["<|end_message|>"]
    base = mx.zeros((1, len(pieces)), dtype=mx.float32)
    base = base.at[0, id_of["other"]].add(10.0)

    proc = make_thinking_steering_processor(
        tok,
        thinking_soft_budget=2,
        thinking_budget=10,
        start_in_thinking=True,
        start_token="<|message_model|><|content_thinking|>",
        end_token="<|end_message|>",
        steer_answer=True,
    )
    assert proc is not None
    assert proc.answer_steer_seq == tuple(steer)

    proc(mx.array([start], dtype=mx.int32), base)
    seq = list(start) + [id_of["thought"], id_of["thought"], end_id]
    # Steers once into <|message_model|><|content_text|>.
    for expected in steer:
        out = proc(mx.array([seq], dtype=mx.int32), base)
        assert int(mx.argmax(out[0]).item()) == expected
        seq.append(expected)
    # Answer ends with the same <|end_message|>: steering must stop.
    seq.extend([id_of["Paris"], end_id])
    out_after = proc(mx.array([seq], dtype=mx.int32), base)
    assert proc.tracker._last_closed_count == -1
    assert int(mx.argmax(out_after[0]).item()) == id_of["other"]


def test_dry_scans_prompt_ids_on_empty_first_call_and_spoken_passes_prompt(
    tmp_path, monkeypatch
):
    """DRYPenalty attaches prompt_ids when step 0 receives an empty token list
    (speak.stream_speech), and speech_run passes encoded prompt_ids."""
    import contextlib
    from types import SimpleNamespace

    from gmlx.commands import cli as cli_mod
    from gmlx.commands import speech_run
    from gmlx.gen.penalties import DRYPenalty
    from gmlx.load import loadlog, vlm
    from gmlx.models.lfm3 import speak
    from gmlx.stream import expert_streaming

    dry = DRYPenalty(multiplier=2.0, allowed_length=2, prompt_ids=[1, 2, 3, 4])
    logits = mx.zeros((1, 10), dtype=mx.float32)
    dry(mx.array([], dtype=mx.int32), logits)
    out = dry(mx.array([1, 2, 3], dtype=mx.int32), logits)
    assert float(out[0, 4].item()) < 0.0

    # Verify speech_run forwards encoded prompt_ids into DRYPenalty.
    tok = _FakeTokenizer({0: "<eos>", 1: "hi", 2: "there"})
    seen_procs: list = []

    class _FakeSpeechModel:
        def speech_capabilities(self):
            return {"sample_rate": 16000}

    monkeypatch.setattr(loadlog, "load_ui", lambda *_a, **_kw: contextlib.nullcontext())
    monkeypatch.setattr(
        vlm,
        "load_vlm_model",
        lambda *_a, **_kw: (_FakeSpeechModel(), {}, SimpleNamespace(tokenizer=tok)),
    )
    monkeypatch.setattr(cli_mod, "print_family_note", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "_apply_placement", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "unfit_request", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "max_tokens_label", lambda *_a, **_kw: "4")
    monkeypatch.setattr(cli_mod, "rope_override_from_args", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "_media_inputs", lambda *_a, **_kw: ([], []))
    monkeypatch.setattr(expert_streaming, "_resolve_prefill_step", lambda *_a, **_kw: (16, True))
    monkeypatch.setattr(speech_run, "_prompt", lambda *_a, **_kw: ("hi", "interleaved"))
    monkeypatch.setattr(
        speak,
        "stream_speech",
        lambda *_a, **kw: (
            seen_procs.append(kw.get("logits_processors") or []),
            iter([
                SimpleNamespace(
                    text="", audio=None, prompt_tokens=1, prompt_seconds=0.1,
                    text_tokens=0, frames=0, generation_seconds=0.1,
                    first_audio_seconds=0.0, peak_memory_gb=0.0,
                    finish_reason="stop",
                )
            ]),
        )[1],
    )
    import gmlx._vendor.mlx_lm.sample_utils as su

    monkeypatch.setattr(su, "make_sampler", lambda **_kw: None)
    monkeypatch.setattr(su, "make_logits_processors", lambda **_kw: [])
    ns = SimpleNamespace(
        gguf=str(tmp_path / "m.gguf"), mmproj=str(tmp_path / "p.gguf"),
        hf_source=None, arch=None, no_zero_copy=False, verbose=False,
        logit_bias=None, prefill_step_size=None, max_tokens=4,
        repetition_penalty=0.0, repetition_context_size=20,
        presence_penalty=0.0, frequency_penalty=0.0,
        temp=0.0, top_p=1.0, top_k=0, min_p=0.0, seed=None, tts=False,
        max_kv_size=None, speech_out=str(tmp_path / "out.wav"),
        bias_rules=None, text_bias=None, dry_multiplier=1.0,
        dry_sequence_breakers=None, thinking_loop_damping=0.0,
        thinking_soft_budget=None,
    )
    assert speech_run.run(ns) == 0
    dry_p = next(p for p in seen_procs[0] if hasattr(p, "multiplier"))
    assert dry_p._init_prompt_ids == (1,)


def test_serve_steering_disables_answer_steer_for_tool_requests(monkeypatch):
    """install_decode_steering disables Harmony answer-channel steering when
    args._kq_has_tools is True."""
    import importlib
    from types import SimpleNamespace

    from gmlx.serve.patches import sampling as sampling_mod

    gen_mod = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    orig_cls = gen_mod.ResponseGenerator
    pieces = [
        "<|channel|>", "analysis", "<|message|>", "<|end|>",
        "<|start|>", "assistant", "final", "body",
    ]
    tok = _FakeTokenizer({i: p for i, p in enumerate(pieces)})

    class _DummyRG:
        tokenizer = tok

        def _make_logits_processors(self, _args, input_ids=None):
            return []

    monkeypatch.setattr(gen_mod, "ResponseGenerator", _DummyRG)
    monkeypatch.setattr(sampling_mod, "_install_gen_args_transform", lambda *_a, **_kw: None)
    sampling_mod.install_decode_steering()
    try:
        rg = _DummyRG()
        cfg = {
            "bias_rules": [], "dry_multiplier": 0.0, "dry_base": 1.75,
            "dry_allowed_length": 2, "dry_penalty_last_n": -1,
            "dry_sequence_breakers": None, "thinking_loop_damping": 0.0,
            "thinking_soft_budget": 4,
        }
        args_tools = SimpleNamespace(
            _kq_decode_steering=cfg, _kq_has_tools=True,
            thinking_start_token="<|channel|>analysis<|message|>",
            thinking_end_token="<|end|>", thinking_budget=None,
        )
        args_plain = SimpleNamespace(
            _kq_decode_steering=cfg, _kq_has_tools=False,
            thinking_start_token="<|channel|>analysis<|message|>",
            thinking_end_token="<|end|>", thinking_budget=None,
        )
        p_tools = rg._make_logits_processors(args_tools, input_ids=None)[0]
        p_plain = rg._make_logits_processors(args_plain, input_ids=None)[0]
        assert p_tools.answer_steer_seq == ()
        assert p_plain.answer_steer_seq != ()
    finally:
        monkeypatch.setattr(gen_mod, "ResponseGenerator", orig_cls)


def test_server_chat_status_and_scoped_all_clear_messages(capsys):
    """Server-mode slash status reports when knobs are not set locally,
    /bias-rule warns on replacing profile rules, and scoped zero-bias clearing
    of an all-scope rule prints an explanation."""
    from types import SimpleNamespace

    from gmlx.commands import cli as cli_mod
    from gmlx.tui import chat as chat_mod

    st = chat_mod.ChatState()
    st.assistant_brain = object()
    st.assistant_extra = {}
    chat_mod._handle_slash("/bias-rule", st)
    chat_mod._handle_slash("/dry", st)
    chat_mod._handle_slash("/thinking-loop-damping", st)
    chat_mod._handle_slash("/thinking-soft-budget", st)
    out = capsys.readouterr().out
    assert out.count("not set locally (server profile applies)") == 4

    chat_mod._handle_slash("/bias-rule add no_cjk", st)
    assert "replaces server profile bias_rules" in capsys.readouterr().out

    # Scoped clear on an all-scope rule prints a message in both chat and CLI.
    st_local = chat_mod.ChatState()
    chat_mod._handle_slash("/bias-rule no_emoji", st_local)
    _ = capsys.readouterr()
    chat_mod._handle_slash('/bias-rule {"preset":"no_emoji","scope":"thinking","bias":0}', st_local)
    assert "scope 'all'" in capsys.readouterr().out

    ns = SimpleNamespace(bias_rules=['{"preset":"no_emoji","scope":"thinking","bias":0}'])
    cli_mod._apply_sampling_to_args(ns, {"bias_rules": ["no_emoji"]}, explicit={"bias_rules"})
    assert "cannot clear scope 'thinking'" in capsys.readouterr().err

    # In server mode, /dry after an override prints only the multiplier.
    chat_mod._handle_slash("/dry 0.8", st)
    _ = capsys.readouterr()
    chat_mod._handle_slash("/dry", st)
    dry_status = capsys.readouterr().out
    assert "dry = 0.8" in dry_status
    assert "base=" not in dry_status


def test_chat_preserves_empty_dry_sequence_breakers(tmp_path, monkeypatch):
    """Chat keeps dry_sequence_breakers: [] as 'no breakers' across turns and
    /dry updates, and ChatState defaults to the real DRY default breakers."""
    import importlib
    from types import SimpleNamespace

    from gmlx.commands import cli as cli_mod
    from gmlx.gen import generation as gen_mod
    from gmlx.gen import thinking_budget as tb_mod
    from gmlx.gen.penalties import DEFAULT_DRY_SEQUENCE_BREAKERS, DRYPenalty
    from gmlx.tui import chat as chat_mod

    assert chat_mod.ChatState().dry_breakers == DEFAULT_DRY_SEQUENCE_BREAKERS

    gguf = tmp_path / "m.gguf"
    gguf.write_bytes(b"GGUF")
    pieces = ["<eos>", "hi", "\n", ":", '"', "*", " "]
    tok = _FakeTokenizer({i: p for i, p in enumerate(pieces)}, eos_token_ids={0})
    id_of = {p: i for i, p in enumerate(pieces)}
    tok.encode = lambda text, add_special_tokens=False: [
        id_of[p] for p in text.split() if p in id_of
    ]

    seen_breakers: list[tuple[tuple[str, ...] | None, frozenset[int]]] = []
    orig_build = gen_mod.build_steering_processors

    def _spy_build(*args, **kwargs):
        procs = orig_build(*args, **kwargs)
        dry_p = next(p for p in procs if isinstance(p, DRYPenalty))
        seen_breakers.append((kwargs.get("dry_sequence_breakers"), dry_p.breaker_ids))
        return procs

    def _fake_apply_defaults(args, *_a, **_kw):
        args.dry_multiplier = 1.0
        args.dry_sequence_breakers = []

    lm_gen = importlib.import_module("gmlx._vendor.mlx_lm.generate")

    def _fake_stream(_model, _tok, _prompt, **kwargs):
        pc = kwargs.get("prompt_cache")
        if isinstance(pc, list):
            pc.extend([1, 2])
        yield SimpleNamespace(
            text="hi", prompt_tokens=1, prompt_tps=10.0,
            generation_tokens=1, generation_tps=10.0, finish_reason="stop",
        )

    class _FakeBackend:
        model = object()
        config = {}
        processor = None
        drafter = None
        model_type = ""
        load_pending = False

        def __init__(self):
            self.tok = tok

        def new_text_cache(self):
            return []

        def join(self):
            return False

    monkeypatch.setattr(gen_mod, "build_steering_processors", _spy_build)
    monkeypatch.setattr(lm_gen, "stream_generate", _fake_stream)
    monkeypatch.setattr(cli_mod, "pair_speech_encoder", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "_decide_table_cap", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "preload_wire_check", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "_ensure_stream_cb_caps", lambda *_a, **_kw: None)
    monkeypatch.setattr(cli_mod, "apply_family_defaults", _fake_apply_defaults)
    monkeypatch.setattr(cli_mod, "print_family_note", lambda *_a, **_kw: None)
    monkeypatch.setattr(tb_mod, "install_finish_thinking_key", lambda: None)
    monkeypatch.setattr(chat_mod, "_build_model_info", lambda *_a, **_kw: {})
    monkeypatch.setattr(chat_mod, "_load_chat_backend", lambda *_a, **_kw: _FakeBackend())
    monkeypatch.setattr(chat_mod, "_cache_tokens", lambda c: len(c) if isinstance(c, list) else 0)
    inputs = iter(["hi", "/dry 1.5", "hi", "/quit"])
    monkeypatch.setattr(chat_mod, "_read_input", lambda *_a, **_kw: next(inputs))

    rc = chat_mod.cmd_chat([str(gguf), "--no-chat-template"])
    assert rc == 0
    assert seen_breakers == [
        ((), frozenset({0})),
        ((), frozenset({0})),
    ]


def test_apply_sampling_clears_profile_text_bias_and_blocked_match(capsys):
    """--bias-rule zero-bias clears matching profile text_bias entries without
    double-counting them, and blocked_scoped_clears respects match mode."""
    from types import SimpleNamespace

    from gmlx.commands import cli as cli_mod
    from gmlx.gen.bias_rules import blocked_scoped_clears
    from gmlx.tui import chat as chat_mod

    # Clearing one text_bias entry keeps remaining bias_rules and text_bias once.
    ns = SimpleNamespace(bias_rules=['{"text":"Wait","bias":0}'], text_bias=None)
    applied = cli_mod._apply_sampling_to_args(
        ns,
        {"bias_rules": ["no_emoji"], "text_bias": {"Wait": -1.5, "Hmm": -2.0}},
        explicit={"bias_rules"},
    )
    assert "bias_rules" in applied
    assert ns.bias_rules == [
        {"preset": "no_emoji"},
        {"text": "Hmm", "bias": -2.0},
    ]
    assert ns.text_bias is None

    # Profile with text_bias only still clears cleanly and skips text_bias copy.
    ns_only = SimpleNamespace(bias_rules=['{"text":"Wait","bias":0}'], text_bias=None)
    applied_only = cli_mod._apply_sampling_to_args(
        ns_only,
        {"text_bias": {"Wait": -1.5}},
        explicit={"bias_rules"},
    )
    assert "bias_rules" in applied_only
    assert ns_only.bias_rules == []
    assert ns_only.text_bias is None

    # Clearing a preset while profile also defines text_bias keeps Wait once.
    ns_preset = SimpleNamespace(
        bias_rules=['{"preset":"no_emoji","bias":0}'], text_bias=None
    )
    cli_mod._apply_sampling_to_args(
        ns_preset,
        {"bias_rules": ["no_emoji"], "text_bias": {"Wait": -1.5}},
        explicit={"bias_rules"},
    )
    assert ns_preset.bias_rules == [{"text": "Wait", "bias": -1.5}]
    assert ns_preset.text_bias is None

    # blocked_scoped_clears matches both text and match mode.
    assert blocked_scoped_clears(
        [{"text": "Wait", "bias": -1.5, "match": "auto"}],
        ['{"text":"Wait","scope":"thinking","match":"exact","bias":0}'],
    ) == []
    assert blocked_scoped_clears(
        [{"text": "Wait", "bias": -1.5, "match": "auto"}],
        ['{"text":"Wait","scope":"thinking","match":"auto","bias":0}'],
    ) == [("'Wait'", "thinking")]

    st = chat_mod.ChatState()
    chat_mod._handle_slash('/bias-rule {"text":"Wait","bias":-1.5}', st)
    _ = capsys.readouterr()
    chat_mod._handle_slash(
        '/bias-rule {"text":"Wait","scope":"thinking","match":"exact","bias":0}', st
    )
    assert "had no effect" not in capsys.readouterr().out

    # Clearing a redundant scoped rule while scope 'all' exists removes the
    # scoped entry and reports that scope 'all' remains active.
    st_dup = chat_mod.ChatState()
    chat_mod._handle_slash('/bias-rule {"text":"Wait","bias":-1.5}', st_dup)
    chat_mod._handle_slash(
        '/bias-rule {"text":"Wait","scope":"thinking","bias":-3.0}', st_dup
    )
    _ = capsys.readouterr()
    chat_mod._handle_slash(
        '/bias-rule {"text":"Wait","scope":"thinking","bias":0}', st_dup
    )
    dup_out = capsys.readouterr().out
    assert "removed scope 'thinking'" in dup_out
    assert "remains active" in dup_out
    assert [r.to_dict() for r in st_dup.bias_rules] == [
        {"text": "Wait", "bias": -1.5}
    ]

    # Explicit --text-bias, missing text_bias attr, and empty text_bias do not
    # fold profile text_bias into args.bias_rules.
    ns_exp = SimpleNamespace(
        bias_rules=['{"preset":"no_emoji","bias":0}'],
        text_bias='{"Hmm": -2.0}',
    )
    cli_mod._apply_sampling_to_args(
        ns_exp,
        {"bias_rules": ["no_emoji"], "text_bias": {"Wait": -1.5}},
        explicit={"bias_rules", "text_bias"},
    )
    assert ns_exp.bias_rules == []
    assert ns_exp.text_bias == '{"Hmm": -2.0}'

    ns_no_attr = SimpleNamespace(bias_rules=['{"text":"Wait","bias":0}'])
    cli_mod._apply_sampling_to_args(
        ns_no_attr,
        {"bias_rules": ["no_emoji"], "text_bias": {"Wait": -1.5}},
        explicit={"bias_rules"},
    )
    assert ns_no_attr.bias_rules == [{"preset": "no_emoji"}]

    ns_empty_tb = SimpleNamespace(
        bias_rules=['{"text":"Wait","bias":0}'], text_bias=None
    )
    cli_mod._apply_sampling_to_args(
        ns_empty_tb, {"text_bias": {}}, explicit={"bias_rules"}
    )
    assert ns_empty_tb.bias_rules == ['{"text":"Wait","bias":0}']
    assert ns_empty_tb.text_bias == {}

    # No-op clear with profile text_bias still reports text_bias in applied.
    ns_noop = SimpleNamespace(
        bias_rules=['{"text":"Other","bias":0}'], text_bias=None
    )
    applied_noop = cli_mod._apply_sampling_to_args(
        ns_noop, {"text_bias": {"Wait": -1.5}}, explicit={"bias_rules"}
    )
    assert "text_bias" in applied_noop
    assert ns_noop.bias_rules == [{"text": "Wait", "bias": -1.5}]
    assert ns_noop.text_bias is None

    # Mixed valid-clear + invalid JSON behaves identically in either order.
    for items in (
        ['{"text":"Wait","bias":0}', "{bad"],
        ["{bad", '{"text":"Wait","bias":0}'],
    ):
        ns_bad = SimpleNamespace(bias_rules=list(items), text_bias=None)
        cli_mod._apply_sampling_to_args(
            ns_bad, {"text_bias": {"Wait": -1.5}}, explicit={"bias_rules"}
        )
        assert ns_bad.bias_rules == list(items)


def test_negative_text_bias_byte_suffix_splits_boundaries_and_mtp(capsys):
    """Negative text rules block any split at the completing token, enforce
    word boundaries in both auto and exact modes (skipping case variants and
    whitespace stripping in exact mode), reset across special tokens, count
    overlaps once, preserve positive biases and loop damping tables, match MTP
    rollback, and report completion guards in preview."""
    from types import SimpleNamespace

    from gmlx.commands import tokenize as tok_mod
    from gmlx.gen.bias_rules import (
        ByteSuffixBiasProcessor,
        _byte_prefix_upper_bound,
        compile_text_rule,
        preview_bias_rule,
    )
    from gmlx.gen.thinking_budget import _compile_thinking_steering_tables

    assert _byte_prefix_upper_bound(b"\xff") is None
    assert _byte_prefix_upper_bound(b"\x01\xff") == b"\x02"

    vocab = {
        0: "<eos>",
        1: "\u2581Jupiter",
        2: "\u2581J",
        3: "J",
        4: "upiter",
        5: "up",
        6: "iter",
        7: "iter.",
        8: "iterate",
        9: "**",
        10: "**Jupiter**",
        11: "jupiter",
        12: "p",
        13: "art",
        14: "\u2581art",
        15: "a",
        16: "rt",
        17: "part",
        18: "par",
        19: "t",
        20: "icle",
        21: "my",
        22: "iter\u2581Jupiter",
        23: "\u2014",
        24: "\u00e9",
        25: "x\u2581Jupiter",
        26: "x",
        27: "Jupiter",
        28: "Wait",
        29: "Hmm",
        30: "\u2581Wait",
        31: "aa",
        32: "foo",
        33: "foo Jupiter",
        34: "article",
        35: "part art",
    }
    tok = _FakeTokenizer(vocab, special_ids={0}, eos_token_ids={0})
    t = {v: k for k, v in vocab.items()}
    V = len(vocab)

    def _run_logits(procs, seq, *, dtype=mx.float32, vocab_w=V):
        out = mx.zeros((1, vocab_w), dtype=dtype)
        arr = mx.array(seq, dtype=mx.int32)
        for p in procs:
            out = p(arr, out)
        return out[0]

    # Jupiter splits: " J" + "upiter", "J" + "upiter", "J" + "up" + "iter",
    # "**Jupiter**", "**" + "J" + "up" + "iter", em-dash + "J" + "upiter".
    jup_procs = make_bias_rule_processors(tok, text_bias={"Jupiter": -100.0})
    assert len(jup_procs) == 1 and isinstance(jup_procs[0], ByteSuffixBiasProcessor)

    v_start = _run_logits(jup_procs, [0])
    assert v_start[t["\u2581Jupiter"]].item() == pytest.approx(-100.0)
    assert v_start[t["**Jupiter**"]].item() == pytest.approx(-100.0)
    assert v_start[t["x\u2581Jupiter"]].item() == pytest.approx(-100.0)
    assert v_start[t["foo Jupiter"]].item() == pytest.approx(-100.0)
    assert v_start[t["Jupiter"]].item() == pytest.approx(-100.0)
    assert v_start[t["jupiter"]].item() == pytest.approx(-100.0)
    # "my" + "Jupiter" is not a word boundary in auto mode.
    assert _run_logits(jup_procs, [0, t["my"]])[t["Jupiter"]].item() == 0.0
    # " J" + "upiter" and "J" + "upiter" are both blocked.
    assert _run_logits(jup_procs, [0, t["\u2581J"]])[t["upiter"]].item() == pytest.approx(-100.0)
    assert _run_logits(jup_procs, [0, t["J"]])[t["upiter"]].item() == pytest.approx(-100.0)
    # "J" + "up" + "iter" (and "iter."), while "up" and "iterate" stay allowed.
    v_j = _run_logits(jup_procs, [0, t["J"]])
    assert v_j[t["up"]].item() == 0.0
    v_jup = _run_logits(jup_procs, [0, t["J"], t["up"]])
    assert v_jup[t["iter"]].item() == pytest.approx(-100.0)
    assert v_jup[t["iter."]].item() == pytest.approx(-100.0)
    assert v_jup[t["iterate"]].item() == 0.0
    # "**" + "J" + "up" + "iter" and em-dash + "J" + "upiter" are blocked.
    v_bold = _run_logits(jup_procs, [0, t["**"], t["J"], t["up"]])
    assert v_bold[t["iter"]].item() == pytest.approx(-100.0)
    v_dash = _run_logits(jup_procs, [0, t["\u2014"], t["J"]])
    assert v_dash[t["upiter"]].item() == pytest.approx(-100.0)
    # Overlap between static_ids ("iter Jupiter") and completion ("iter...") counts once.
    assert v_jup[t["iter\u2581Jupiter"]].item() == pytest.approx(-100.0)
    # Special token in the middle resets the match.
    assert _run_logits(jup_procs, [t["J"], t["up"], 0])[t["iter"]].item() == 0.0
    assert _run_logits(jup_procs, [t["J"], 0])[t["upiter"]].item() == 0.0
    # Narrow vocab and float16 remain safe (including BAN_BIAS clipping).
    v_narrow = _run_logits(jup_procs, [0, t["J"]], vocab_w=5)
    assert v_narrow[t["upiter"]].item() == pytest.approx(-100.0)
    ban_procs = make_bias_rule_processors(tok, text_bias={"Jupiter": BAN_BIAS})
    v_f16 = _run_logits(ban_procs, [0, t["J"]], dtype=mx.float16)
    assert v_f16.dtype == mx.float16
    assert mx.isfinite(v_f16[t["upiter"]]).item()
    assert v_f16[t["upiter"]].item() < -1000.0
    # clone() gets an independent cache dict.
    clone_p = jup_procs[0].clone()
    assert clone_p._cache == {} and clone_p._cache is not jup_procs[0]._cache

    # "part" and "article" survive a ban on "art", while " art", "art", and
    # "part art" (second match passes boundary) hit.
    art_procs = make_bias_rule_processors(tok, text_bias={"art": -50.0})
    v_art0 = _run_logits(art_procs, [0])
    assert v_art0[t["\u2581art"]].item() == pytest.approx(-50.0)
    assert v_art0[t["art"]].item() == pytest.approx(-50.0)
    assert v_art0[t["part"]].item() == 0.0
    assert v_art0[t["article"]].item() == 0.0
    assert v_art0[t["part art"]].item() == pytest.approx(-50.0)
    assert _run_logits(art_procs, [0, t["p"]])[t["art"]].item() == 0.0
    assert _run_logits(art_procs, [0, t["par"]])[t["t"]].item() == 0.0
    assert _run_logits(art_procs, [0, t["p"], t["a"]])[t["rt"]].item() == 0.0
    # Accented letter before "art" is a word character, not a boundary.
    assert _run_logits(art_procs, [0, t["\u00e9"]])[t["art"]].item() == 0.0
    # Self-overlapping non-word exact pattern "--" after "--" matches both
    # k=0 and k=1 prefixes on token "--" and must count once per token.
    vocab_sym = {0: "<eos>", 1: "--", 2: "-"}
    tok_sym = _FakeTokenizer(vocab_sym, special_ids={0}, eos_token_ids={0})
    sym_procs = make_bias_rule_processors(
        tok_sym, bias_rules=[{"text": "--", "bias": -10.0, "match": "exact"}]
    )
    assert sym_procs[0](mx.array([0, 1]), mx.zeros((1, 3)))[0, 1].item() == pytest.approx(-10.0)

    # exact mode skips case variants and keeps word boundaries.
    exact_procs = make_bias_rule_processors(
        tok,
        bias_rules=[{"text": "Jupiter", "bias": -40.0, "match": "exact"}],
    )
    v_ex_mid = _run_logits(exact_procs, [0, t["my"]])
    assert v_ex_mid[t["Jupiter"]].item() == 0.0
    v_ex = _run_logits(exact_procs, [0, t["**"]])
    assert v_ex[t["Jupiter"]].item() == pytest.approx(-40.0)
    assert v_ex[t["jupiter"]].item() == 0.0
    assert _run_logits(exact_procs, [0, t["J"], t["up"]])[t["iter"]].item() == pytest.approx(-40.0)
    assert _run_logits(exact_procs, [0, t["J"], t["up"]])[t["iterate"]].item() == 0.0

    # Unspaced scripts and Hangul act as word boundaries, fullwidth Latin stays
    # a word char, and Latin words survive "art" bans.
    cjk_vocab = {
        0: "<eos>",
        1: "\u4f5c\u4e3a",            # "as"
        2: "\u4eba\u5de5",            # "artificial"
        3: "\u667a\u80fd",            # "intelligence"
        4: "\uff21art",               # fullwidth A + "art"
        5: "AI",
        6: "\u5df4\u9ece",            # "Paris"
        7: "\u5728",                  # "in"
        8: "\u0e17\u0e35\u0e48",      # Thai "at"
        9: "\u0e1b\u0e32\u0e23\u0e35\u0e2a",  # Thai "Paris"
        10: "cart",
        11: "article",
        12: "art",
        13: "x\x00foo",               # token containing NUL separator
        14: "foo",
        15: "yfoo",
        16: "z\x00a",
        17: "\x00a",
        18: "\u314b",                 # Hangul Compatibility Jamo
    }
    tok_cjk = _FakeTokenizer(cjk_vocab, special_ids={0}, eos_token_ids={0})
    ct = {v: k for k, v in cjk_vocab.items()}
    Vc = len(cjk_vocab)
    # Chinese multi-token phrase caught after preceding CJK characters.
    ai_zh = make_bias_rule_processors(
        tok_cjk, text_bias={"\u4eba\u5de5\u667a\u80fd": -100.0}
    )
    assert ai_zh[0](mx.array([0, ct["\u4f5c\u4e3a"], ct["\u4eba\u5de5"]]), mx.zeros((1, Vc)))[0, ct["\u667a\u80fd"]].item() == pytest.approx(-100.0)
    # "AI" caught between CJK tokens.
    ai_en = make_bias_rule_processors(tok_cjk, text_bias={"AI": -100.0})
    assert ai_en[0](mx.array([0, ct["\u4eba\u5de5"], ct["\u667a\u80fd"]]), mx.zeros((1, Vc)))[0, ct["AI"]].item() == pytest.approx(-100.0)
    # Chinese and Thai "Paris" caught mid-sentence.
    paris_zh = make_bias_rule_processors(tok_cjk, text_bias={"\u5df4\u9ece": -100.0})
    assert paris_zh[0](mx.array([0, ct["\u5728"]]), mx.zeros((1, Vc)))[0, ct["\u5df4\u9ece"]].item() == pytest.approx(-100.0)
    paris_th = make_bias_rule_processors(
        tok_cjk, text_bias={"\u0e1b\u0e32\u0e23\u0e35\u0e2a": -100.0}
    )
    assert paris_th[0](mx.array([0, ct["\u0e17\u0e35\u0e48"]]), mx.zeros((1, Vc)))[0, ct["\u0e1b\u0e32\u0e23\u0e35\u0e2a"]].item() == pytest.approx(-100.0)
    # "cart", "article", and fullwidth "Aart" survive "art" ban. Hangul
    # Compatibility Jamo is a boundary.
    art_c = make_bias_rule_processors(tok_cjk, text_bias={"art": -50.0})
    zc = art_c[0](mx.array([0]), mx.zeros((1, Vc)))[0]
    assert zc[ct["art"]].item() == pytest.approx(-50.0)
    assert zc[ct["cart"]].item() == 0.0
    assert zc[ct["article"]].item() == 0.0
    assert zc[ct["\uff21art"]].item() == 0.0
    assert art_c[0](mx.array([0, ct["\u314b"]]), mx.zeros((1, Vc)))[0, ct["art"]].item() == pytest.approx(-50.0)
    # Haystack handles NUL bytes in tokens and rules (exact mode).
    nul_tok_p = make_bias_rule_processors(
        tok_cjk, bias_rules=[{"text": "foo", "bias": -20.0, "match": "exact"}]
    )
    zn = nul_tok_p[0](mx.array([0]), mx.zeros((1, Vc)))[0]
    assert zn[ct["x\x00foo"]].item() == pytest.approx(-20.0)
    assert zn[ct["yfoo"]].item() == 0.0
    nul_rule_p = make_bias_rule_processors(
        tok_cjk, bias_rules=[{"text": "\x00a", "bias": -20.0, "match": "exact"}]
    )
    zr = nul_rule_p[0](mx.array([0]), mx.zeros((1, Vc)))[0]
    assert zr[ct["z\x00a"]].item() == pytest.approx(-20.0)
    assert zr[ct["\x00a"]].item() == pytest.approx(-20.0)

    # Rule cache holds more than 512 entries without thrashing.
    from gmlx.gen.bias_rules import _compile_byte_suffix_rule, vocab_table

    tbl_cjk = vocab_table(tok_cjk)
    for i in range(600):
        _compile_byte_suffix_rule(tok_cjk, f"w{i}", match="exact", table=tbl_cjk)
    assert len(tbl_cjk._byte_rule_cache) >= 600

    # Positive bias stays canonical and does not boost "iter" or "iterate".
    pos_procs = make_bias_rule_processors(tok, text_bias={"Jupiter": 5.0})
    assert not any(isinstance(p, ByteSuffixBiasProcessor) for p in pos_procs)
    v_pos = _run_logits(pos_procs, [0, t["J"], t["up"]])
    assert v_pos[t["iter"]].item() == 0.0
    assert v_pos[t["iterate"]].item() == 0.0

    # Loop-damping tables still come from compile_text_rule and are unchanged.
    _b, _sb, _sep, _de, _ws, pivot_ids, _pp = _compile_thinking_steering_tables(
        tok, None
    )
    wait_static, _wait_phrases = compile_text_rule(tok, "Wait", -1.0)
    assert set(wait_static.keys()).issubset(set(pivot_ids))

    # Plain decode and MTP SpecRowProcessors rollback agree.
    prompt = [0, t["J"]]
    mtp_procs = make_bias_rule_processors(tok, text_bias={"Jupiter": -100.0})
    rows = SpecRowProcessors.from_processors(mtp_procs, prompt)
    assert rows is not None
    plan = rows.plan([t["up"]])
    assert plan is not None
    ver = rows.apply(mx.zeros((2, V)), plan)
    assert ver[0, t["upiter"]].item() == pytest.approx(-100.0)
    assert ver[0, t["iter"]].item() == 0.0
    assert ver[1, t["iter"]].item() == pytest.approx(-100.0)
    assert ver[1, t["iterate"]].item() == 0.0
    # Roll back rejected draft and commit "x" instead: "upiter" must clear.
    rows.commit([t["x"]])
    plan2 = rows.plan([])
    assert plan2 is not None
    ver2 = rows.apply(mx.zeros((1, V)), plan2)
    assert ver2[0, t["upiter"]].item() == 0.0

    # preview_bias_rule and gmlx tokenize report the completion guard.
    pv = preview_bias_rule(tok, {"text": "Jupiter", "bias": -100.0})
    assert pv.has_completion_guard is True
    assert pv.completion_prefixes > 0
    assert pv.phrase_sequences == ()
    assert any(tid == t["\u2581Jupiter"] for tid, _tx, _b in pv.static_tokens)
    ns_prev = SimpleNamespace(
        preview_rule=['{"text":"Jupiter","bias":-100}'],
        text_bias=None,
        limit=10,
        export_logit_bias=False,
        json=False,
    )
    assert tok_mod._cmd_preview(ns_prev, tok) == 0
    assert "completion_guard=" in capsys.readouterr().out
    ns_exp = SimpleNamespace(
        preview_rule=['{"text":"Jupiter","bias":-100}'],
        text_bias=None,
        limit=10,
        export_logit_bias=True,
        json=False,
    )
    assert tok_mod._cmd_preview(ns_exp, tok) == 0
    captured = capsys.readouterr()
    assert "multi-token phrase and split-completion guard omitted" in captured.err
    assert str(t["\u2581Jupiter"]) in captured.out

    # 1-byte auto rule reports boundary-only guard. JSON exposes guard fields.
    ns_one = SimpleNamespace(
        preview_rule=['{"text":"J","bias":-10}'],
        text_bias=None,
        limit=10,
        export_logit_bias=False,
        json=False,
    )
    assert tok_mod._cmd_preview(ns_one, tok) == 0
    assert "completion_guard=boundary-only" in capsys.readouterr().out
    ns_json = SimpleNamespace(
        preview_rule=['{"text":"Jupiter","bias":-100}'],
        text_bias=None,
        limit=10,
        export_logit_bias=False,
        json=True,
    )
    assert tok_mod._cmd_preview(ns_json, tok) == 0
    import json as _json

    payload = _json.loads(capsys.readouterr().out)
    assert payload[0]["has_completion_guard"] is True
    assert payload[0]["completion_prefixes"] > 0

