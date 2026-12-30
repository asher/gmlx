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
    # Plain ASCII tail: static emoji tokens banned, punctuation/math/special safe.
    logits = mx.zeros((1, V))
    for p in procs:
        logits = p(mx.array([3, 4]), logits)
    vals = logits.reshape(-1).tolist()
    for banned in (7, 8, 9, 10):
        assert vals[banned] <= BAN_BIAS / 2
    for safe in (0, 1, 2, 3, 4, 11, 12, 14, 15, 16, 17, 18, 20, 22):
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

    # After 0xE2 0x80 (tokens 18, 20): 0x8D (21, ZWJ) blocked, 0x94 (22, em-dash) safe!
    logits_e280 = mx.zeros((1, V))
    for p in procs:
        logits_e280 = p(mx.array([3, 18, 20]), logits_e280)
    vals_e280 = logits_e280.reshape(-1).tolist()
    assert vals_e280[21] <= BAN_BIAS / 2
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

    # no_cjk bans CJK + Kana + 0xE4 byte tokens, leaves emoji/accented Latin/ASCII alone.
    cjk_procs = make_bias_rule_processors(tok, bias_rules=["no_cjk"])
    logits_cjk = mx.zeros((1, V))
    for p in cjk_procs:
        logits_cjk = p(mx.array([3]), logits_cjk)
    vc = logits_cjk.reshape(-1).tolist()
    assert vc[12] <= BAN_BIAS / 2
    assert vc[13] <= BAN_BIAS / 2
    assert vc[26] <= BAN_BIAS / 2  # raw 0xE4 is strictly CJK range
    assert vc[3] == 0.0
    assert vc[14] == 0.0  # accented Latin preserved
    assert vc[7] == 0.0   # emoji preserved


def test_text_bias_word_expansion_and_phrase_trie_no_collateral():
    tok = _spm_vocab_tokenizer()
    V = len(tok)
    procs = make_bias_rule_processors(
        tok, text_bias={"Wait": -2.5, "As an AI": -50.0}
    )

    # Plain context: "Wait" variants (28, 29, 30, 31) penalized; "awaiting" (32),
    # "As" (33), " an" (34), and " AI" (35) untouched!
    logits = mx.zeros((1, V))
    for p in procs:
        logits = p(mx.array([3, 4]), logits)
    vals = logits.reshape(-1).tolist()
    for tid in (28, 29, 30, 31):
        assert vals[tid] == pytest.approx(-2.5)
    assert vals[32] == 0.0  # "awaiting" NOT poisoned
    assert vals[33] == 0.0  # "As" NOT poisoned
    assert vals[34] == 0.0  # " an" NOT poisoned
    assert vals[35] == 0.0  # " AI" NOT poisoned out of context

    # After ["As", " an"] (33, 34): " AI" (35) gets -50.0!
    logits_phrase = mx.zeros((1, V))
    for p in procs:
        logits_phrase = p(mx.array([3, 33, 34]), logits_phrase)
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

    # Step 1 (still inside thinking after token 4): same.
    out1 = mx.zeros((1, V))
    for p in procs:
        out1 = p(mx.array(prompt + [4]), out1)
    assert out1.reshape(-1).tolist()[28] == pytest.approx(-3.0)
    assert out1.reshape(-1).tolist()[7] == 0.0

    # Step 2 (after </think>, token 2 -> in answer): Wait restored, emoji banned!
    out2 = mx.zeros((1, V))
    for p in procs:
        out2 = p(mx.array(prompt + [4, 2]), out2)
    assert out2.reshape(-1).tolist()[28] == 0.0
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
    assert ver[0, 28].item() == pytest.approx(-3.0)
    assert ver[0, 7].item() == 0.0
    assert ver[1, 28].item() == 0.0
    assert ver[1, 7].item() <= BAN_BIAS / 2
    assert ver[2, 28].item() == 0.0
    assert ver[2, 7].item() <= BAN_BIAS / 2

    # Reject draft 2 (</think>) and commit 5 (still inside thinking!): must roll back cleanly!
    rows.commit([5])
    plan2 = rows.plan([])
    assert plan2 is not None
    ver2 = rows.apply(mx.zeros((1, V)), plan2)
    assert ver2[0, 28].item() == pytest.approx(-3.0)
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
        2: _bl(b"\x80\x8d"),   # merged 2-byte ZWJ tail
        3: _bl(b"\x80\x94"),   # merged 2-byte em-dash tail (must stay allowed!)
        4: _bl(b"\xef"),
        5: _bl(b"\xb8\x8f"),   # merged 2-byte VS16 tail
        6: _bl(b"\xe3"),
        7: _bl(b"\xb8"),       # U+3E00 middle byte (CJK Ext A)
        8: _bl(b"\xbf\x80"),   # U+FFC0 tail (CJK halfwidth)
        9: _bl(b"\xbf\xbd"),   # U+FFFD tail (replacement char, must stay allowed!)
        10: _bl(b"\x20"),
        11: _bl(b"\x0a"),
        12: _bl(b"\x09"),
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

