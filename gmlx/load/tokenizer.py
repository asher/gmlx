"""Build a `PreTrainedTokenizerFast` from GGUF tokenizer metadata.

`load_tokenizer_from_gguf(meta, arch)` returns a fully functional fast
tokenizer (BPE) wrapped in `PreTrainedTokenizerFast`, with chat template,
special tokens, and `add_bos_token` honored - the equivalent of running
`AutoTokenizer.from_pretrained(<hf_source>)` but sourced entirely from
GGUF KV metadata.

Two construction paths, both BPE (verified empirically against the HF
tokenizer.json for each family - the design doc's Unigram-for-gemma4
prescription was wrong; gemma-4 also exports BPE with byte_fallback):

  - SPM-style BPE      (gemma4, gemma3; Llama-2/Mistral/Vicuna):
      Replace " " -> ▁ in the normalizer; pre-tokenize by splitting on " "
      (merged_with_previous); decoder reverses ▁ -> " " and applies byte
      fallback. byte_fallback=True in the BPE model. Two sub-cases:
        * explicit merges (gemma) - used as-is.
        * mergeless scored vocab (classic SentencePiece, e.g. Llama-2) -
          merges are reconstructed from `tokenizer.ggml.scores` and a dummy
          ▁ prefix is prepended (sentencepiece add_dummy_prefix), matching
          HF's LlamaTokenizerFast bit-for-bit.

  - ByteLevel BPE      (qwen35, qwen3, llama3, gpt2):
      NFC normalizer where PRE_TOKENIZERS says so; pre-tokenize via the
      regex split it gives the GGUF's pre name + ByteLevel; ByteLevel decoder +
      post-processor. byte_fallback=False.

No transformers monkey-patching, no vendored converters. Built directly
from `tokenizers` primitives.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass

import numpy as np


from tokenizers import (
    AddedToken,
    Regex,
    Tokenizer,
    decoders,
    models,
    normalizers,
    pre_tokenizers,
    processors,
)
from transformers import PreTrainedTokenizerFast

from . import gguf_meta as _gguf_meta
from . import loadlog

# The dual-mode GGUF KV readers (decoded KV dict or gguf-py GGUFReader) live
# in gguf_meta; aliased to keep the vocab-builder call sites short.
from .gguf_meta import (
    read_bool as _read_bool,
    read_float_array as _read_float_array,
    read_int as _read_int,
    read_int_array as _read_int_array,
    read_str_array as _read_str_array,
    read_string as _read_string,
)

_log = logging.getLogger(__name__)


# Word-split regexes for byte-level BPE, keyed below by the GGUF
# `tokenizer.ggml.pre` name. Each is llama.cpp's regex for that name, in the
# tokenizer.json spelling where llama.cpp keeps one in a comment: case
# classes as \p{Lu}..., contractions as (?i:...). A tuple of regexes is
# applied in sequence, as llama.cpp does.


def _bytelevel_pattern(digit_clause: str) -> str:
    """The GPT-4 style split with a family's digit clause."""
    return (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
        r"[^\r\n\p{L}\p{N}]?\p{L}+|"
        f"{digit_clause}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|"
        r"\s*[\r\n]+|"
        r"\s+(?!\S)|"
        r"\s+"
    )


# Every digit alone (llama.cpp QWEN2). The fallback for unknown names.
QWEN2_PATTERN = _bytelevel_pattern(r"\p{N}")
# Digit runs of up to three (llama.cpp LLAMA3, DBRX, SMAUG, CHATGLM4).
LLAMA3_PATTERN = _bytelevel_pattern(r"\p{N}{1,3}")

# Qwen 3.5: combining marks stay inside letter runs and out of the
# punctuation clause.
QWEN35_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
    r"[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|"
    r"\p{N}|"
    r" ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|"
    r"\s*[\r\n]+|"
    r"\s+(?!\S)|"
    r"\s+"
)

# The GPT-2 regex, verbatim. It has no trailing \s+ clause: whitespace that
# no clause takes becomes its own piece.
GPT2_PATTERN = (
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)"
)
# SmolLM, StarCoder and their siblings: digits split first, then GPT-2.
_SMOLLM_PATTERNS = (r"\p{N}", GPT2_PATTERN)

# o200k (GPT-4o) word-split pattern, verbatim from the upstream
# tokenizer.json. Contraction suffixes attach to the word clauses, letter
# runs split on case transitions, and digits group up to 3.
O200K_PATTERN = (
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n/]*|"
    r"\s*[\r\n]+|"
    r"\s+(?!\S)|"
    r"\s+"
)


def _tekken_pattern(digit_clause: str) -> str:
    """Tekken: the o200k split without contraction suffixes."""
    return (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*"
        r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+"
        r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
        f"{digit_clause}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n/]*|"
        r"\s*[\r\n]+|"
        r"\s+(?!\S)|"
        r"\s+"
    )


TEKKEN_PATTERN = _tekken_pattern(r"\p{N}")
# Digit groups of three counted from the right.
TEKKEN_NUM3_PATTERN = _tekken_pattern(
    r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}")

# Kimi K2/K3 word-split, verbatim from tokenization_kimi.py (llama.cpp ports
# the same pattern as the hand-coded unicode_regex_split_custom_kimi_k2).
# o200k-shaped, plus: Han runs are isolated as their own pieces and excluded
# from the letter clauses via `&&[^\p{Han}]` class intersection - supported by
# the tokenizers engine (Oniguruma) and verified piecewise against a
# regex-module V1 reference on mixed Han/Latin/marks/digit corpora.
KIMI_K2_PATTERN = (
    r"[\p{Han}]+|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|"
    r"\s*[\r\n]+|"
    r"\s+(?!\S)|"
    r"\s+"
)

# K2 Horizon word-split, from the HF tokenizer.json (llama.cpp's
# LLAMA_VOCAB_PRE_TYPE_K2_HORIZON spells the same regex with explicit-case
# contractions). The llama3 split, with marks, ZWNJ and ZWJ inside letter runs.
# The HF tokenizer normalizes NFC, so this pre keeps the NFC step.
K2_HORIZON_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
    r"[^\r\n\p{L}\p{N}]?(?:\p{L}|\p{M}|\x{200C}|\x{200D})+|"
    r"\p{N}{1,3}|"
    r" ?[^\s\p{L}\p{N}]+[\r\n]*|"
    r"\s*[\r\n]+|"
    r"\s+(?!\S)|"
    r"\s+"
)

# DeepSeek-V3 family word-split: three regexes in sequence, verbatim from
# llama.cpp's DEEPSEEK3_LLM group. The second regex is the CJK run clause
# (kanji U+4E00-9FA5 + hiragana U+3040-309F + katakana U+30A0-30FF), spelled
# with \u escapes to keep this file ASCII.
_DEEPSEEK3_PATTERNS = (
    r"\p{N}{1,3}",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    r"""[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+"""
    r"""|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+"""
    r"""| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+""",
)

# Flint word-split, verbatim from the HF tokenizer.json (llama.cpp's
# LLAMA_VOCAB_PRE_TYPE_FLINT spells the same regexes with explicit-case
# contractions). Three regexes in sequence, like deepseek-v3: digit runs of
# up to 3, the CJK run clause, then an o200k-shaped split whose punctuation
# clause is \p{P}\p{S}. The HF tokenizer has no normalizer.
_FLINT_PATTERNS = (
    r"\p{N}{1,3}",
    "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+"
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    r" ?[\p{P}\p{S}]+[\r\n]*|"
    r"\s*[\r\n]+|"
    r"\s+(?!\S)|"
    r"\s+",
)


@dataclass(frozen=True)
class PreTokenizer:
    """How llama.cpp splits and merges for one `tokenizer.ggml.pre` name.

    ``ignore_merges`` emits a pre-token that is a whole vocab entry as one
    id, without running the merges. ``add_bos`` is the default for
    `tokenizer.ggml.add_bos_token` when the GGUF lacks the key; None keeps
    the key's own default. ``nfc`` applies NFC before the split. llama.cpp
    never normalizes; set it only where the reference tokenizer.json
    declares NFC, so those names match Hugging Face.
    """
    patterns: tuple[str, ...]
    ignore_merges: bool = False
    add_bos: bool | None = None
    nfc: bool = False


def _entry(pattern, *, ignore_merges=False, add_bos=None,
           nfc=False) -> PreTokenizer:
    patterns = pattern if isinstance(pattern, tuple) else (pattern,)
    return PreTokenizer(patterns, ignore_merges, add_bos, nfc)


def _group(names: str, entry: PreTokenizer) -> dict[str, PreTokenizer]:
    return dict.fromkeys(names.split(), entry)


# `tokenizer.ggml.pre` name -> split regexes and flags, from the BPE load
# block of llama.cpp's src/llama-vocab.cpp. tests/load/data/llama_cpp_pre.json
# holds a snapshot of that table, and a test keeps the two in step. Line
# numbers below are at the snapshot's commit. qwen3, qwen35moe and hyv4 are
# names llama.cpp does not list; gmlx keeps them for GGUFs already written
# with them. nfc is set per name: the Qwen tokenizer.json files and
# K2-Horizon's declare NFC.
PRE_TOKENIZERS: dict[str, PreTokenizer] = {
    **_group("qwen2 qwen3 deepseek-r1-qwen", _entry(QWEN2_PATTERN, nfc=True)),
    **_group("f2llmv2 kormo megrez grok-2 hunyuan solar-open stablelm2",
             _entry(QWEN2_PATTERN)),
    **_group("qwen35 qwen35moe", _entry(QWEN35_PATTERN, nfc=True)),
    # llama-vocab.cpp:2585-2590: the qwen35 split over a tiktoken vocab.
    "qwen4": _entry(QWEN35_PATTERN, ignore_merges=True),
    # llama-vocab.cpp:2481-2496 sets ignore_merges and add_bos.
    **_group("llama-bpe llama3 llama-v3 falcon3 falcon-h1 midm-2.0 "
             "jina-v5-nano lfm2",
             _entry(LLAMA3_PATTERN, ignore_merges=True, add_bos=True)),
    **_group("dbrx smaug-bpe chatglm-bpe", _entry(LLAMA3_PATTERN)),
    # llama-vocab.cpp:2608-2615.
    **_group("glm4 glm5", _entry(LLAMA3_PATTERN, ignore_merges=True)),
    **_group("gpt-2 olmo mpt jais trillion granite-docling phi-2 exaone4 "
             "gigachat a.x-4.0 mellum modern-bert roberta-bpe jina-de "
             "jina-es jina-v1-en jina-v2-code jina-v2-de jina-v2-es",
             _entry(GPT2_PATTERN)),
    **_group("smollm starcoder codeshell command-r exaone refact "
             "minerva-7b mellum2", _entry(_SMOLLM_PATTERNS)),
    # llama-vocab.cpp:2622-2634 sets ignore_merges and add_bos.
    **_group("tekken pixtral",
             _entry(TEKKEN_PATTERN, ignore_merges=True, add_bos=True)),
    "tekken-num3": _entry(TEKKEN_NUM3_PATTERN, ignore_merges=True,
                          add_bos=True),
    # llama-vocab.cpp:2677-2693 (inkling2: GPT4O, ignore_merges, no BOS).
    **_group("gpt-4o llama4 kanana2 talkie minimax-m2",
             _entry(O200K_PATTERN)),
    "inkling2": _entry(O200K_PATTERN, ignore_merges=True),
    **_group("deepseek-v3 joyai-llm hunyuan-dense hy_v4 hyv4",
             _entry(_DEEPSEEK3_PATTERNS)),
    "kimi-k2": _entry(KIMI_K2_PATTERN),
    "k2-horizon": _entry(K2_HORIZON_PATTERN, nfc=True),
    "flint": _entry(_FLINT_PATTERNS),
}
_FALLBACK = _entry(QWEN2_PATTERN)


def pre_tokenizer(pre_id: str) -> PreTokenizer:
    """The table entry for ``pre_id``, or the qwen2 split for a name the
    table does not list."""
    return PRE_TOKENIZERS.get(pre_id, _FALLBACK)


def _bytelevel_split_patterns(pre_id: str) -> tuple[str, ...]:
    return pre_tokenizer(pre_id).patterns


# Public entry point

# gemma-4 multimodal marker roles. The boundary + soft-token placeholder tokens
# live in the GGUF vocab as CONTROL (type-3) entries, but nothing in the GGUF
# labels their *role* - that is an arch convention, ported from llama.cpp's mtmd
# (tools/mtmd/mtmd.cpp gemma4v: img_beg "<|image>", img_end "<image|>") and the
# matching HF processor. mlx-vlm's Gemma4Processor reads these off the tokenizer
# via getattr, so attaching them here keeps the VLM processor fully GGUF-derived
# (no HF download). Maps tokenizer attribute -> literal token string.
_GEMMA4_MM_TOKEN_ROLES = {
    "boi_token":   "<|image>",
    "image_token": "<|image|>",
    "eoi_token":   "<image|>",
    "boa_token":   "<|audio>",
    "audio_token": "<|audio|>",
    "eoa_token":   "<audio|>",
}


def _attach_vlm_token_attrs(fast, tokens: list[str]) -> None:
    """Attach gemma-4 multimodal marker attributes to a GGUF-built tokenizer.

    No-op unless the gemma-4 image-marker triple (<|image>, <|image|>, <image|>)
    is present in the vocab, so text-only / non-gemma-4 tokenizers are untouched
    and the text path stays byte-identical (these attributes don't affect
    encode/decode). Sets the marker strings + the soft-token *ids* the model's
    masked_scatter keys on (image_token_id / audio_token_id)."""
    if not all(t in tokens for t in ("<|image>", "<|image|>", "<image|>")):
        return
    id_of = {t: i for i, t in enumerate(tokens)}
    for attr, tstr in _GEMMA4_MM_TOKEN_ROLES.items():
        if tstr in id_of:
            setattr(fast, attr, tstr)
    fast.image_token_id = id_of.get("<|image|>")
    if "<|audio|>" in id_of:
        fast.audio_token_id = id_of["<|audio|>"]


def _unbuildable_normal_tokens(
    meta, arch: str, tokens: list[str], token_types: list[int] | None,
    raw_merges: list[str] | None,
) -> list[str]:
    """Sentinel tokens that a ds4-converted header leaves typed NORMAL.

    ds4 types a token CONTROL only when the source ``added_tokens`` marks it
    special, so the rest of the sentinel block (<|User|>, <|Assistant|>, the
    fim and tool markers) stays NORMAL and its text splits into ordinary BPE
    pieces. Recover them from the vocabulary: a multi-symbol token that no
    merge builds is unreachable, so BPE can never emit it and registering it
    as atomic changes no other tokenization.

    Gated on ds4's JSON config blob, which llama.cpp does not write, because
    an unreachable NORMAL token elsewhere can be intended dead vocab.
    """
    if token_types is None or not raw_merges:
        return []
    if _read_string(meta, f"{arch}.config") is None:
        return []
    built = {a + b for a, b in _parse_merges(raw_merges)}
    out = [t for t, ty in zip(tokens, token_types)
           if ty == 1 and len(t) > 1 and t not in built]
    if out:
        loadlog.verbose_print(
            f"[tokenizer] {len(out)} unreachable NORMAL token(s) made atomic "
            f"({', '.join(out[:3])} ...)")
    return out


def load_tokenizer_from_gguf(
    meta, arch: str, *, chat_template_override: str | None = None,
) -> PreTrainedTokenizerFast:
    """Build a HF fast tokenizer from GGUF tokenizer metadata.

    ``chat_template_override`` (inline Jinja string) replaces whatever chat
    template the GGUF metadata carries. It is applied to the fast tokenizer
    *before* turn-end-EOS inference, so multi-EOS detection runs against the
    override (bolting it on afterwards would mis-detect EOS ids). Use it for
    GGUFs with broken/missing templates, the Mistral/Tekken tokenizer gotchas,
    or to force thinking vs non-thinking templates.
    """
    tokens = _read_str_array(meta, "tokenizer.ggml.tokens")
    if tokens is None:
        raise ValueError("GGUF missing tokenizer.ggml.tokens")
    raw_merges = _read_str_array(meta, "tokenizer.ggml.merges")
    scores = _read_float_array(meta, "tokenizer.ggml.scores")
    token_types = _read_int_array(meta, "tokenizer.ggml.token_type")
    if token_types is not None and len(token_types) != len(tokens):
        loadlog.verbose_print(
            f"[tokenizer] token_type length {len(token_types)} != vocab "
            f"{len(tokens)}; ignoring the overhang")

    model_id = _read_string(meta, "tokenizer.ggml.model") or ""
    pre_id = _read_string(meta, "tokenizer.ggml.pre") or ""

    def _special_id(key: str) -> int | None:
        # Out-of-range values (the -1 "unset" sentinel, uint32 wraparound, or
        # HF's pad == vocab_size convention) mean "no such special token";
        # indexing them would silently alias an arbitrary vocab entry.
        tid = _read_int(meta, f"tokenizer.ggml.{key}")
        if tid is None or 0 <= tid < len(tokens):
            return tid
        loadlog.verbose_print(
            f"[tokenizer] ignoring out-of-range {key}={tid} "
            f"(vocab {len(tokens)})")
        return None

    bos_id = _special_id("bos_token_id")
    eos_id = _special_id("eos_token_id")
    pad_id = _special_id("padding_token_id")
    unk_id = _special_id("unknown_token_id")
    # add_bos_token mirrors llama.cpp's raw-prompt convention (auto-prepend
    # BOS), which the real AutoTokenizer for SPM instruct models - gemma,
    # Llama-2 - also does. Honored via a BOS post-processor below, not the
    # PreTrainedTokenizerFast.add_bos_token flag (vestigial for fast
    # tokenizers; behavior comes from the post-processor). The chat path stays
    # single-BOS because the only encode sites (generate/serve) pass
    # add_special_tokens=False whenever the prompt already starts with the BOS
    # string the chat template injected.
    add_bos = _read_bool(meta, "tokenizer.ggml.add_bos_token")
    add_eos = _read_bool(meta, "tokenizer.ggml.add_eos_token")

    chat_template = _read_string(meta, "tokenizer.chat_template")
    if chat_template_override is not None:
        chat_template = chat_template_override

    style = _classify(model_id, pre_id,
                      has_merges=bool(raw_merges), has_scores=bool(scores))
    if style == "bytelevel":
        tok = _build_bytelevel_bpe(tokens, raw_merges, pre_id=pre_id)
        if pre_id not in PRE_TOKENIZERS:
            loadlog.warn(
                f"[tokenizer] unknown pre-tokenizer {pre_id!r}: splitting "
                "words with the generic pattern, so token ids can differ "
                "from llama.cpp")
        if add_bos is None:
            # As in llama.cpp, the pre name sets the default and a present
            # key wins.
            add_bos = pre_tokenizer(pre_id).add_bos
    elif style == "spm":
        unk_str = tokens[unk_id] if unk_id is not None else None
        if raw_merges:
            # Explicit merges (gemma4/gemma3): byte-level pre-tokenizing SPM BPE.
            tok = _build_spm_bpe(tokens, _parse_merges(raw_merges),
                                 unk_str=unk_str)
        else:
            # Mergeless scored vocab (classic SentencePiece): reconstruct merges
            # from scores. Whether to prepend the dummy ▁ prefix is the
            # sentencepiece add_dummy_prefix flag - `tokenizer.ggml.add_space_prefix`
            # when present (gemma sets it False), else its sentencepiece default
            # True (Llama-2/Mistral/Vicuna leave it unset).
            if scores is None:
                raise ValueError(
                    "GGUF SPM tokenizer has neither merges nor scores")
            asp = _read_bool(meta, "tokenizer.ggml.add_space_prefix")
            add_prefix = True if asp is None else asp
            tok = _build_spm_bpe(tokens, _derive_spm_merges(tokens, scores),
                                 unk_str=unk_str, add_prefix_space=add_prefix)
    else:
        raise NotImplementedError(
            f"cannot synthesize a tokenizer from this GGUF's metadata "
            f"(arch={arch!r} model={model_id!r} pre={pre_id!r}) - pass "
            f"--hf-source <the checkpoint's HF repo id> to load the "
            f"tokenizer from Hugging Face instead")

    # Special tokens: registered as AddedToken so the fast tokenizer treats
    # them as atomic during encode and emits them verbatim during decode.
    bos_str = tokens[bos_id] if bos_id is not None else None
    eos_str = tokens[eos_id] if eos_id is not None else None
    pad_str = tokens[pad_id] if pad_id is not None else None

    special_tokens: list[str] = []
    seen: set[str] = set()
    for t in (bos_str, eos_str, pad_str):
        if t is not None and t not in seen:
            special_tokens.append(t)
            seen.add(t)
    # GGUF type=3 = control tokens. Add them as specials so they round-trip
    # through encode/decode without splitting.
    user_defined: list[str] = []
    if token_types is not None:
        for tstr, ttype in zip(tokens, token_types):
            if ttype == 3 and tstr not in seen:
                special_tokens.append(tstr)
                seen.add(tstr)
            # GGUF type=4 = USER_DEFINED (e.g. <think>, </think>, <tool_call>).
            # These are already in the BPE vocab, but unless registered as added
            # tokens the pre-tokenizer lets BPE split the chat template's literal
            # "<think>" into ["<th","ink",">"] - a malformed thinking/tool-call
            # marker that drives the model into degenerate output. Register them
            # as atomic but non-special added tokens (matching HF's special=false
            # for these), so they encode to their single vocab id yet stay
            # visible on decode.
            elif ttype == 4 and tstr not in seen:
                user_defined.append(tstr)
                seen.add(tstr)
    for tstr in _unbuildable_normal_tokens(meta, arch, tokens, token_types,
                                           raw_merges):
        if tstr not in seen:
            user_defined.append(tstr)
            seen.add(tstr)
    if special_tokens:
        tok.add_special_tokens([AddedToken(s, normalized=False, special=True)
                                for s in special_tokens])
    if user_defined:
        tok.add_tokens([AddedToken(s, normalized=False, special=False)
                        for s in user_defined])

    # Honor add_bos_token / add_eos_token: a post-processor wraps the sequence
    # with BOS/EOS when encode() is called with the default
    # add_special_tokens=True (raw-completion parity with llama.cpp). Composed
    # onto any existing post-processor (ByteLevel) rather than replacing it.
    # encode(..., add_special_tokens=False) - used by every internal chat-path
    # encode site - bypasses it, so a chat template that already carries a
    # literal BOS/EOS never doubles up.
    wrap_bos = add_bos and bos_str is not None and bos_id is not None
    wrap_eos = add_eos and eos_str is not None and eos_id is not None
    if wrap_bos or wrap_eos:
        specials = []
        if wrap_bos:
            specials.append((bos_str, bos_id))
        if wrap_eos:
            specials.append((eos_str, eos_id))
        head = [bos_str] if wrap_bos else []
        tail = [eos_str] if wrap_eos else []
        wrap_proc = processors.TemplateProcessing(
            single=" ".join(head + ["$A"] + tail),
            pair=" ".join(head + ["$A"] + tail + ["$B"] + tail),
            special_tokens=specials,
        )
        existing = tok.post_processor
        tok.post_processor = (
            processors.Sequence([existing, wrap_proc])
            if existing is not None else wrap_proc)

    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token=bos_str,
        eos_token=eos_str,
        pad_token=pad_str,
        unk_token=tokens[unk_id] if unk_id is not None else None,
        chat_template=chat_template,
    )

    _self_test_roundtrip(fast)

    fast._gguf_add_bos_token = bool(add_bos)
    fast._gguf_add_eos_token = bool(add_eos)
    # Non-underscore name so it proxies through mlx-lm's TokenizerWrapper to the
    # generate sites (the wrapper routes _-prefixed attrs back to itself).
    fast.gguf_suppress_tokens = _read_int_array(
        meta, "tokenizer.ggml.suppress_tokens") or []
    fast.gguf_named_templates = _named_templates(meta)
    fast.gguf_decision = _decision_meta(meta, arch)
    # A d1 prompt breaks these texts where user text spells them.
    fast.gguf_control_texts = (
        [t for t, ty in zip(tokens, token_types) if ty == 3]
        if fast.gguf_decision and token_types is not None else [])
    _attach_vlm_token_attrs(fast, tokens)

    template_eos = _infer_turn_end_eos(fast, eos_id, tokens, token_types)
    meta_eos = _metadata_stop_ids(meta, len(tokens))
    name_eos = (_named_eog_ids(tokens, token_types)
                + _pre_eog_ids(pre_id, tokens))
    all_eos = _drop_text_close_eog(_drop_message_end_eog(_dedup_ids(
        ([eos_id] if eos_id is not None else [])
        + template_eos + meta_eos + name_eos), tokens), tokens)
    fast._gguf_eos_token_ids = all_eos

    extra_eos = [tid for tid in all_eos if tid != eos_id]
    eos_str = f"eos={eos_id}"
    if extra_eos:
        extra_strs = [f"{tid}={tokens[tid]!r}" if 0 <= tid < len(tokens)
                      else str(tid) for tid in extra_eos]
        eos_str += f" extra_eos=[{', '.join(extra_strs)}]"

    loadlog.verbose_print(
        f"[tokenizer] built from GGUF: vocab={len(tokens)} "
        f"style={style} model={model_id!r} pre={pre_id!r} "
        f"bos={bos_id}{'+auto' if add_bos else ''} {eos_str} "
        f"chat_template={'yes' if chat_template else 'no'}"
        + (f" ({len(chat_template)} chars)" if chat_template else ""))
    return fast


def _meta_keys(meta) -> list[str]:
    return list(meta.fields) if _gguf_meta.is_reader(meta) else list(meta)


def _named_templates(meta) -> dict[str, str]:
    """The extra chat templates (``tokenizer.chat_template.<name>``) by name."""
    head = "tokenizer.chat_template."
    out = {}
    for key in _meta_keys(meta):
        if key.startswith(head) and len(key) > len(head):
            text = _read_string(meta, key)
            if text:
                out[key[len(head):]] = text
    return out


def _decision_meta(meta, arch: str) -> dict | None:
    """``<arch>.decision.*``: the decision type, and the temperatures and
    score biases the decision readout applies, as llama.cpp reads them.
    None when the GGUF names no decision type."""
    prefix = f"{arch}.decision."
    kind = _read_string(meta, prefix + "type")
    if not kind:
        return None
    temps: dict[str, float] = {}
    bias: dict[int, list[float]] = {}
    for key in _meta_keys(meta):
        if key.startswith(prefix + "temperature."):
            t = _gguf_meta.read_float(meta, key)
            if t is None or not t > 0:
                loadlog.verbose_print(f"[tokenizer] ignored {key}: not positive")
                continue
            temps[key[len(prefix + "temperature."):]] = t
        elif key.startswith(prefix + "score_bias."):
            parts = key[len(prefix + "score_bias."):].split(".")
            try:
                n, level = int(parts[0]), int(parts[1])
                ok = len(parts) == 2 and 2 <= n <= 255 and 0 <= level < n
            except (ValueError, IndexError):
                ok = False
            if not ok:
                loadlog.verbose_print(f"[tokenizer] ignored {key}")
                continue
            bias.setdefault(n, [0.0] * n)[level] = float(
                _gguf_meta.read_float(meta, key) or 0.0)
    return {"type": kind, "temperature": temps, "score_bias": bias}


# Style classification

def _classify(model_id: str, pre_id: str, *,
              has_merges: bool, has_scores: bool) -> str:
    """Pick a construction style from GGUF tokenizer.ggml.{model,pre}.

    GGUF's `model` field is unreliable across families (gemma4 advertises
    "gemma4" but the on-disk HF tokenizer is BPE; "gpt2" is a generic BPE
    marker shared by many byte-level BPEs). Combine with `pre` and the presence
    of merges/scores to pick the right path.
    """
    # ByteLevel BPE conversions always ship a merge list.
    if has_merges and (pre_id in PRE_TOKENIZERS or model_id == "gpt2"):
        return "bytelevel"
    if has_merges:
        # SPM-style BPE with explicit merges (gemma4/gemma3), or any other
        # merge-bearing BPE we treat as SPM by default - ByteLevel mis-decoding
        # is loud (mojibake), so this default is safer than guessing ByteLevel.
        return "spm"
    if has_scores:
        # Mergeless but scored = classic SentencePiece (Llama-2/Mistral/Vicuna);
        # merges are reconstructed from scores at build time.
        return "spm"
    # Mergeless and scoreless -> Unigram, which we have no target for.
    return "unsupported"


# ByteLevel BPE (qwen35, qwen3, llama3, gpt2)

def _parse_merges(raw_merges: list[str]) -> list[tuple[str, str]]:
    """Split each merge string at its first ASCII space.

    GGUF stores merges as "<token1> <token2>" (a single literal space
    separator). HF tokenizer expects a list of (token1, token2) tuples.
    Tokens themselves never contain literal ASCII space - gemma4 uses ▁,
    qwen35 uses Ġ - so first-space split is unambiguous.
    """
    out: list[tuple[str, str]] = []
    for m in raw_merges:
        sep = m.find(" ")
        if sep < 0:
            raise ValueError(f"malformed merge (no space): {m!r}")
        out.append((m[:sep], m[sep + 1:]))
    return out


def _build_bytelevel_bpe(tokens: list[str], raw_merges: list[str],
                         pre_id: str = "") -> Tokenizer:
    vocab = {tok: i for i, tok in enumerate(tokens)}
    # llama.cpp stores CONTROL/special token text raw (decoded), while the BPE
    # merges stay in byte-level space, so a merge whose product is a control
    # token references a spelling the vocab doesn't carry - MiniMax-M3's unk
    # is the raw U+FFFD bytes, whose byte-level spelling "ï¿½" appears in 5
    # merges. HF BPE hard-fails init on such merges ("out of vocabulary");
    # llama.cpp keeps them in bpe_ranks but the merged text can never resolve
    # to a token id, so dropping them reproduces its effective behavior.
    # (Aliasing the byte-level spelling to the same id is not an option: the
    # duplicate-id vocab key doesn't survive the tokenizer's JSON round-trip
    # inside PreTrainedTokenizerFast's deepcopy.)
    parsed = _parse_merges(raw_merges)
    merges = [(a, b) for a, b in parsed
              if a in vocab and b in vocab and (a + b) in vocab]
    if len(merges) != len(parsed):
        loadlog.verbose_print(
            f"[tokenizer] dropped {len(parsed) - len(merges)} merges whose "
            "parts/product are not vocab entries (control-token spellings)")
    # Without ignore_merges greedy BPE cannot reach some vocab entries: on
    # glm4, " CJK" spellings lose to a shorter first merge and stop short.
    entry = pre_tokenizer(pre_id)
    tok = Tokenizer(models.BPE(
        vocab=vocab, merges=merges,
        byte_fallback=False, fuse_unk=False,
        ignore_merges=entry.ignore_merges))
    if entry.nfc:
        tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(p), behavior="isolated", invert=False)
        for p in entry.patterns
    ] + [
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    return tok


# SPM-style BPE (gemma4, gemma3 - explicit merges; llama-2/mistral - derived)

def _derive_spm_merges(tokens: list[str],
                       scores: list[float]) -> list[tuple[str, str]]:
    """Reconstruct the BPE merge list from a scored SentencePiece vocab.

    Classic SPM GGUFs (Llama-2, Mistral-7B, Vicuna, LLaVA text tower) store
    `tokenizer.ggml.{tokens,scores}` but *no* merges. This is the same
    extraction HF's ``LlamaConverter`` / ``SentencePieceExtractor`` runs over
    the sentencepiece proto: for every vocab piece, enumerate the splits whose
    two halves are both in the vocab, order each piece's candidate splits by the
    two halves' ids, then order all merges by the merged piece's score (highest
    first = earliest merge). O(vocab x avg_piece_len), not O(vocab^2).
    """
    vocab = {t: i for i, t in enumerate(tokens)}
    merges: list[tuple[float, str, str]] = []
    for piece, score in zip(tokens, scores):
        if len(piece) < 2:
            continue
        local: list[tuple[int, int, str, str]] = []
        for j in range(1, len(piece)):
            left, right = piece[:j], piece[j:]
            li, ri = vocab.get(left), vocab.get(right)
            if li is not None and ri is not None:
                local.append((li, ri, left, right))
        local.sort(key=lambda x: (x[0], x[1]))
        for li, ri, left, right in local:
            merges.append((score, left, right))
    merges.sort(key=lambda x: x[0], reverse=True)
    return [(left, right) for _score, left, right in merges]


def _build_spm_bpe(tokens: list[str], merges: list[tuple[str, str]],
                   *, unk_str: str | None,
                   add_prefix_space: bool = False) -> Tokenizer:
    """Build an SPM-style BPE tokenizer.

    ``add_prefix_space`` mirrors sentencepiece's ``add_dummy_prefix`` (the
    Llama-2/Mistral default): a leading ``▁`` is prepended so the first word
    tokenizes identically to a mid-sentence one (``Hello`` -> ``▁Hello``), and
    the decoder strips that one leading space back off. gemma's GGUF merges are
    passed with it ``False`` (its validated behavior is unchanged).
    """
    vocab = {tok: i for i, tok in enumerate(tokens)}
    tok = Tokenizer(models.BPE(
        vocab=vocab, merges=merges,
        unk_token=unk_str,
        byte_fallback=True,
        fuse_unk=True,
        ignore_merges=False))
    if add_prefix_space:
        # Exact LlamaTokenizerFast (legacy) recipe: Prepend ▁ + Replace, no
        # pre-tokenizer, and a trailing Strip in the decoder for the dummy
        # prefix.
        tok.normalizer = normalizers.Sequence([
            normalizers.Prepend("▁"),
            normalizers.Replace(" ", "▁"),
        ])
        tok.pre_tokenizer = None
        tok.decoder = decoders.Sequence([
            decoders.Replace("▁", " "),
            decoders.ByteFallback(),
            decoders.Fuse(),
            decoders.Strip(content=" ", left=1, right=0),
        ])
    else:
        tok.normalizer = normalizers.Replace(" ", "▁")
        tok.pre_tokenizer = pre_tokenizers.Split(
            " ", behavior="merged_with_previous", invert=False)
        tok.decoder = decoders.Sequence([
            decoders.Replace("▁", " "),
            decoders.ByteFallback(),
            decoders.Fuse(),
        ])
    return tok


# Turn-end EOS inference

def _infer_turn_end_eos(
    fast: PreTrainedTokenizerFast,
    eos_id: int | None,
    tokens: list[str],
    token_types: list[int] | None,
) -> list[int]:
    """Find additional EOS token IDs by detecting the turn-end marker from
    the chat template.

    Renders a test conversation with a sentinel in the assistant slot, then
    checks which control token (GGUF type=3) appears immediately after the
    sentinel.  Returns IDs that differ from the primary eos_id.
    """
    if not fast.chat_template:
        return []
    try:
        rendered = fast.apply_chat_template(
            [{"role": "user", "content": "hi"},
             {"role": "assistant", "content": "GGUF_SENTINEL"}],
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception:
        return []

    pos = rendered.rfind("GGUF_SENTINEL")
    if pos < 0:
        return []
    suffix = rendered[pos + len("GGUF_SENTINEL"):]
    if not suffix:
        return []

    # If the template already terminates the turn with the primary EOS, the
    # heuristic has nothing to add - and adopting whatever control token comes
    # first would be wrong. Kimi K3 is the motivating case: the suffix is
    # <|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>, eos is
    # <|end_of_msg|>, and <|close|> also closes the think section mid-turn, so
    # adopting it would stop generation at end-of-thinking.
    if eos_id is not None and 0 <= eos_id < len(tokens):
        eos_str = tokens[eos_id]
        if eos_str and eos_str in suffix:
            return []

    extra: list[int] = []
    if token_types is not None:
        for tid, (tstr, ttype) in enumerate(zip(tokens, token_types)):
            if ttype == 3 and tid != eos_id and tstr and suffix.startswith(tstr):
                extra.append(tid)
                break
    return extra


# GGUF metadata keys for end-of-generation tokens that llama.cpp folds into its
# stop set (see llama-vocab.cpp): end-of-turn, end-of-message, and the FIM
# rep/sep/pad markers. The turn-end token is frequently not the eos - GLM
# declares <|user|> as eot_token_id - so a loader that stops only on
# eos_token_id (and the chat-template heuristic above, which misses it because
# nothing trails the assistant turn in a no-generation-prompt render) runs past
# the model's own turn boundary into degenerate, looping output.
_EOG_METADATA_KEYS = (
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.eom_token_id",
    "tokenizer.ggml.fim_rep_token_id",
    "tokenizer.ggml.fim_sep_token_id",
    "tokenizer.ggml.fim_pad_token_id",
)


def _metadata_stop_ids(meta, n_vocab: int | None = None) -> list[int]:
    """End-of-generation token ids declared in GGUF metadata (eot/eom/FIM),
    mirroring llama.cpp's EOG set. Order-preserving; may repeat the primary eos
    or itself - the caller dedups. When ``n_vocab`` is given, out-of-range ids
    (the -1 "unset" sentinel, uint32 wraparound) are dropped, matching
    ``_special_id`` - an out-of-range stop id would otherwise alias a vocab row
    in the XTC special-token mask (generation.py) or the log line below."""
    out: list[int] = []
    for key in _EOG_METADATA_KEYS:
        tid = _read_int(meta, key)
        if tid is None:
            continue
        if n_vocab is not None and not (0 <= tid < n_vocab):
            loadlog.verbose_print(
                f"[tokenizer] ignoring out-of-range {key}={tid} "
                f"(vocab {n_vocab})")
            continue
        out.append(tid)
    return out


# Stop-token spellings llama.cpp folds into its EOG set by name
# (llama-vocab.cpp special_eog_ids scan), regardless of what the GGUF eos
# metadata declares.
_EOG_NAMES = (
    "<|eot_id|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>",
    "<|flush|>", "<|calls|>", "<end_of_turn>", "<|endoftext|>", "</s>",
    "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>",
    "<end_of_utterance>", "<eos>", "<turn|>", "<|tool_response>",
    "<｜end▁of▁sentence｜>", "[e~[", "<|ifm|im_end|>",
)


# Stop spellings that end a turn only under one pre. llama.cpp adds
# <|user|> and <|observation|> for the flint pre. <|developer|> is in the
# HF eos_token_id list but not llama.cpp's, which never reads the GGUF's
# tokenizer.ggml.eog_token_ids, so every Flint file gets it here.
_EOG_NAMES_BY_PRE = {
    "flint": ("<|user|>", "<|observation|>", "<|developer|>"),
}


def _pre_eog_ids(pre_id: str | None, tokens: list[str]) -> list[int]:
    """Stop ids that the ``pre_id`` family ends a turn with, by spelling."""
    out = []
    for name in _EOG_NAMES_BY_PRE.get(pre_id or "", ()):
        try:
            out.append(tokens.index(name))
        except ValueError:
            continue
    return out


def _named_eog_ids(tokens: list[str], token_types: list[int] | None) -> list[int]:
    """Stop ids found by spelling, since GGUF eos metadata is often
    incomplete. qwen4exp marks only <|im_end|> while <|endoftext|> is a real
    stop, Kimi declares no eot/eom id at all, and Gemma-4 files type
    <|tool_response> as text and some type <eos> the same way. Every name
    folds in whatever its token type, as in llama.cpp, except </s>. Qwen2,
    Qwen3 and Gemma 1 to 4 vocabularies hold </s> as ordinary text, so it
    folds in only when control-typed."""
    out = []
    for name in _EOG_NAMES:
        try:
            tid = tokens.index(name)
        except ValueError:
            continue
        control = (token_types is not None and tid < len(token_types)
                   and token_types[tid] == 3)
        if not control:
            if name == "</s>":
                continue
            loadlog.verbose_print(
                f"[tokenizer] stop token {tid} {name!r} has no control type; "
                "added to the stop set by name, as llama.cpp does")
        out.append(tid)
    return out


# Harmony (gpt-oss) and solar-open end each message with <|end|> and the turn
# with <|return|> (or <|call|> for a tool call). The assistant emits
# "analysis ... <|end|>" and then opens the final channel, so stopping on
# <|end|> returns the reasoning and no answer. Both the name table above and
# the chat-template heuristic (a stored assistant turn is suffixed <|end|>)
# pull it in; mirror llama.cpp (llama-vocab.cpp) and drop it when the stop set
# also spells the turn-end pair. phi-3 has <|end|> and neither pair, so it
# keeps stopping on <|end|>.
def _drop_message_end_eog(ids: list[int], tokens: list[str]) -> list[int]:
    names = {tokens[t] for t in ids if 0 <= t < len(tokens)}
    if "<|end|>" not in names:
        return ids
    has_call = "<|call|>" in names or "<|calls|>" in names
    if not (has_call and ("<|return|>" in names or "<|flush|>" in names)):
        return ids
    loadlog.verbose_print(
        "[tokenizer] <|end|> closes a message, not the turn: dropped from "
        "the stop set (harmony/solar-open)")
    return [t for t in ids
            if not (0 <= t < len(tokens)) or tokens[t] != "<|end|>"]


# llama.cpp (llama-vocab.cpp) drops </s> from a stop set that also holds
# <|tool_response>, which only Gemma-4 spells. _named_eog_ids adds </s> only
# when control-typed, so this fires only when a Gemma-4 file marks </s>
# control or declares it as a stop id.
def _drop_text_close_eog(ids: list[int], tokens: list[str]) -> list[int]:
    names = {tokens[t] for t in ids if 0 <= t < len(tokens)}
    if "</s>" not in names or "<|tool_response>" not in names:
        return ids
    loadlog.verbose_print(
        "[tokenizer] </s> dropped from the stop set beside <|tool_response> "
        "(gemma4), as llama.cpp does")
    return [t for t in ids if not (0 <= t < len(tokens) and tokens[t] == "</s>")]


def _dedup_ids(ids: list[int]) -> list[int]:
    seen: set[int] = set()
    out: list[int] = []
    for tid in ids:
        if tid not in seen:
            out.append(tid)
            seen.add(tid)
    return out


# Tokens the model must never emit (tokenizer.ggml.suppress_tokens). Gemma-4
# declares its multimodal placeholder ids (<image|>/<audio|>) here so the
# text-only checkpoint can't surface them - llama.cpp applies the same mask
# inside the gemma4 graph. We fold them into the sampler's logit_bias as a
# strongly-negative additive bias: model-agnostic (only models that declare the
# key are affected) and needs no model-forward seam.
_SUPPRESS_BIAS = -1e9


def merge_suppressed_tokens(logit_bias: dict | None, tokenizer) -> dict | None:
    """Fold a model's GGUF-declared suppress_tokens into a logit_bias dict so
    they're never sampled. No-op when the model declares none."""
    suppress = getattr(tokenizer, "gguf_suppress_tokens", None)
    if not suppress:
        return logit_bias
    # Same out-of-range rule as the special-token ids: a -1 sentinel would
    # silently suppress the last vocab token; >= vocab would index out of range.
    try:
        vocab = len(tokenizer)
    except TypeError:   # TokenizerWrapper proxies attrs but not __len__
        vocab = getattr(tokenizer, "vocab_size", None)
    merged = dict(logit_bias or {})
    for tid in suppress:
        if 0 <= int(tid) and (vocab is None or int(tid) < vocab):
            merged.setdefault(int(tid), _SUPPRESS_BIAS)
        else:
            loadlog.verbose_print(
                f"[tokenizer] ignoring out-of-range suppress token {tid} "
                f"(vocab {vocab})")
    return merged


# Round-trip self-test

def _self_test_roundtrip(fast: PreTrainedTokenizerFast) -> None:
    """Catch gross misconfiguration (wrong normalizer/decoder pairing).

    Fast-fail before the caller burns hours on a model run with a broken
    tokenizer. Doesn't catch all encode-divergence-from-HF cases; the
    caller should also do a fixture-set comparison vs HF when one is
    available.
    """
    samples = [
        "Hello, world!",
        "def f(x): return x*2",
    ]
    for s in samples:
        ids = fast.encode(s, add_special_tokens=False)
        back = fast.decode(ids, skip_special_tokens=False)
        if back != s:
            raise RuntimeError(
                f"tokenizer round-trip failed: {s!r} -> {ids[:10]} -> {back!r}")


# Model type -> package that ships the chat template gmlx applies when the
# GGUF carries none of its own or the wrong one. deepseek_v41: converters
# copy the V4 template, whose DSML tags lack the V4.1 leading space and
# whose reasoning effort is a string, not the 1-100 budget.
BUNDLED_CHAT_TEMPLATES: dict[str, str] = {
    "deepseek_v41": "gmlx.models.deepseek_v41",
}


def bundled_chat_template(model_type: str | None) -> str | None:
    """The template gmlx ships for ``model_type``, or None."""
    package = BUNDLED_CHAT_TEMPLATES.get(model_type or "")
    if package is None:
        return None
    from importlib.resources import files

    return files(package).joinpath("chat_template.jinja").read_text(
        encoding="utf-8")


def finish_gguf_tokenizer(raw, model_type: str | None) -> None:
    """The per-model transforms a synthesized tokenizer needs after its
    template is set. The model loader and the header-only readers both
    call it, so a tokenizer built either way renders the same text."""
    if model_type == "deepseek_v4":
        from gmlx.models.deepseek_v4.chat import install_string_content

        install_string_content(raw)
    if model_type == "deepseek_v41":
        import gmlx.models.deepseek_v41.tools as deepseek_v41_tools

        deepseek_v41_tools.install_message_normalizer(raw)
    if model_type == "k2_horizon":
        import gmlx.models.k2_horizon.tools as k2_horizon_tools

        k2_horizon_tools.install_message_normalizer(raw)


def bundled_chat_template_for_arch(arch: str | None) -> str | None:
    """The same, addressed by GGUF architecture, for the paths that read a
    header rather than a synthesized config."""
    from gmlx.load.config_synth import GGUF_ARCH_TO_MODEL_TYPE

    return bundled_chat_template(GGUF_ARCH_TO_MODEL_TYPE.get(arch or ""))


# ---------------------------------------------------------------------------
# Vocabulary bytes, for tools that align two tokenizers over the same text
# ---------------------------------------------------------------------------

_SPM_SPACE = "\u2581"


def hf_inner(tokenizer):
    """The HF fast tokenizer behind an mlx-lm TokenizerWrapper, else the
    tokenizer itself."""
    cand = getattr(tokenizer, "_tokenizer", None)
    if cand is not None and hasattr(cand, "convert_ids_to_tokens"):
        return cand
    return tokenizer


def backend(tokenizer):
    """The Rust ``tokenizers.Tokenizer`` behind a fast tokenizer."""
    inner = hf_inner(tokenizer)
    return inner._tokenizer if hasattr(inner, "_tokenizer") else inner


def special_ids(tokenizer) -> set[int]:
    """``all_special_ids`` plus added tokens flagged special. Plain added
    text tokens are not specials."""
    inner = hf_inner(tokenizer)
    out = set(int(i) for i in inner.all_special_ids)
    for tid, t in getattr(inner, "added_tokens_decoder", {}).items():
        if getattr(t, "special", False):
            out.add(int(tid))
    return out


def byte_decoder() -> dict[str, int]:
    """The GPT-2 byte-level BPE map from vocabulary character to byte:
    printable ASCII and two Latin-1 ranges map to themselves, the other
    bytes to code points from 256 up, in byte order."""
    keep = (list(range(ord("!"), ord("~") + 1))
            + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1)))
    out = {chr(b): b for b in keep}
    n = 0
    for b in range(256):
        if b not in out.values():
            out[chr(256 + n)] = b
            n += 1
    return out


def is_bytelevel(tokenizer) -> bool:
    b = backend(tokenizer)
    dec = b.decoder
    if dec is not None and type(dec).__name__ == "ByteLevel":
        return True
    pre = b.pre_tokenizer
    return "ByteLevel" in (repr(pre) if pre is not None else "")


def eos_ids(tokenizer) -> list[int]:
    inner = hf_inner(tokenizer)
    ids = list(getattr(inner, "_gguf_eos_token_ids", None) or [])
    if not ids and inner.eos_token_id is not None:
        ids = [inner.eos_token_id]
    return ids


def _piece_bytes(tok: str, *, bytelevel: bool, bd: dict[str, int] | None) -> bytes | None:
    """One vocabulary piece's bytes under the ``token_bytes`` rules, or
    ``None`` when a ByteLevel piece holds a character outside the map."""
    if bytelevel:
        try:
            return bytes(bd[ch] for ch in tok)  # type: ignore[index]
        except KeyError:
            return None
    if tok.startswith("<0x") and tok.endswith(">") and len(tok) == 6:
        try:
            return bytes([int(tok[3:5], 16)])
        except ValueError:
            pass
    return tok.replace(_SPM_SPACE, " ").encode("utf-8")


def _added_text(inner) -> dict[int, str]:
    return {int(tid): str(t)
            for tid, t in getattr(inner, "added_tokens_decoder", {}).items()
            if not getattr(t, "special", False)}


def token_bytes(tokenizer, width: int | None = None) -> list[bytes | None]:
    """The byte string of every id in ``[0, width)``, with ``None`` for
    specials and for ids the vocabulary does not fill. ``width`` defaults
    to the tokenizer's length; a wider value (a model head padded past the
    vocabulary) leaves the surplus ``None``.

    ByteLevel vocabularies map each vocabulary character through the GPT-2
    byte decoder. SentencePiece vocabularies map U+2581 to a space and
    ``<0xNN>`` pieces to that byte, and keep everything else as UTF-8.
    Added tokens that are not specials are literal text either way."""
    inner = hf_inner(tokenizer)
    n = len(inner)
    if width is None:
        width = n
    special = special_ids(tokenizer)
    added_text = _added_text(inner)
    out: list[bytes | None] = [None] * width
    bytelevel = is_bytelevel(tokenizer)
    bd = byte_decoder() if bytelevel else None
    toks = inner.convert_ids_to_tokens(list(range(min(n, width))))
    for tid, tok in enumerate(toks):
        if tok is None or tid in special:
            continue
        if tid in added_text:
            out[tid] = added_text[tid].encode("utf-8")
            continue
        out[tid] = _piece_bytes(tok, bytelevel=bytelevel, bd=bd)
    return out


class _BytesContext:
    """What ``token_bytes_for`` needs from one tokenizer, built once."""

    def __init__(self, tokenizer):
        self.fallback = False
        self.special: set[int] = set()
        self.added: dict[int, str] = {}
        self.bytelevel = False
        self.bd: dict[str, int] | None = None
        self.n = 0
        self.warned = False
        self.inner = tokenizer
        try:
            b = backend(tokenizer)
            b.decoder, b.pre_tokenizer  # noqa: B018 - a fast backend has both
            inner = hf_inner(tokenizer)
            self.inner = inner
            self.n = len(inner)
            self.special = special_ids(tokenizer)
            self.added = _added_text(inner)
            self.bytelevel = is_bytelevel(tokenizer)
            self.bd = byte_decoder() if self.bytelevel else None
        except Exception:
            self.fallback = True


_BYTES_ATTR = "_gmlx_token_bytes_ctx"


def _bytes_context(tokenizer, lock) -> _BytesContext:
    ctx = getattr(tokenizer, _BYTES_ATTR, None)
    if ctx is not None:
        return ctx
    if lock is None:
        ctx = _BytesContext(tokenizer)
    else:
        with lock:
            ctx = getattr(tokenizer, _BYTES_ATTR, None) or _BytesContext(tokenizer)
    try:
        setattr(tokenizer, _BYTES_ATTR, ctx)
    except (AttributeError, TypeError):
        pass
    return ctx


def _decoded_bytes(tokenizer, tid: int) -> bytes:
    try:
        return tokenizer.decode([int(tid)]).encode("utf-8")
    except Exception:
        return b""


def token_bytes_for(tokenizer, ids, *, lock=None) -> list[bytes]:
    """The raw vocabulary bytes of each id in ``ids``, under the rules of
    ``token_bytes``. A special gets the UTF-8 of its token text, and an id
    past the vocabulary (a padded head) gets ``b""``.

    The per-tokenizer context is built once, under ``lock`` when given, and
    cached on the tokenizer. Each call then converts only the ids it gets.
    A tokenizer with no fast backend, and an id whose lookup fails, get the
    bytes of the id decoded alone, as UTF-8."""
    ctx = _bytes_context(tokenizer, lock)
    out: list[bytes] = []
    for tid in ids:
        tid = int(tid)
        if ctx.fallback:
            out.append(_decoded_bytes(tokenizer, tid))
            continue
        if tid < 0 or tid >= ctx.n:
            out.append(b"")
            continue
        try:
            tok = ctx.inner.convert_ids_to_tokens(tid)
            if tok is None:
                got = b""
            elif tid in ctx.added:
                got = ctx.added[tid].encode("utf-8")
            elif tid in ctx.special:
                got = str(tok).encode("utf-8")
            else:
                got = _piece_bytes(tok, bytelevel=ctx.bytelevel, bd=ctx.bd)
            if got is None:
                raise KeyError(tid)
        except Exception:
            got = _decoded_bytes(tokenizer, tid)
            if not ctx.warned:
                ctx.warned = True
                _log.warning("token bytes: id %d has no vocabulary bytes; "
                             "using its decoded text", tid)
        out.append(got)
    if ctx.fallback and not ctx.warned:
        ctx.warned = True
        _log.warning("token bytes: the tokenizer has no fast backend; logprob "
                     "bytes are the decoded text of each token")
    return out


def whitespace_start_mask(tokenizer, width: int,
                          token_bytes_list: list[bytes | None] | None = None) -> np.ndarray:
    """A boolean array over ``[0, width)`` that is True for ids whose bytes
    start with ASCII whitespace and for the end-of-sequence ids. Pass the
    ``token_bytes`` list to avoid computing it twice."""
    tb = token_bytes(tokenizer, width) if token_bytes_list is None else token_bytes_list
    mask = np.zeros(width, dtype=bool)
    for tid, b in enumerate(tb):
        if b and b[0] in b" \t\n\r\x0b\x0c":
            mask[tid] = True
    for tid in eos_ids(tokenizer):
        if 0 <= tid < width:
            mask[tid] = True
    return mask


def vocab_map_hash(tokenizer) -> str:
    """A 16-hex-digit SHA-256 prefix over the id-to-token map with special
    ids left out. Equal hashes mean equal id-to-token maps outside the
    specials, not identical tokenization: merges, the pre-tokenizer, the
    normalizer and the special ids are not covered, so callers that need
    the same encoding check that separately. A map that is a prefix of a
    longer one hashes differently and needs a prefix comparison."""
    inner = hf_inner(tokenizer)
    special = set(inner.all_special_ids)
    h = hashlib.sha256()
    toks = inner.convert_ids_to_tokens(list(range(len(inner))))
    for tid, tok in enumerate(toks):
        if tid in special:
            continue
        h.update(f"{tid}\t{tok}\n".encode("utf-8", errors="replace"))
    return h.hexdigest()[:16]
