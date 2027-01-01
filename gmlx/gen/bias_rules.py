"""Tokenizer-agnostic logit bias rules: presets, word/phrase biases, and
thinking/answer scoping.

Compiles symbolic steering rules once per loaded tokenizer into fast logits
processors that work across every model architecture, plain decode, batched
serving, and MTP speculative verification (``gmlx.spec.row_procs``):

- Built-in token-class presets (``no_emoji``, ``ascii_only``, ``no_cjk``)
  combine a static vocabulary scan with a stateless UTF-8 byte-fallback guard
  so byte-level BPE and SentencePiece tokenizers cannot spell blocked
  characters out of raw UTF-8 continuation bytes without collateral damage to
  normal punctuation or math symbols.
- ``text_bias`` / text rules use a stateless byte-suffix completion matcher
  for negative biases (catching any tokenization split with word boundaries)
  and canonical token/prefix-trie matching for positive biases so earlier
  subwords and partial suffixes are never perturbed out of context.
- ``scope`` (``"all"``, ``"thinking"``, ``"answer"``) gates any compiled rule
  against the model's resolved thinking delimiters from
  ``gmlx.gen.thinking_budget``.
"""

from __future__ import annotations

import array
import bisect
import json
import logging
import math
import re
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import mlx.core as mx

_log = logging.getLogger(__name__)

BIAS_PRESETS: tuple[str, ...] = ("no_emoji", "ascii_only", "no_cjk")
BIAS_SCOPES: tuple[str, ...] = ("all", "thinking", "answer")
BIAS_MATCH_MODES: tuple[str, ...] = ("auto", "exact")

BAN_BIAS: float = -1e9
MAX_BIAS: float = 1e9
_F16_MAX_BIAS: float = 1e4

_SPM_BYTE_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
_SPM_SPACE = "\u2581"
_GPT2_SPACE = "\u0120"


def _gpt2_unicode_to_byte() -> dict[str, int]:
    """Inverse of the GPT-2 ByteLevel BPE byte->unicode table."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(0xA1, 0xAC + 1))
        + list(range(0xAE, 0xFF + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B: dict[str, int] = _gpt2_unicode_to_byte()


@dataclass(frozen=True)
class BiasRuleSpec:
    """One validated symbolic bias rule (either a preset or a text/phrase bias)."""

    preset: str | None = None
    text: str | None = None
    bias: float = BAN_BIAS
    scope: str = "all"
    match: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        if self.preset is not None:
            out: dict[str, Any] = {"preset": self.preset}
            if self.scope != "all":
                out["scope"] = self.scope
            if self.bias != BAN_BIAS:
                out["bias"] = self.bias
            return out
        out = {"text": self.text, "bias": self.bias}
        if self.scope != "all":
            out["scope"] = self.scope
        if self.match != "auto":
            out["match"] = self.match
        return out


def _checked_bias(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where} must be a finite number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{where} must be a finite number, got {value!r}")
    return max(-MAX_BIAS, min(MAX_BIAS, v))


def _checked_scope(value: Any, where: str) -> str:
    if not isinstance(value, str) or value not in BIAS_SCOPES:
        raise ValueError(
            f"{where} must be one of {', '.join(BIAS_SCOPES)}, got {value!r}"
        )
    return value


def _checked_match(value: Any, where: str) -> str:
    if not isinstance(value, str) or value not in BIAS_MATCH_MODES:
        raise ValueError(
            f"{where} must be one of {', '.join(BIAS_MATCH_MODES)}, got {value!r}"
        )
    return value


def parse_bias_rule(raw: Any, *, where: str = "bias_rules") -> BiasRuleSpec:
    """Parse one symbolic bias rule from CLI text, YAML config, or API JSON.

    Accepted forms:
    - ``"no_emoji"`` or ``"no_emoji:answer"`` (preset, optional scope)
    - ``{"preset": "no_emoji", "scope": "answer", "bias": -1e9}``
    - ``{"text": "Wait", "bias": -1.5, "scope": "thinking", "match": "auto"}``
    """
    if isinstance(raw, BiasRuleSpec):
        return raw
    if isinstance(raw, str):
        spec = raw.strip()
        if not spec:
            raise ValueError(f"{where}: rule cannot be empty")
        if spec.startswith("{"):
            try:
                parsed = json.loads(spec)
            except json.JSONDecodeError as e:
                raise ValueError(f"{where} is not valid JSON: {e}") from e
            if not isinstance(parsed, Mapping):
                raise ValueError(
                    f"{where}: JSON rule must be an object, got "
                    f"{type(parsed).__name__}"
                )
            return parse_bias_rule(parsed, where=where)
        name, sep, scope_raw = spec.partition(":")
        name = name.strip()
        scope = _checked_scope(scope_raw.strip(), f"{where} scope") if sep else "all"
        if name not in BIAS_PRESETS:
            raise ValueError(
                f"{where}: unknown bias preset {name!r} "
                f"(expected one of {', '.join(BIAS_PRESETS)})"
            )
        return BiasRuleSpec(preset=name, bias=BAN_BIAS, scope=scope)
    if isinstance(raw, Mapping):
        unknown = set(raw) - {"preset", "text", "bias", "scope", "match"}
        if unknown:
            raise ValueError(
                f"{where}: unknown key(s) {sorted(unknown)}; expected preset "
                "or text, with optional bias, scope, match"
            )
        has_preset = "preset" in raw and raw["preset"] is not None
        has_text = "text" in raw and raw["text"] is not None
        if has_preset == has_text:
            raise ValueError(
                f"{where}: specify exactly one of 'preset' or 'text'"
            )
        scope = _checked_scope(raw.get("scope", "all"), f"{where}.scope")
        if has_preset:
            preset = raw["preset"]
            if not isinstance(preset, str) or preset not in BIAS_PRESETS:
                raise ValueError(
                    f"{where}.preset: unknown preset {preset!r} "
                    f"(expected one of {', '.join(BIAS_PRESETS)})"
                )
            if "match" in raw and raw["match"] is not None:
                raise ValueError(
                    f"{where}: 'match' applies only to 'text' rules, not presets"
                )
            bias = (
                BAN_BIAS
                if raw.get("bias") is None
                else _checked_bias(raw["bias"], f"{where}.bias")
            )
            return BiasRuleSpec(preset=preset, bias=bias, scope=scope)
        text = raw["text"]
        if not isinstance(text, str) or not text:
            raise ValueError(f"{where}.text must be a non-empty string")
        if "bias" not in raw or raw["bias"] is None:
            raise ValueError(f"{where}: 'text' rule requires a numeric 'bias'")
        bias = _checked_bias(raw["bias"], f"{where}.bias")
        match = _checked_match(raw.get("match", "auto"), f"{where}.match")
        return BiasRuleSpec(text=text, bias=bias, scope=scope, match=match)
    raise ValueError(
        f"{where}: expected a preset name or rule mapping, got {type(raw).__name__}"
    )


def parse_text_bias(
    raw: Any, *, where: str = "text_bias"
) -> tuple[BiasRuleSpec, ...]:
    """Parse a ``{text: bias}`` or ``{text: {bias, scope, match}}`` mapping
    (or JSON string) into :class:`BiasRuleSpec` entries."""
    if raw is None:
        return ()
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return ()
        try:
            raw = json.loads(s)
        except json.JSONDecodeError as e:
            raise ValueError(f"{where} is not valid JSON: {e}") from e
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"{where} must be a mapping of text to bias, got {type(raw).__name__}"
        )
    out: list[BiasRuleSpec] = []
    for text, val in raw.items():
        if not isinstance(text, str) or not text:
            raise ValueError(f"{where} keys must be non-empty strings, got {text!r}")
        if isinstance(val, Mapping):
            entry = dict(val)
            entry["text"] = text
            out.append(parse_bias_rule(entry, where=f"{where}[{text!r}]"))
        else:
            bias = _checked_bias(val, f"{where}[{text!r}]")
            out.append(BiasRuleSpec(text=text, bias=bias, scope="all", match="auto"))
    return tuple(out)


def normalize_bias_rules(
    bias_rules: Any = None,
    text_bias: Any = None,
    *,
    where_rules: str = "bias_rules",
    where_text: str = "text_bias",
) -> tuple[BiasRuleSpec, ...]:
    """Validate and combine ``bias_rules`` and ``text_bias`` into a tuple of
    :class:`BiasRuleSpec`."""
    specs: list[BiasRuleSpec] = []
    if bias_rules is not None:
        if isinstance(bias_rules, str):
            specs.append(parse_bias_rule(bias_rules, where=where_rules))
        elif isinstance(bias_rules, Sequence) and not isinstance(
            bias_rules, (bytes, bytearray)
        ):
            for i, item in enumerate(bias_rules):
                specs.append(parse_bias_rule(item, where=f"{where_rules}[{i}]"))
        else:
            raise ValueError(
                f"{where_rules} must be a list of preset names or rule objects"
            )
    if text_bias is not None:
        specs.extend(parse_text_bias(text_bias, where=where_text))
    return tuple(specs)


def merge_bias_rule_overrides(
    base_rules: Any,
    override_rules: Any,
    *,
    where_base: str = "bias_rules",
    where_override: str = "bias_rules",
) -> list[dict[str, Any]]:
    """Apply surgical CLI/live ``override_rules`` on top of ``base_rules``.

    A zero-bias override removes matching entries from ``base_rules`` (if its
    ``scope`` is ``"all"``, every scope of that preset or text rule is
    removed). Non-zero overrides replace any exact match and append at the end.
    """
    base_specs = list(normalize_bias_rules(base_rules, where_rules=where_base))
    over_specs = list(normalize_bias_rules(override_rules, where_rules=where_override))

    def _matches(existing: BiasRuleSpec, ov: BiasRuleSpec) -> bool:
        if ov.preset is not None:
            if existing.preset != ov.preset:
                return False
            return ov.scope == "all" and ov.bias == 0.0 or existing.scope == ov.scope
        if existing.text != ov.text:
            return False
        if ov.scope == "all" and ov.bias == 0.0:
            return True
        return existing.scope == ov.scope and existing.match == ov.match

    result = base_specs
    for ov in over_specs:
        result = [r for r in result if not _matches(r, ov)]
        if ov.bias != 0.0:
            result.append(ov)
    return [r.to_dict() for r in result]


def blocked_scoped_clears(
    base_rules: Any,
    override_rules: Any,
    *,
    where_base: str = "bias_rules",
    where_override: str = "bias_rules",
) -> list[tuple[str, str]]:
    """Return ``(target_label, scope)`` pairs for scoped zero-bias overrides
    that cannot clear a matching ``scope="all"`` entry in ``base_rules``."""
    base_specs = list(normalize_bias_rules(base_rules, where_rules=where_base))
    over_specs = list(normalize_bias_rules(override_rules, where_rules=where_override))
    out: list[tuple[str, str]] = []
    for ov in over_specs:
        if ov.bias != 0.0 or ov.scope == "all":
            continue
        if any(
            r.scope == "all"
            and (
                (ov.preset is not None and r.preset == ov.preset)
                or (
                    ov.text is not None
                    and r.text == ov.text
                    and r.match == ov.match
                )
            )
            for r in base_specs
        ):
            target = ov.preset if ov.preset is not None else repr(ov.text)
            out.append((target, ov.scope))
    return out


# ---------------------------------------------------------------------------
# Unicode classifiers (pure ASCII source via hex ranges)
# ---------------------------------------------------------------------------


def is_emoji_codepoint(cp: int) -> bool:
    """True for Unicode emoji presentation, pictographs, dingbats, and VS16/keycap."""
    if 0x1F000 <= cp <= 0x1FAFF:
        return True
    if 0x2600 <= cp <= 0x27BF:
        return True
    if 0x231A <= cp <= 0x231B or 0x23E9 <= cp <= 0x23F3 or 0x23F8 <= cp <= 0x23FA:
        return True
    # Exclude U+200D (ZWJ) so Indic/Hindi conjuncts are not blocked; every ZWJ
    # emoji sequence already contains an emoji base codepoint from the ranges above.
    return cp in (0x20E3, 0x2B1B, 0x2B1C, 0x2B50, 0x2B55, 0xFE0F)


def is_cjk_codepoint(cp: int) -> bool:
    """True for CJK ideographs, Kana, Hangul, CJK punctuation, and fullwidth forms."""
    if 0x4E00 <= cp <= 0x9FFF:
        return True
    if 0x3000 <= cp <= 0x30FF or 0x3400 <= cp <= 0x4DBF:
        return True
    if 0xAC00 <= cp <= 0xD7AF or 0xF900 <= cp <= 0xFAFF or 0xFF00 <= cp <= 0xFFEF:
        return True
    return 0x20000 <= cp <= 0x2FA1F


def _contains_emoji_bytes(raw: bytes) -> bool:
    """True if raw UTF-8 bytes contain an incomplete prefix or byte sequence
    that can only belong to an emoji/pictographic codepoint."""
    if not raw:
        return False
    # 0xF0 0x9F is the exact 2-byte prefix of U+1F000..U+1FFFF.
    if b"\xf0\x9f" in raw:
        return True
    n = len(raw)
    for i in range(n - 1):
        b0 = raw[i]
        b1 = raw[i + 1]
        # 0xE2 followed by 0x98..0x9E starts U+2600..U+27BF.
        if b0 == 0xE2 and 0x98 <= b1 <= 0x9E:
            return True
        if i + 2 < n:
            b2 = raw[i + 2]
            if b0 == 0xE2:
                if b1 == 0x83 and b2 == 0xA3:  # U+20E3 combining keycap
                    return True
                if b1 == 0x8C and b2 in (0x9A, 0x9B):  # U+231A..U+231B
                    return True
                if b1 == 0x8F and (0xA9 <= b2 <= 0xB3 or 0xB8 <= b2 <= 0xBA):
                    return True
                if b1 == 0xAC and b2 in (0x9B, 0x9C):  # U+2B1B..U+2B1C
                    return True
                if b1 == 0xAD and b2 in (0x90, 0x95):  # U+2B50, U+2B55
                    return True
            elif b0 == 0xEF and b1 == 0xB8 and b2 == 0x8F:  # U+FE0F VS16
                return True
    return False


def _contains_cjk_bytes(raw: bytes) -> bool:
    """True if raw UTF-8 bytes contain a CJK multi-byte lead sequence matching
    :func:`is_cjk_codepoint`."""
    if not raw:
        return False
    n = len(raw)
    for i in range(n):
        b0 = raw[i]
        if 0xE5 <= b0 <= 0xE9:
            return True
        if b0 in (0xEB, 0xEC):
            return True
        if i + 1 < n:
            b1 = raw[i + 1]
            # U+3000..U+30FF (E3 80..83) and U+3400..U+3FFF (E3 90..BF)
            if b0 == 0xE3 and (0x80 <= b1 <= 0x83 or 0x90 <= b1 <= 0xBF):
                return True
            # U+4000..U+4DBF (E4 80..B6) and U+4E00..U+4FFF (E4 B8..BF);
            # excludes Yijing hexagrams U+4DC0..U+4DFF (E4 B7 80..BF).
            if b0 == 0xE4 and (0x80 <= b1 <= 0xB6 or 0xB8 <= b1 <= 0xBF):
                return True
            if b0 == 0xEA and 0xB0 <= b1 <= 0xBF:
                return True
            # U+D000..U+D7AF (ED 80..9D, plus ED 9E 80..AF); excludes
            # Hangul Jamo Extended-B U+D7B0..U+D7BF (ED 9E B0..BF).
            if b0 == 0xED:
                if 0x80 <= b1 <= 0x9D:
                    return True
                if b1 == 0x9E and i + 2 < n and 0x80 <= raw[i + 2] <= 0xAF:
                    return True
            # U+F900..U+FAFF (EF A4..AB), U+FF00..U+FFEF (EF BC..BE, EF BF 80..AF)
            if b0 == 0xEF:
                if 0xA4 <= b1 <= 0xAB or 0xBC <= b1 <= 0xBE:
                    return True
                if b1 == 0xBF and i + 2 < n and raw[i + 2] <= 0xAF:
                    return True
            if b0 == 0xF0 and 0xA0 <= b1 <= 0xAF:
                return True
    return False


def _incomplete_utf8_tail(data: bytes) -> bytes:
    """Return the trailing incomplete UTF-8 byte sequence of ``data`` (0..3 bytes)."""
    if not data:
        return b""
    # Walk back at most 3 bytes to locate the start of the last codepoint.
    start = max(0, len(data) - 4)
    idx = len(data) - 1
    while idx >= start and (data[idx] & 0xC0) == 0x80:
        idx -= 1
    if idx < start:
        return b""
    lead = data[idx]
    if lead < 0x80:
        expected = 1
    elif 0xC2 <= lead <= 0xDF:
        expected = 2
    elif 0xE0 <= lead <= 0xEF:
        expected = 3
    elif 0xF0 <= lead <= 0xF4:
        expected = 4
    else:
        return b""
    rem = data[idx:]
    return rem if len(rem) < expected else b""


# ---------------------------------------------------------------------------
# Cached vocabulary table (decoded text + raw UTF-8 bytes per token id)
# ---------------------------------------------------------------------------


def _inner_tokenizer(tokenizer: Any) -> Any:
    """Unwrap an mlx-lm TokenizerWrapper to its HF PreTrainedTokenizerFast
    without stripping into the Rust tokenizers.Tokenizer (matching
    ``gmlx.load.tokenizer.hf_inner``)."""
    cand = getattr(tokenizer, "_tokenizer", None)
    if cand is not None and hasattr(cand, "convert_ids_to_tokens"):
        return cand
    return tokenizer


def _backend_tokenizer(inner: Any) -> Any:
    bt = getattr(inner, "backend_tokenizer", None)
    if bt is not None:
        return bt
    if hasattr(inner, "decoder") or hasattr(inner, "pre_tokenizer"):
        return inner
    return None


def _detect_byte_level(inner: Any, vocab: Mapping[str, int]) -> bool:
    bt = _backend_tokenizer(inner)
    if bt is not None:
        try:
            dec = bt.decoder
            if dec is not None and "ByteLevel" in repr(dec):
                return True
            pt = bt.pre_tokenizer
            if pt is not None and "ByteLevel" in repr(pt):
                return True
        except Exception as exc:  # noqa: BLE001 - best-effort introspection
            _log.debug("byte-level tokenizer introspection skipped: %s", exc)
    # Heuristic fallback when backend_tokenizer is absent: GPT-2 byte-level
    # vocabularies encode spaces as U+0120 and newlines as U+010A.
    return (_GPT2_SPACE in vocab or "\u010a" in vocab) and _SPM_SPACE not in vocab


def _detect_spm(inner: Any, vocab: Mapping[str, int]) -> bool:
    bt = _backend_tokenizer(inner)
    if bt is not None:
        try:
            dec = bt.decoder
            if dec is not None and ("Metaspace" in repr(dec) or "ByteFallback" in repr(dec)):
                return True
            pt = bt.pre_tokenizer
            if pt is not None and "Metaspace" in repr(pt):
                return True
        except Exception as exc:  # noqa: BLE001 - best-effort introspection
            _log.debug("spm tokenizer introspection skipped: %s", exc)
    return any(_SPM_SPACE in p or _SPM_BYTE_RE.match(p) for p in vocab)


def _special_token_ids(tokenizer: Any, inner: Any) -> frozenset[int]:
    ids: set[int] = set()
    for obj in (tokenizer, inner):
        for attr in ("all_special_ids", "eos_token_ids", "_gguf_eos_token_ids"):
            val = getattr(obj, attr, None)
            if isinstance(val, (set, frozenset, list, tuple)):
                ids.update(int(x) for x in val if isinstance(x, int) and x >= 0)
        for attr in ("bos_token_id", "eos_token_id", "pad_token_id", "unk_token_id"):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and val >= 0:
                ids.add(val)
        dec = getattr(obj, "added_tokens_decoder", None)
        if isinstance(dec, Mapping):
            for tid, tok_obj in dec.items():
                if getattr(tok_obj, "special", False):
                    ids.add(int(tid))
    return frozenset(ids)


def _added_literal_ids(tokenizer: Any, inner: Any) -> frozenset[int]:
    """Token ids registered as non-special AddedTokens (stored as literal UTF-8
    rather than ByteLevel-encoded pieces)."""
    ids: set[int] = set()
    for obj in (tokenizer, inner):
        dec = getattr(obj, "added_tokens_decoder", None)
        if isinstance(dec, Mapping):
            for tid, tok_obj in dec.items():
                if not getattr(tok_obj, "special", False):
                    ids.add(int(tid))
    return frozenset(ids)


def _piece_to_bytes_and_text(
    piece: str, *, byte_level: bool, spm: bool
) -> tuple[bytes, str]:
    m = _SPM_BYTE_RE.match(piece)
    if m is not None:
        b = bytes([int(m.group(1), 16)])
        return b, (b.decode("ascii") if b[0] < 0x80 else "")
    if byte_level:
        buf = bytearray()
        all_mapped = True
        for ch in piece:
            bv = _GPT2_U2B.get(ch)
            if bv is None:
                all_mapped = False
                break
            buf.append(bv)
        if all_mapped:
            raw = bytes(buf)
            return raw, raw.decode("utf-8", errors="ignore")
    text = piece.replace(_SPM_SPACE, " ") if spm else piece
    return text.encode("utf-8", errors="ignore"), text


class VocabTable:
    """Per-tokenizer index of decoded text, raw UTF-8 bytes, and byte-prefix
    buckets. Built once per tokenizer instance and cached."""

    def __init__(self, tokenizer: Any):
        inner = _inner_tokenizer(tokenizer)
        self.special_ids: frozenset[int] = _special_token_ids(tokenizer, inner)
        raw_bytes: dict[int, bytes] = {}
        texts: dict[int, str] = {}
        vocab_size = 0

        get_vocab = getattr(inner, "get_vocab", None)
        vocab = get_vocab() if callable(get_vocab) else None
        if isinstance(vocab, Mapping) and vocab:
            vocab_size = max(int(i) for i in vocab.values()) + 1
            byte_level = _detect_byte_level(inner, vocab)
            spm = (not byte_level) and _detect_spm(inner, vocab)
            literal_ids = _added_literal_ids(tokenizer, inner)
            for piece, tid_raw in vocab.items():
                tid = int(tid_raw)
                pstr = str(piece)
                if tid in self.special_ids:
                    raw_bytes[tid] = b""
                    texts[tid] = pstr
                    continue
                if tid in literal_ids:
                    raw_bytes[tid] = pstr.encode("utf-8", errors="ignore")
                    texts[tid] = pstr
                    continue
                rb, tx = _piece_to_bytes_and_text(
                    pstr, byte_level=byte_level, spm=spm
                )
                raw_bytes[tid] = rb
                texts[tid] = tx
        else:
            try:
                vocab_size = len(inner)
            except TypeError:
                vocab_size = int(getattr(inner, "vocab_size", 0) or 0)
            for tid in range(vocab_size):
                if tid in self.special_ids:
                    raw_bytes[tid] = b""
                    texts[tid] = ""
                    continue
                try:
                    tx = tokenizer.decode([tid])
                except Exception:  # noqa: BLE001 - undecodable token id
                    tx = ""
                texts[tid] = tx
                raw_bytes[tid] = tx.encode("utf-8", errors="ignore")

        self.vocab_size = vocab_size
        self.raw_bytes = raw_bytes
        self.texts = texts
        # Map first raw byte -> tuple of non-special token ids starting with it.
        by_first: dict[int, list[int]] = {}
        for tid, rb in raw_bytes.items():
            if rb and tid not in self.special_ids:
                by_first.setdefault(rb[0], []).append(tid)
        self.by_first_byte: dict[int, tuple[int, ...]] = {
            b: tuple(sorted(ids)) for b, ids in by_first.items()
        }
        self._preset_cache: dict[str, tuple[tuple[int, ...], dict[bytes, tuple[int, ...]]]] = {}
        self._word_index: dict[str, tuple[int, ...]] | None = None
        self._sorted_bytes: tuple[tuple[bytes, ...], tuple[int, ...]] | None = None
        self._bytes_haystack: (
            tuple[bytes, array.array, array.array, tuple[tuple[bytes, int], ...]]
            | None
        ) = None
        self._text_rule_cache: OrderedDict[
            tuple[str, str],
            tuple[tuple[int, ...], tuple[tuple[tuple[int, ...], int], ...]],
        ] = OrderedDict()
        self._byte_rule_cache: OrderedDict[
            tuple[str, str], _CompiledByteRule
        ] = OrderedDict()
        self._dry_breaker_cache: dict[tuple[str, ...], frozenset[int]] = {}
        self._thinking_tables_cache: dict[int | None, Any] = {}

    def sorted_bytes_index(self) -> tuple[tuple[bytes, ...], tuple[int, ...]]:
        """Lazy index of ``(raw_bytes, token_id)`` sorted by bytes for
        non-special tokens, enabling bisect prefix queries."""
        with _VOCAB_LOCK:
            if self._sorted_bytes is not None:
                return self._sorted_bytes
        pairs = sorted(
            (rb, tid)
            for tid, rb in self.raw_bytes.items()
            if rb and tid not in self.special_ids
        )
        built = (
            tuple(rb for rb, _ in pairs),
            tuple(tid for _, tid in pairs),
        )
        with _VOCAB_LOCK:
            if self._sorted_bytes is None:
                self._sorted_bytes = built
            return self._sorted_bytes

    def bytes_haystack_index(
        self,
    ) -> tuple[bytes, array.array, array.array, tuple[tuple[bytes, int], ...]]:
        """Lazy NUL-separated haystack of non-special tokens with length >= 2
        for fast C-level ``bytes.find`` substring scans across the vocab."""
        with _VOCAB_LOCK:
            if self._bytes_haystack is not None:
                return self._bytes_haystack
        keys, tids = self.sorted_bytes_index()
        parts: list[bytes] = []
        starts = array.array("Q")
        htids = array.array("I")
        sep_tokens: list[tuple[bytes, int]] = []
        offset = 0
        for rb, tid in zip(keys, tids):
            if len(rb) < 2:
                continue
            if b"\x00" in rb:
                sep_tokens.append((rb, tid))
                continue
            starts.append(offset)
            htids.append(tid)
            parts.append(rb)
            offset += len(rb) + 1
        haystack = b"\x00".join(parts)
        # Sentinel makes tok_end == starts[i + 1] - 1 exact for the last token.
        starts.append(len(haystack) + 1)
        built = (haystack, starts, htids, tuple(sep_tokens))
        with _VOCAB_LOCK:
            if self._bytes_haystack is None:
                self._bytes_haystack = built
            return self._bytes_haystack

    def word_index(self) -> dict[str, tuple[int, ...]]:
        """Lazy index mapping whitespace-stripped token text -> sorted non-special
        token ids, avoiding repeated full-vocab scans on text_bias rules."""
        with _VOCAB_LOCK:
            if self._word_index is not None:
                return self._word_index
        buckets: dict[str, list[int]] = {}
        specials = self.special_ids
        for tid, piece in self.texts.items():
            if tid in specials or not piece:
                continue
            stripped = piece[1:] if piece[0] in (" ", "\n", "\t") else piece
            if stripped:
                buckets.setdefault(stripped, []).append(tid)
        built = {k: tuple(sorted(v)) for k, v in buckets.items()}
        with _VOCAB_LOCK:
            if self._word_index is None:
                self._word_index = built
            return self._word_index

    def preset_matches(
        self, preset: str
    ) -> tuple[tuple[int, ...], dict[bytes, tuple[int, ...]]]:
        """Return ``(static_ids, guard_table)`` for ``preset``.

        ``guard_table`` maps a trailing incomplete UTF-8 byte prefix (1..2
        bytes) to the token ids whose leading bytes would complete a blocked
        codepoint.
        """
        with _VOCAB_LOCK:
            cached = self._preset_cache.get(preset)
            if cached is not None:
                return cached
        static_ids: list[int] = []
        guard: dict[bytes, tuple[int, ...]] = {}
        if preset == "no_emoji":
            for tid, tx in self.texts.items():
                if tid in self.special_ids:
                    continue
                rb = self.raw_bytes.get(tid, b"")
                if any(is_emoji_codepoint(ord(ch)) for ch in tx) or _contains_emoji_bytes(rb):
                    static_ids.append(tid)
            guard = self._build_guard(
                {
                    b"\xf0": (0x9F,),
                    b"\xe2": tuple(range(0x98, 0x9F)),
                    b"\xe2\x83": (0xA3,),
                    b"\xe2\x8c": (0x9A, 0x9B),
                    b"\xe2\x8f": tuple(range(0xA9, 0xB4)) + (0xB8, 0xB9, 0xBA),
                    b"\xe2\xac": (0x9B, 0x9C),
                    b"\xe2\xad": (0x90, 0x95),
                    b"\xef\xb8": (0x8F,),
                },
                pair_checks={
                    b"\xe2": (
                        (0x83, 0x8C, 0x8F, 0xAC, 0xAD),
                        _contains_emoji_bytes,
                    ),
                    b"\xef": ((0xB8,), _contains_emoji_bytes),
                },
            )
        elif preset == "ascii_only":
            for tid, tx in self.texts.items():
                if tid in self.special_ids:
                    continue
                rb = self.raw_bytes.get(tid, b"")
                if any(ord(ch) > 0x7F for ch in tx) or any(b >= 0x80 for b in rb):
                    static_ids.append(tid)
        elif preset == "no_cjk":
            for tid, tx in self.texts.items():
                if tid in self.special_ids:
                    continue
                rb = self.raw_bytes.get(tid, b"")
                if any(is_cjk_codepoint(ord(ch)) for ch in tx) or _contains_cjk_bytes(rb):
                    static_ids.append(tid)
            cont_all = tuple(range(0x80, 0xC0))
            guard = self._build_guard(
                {
                    b"\xe3": tuple(range(0x80, 0x84)) + tuple(range(0x90, 0xC0)),
                    b"\xe4": tuple(range(0x80, 0xB7)) + tuple(range(0xB8, 0xC0)),
                    b"\xe5": cont_all,
                    b"\xe6": cont_all,
                    b"\xe7": cont_all,
                    b"\xe8": cont_all,
                    b"\xe9": cont_all,
                    b"\xea": tuple(range(0xB0, 0xC0)),
                    b"\xeb": cont_all,
                    b"\xec": cont_all,
                    b"\xed": tuple(range(0x80, 0x9E)),
                    b"\xed\x9e": tuple(range(0x80, 0xB0)),
                    b"\xef": tuple(range(0xA4, 0xAC)) + tuple(range(0xBC, 0xBF)),
                    b"\xef\xbf": tuple(range(0x80, 0xB0)),
                    b"\xf0": tuple(range(0xA0, 0xB0)),
                },
                pair_checks={
                    b"\xed": ((0x9E,), _contains_cjk_bytes),
                    b"\xef": ((0xBF,), _contains_cjk_bytes),
                },
            )
        else:
            raise ValueError(f"unknown preset {preset!r}")

        res = (tuple(sorted(static_ids)), guard)
        with _VOCAB_LOCK:
            self._preset_cache[preset] = res
        return res

    def _build_guard(
        self,
        spec: Mapping[bytes, Sequence[int]],
        *,
        pair_checks: Mapping[bytes, tuple[Sequence[int], Callable[[bytes], bool]]]
        | None = None,
    ) -> dict[bytes, tuple[int, ...]]:
        buckets: dict[bytes, set[int]] = {}
        for prefix, bad_bytes in spec.items():
            slot = buckets.setdefault(prefix, set())
            for b in bad_bytes:
                slot.update(self.by_first_byte.get(b, ()))
        if pair_checks:
            for prefix, (lead_bytes, pred) in pair_checks.items():
                slot = buckets.setdefault(prefix, set())
                for b1 in lead_bytes:
                    for tid in self.by_first_byte.get(b1, ()):
                        rb = self.raw_bytes.get(tid, b"")
                        if len(rb) >= 2 and pred(prefix + rb[:2]):
                            slot.add(tid)
        return {
            prefix: tuple(sorted(ids))
            for prefix, ids in buckets.items()
            if ids
        }


_VOCAB_LOCK = threading.RLock()
_VOCAB_CACHE: weakref.WeakKeyDictionary[Any, VocabTable] = weakref.WeakKeyDictionary()
# Bounded strong-ref fallback only for non-weakrefable tokenizer stubs so
# GC + address reuse cannot cause id() ABA collisions.
_VOCAB_FALLBACK_CACHE: list[tuple[Any, VocabTable]] = []


def vocab_table(tokenizer: Any) -> VocabTable:
    """Return the cached :class:`VocabTable` for ``tokenizer``."""
    inner = _inner_tokenizer(tokenizer)
    with _VOCAB_LOCK:
        try:
            cached = _VOCAB_CACHE.get(inner)
            if cached is not None:
                return cached
            table = VocabTable(tokenizer)
            _VOCAB_CACHE[inner] = table
            return table
        except TypeError:
            for idx, (obj, tbl) in enumerate(_VOCAB_FALLBACK_CACHE):
                if obj is inner:
                    if idx != len(_VOCAB_FALLBACK_CACHE) - 1:
                        _VOCAB_FALLBACK_CACHE.append(_VOCAB_FALLBACK_CACHE.pop(idx))
                    return tbl
            table = VocabTable(tokenizer)
            if len(_VOCAB_FALLBACK_CACHE) >= 16:
                _VOCAB_FALLBACK_CACHE.pop(0)
            _VOCAB_FALLBACK_CACHE.append((inner, table))
            return table


# ---------------------------------------------------------------------------
# Text / phrase expansion
# ---------------------------------------------------------------------------


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    return [int(t) for t in ids]


def expand_text_variants(text: str, *, match: str = "auto") -> list[str]:
    """Return the string variants to match for ``text``."""
    if match == "exact":
        return [text]
    bases = [text]
    stripped = text.lstrip(" \t\n")
    if stripped and any(ch.isalpha() for ch in stripped):
        lead = text[: len(text) - len(stripped)]
        for cand in (
            stripped.lower(),
            stripped.upper(),
            stripped[:1].lower() + stripped[1:],
            stripped[:1].upper() + stripped[1:].lower(),
            stripped[:1].upper() + stripped[1:],
        ):
            full = lead + cand
            if full not in bases:
                bases.append(full)
    out: list[str] = []
    seen: set[str] = set()
    for base in bases:
        cands = [base]
        if not base[0].isspace():
            cands.extend([" " + base, "\n" + base])
        for c in cands:
            if c not in seen:
                seen.add(c)
                out.append(c)
    return out


_TEXT_RULE_CACHE_MAX = 512


def compile_text_rule(
    tokenizer: Any,
    text: str,
    bias: float,
    *,
    match: str = "auto",
    table: VocabTable | None = None,
) -> tuple[dict[int, float], list[tuple[tuple[int, ...], int, float]]]:
    """Compile a text/phrase bias into ``(static_token_biases, phrase_rules)``.

    Single-token variants become static biases; multi-token variants become
    ``(prefix_ids, final_id, bias)`` entries for :class:`PrefixTrieBiasProcessor`.
    Results are cached (bias-independent) on the tokenizer's :class:`VocabTable`.
    """
    tbl = table or vocab_table(tokenizer)
    cache_key = (text, match)
    with _VOCAB_LOCK:
        cached = tbl._text_rule_cache.get(cache_key)
        if cached is not None:
            tbl._text_rule_cache.move_to_end(cache_key)
            s_ids, p_keys = cached
            return (
                {tid: bias for tid in s_ids},
                [(pref, final, bias) for pref, final in p_keys],
            )

    variants = expand_text_variants(text, match=match)
    static_set: set[int] = set()
    phrase_keys_raw: dict[tuple[tuple[int, ...], int], None] = {}

    for v in variants:
        ids = _encode_no_special(tokenizer, v)
        if not ids:
            continue
        if len(ids) == 1:
            tid = ids[0]
            if match == "exact" or tid not in tbl.special_ids:
                piece = tbl.texts.get(tid, "")
                # Guard against tokenizers that drop unknown characters and
                # return a bare whitespace or partial fragment as a single id.
                if not v.strip() or piece.strip().lower() == v.strip().lower():
                    static_set.add(tid)
        else:
            phrase_keys_raw[(tuple(ids[:-1]), ids[-1])] = None

    # For single-word auto rules, also look up alternate BPE forms (e.g. tab or
    # newline prefix) via the O(1) lazy word index without rescanning the vocab.
    if match == "auto" and text.strip() and not any(ch.isspace() for ch in text.strip()):
        widx = tbl.word_index()
        for word in {v.lstrip(" \n") for v in variants}:
            static_set.update(widx.get(word, ()))

    # Drop multi-token variants whose final token is already statically biased
    # by the same rule (for example SPM adding a bare space token ahead of a
    # single-token word), and drop longer prefixes when a strict suffix already
    # targets the same final token (for example ("\n", "As", " an") -> " AI"
    # alongside ("As", " an") -> " AI"), so a token is never double-counted.
    phrase_key_set = set(phrase_keys_raw)
    filtered_phrases = tuple(
        (pref, final)
        for pref, final in phrase_keys_raw
        if final not in static_set
        and not any((pref[i:], final) in phrase_key_set for i in range(1, len(pref)))
    )
    static_tuple = tuple(sorted(static_set))

    with _VOCAB_LOCK:
        tbl._text_rule_cache[cache_key] = (static_tuple, filtered_phrases)
        tbl._text_rule_cache.move_to_end(cache_key)
        while len(tbl._text_rule_cache) > _TEXT_RULE_CACHE_MAX:
            tbl._text_rule_cache.popitem(last=False)

    return (
        {tid: bias for tid in static_tuple},
        [(pref, final, bias) for pref, final in filtered_phrases],
    )


# ---------------------------------------------------------------------------
# Byte-suffix completion matching for negative text rules
# ---------------------------------------------------------------------------


def _byte_prefix_upper_bound(rem: bytes) -> bytes | None:
    """Return the exclusive upper bound for byte strings starting with ``rem``,
    or ``None`` when ``rem`` is all ``0xFF`` bytes."""
    for i in range(len(rem) - 1, -1, -1):
        if rem[i] < 0xFF:
            return rem[:i] + bytes([rem[i] + 1])
    return None


def _is_ascii_word_byte(b: int) -> bool:
    return (48 <= b <= 57) or (65 <= b <= 90) or (97 <= b <= 122) or b == 95


_BYTE_RULE_CACHE_MAX = 4096


def _is_unspaced_script(cp: int) -> bool:
    """True for scripts written without spaces between words (CJK, Kana,
    Hangul, Bopomofo, Thai, Lao, Tibetan, Myanmar, Khmer, Tai, Yi)."""
    if (
        0xFF10 <= cp <= 0xFF19
        or 0xFF21 <= cp <= 0xFF3A
        or 0xFF41 <= cp <= 0xFF5A
    ):
        return False
    if is_cjk_codepoint(cp):
        return True
    return (
        0x0E00 <= cp <= 0x109F
        or 0x1100 <= cp <= 0x11FF
        or 0x1780 <= cp <= 0x17FF
        or 0x1950 <= cp <= 0x19FF
        or 0x1A20 <= cp <= 0x1AAF
        or 0x3100 <= cp <= 0x318F
        or 0x31A0 <= cp <= 0x31BF
        or 0x31F0 <= cp <= 0x31FF
        or 0xA000 <= cp <= 0xA4CF
        or 0xA960 <= cp <= 0xA97F
        or 0xA9E0 <= cp <= 0xA9FF
        or 0xAA60 <= cp <= 0xAADF
        or 0xD7B0 <= cp <= 0xD7FF
        or 0x1AFF0 <= cp <= 0x1B16F
        or 0x30000 <= cp <= 0x323AF
    )


def _is_word_char(ch: str) -> bool:
    if ch == "_":
        return True
    return ch.isalnum() and not _is_unspaced_script(ord(ch))


def _is_word_byte_before(buf: bytes, pos: int) -> bool:
    if pos <= 0:
        return False
    b = buf[pos - 1]
    if b < 0x80:
        return _is_ascii_word_byte(b)
    start = pos - 1
    while start > 0 and pos - start < 4 and (buf[start] & 0xC0) == 0x80:
        start -= 1
    try:
        ch = buf[start:pos].decode("utf-8")
    except UnicodeDecodeError:
        return True
    return len(ch) == 1 and _is_word_char(ch)


def _is_word_byte_after(buf: bytes, pos: int) -> bool:
    n = len(buf)
    if pos >= n:
        return False
    b = buf[pos]
    if b < 0x80:
        return _is_ascii_word_byte(b)
    if (b & 0xE0) == 0xC0:
        width = 2
    elif (b & 0xF0) == 0xE0:
        width = 3
    elif (b & 0xF8) == 0xF0:
        width = 4
    else:
        return True
    end = pos + width
    if end > n:
        return True
    try:
        ch = buf[pos:end].decode("utf-8")
    except UnicodeDecodeError:
        return True
    return len(ch) == 1 and _is_word_char(ch)


def _scan_token_interior(
    wb: bytes,
    wlen: int,
    b: bytes,
    lead_b: bool,
    trail_b: bool,
) -> bool:
    """True when ``wb`` occurs at offset >= 1 inside ``b`` with valid bounds."""
    pos = 1
    while True:
        j = b.find(wb, pos)
        if j < 0:
            return False
        if (not lead_b or not _is_word_byte_before(b, j)) and (
            not trail_b or not _is_word_byte_after(b, j + wlen)
        ):
            return True
        pos = j + 1


@dataclass(frozen=True)
class _CompiledByteRule:
    """Bias-independent byte-suffix completion tables for one text rule."""

    by_prefix: dict[tuple[bytes, bool], tuple[int, ...]]
    static_ids: tuple[int, ...]
    max_word_len: int


def _compile_byte_suffix_rule(
    tokenizer: Any,
    text: str,
    *,
    match: str = "auto",
    table: VocabTable | None = None,
) -> _CompiledByteRule:
    """Compile a negative text rule into byte-suffix completion tables cached
    on ``table``. Both ``auto`` and ``exact`` enforce word boundaries (treating
    unspaced scripts such as CJK and Thai as boundaries). ``auto`` expands case
    variants and strips outer whitespace, while ``exact`` matches literal text."""
    tbl = table or vocab_table(tokenizer)
    cache_key = (text, match)
    with _VOCAB_LOCK:
        cached = tbl._byte_rule_cache.get(cache_key)
        if cached is not None:
            tbl._byte_rule_cache.move_to_end(cache_key)
            return cached

    if not text:
        empty = _CompiledByteRule(by_prefix={}, static_ids=(), max_word_len=0)
        with _VOCAB_LOCK:
            tbl._byte_rule_cache[cache_key] = empty
            tbl._byte_rule_cache.move_to_end(cache_key)
            while len(tbl._byte_rule_cache) > _BYTE_RULE_CACHE_MAX:
                tbl._byte_rule_cache.popitem(last=False)
        return empty
    if match == "exact":
        raw_words = [text]
    else:
        stripped_variants = [
            v.strip() for v in expand_text_variants(text, match=match) if v.strip()
        ]
        raw_words = stripped_variants if stripped_variants else [text]

    word_entries: list[tuple[bytes, bool, bool]] = []
    seen_words: set[bytes] = set()
    for w_str in raw_words:
        wb = w_str.encode("utf-8")
        if not wb or wb in seen_words:
            continue
        seen_words.add(wb)
        lead_b = _is_word_byte_after(wb, 0)
        trail_b = _is_word_byte_before(wb, len(wb))
        word_entries.append((wb, lead_b, trail_b))

    if not word_entries:
        empty = _CompiledByteRule(by_prefix={}, static_ids=(), max_word_len=0)
        with _VOCAB_LOCK:
            tbl._byte_rule_cache[cache_key] = empty
            tbl._byte_rule_cache.move_to_end(cache_key)
            while len(tbl._byte_rule_cache) > _BYTE_RULE_CACHE_MAX:
                tbl._byte_rule_cache.popitem(last=False)
        return empty

    keys, tids = tbl.sorted_bytes_index()
    haystack, starts, htids, sep_tokens = tbl.bytes_haystack_index()
    prefix_sets: dict[tuple[bytes, bool], set[int]] = {}
    static_set: set[int] = set()

    for wb, lead_b, trail_b in word_entries:
        wlen = len(wb)
        # k = 0 covers tokens starting with the word itself (boundary-checked
        # against the preceding decoded bytes at runtime).
        for k in range(wlen):
            rem = wb[k:]
            rlen = len(rem)
            lo = bisect.bisect_left(keys, rem)
            hi_bound = _byte_prefix_upper_bound(rem)
            hi = len(keys) if hi_bound is None else bisect.bisect_left(keys, hi_bound)
            if lo >= hi:
                continue
            pkey = (wb[:k], lead_b)
            slot = prefix_sets.setdefault(pkey, set())
            if not trail_b:
                slot.update(tids[lo:hi])
            else:
                for i in range(lo, hi):
                    b = keys[i]
                    if len(b) == rlen or not _is_word_byte_after(b, rlen):
                        slot.add(tids[i])

        # Also catch full occurrences starting inside a single token (j >= 1).
        if b"\x00" in wb:
            for b, tid in zip(keys, tids):
                if len(b) > wlen and _scan_token_interior(wb, wlen, b, lead_b, trail_b):
                    static_set.add(tid)
        else:
            cur = 0
            while True:
                pos = haystack.find(wb, cur)
                if pos < 0:
                    break
                ti = bisect.bisect_right(starts, pos) - 1
                tok_start = starts[ti]
                tok_end = starts[ti + 1] - 1
                if pos > tok_start:
                    if (not lead_b or not _is_word_byte_before(haystack, pos)) and (
                        not trail_b or not _is_word_byte_after(haystack, pos + wlen)
                    ):
                        static_set.add(htids[ti])
                        cur = tok_end + 1
                        continue
                cur = pos + 1
            for b, tid in sep_tokens:
                if len(b) > wlen and _scan_token_interior(wb, wlen, b, lead_b, trail_b):
                    static_set.add(tid)

    compiled = _CompiledByteRule(
        by_prefix={pk: tuple(sorted(ids)) for pk, ids in prefix_sets.items() if ids},
        static_ids=tuple(sorted(static_set)),
        max_word_len=max(len(wb) for wb, _lb, _tb in word_entries),
    )
    with _VOCAB_LOCK:
        tbl._byte_rule_cache[cache_key] = compiled
        tbl._byte_rule_cache.move_to_end(cache_key)
        while len(tbl._byte_rule_cache) > _BYTE_RULE_CACHE_MAX:
            tbl._byte_rule_cache.popitem(last=False)
    return compiled


# ---------------------------------------------------------------------------
# Runtime logits processors (stateless/history-based for MTP compatibility)
# ---------------------------------------------------------------------------


def _safe_bias_array(val: mx.array, dtype: Any) -> mx.array:
    import mlx.core as mx

    if dtype == mx.float16:
        return mx.clip(val, -_F16_MAX_BIAS, _F16_MAX_BIAS).astype(dtype)
    return val.astype(dtype)


def _safe_bias_scalar(val: float, dtype: Any) -> mx.array:
    import mlx.core as mx

    if dtype == mx.float16:
        val = max(-_F16_MAX_BIAS, min(_F16_MAX_BIAS, val))
    return mx.array(val, dtype=dtype)


class StaticBiasProcessor:
    """Add a precompiled sparse bias vector to logits."""

    def __init__(self, biases: Mapping[int, float]):
        import mlx.core as mx

        items = sorted((int(k), float(v)) for k, v in biases.items() if v != 0.0)
        self.biases = dict(items)
        self._id_list: tuple[int, ...] = tuple(k for k, _ in items)
        self._max_id: int = items[-1][0] if items else -1
        self._indices = (
            mx.array([k for k, _ in items], dtype=mx.int32) if items else None
        )
        self._values = (
            mx.array([v for _, v in items], dtype=mx.float32) if items else None
        )

    def clone(self) -> StaticBiasProcessor:
        return self

    def __call__(self, _tokens: Any, logits: mx.array) -> mx.array:
        if self._indices is None or self._values is None:
            return logits
        vocab = logits.shape[-1]
        if self._max_id >= vocab:
            cut = bisect.bisect_left(self._id_list, vocab)
            if cut == 0:
                return logits
            idx = self._indices[:cut]
            val = self._values[:cut]
            return logits.at[..., idx].add(_safe_bias_array(val, logits.dtype))
        return logits.at[..., self._indices].add(
            _safe_bias_array(self._values, logits.dtype)
        )


class Utf8ByteGuardProcessor:
    """Stateless UTF-8 byte-fallback guard over the recent token tail.

    Inspects at most the last 4 tokens to reconstruct any trailing incomplete
    UTF-8 byte sequence and bans continuation tokens that would complete a
    blocked codepoint. O(1) no-op on every normal UTF-8 boundary.
    """

    def __init__(
        self,
        raw_bytes: Mapping[int, bytes],
        guard_table: Mapping[bytes, Sequence[int]],
        bias: float = BAN_BIAS,
    ):
        import mlx.core as mx

        self._raw_bytes = raw_bytes
        self._bias = float(bias)
        self._arrays: dict[bytes, tuple[mx.array, tuple[int, ...], int]] = {}
        for prefix, ids in guard_table.items():
            if ids:
                s_ids = tuple(sorted(int(t) for t in ids))
                self._arrays[prefix] = (
                    mx.array(list(s_ids), dtype=mx.int32),
                    s_ids,
                    s_ids[-1],
                )

    def clone(self) -> Utf8ByteGuardProcessor:
        return self

    def __call__(self, tokens: Any, logits: mx.array) -> mx.array:
        if not self._arrays:
            return logits
        tail = _tail_ids(tokens, 4)
        if not tail:
            return logits
        last_bytes = self._raw_bytes.get(tail[-1], b"")
        # Fast path: most tokens end on an ASCII or complete UTF-8 character.
        if not last_bytes or last_bytes[-1] < 0x80:
            return logits
        buf = b"".join(self._raw_bytes.get(t, b"") for t in tail)
        pending = _incomplete_utf8_tail(buf)
        if not pending:
            return logits
        entry = self._arrays.get(pending)
        if entry is None:
            return logits
        idx, id_list, max_id = entry
        vocab = logits.shape[-1]
        if max_id >= vocab:
            cut = bisect.bisect_left(id_list, vocab)
            if cut == 0:
                return logits
            idx = idx[:cut]
        return logits.at[..., idx].add(_safe_bias_scalar(self._bias, logits.dtype))


class PrefixTrieBiasProcessor:
    """Stateless suffix-matched bias processor for multi-token phrases.

    Applies ``bias`` to ``final_id`` only when the token history ends with
    ``prefix_ids``. Works identically on plain decode, batched serve, and MTP
    speculative verify rounds.
    """

    def __init__(self, entries: Sequence[tuple[tuple[int, ...], int, float]]):
        import mlx.core as mx

        grouped: dict[tuple[int, ...], dict[int, float]] = {}
        for prefix, final_id, bias in entries:
            if not prefix or bias == 0.0:
                continue
            slot = grouped.setdefault(tuple(int(t) for t in prefix), {})
            slot[int(final_id)] = slot.get(int(final_id), 0.0) + float(bias)
        self._by_prefix: dict[
            tuple[int, ...], tuple[mx.array, mx.array, tuple[int, ...], int]
        ] = {}
        lengths: set[int] = set()
        for prefix, targets in grouped.items():
            items = sorted((k, v) for k, v in targets.items() if v != 0.0)
            if not items:
                continue
            lengths.add(len(prefix))
            id_list = tuple(k for k, _ in items)
            self._by_prefix[prefix] = (
                mx.array(list(id_list), dtype=mx.int32),
                mx.array([v for _, v in items], dtype=mx.float32),
                id_list,
                id_list[-1],
            )
        self._lengths: tuple[int, ...] = tuple(sorted(lengths))
        self._max_len: int = max(lengths) if lengths else 0

    def clone(self) -> PrefixTrieBiasProcessor:
        return self

    def __call__(self, tokens: Any, logits: mx.array) -> mx.array:
        if not self._by_prefix:
            return logits
        tail = tuple(_tail_ids(tokens, self._max_len))
        if not tail:
            return logits
        n = len(tail)
        vocab = logits.shape[-1]
        for length in self._lengths:
            if n < length:
                break
            hit = self._by_prefix.get(tail[n - length :])
            if hit is None:
                continue
            idx, val, id_list, max_id = hit
            if max_id >= vocab:
                cut = bisect.bisect_left(id_list, vocab)
                if cut == 0:
                    continue
                idx, val = idx[:cut], val[:cut]
            logits = logits.at[..., idx].add(_safe_bias_array(val, logits.dtype))
        return logits


_CACHE_MISS = object()


class ByteSuffixBiasProcessor:
    """Stateless byte-suffix completion matcher for negative text biases.

    Inspects the trailing decoded bytes (stopping at special tokens) and biases
    only the completing token of any tokenization split, merging static and
    completion matches per rule so overlapping hits count once. Works
    identically on plain decode, batched serve, and MTP speculative verify.
    """

    _CACHE_MAX = 512

    def __init__(
        self,
        raw_bytes: Mapping[int, bytes],
        special_ids: frozenset[int],
        rules: Sequence[tuple[_CompiledByteRule, float]],
    ):
        self._raw_bytes = raw_bytes
        self._special_ids = special_ids
        self._rules: tuple[tuple[_CompiledByteRule, float], ...] = tuple(
            (r, float(b)) for r, b in rules if b != 0.0 and (r.by_prefix or r.static_ids)
        )
        # Keep up to max_word_len + 4 bytes so a preceding UTF-8 character is
        # never truncated during boundary checks.
        self._max_buf_bytes = (
            max((r.max_word_len for r, _b in self._rules), default=0) + 4
        )
        self._cache: dict[
            tuple[tuple[tuple[bytes, bool], ...], ...],
            tuple[mx.array, mx.array, tuple[int, ...], int] | None,
        ] = {}

    def clone(self) -> ByteSuffixBiasProcessor:
        out = object.__new__(ByteSuffixBiasProcessor)
        out._raw_bytes = self._raw_bytes
        out._special_ids = self._special_ids
        out._rules = self._rules
        out._max_buf_bytes = self._max_buf_bytes
        out._cache = {}
        return out

    def _compile_entry(
        self, hit_key: tuple[tuple[tuple[bytes, bool], ...], ...]
    ) -> tuple[mx.array, mx.array, tuple[int, ...], int] | None:
        import mlx.core as mx

        merged: dict[int, float] = {}
        for (rule, bias), matched in zip(self._rules, hit_key):
            if not matched and not rule.static_ids:
                continue
            ids: set[int] = set(rule.static_ids)
            for mk in matched:
                ids.update(rule.by_prefix[mk])
            for tid in ids:
                merged[tid] = max(-MAX_BIAS, min(MAX_BIAS, merged.get(tid, 0.0) + bias))
        items = sorted((k, v) for k, v in merged.items() if v != 0.0)
        if not items:
            return None
        id_list = tuple(k for k, _ in items)
        return (
            mx.array(list(id_list), dtype=mx.int32),
            mx.array([v for _, v in items], dtype=mx.float32),
            id_list,
            id_list[-1],
        )

    def __call__(self, tokens: Any, logits: mx.array) -> mx.array:
        if not self._rules:
            return logits
        buf = b""
        raw_bytes = self._raw_bytes
        special_ids = self._special_ids
        limit = self._max_buf_bytes
        for tid in reversed(_tail_ids(tokens, limit)):
            if tid in special_ids:
                break
            rb = raw_bytes.get(tid, b"")
            if rb:
                buf = rb + buf
                if len(buf) >= limit:
                    break
        buf_len = len(buf)
        hit_parts: list[tuple[tuple[bytes, bool], ...]] = []
        any_hit = False
        for rule, _bias in self._rules:
            matched: list[tuple[bytes, bool]] = []
            for pkey in rule.by_prefix:
                pref, lead_b = pkey
                plen = len(pref)
                if buf_len >= plen and (plen == 0 or buf.endswith(pref)):
                    if (
                        not lead_b
                        or buf_len == plen
                        or not _is_word_byte_before(buf, buf_len - plen)
                    ):
                        matched.append(pkey)
            if matched or rule.static_ids:
                any_hit = True
            hit_parts.append(tuple(matched))
        if not any_hit:
            return logits
        hit_key = tuple(hit_parts)
        entry_raw: Any = self._cache.get(hit_key, _CACHE_MISS)
        if entry_raw is _CACHE_MISS:
            entry = self._compile_entry(hit_key)
            if len(self._cache) >= self._CACHE_MAX:
                self._cache.clear()
            self._cache[hit_key] = entry
        else:
            entry = entry_raw
        if entry is None:
            return logits
        idx, val, id_list, max_id = entry
        vocab = logits.shape[-1]
        if max_id >= vocab:
            cut = bisect.bisect_left(id_list, vocab)
            if cut == 0:
                return logits
            idx, val = idx[:cut], val[:cut]
        return logits.at[..., idx].add(_safe_bias_array(val, logits.dtype))


def _tail_ids(tokens: Any, k: int) -> list[int]:
    if tokens is None or k <= 0:
        return []
    if hasattr(tokens, "reshape") and hasattr(tokens, "tolist"):
        flat = tokens.reshape(-1)
        n = int(flat.shape[0])
        if n == 0:
            return []
        return [int(t) for t in flat[max(0, n - k) :].tolist()]
    seq = list(tokens)
    return [int(t) for t in seq[-k:]]


def _is_mx_array(tokens: Any) -> bool:
    import mlx.core as mx

    return isinstance(tokens, mx.array)


def _seq_len(tokens: Any) -> int:
    if tokens is None:
        return 0
    if hasattr(tokens, "reshape") and hasattr(tokens, "shape"):
        return int(tokens.reshape(-1).shape[0])
    return len(tokens)


def _slice_range(tokens: Any, start: int, end: int) -> list[int]:
    """Extract ``tokens[start:end]`` as ``list[int]`` without materializing
    outside ``[start, end)``."""
    if tokens is None or end <= start:
        return []
    lo = max(0, start)
    if hasattr(tokens, "reshape") and hasattr(tokens, "tolist"):
        flat = tokens.reshape(-1)
        n = int(flat.shape[0])
        hi = min(n, end)
        if lo >= hi:
            return []
        raw = flat[lo:hi].tolist()
        if isinstance(raw, list):
            return [int(t) for t in raw]
        return [int(raw)]
    seq = list(tokens)
    hi = min(len(seq), end)
    if lo >= hi:
        return []
    return [int(t) for t in seq[lo:hi]]


def _coerce_id_tail(prompt_ids: Any, keep: int) -> list[int]:
    if prompt_ids is None:
        return []
    n = _seq_len(prompt_ids)
    if n <= 0:
        return []
    return _slice_range(prompt_ids, max(0, n - keep), n)


_TRACKER_SNAP_STRIDE = 64
_TRACKER_RECENT_SNAPS = 32


class ThinkingStateTracker:
    """History-based thinking-block tracker with O(1) incremental forward and
    O(1) MTP rollback snapshots.

    Tracks whether the current decode position is inside a thinking block and
    how many tokens have been generated inside the current block. Assumes a
    single-branch append or tail-rollback token stream (plain decode, serve,
    and MTP verify rounds); callers switching between unrelated histories
    should ``clone()`` a fresh instance. On the first call, records the prompt
    length baseline (matching ``OutputPenalty`` and
    ``ThinkingBudgetProcessor``) so prompt tokens are skipped while
    ``start_in_thinking`` and partial prompt-tail start markers are honored.
    """

    def __init__(
        self,
        *,
        start_seq: Sequence[int] | None,
        end_seq: Sequence[int],
        start_in_thinking: bool = False,
        alt_end_seqs: Sequence[Sequence[int]] = (),
        soft_end_seqs: Sequence[Sequence[int]] = (),
        count_seed: int = 0,
        prompt_ids: Any = None,
    ):
        self.start_seq = tuple(int(t) for t in start_seq) if start_seq else None
        self.end_seq = tuple(int(t) for t in end_seq)
        self.alt_end_seqs = tuple(tuple(int(t) for t in s) for s in alt_end_seqs if s)
        self.soft_end_seqs = tuple(tuple(int(t) for t in s) for s in soft_end_seqs if s)
        self.start_in_thinking = bool(start_in_thinking)
        self.count_seed = int(count_seed) if self.start_in_thinking else 0
        self._tail_max = max(
            len(self.end_seq),
            len(self.start_seq or ()),
            1,
            *(len(s) for s in self.alt_end_seqs),
            *(len(s) for s in self.soft_end_seqs),
        )
        self._init_prompt_tail: list[int] = _coerce_id_tail(
            prompt_ids, max(self._tail_max, 16)
        )
        self._baseline: int | None = None
        self._seed_tail_ids: list[int] = []
        self._prompt_tail_ids: list[int] = []
        # Incremental cache and rollback checkpoints:
        # (pos, in_thinking, count, tail_tuple, block_id, last_closed_count)
        self._cached_gen: list[int] = []
        self._cached_in_thinking: bool = self.start_in_thinking
        self._cached_count: int = self.count_seed
        self._cached_tail: list[int] = []
        self._block_id: int = 0
        self._last_closed_count: int = -1
        self._block_epoch: int = 0
        self._last_common_gen: int = 0
        self._snaps: list[tuple[int, bool, int, tuple[int, ...], int, int]] = []
        self._recent_snaps: list[tuple[int, bool, int, tuple[int, ...], int, int]] = []
        self._last_tokens_obj: Any = None

    def clone(self) -> ThinkingStateTracker:
        return ThinkingStateTracker(
            start_seq=self.start_seq,
            end_seq=self.end_seq,
            start_in_thinking=self.start_in_thinking,
            alt_end_seqs=self.alt_end_seqs,
            soft_end_seqs=self.soft_end_seqs,
            count_seed=self.count_seed,
            prompt_ids=self._init_prompt_tail or None,
        )

    def _init_from_first(self, tokens: Any) -> None:
        keep = max(self._tail_max, 16)
        n = _seq_len(tokens)
        tail_seen = _slice_range(tokens, max(0, n - keep), n)
        self._baseline = n
        # Chunked-prefill callers (mlx_lm.generate_step, single-stream VLM)
        # pass only [prompt_ids[-1]] on step 0. Restore the real prompt tail
        # when prompt_ids was supplied so partial multi-token start markers and
        # boundary checks match full-history serve/MTP.
        if n == 0 and self._init_prompt_tail:
            tail_seen = list(self._init_prompt_tail[-keep:])
        elif (
            n == 1
            and len(self._init_prompt_tail) >= 2
            and tail_seen
            and self._init_prompt_tail[-1] == tail_seen[-1]
        ):
            tail_seen = list(self._init_prompt_tail[-keep:])
        self._prompt_tail_ids = list(tail_seen)
        seen = tail_seen[-self._tail_max :]
        seq = self.start_seq or ()
        seed = seen
        for j in range(len(seq) - 1, 0, -1):
            if len(seen) >= j and seen[-j:] == list(seq[:j]):
                seed = list(seq[:j])
                break
        self._seed_tail_ids = list(seed)
        self._reset_cache()

    def _reset_cache(self) -> None:
        self._cached_gen = []
        self._cached_in_thinking = self.start_in_thinking
        self._cached_count = self.count_seed
        self._cached_tail = list(self._seed_tail_ids)
        self._block_id = 0
        self._last_closed_count = -1
        self._block_epoch += 1
        self._last_common_gen = 0
        self._snaps = []
        self._recent_snaps = []

    def _tail_matches(self, tail: list[int], seq: tuple[int, ...]) -> bool:
        k = len(seq)
        return k > 0 and len(tail) >= k and tail[-k:] == list(seq)

    def _step_one(
        self,
        tid: int,
        in_thinking: bool,
        count: int,
        tail: list[int],
        block_id: int,
        last_closed_count: int,
    ) -> tuple[bool, int, int, int]:
        tail.append(tid)
        if len(tail) > self._tail_max:
            del tail[: -self._tail_max]
        if in_thinking:
            closed = (
                self._tail_matches(tail, self.end_seq)
                or any(self._tail_matches(tail, s) for s in self.alt_end_seqs)
                or any(self._tail_matches(tail, s) for s in self.soft_end_seqs)
            )
            if closed:
                self._block_epoch += 1
                return False, count, block_id + 1, count
            return True, count + 1, block_id, last_closed_count
        if self.start_seq and self._tail_matches(tail, self.start_seq):
            self._block_epoch += 1
            return True, 0, block_id + 1, -1
        # Formats such as Inkling reuse the thinking close marker to end the
        # answer. Clear last_closed_count so answer steering cannot reopen.
        # Never match soft_end_seqs outside thinking (Harmony's
        # <|start|>assistant is part of its answer-channel steer header).
        closed_outside = (
            self._tail_matches(tail, self.end_seq)
            or any(self._tail_matches(tail, s) for s in self.alt_end_seqs)
        )
        if closed_outside:
            return False, count, block_id, -1
        return False, count, block_id, last_closed_count

    def _restore_to(self, common: int) -> None:
        """Roll cached state back to ``common`` using snapshots (O(1) on MTP
        draft rejections, bounded by ``_TRACKER_SNAP_STRIDE`` otherwise)."""
        del self._cached_gen[common:]
        while self._recent_snaps and self._recent_snaps[-1][0] > common:
            self._recent_snaps.pop()
        while self._snaps and self._snaps[-1][0] > common:
            self._snaps.pop()
        snap = None
        if self._recent_snaps and self._recent_snaps[-1][0] <= common:
            snap = self._recent_snaps[-1]
        if self._snaps and (snap is None or self._snaps[-1][0] > snap[0]):
            snap = self._snaps[-1]
        if snap is not None:
            pos, in_t, cnt, tail_t, bid, closed_cnt = snap
            tail = list(tail_t)
        else:
            pos = 0
            in_t = self.start_in_thinking
            cnt = self.count_seed
            tail = list(self._seed_tail_ids)
            bid = 0
            closed_cnt = -1
        for tid in self._cached_gen[pos:common]:
            in_t, cnt, bid, closed_cnt = self._step_one(
                tid, in_t, cnt, tail, bid, closed_cnt
            )
        self._cached_in_thinking = in_t
        self._cached_count = cnt
        self._cached_tail = tail
        self._block_id = bid
        self._last_closed_count = closed_cnt

    def _find_common_and_added(
        self, tokens: Any, baseline: int, gen_len: int
    ) -> tuple[int, list[int]]:
        cached_n = len(self._cached_gen)
        # Small sequences: check directly in full so synthetic unit tests that
        # replace interior tokens are always caught with negligible cost.
        if gen_len <= 128 and cached_n <= 128:
            gen = _slice_range(tokens, baseline, baseline + gen_len)
            lim = min(cached_n, len(gen))
            common = 0
            while common < lim and self._cached_gen[common] == gen[common]:
                common += 1
            return common, gen[common:]

        # Fast forward-append probe: slice only the trailing 8 tokens + delta.
        if gen_len >= cached_n and cached_n > 0:
            w = min(8, cached_n)
            probe = _slice_range(
                tokens, baseline + cached_n - w, baseline + gen_len
            )
            if probe[:w] == self._cached_gen[cached_n - w :]:
                return cached_n, probe[w:]

        # Rollback / divergence: walk backwards in doubling windows from the
        # overlap boundary so MTP rejections (<= 16 tokens) resolve in 1 slice.
        k = min(cached_n, gen_len)
        hi = k
        step = 16
        common = 0
        while hi > 0:
            lo = max(0, hi - step)
            seg = _slice_range(tokens, baseline + lo, baseline + hi)
            ref = self._cached_gen[lo:hi]
            if seg == ref:
                common = hi
                break
            first_bad = next(
                (idx for idx, (a, b) in enumerate(zip(seg, ref)) if a != b),
                len(seg),
            )
            if lo == 0 or first_bad >= 8:
                common = lo + first_bad
                break
            hi = lo + first_bad
            step = min(step * 2, 4096)

        added = _slice_range(tokens, baseline + common, baseline + gen_len)
        return common, added

    def _advance(self, tokens: Any) -> None:
        # Fast O(1) reuse when multiple processors inspect the exact same
        # immutable MLX token array during the same decode step. Never match
        # mutable np.ndarray or list objects by identity.
        is_mx = _is_mx_array(tokens)
        if is_mx and tokens is self._last_tokens_obj and self._baseline is not None:
            return
        if self._baseline is None:
            self._init_from_first(tokens)
        assert self._baseline is not None
        n = _seq_len(tokens)
        gen_len = max(0, n - self._baseline)
        cached_n = len(self._cached_gen)
        common, added = self._find_common_and_added(tokens, self._baseline, gen_len)
        self._last_common_gen = common
        if common < cached_n:
            self._restore_to(common)
        if added:
            in_t = self._cached_in_thinking
            cnt = self._cached_count
            tail = self._cached_tail
            bid = self._block_id
            closed_cnt = self._last_closed_count
            pos = len(self._cached_gen)
            for tid in added:
                in_t, cnt, bid, closed_cnt = self._step_one(
                    tid, in_t, cnt, tail, bid, closed_cnt
                )
                pos += 1
                self._cached_gen.append(tid)
                snap = (pos, in_t, cnt, tuple(tail), bid, closed_cnt)
                self._recent_snaps.append(snap)
                if len(self._recent_snaps) > _TRACKER_RECENT_SNAPS:
                    del self._recent_snaps[: -_TRACKER_RECENT_SNAPS]
                if pos % _TRACKER_SNAP_STRIDE == 0:
                    self._snaps.append(snap)
            self._cached_in_thinking = in_t
            self._cached_count = cnt
            self._block_id = bid
            self._last_closed_count = closed_cnt
        self._last_tokens_obj = tokens if is_mx else None

    def state(self, tokens: Any) -> tuple[bool, int, int]:
        """Return ``(in_thinking, block_count, baseline)`` for ``tokens``."""
        self._advance(tokens)
        assert self._baseline is not None
        return self._cached_in_thinking, self._cached_count, self._baseline

    def state_with_gen(
        self, tokens: Any
    ) -> tuple[bool, int, list[int], list[int]]:
        """Return ``(in_thinking, block_count, gen_ids, prompt_tail_ids)``."""
        self._advance(tokens)
        return (
            self._cached_in_thinking,
            self._cached_count,
            self._cached_gen,
            self._prompt_tail_ids,
        )


class ScopedLogitsProcessor:
    """Run ``inner`` only when the active thinking/answer scope matches."""

    def __init__(
        self,
        inner: Callable[[Any, mx.array], mx.array],
        *,
        scope: str,
        tracker: ThinkingStateTracker,
    ):
        if scope not in ("thinking", "answer"):
            raise ValueError(f"ScopedLogitsProcessor scope must be thinking/answer, got {scope!r}")
        self.inner = inner
        self.scope = scope
        self.tracker = tracker

    def clone(self) -> ScopedLogitsProcessor:
        clone_fn = getattr(self.inner, "clone", None)
        inner_clone = clone_fn() if callable(clone_fn) else self.inner
        return ScopedLogitsProcessor(
            inner_clone, scope=self.scope, tracker=self.tracker.clone()
        )

    def __call__(self, tokens: Any, logits: mx.array) -> mx.array:
        in_thinking, _cnt, _base = self.tracker.state(tokens)
        want = in_thinking if self.scope == "thinking" else (not in_thinking)
        if not want:
            return logits
        return self.inner(tokens, logits)


# ---------------------------------------------------------------------------
# End-to-end compilation & preview
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RulePreview:
    """Summary of what a symbolic rule resolves to on a specific tokenizer."""

    rule: BiasRuleSpec
    static_tokens: tuple[tuple[int, str, float], ...]
    phrase_sequences: tuple[tuple[tuple[int, ...], int, str, float], ...]
    has_utf8_guard: bool
    utf8_guard_prefixes: int
    has_completion_guard: bool = False
    completion_prefixes: int = 0


def preview_bias_rule(tokenizer: Any, raw_rule: Any) -> RulePreview:
    """Compile one rule against ``tokenizer`` and return a human-inspectable
    :class:`RulePreview` (used by ``gmlx tokenize --preview-rule``)."""
    spec = parse_bias_rule(raw_rule)
    tbl = vocab_table(tokenizer)
    if spec.preset is not None:
        static_ids, guard = tbl.preset_matches(spec.preset)
        static_rows = tuple(
            (tid, tbl.texts.get(tid, ""), spec.bias) for tid in static_ids
        )
        active_guard = bool(guard) and spec.bias != 0.0
        return RulePreview(
            rule=spec,
            static_tokens=static_rows,
            phrase_sequences=(),
            has_utf8_guard=active_guard,
            utf8_guard_prefixes=len(guard) if active_guard else 0,
        )
    assert spec.text is not None
    if spec.bias < 0.0:
        compiled = _compile_byte_suffix_rule(
            tokenizer, spec.text, match=spec.match, table=tbl
        )
        merged_static = sorted(
            set(compiled.static_ids)
            | set(compiled.by_prefix.get((b"", True), ()))
            | set(compiled.by_prefix.get((b"", False), ()))
        )
        static_rows = tuple(
            (tid, tbl.texts.get(tid, ""), spec.bias) for tid in merged_static
        )
        non_empty = {pref for pref, _lb in compiled.by_prefix if pref}
        has_guard = bool(non_empty) or bool(compiled.by_prefix.get((b"", True)))
        return RulePreview(
            rule=spec,
            static_tokens=static_rows,
            phrase_sequences=(),
            has_utf8_guard=False,
            utf8_guard_prefixes=0,
            has_completion_guard=has_guard,
            completion_prefixes=len(non_empty),
        )
    static_map, phrases = compile_text_rule(
        tokenizer, spec.text, spec.bias, match=spec.match, table=tbl
    )
    static_rows = tuple(
        (tid, tbl.texts.get(tid, ""), b) for tid, b in sorted(static_map.items())
    )
    phrase_rows = tuple(
        (pref, final, tokenizer.decode(list(pref) + [final]), b)
        for pref, final, b in phrases
    )
    return RulePreview(
        rule=spec,
        static_tokens=static_rows,
        phrase_sequences=phrase_rows,
        has_utf8_guard=False,
        utf8_guard_prefixes=0,
    )


def _resolve_tracker(
    tokenizer: Any,
    *,
    start_in_thinking: bool = False,
    start_token: str | None = None,
    end_token: str | None = None,
    prompt: Any = None,
    prompt_ids: Any = None,
) -> ThinkingStateTracker | None:
    from .thinking_budget import (
        _thinking_token_seqs,
        alias_end_seqs,
        soft_end_seqs,
    )

    start_seq, end_seq = _thinking_token_seqs(
        tokenizer, start_token, end_token,
        prompt if prompt is not None else prompt_ids,
    )
    if not end_seq:
        return None
    return ThinkingStateTracker(
        start_seq=start_seq,
        end_seq=end_seq,
        start_in_thinking=start_in_thinking,
        alt_end_seqs=alias_end_seqs(tokenizer, end_seq),
        soft_end_seqs=soft_end_seqs(tokenizer, start_seq),
        prompt_ids=prompt_ids,
    )


def make_bias_rule_processors(
    tokenizer: Any,
    *,
    bias_rules: Any = None,
    text_bias: Any = None,
    start_in_thinking: bool = False,
    thinking_start_token: str | None = None,
    thinking_end_token: str | None = None,
    prompt: str | None = None,
    prompt_ids: Any = None,
) -> list[Callable[[Any, mx.array], mx.array]]:
    """Compile symbolic ``bias_rules`` and ``text_bias`` into logits processors.

    Rules sharing a ``scope`` are coalesced into at most one static processor,
    one UTF-8 byte-guard processor (per bias value), one prefix-trie processor
    for positive multi-token text rules, and one byte-suffix completion
    processor for negative text rules per scope so decode overhead stays
    minimal.
    """
    specs = normalize_bias_rules(bias_rules, text_bias)
    if not specs:
        return []

    tbl = vocab_table(tokenizer)
    by_scope_static: dict[str, dict[int, float]] = {}
    by_scope_phrases: dict[str, list[tuple[tuple[int, ...], int, float]]] = {}
    by_scope_suffix: dict[str, list[tuple[_CompiledByteRule, float]]] = {}
    by_scope_guards: dict[tuple[str, float], dict[bytes, set[int]]] = {}

    for spec in specs:
        if spec.bias == 0.0:
            continue
        scope = spec.scope
        if spec.preset is not None:
            static_ids, guard = tbl.preset_matches(spec.preset)
            slot = by_scope_static.setdefault(scope, {})
            for tid in static_ids:
                prev = slot.get(tid)
                if prev is None or abs(spec.bias) > abs(prev):
                    slot[tid] = spec.bias
            if guard:
                gslot = by_scope_guards.setdefault((scope, spec.bias), {})
                for prefix, ids in guard.items():
                    gslot.setdefault(prefix, set()).update(ids)
        elif spec.bias < 0.0:
            assert spec.text is not None
            compiled = _compile_byte_suffix_rule(
                tokenizer, spec.text, match=spec.match, table=tbl
            )
            if compiled.by_prefix or compiled.static_ids:
                by_scope_suffix.setdefault(scope, []).append((compiled, spec.bias))
        else:
            assert spec.text is not None
            s_map, p_list = compile_text_rule(
                tokenizer, spec.text, spec.bias, match=spec.match, table=tbl
            )
            if s_map:
                slot = by_scope_static.setdefault(scope, {})
                for tid, b in s_map.items():
                    slot[tid] = max(-MAX_BIAS, min(MAX_BIAS, slot.get(tid, 0.0) + b))
            if p_list:
                by_scope_phrases.setdefault(scope, []).extend(p_list)

    need_tracker = any(
        sc in ("thinking", "answer")
        for sc in (
            set(by_scope_static)
            | set(by_scope_phrases)
            | set(by_scope_suffix)
            | {sc for sc, _b in by_scope_guards}
        )
    )
    tracker: ThinkingStateTracker | None = None
    if need_tracker:
        tracker = _resolve_tracker(
            tokenizer,
            start_in_thinking=start_in_thinking,
            start_token=thinking_start_token,
            end_token=thinking_end_token,
            prompt=prompt,
            prompt_ids=prompt_ids,
        )

    def _wrap(
        proc: Callable[[Any, mx.array], mx.array], scope: str
    ) -> Callable[[Any, mx.array], mx.array] | None:
        if scope == "all":
            return proc
        if tracker is None:
            # Non-thinking model: answer scope is always active; thinking scope is a no-op.
            return proc if scope == "answer" else None
        return ScopedLogitsProcessor(proc, scope=scope, tracker=tracker)

    procs: list[Callable[[Any, mx.array], mx.array]] = []
    for scope in BIAS_SCOPES:
        s_raw = by_scope_static.get(scope)
        s_map = {k: v for k, v in s_raw.items() if v != 0.0} if s_raw else None
        if s_map:
            wrapped = _wrap(StaticBiasProcessor(s_map), scope)
            if wrapped is not None:
                procs.append(wrapped)
        for (g_scope, g_bias), g_map in by_scope_guards.items():
            if g_scope != scope:
                continue
            table_frozen = {p: tuple(sorted(ids)) for p, ids in g_map.items() if ids}
            if table_frozen:
                wrapped = _wrap(
                    Utf8ByteGuardProcessor(tbl.raw_bytes, table_frozen, bias=g_bias),
                    scope,
                )
                if wrapped is not None:
                    procs.append(wrapped)
        p_list = by_scope_phrases.get(scope)
        if p_list:
            wrapped = _wrap(PrefixTrieBiasProcessor(p_list), scope)
            if wrapped is not None:
                procs.append(wrapped)
        sf_list = by_scope_suffix.get(scope)
        if sf_list:
            wrapped = _wrap(
                ByteSuffixBiasProcessor(tbl.raw_bytes, tbl.special_ids, sf_list),
                scope,
            )
            if wrapped is not None:
                procs.append(wrapped)

    return procs
