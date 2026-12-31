"""Supervised fine-tuning helpers shared by ``gmlx train``.

Keeps chat-template rendering, prompt-masking validation, target-key
validation, cosine warmup scheduling, and gradient-norm clipping in owned
``gmlx`` code while leaving the vendored mlx-lm trainer untouched.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Iterable
from typing import Any

# The train step cannot replay a layer's dropout mask in the backward
# recompute, so the recompute would see a fresh one.
CHECKPOINT_DROPOUT = (
    "--grad-checkpoint recomputes each layer under a fresh dropout mask; "
    "use it with --dropout 0"
)

_FORBIDDEN_KEY_EXACT = frozenset(
    {
        "lm_head",
        "output",
        "output.weight",
        "embed_tokens",
        "token_embd",
        "token_embd.weight",
    }
)
_FORBIDDEN_KEY_SUFFIXES = (
    ".lm_head",
    ".output",
    ".output.weight",
    ".embed_tokens",
    ".token_embd",
    ".token_embd.weight",
)
_THINKING_CHOICES = ("on", "off", "adaptive")
_LR_SCHEDULE_CHOICES = ("constant", "cosine")
_PROBE_EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max", "none", "off")
_UNSUPPORTED_EFFORT_SENTINEL = "__gmlx_unsupported_effort__"


class SFTConfigError(ValueError):
    """Invalid SFT configuration, template control, or dataset format."""


def _require_int(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SFTConfigError(f"{name} must be an integer, got {value!r}")
    if value < minimum:
        if minimum == 0:
            raise SFTConfigError(
                f"{name} must be a non-negative integer, got {value!r}"
            )
        raise SFTConfigError(f"{name} must be at least {minimum}, got {value}")
    return value


def _require_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SFTConfigError(f"{name} must be a finite number, got {value!r}")
    val = float(value)
    if not math.isfinite(val):
        raise SFTConfigError(f"{name} must be finite, got {value!r}")
    return val


def normalize_sft_keys(keys: Iterable[str] | None) -> tuple[str, ...] | None:
    """Validate and normalize LoRA target module keys for ``gmlx train``."""
    from gmlx.tune.lora import is_all_keys, validate_keys_arg

    if keys is None:
        return None
    try:
        parts = validate_keys_arg(keys, flag="--keys")
    except ValueError as exc:
        raise SFTConfigError(str(exc)) from None
    assert parts is not None
    if is_all_keys(parts):
        return parts
    bad = [
        k
        for k in parts
        if k in _FORBIDDEN_KEY_EXACT or k.endswith(_FORBIDDEN_KEY_SUFFIXES)
    ]
    if bad:
        raise SFTConfigError(
            f"gmlx train cannot adapt output head or embedding keys {bad}; "
            "remove them from --keys"
        )
    return parts


def validate_sft_config(
    *,
    iters: int,
    batch_size: int,
    max_seq_length: int,
    learning_rate: float,
    dropout: float,
    grad_checkpoint: bool,
    keys: Iterable[str] | None = None,
    thinking: str | None = None,
    reasoning_effort: str | None = None,
    lr_schedule: str = "constant",
    warmup_steps: int = 0,
    min_lr_ratio: float | None = None,
    grad_clip: float = 0.0,
    rank: int | None = None,
    scale: float | None = None,
    num_layers: int | None = None,
    val_batches: int | None = None,
    steps_per_report: int | None = None,
    steps_per_eval: int | None = None,
) -> tuple[tuple[str, ...] | None, float]:
    """Validate all SFT knobs before loading the base model.

    Returns ``(normalized_keys, resolved_min_lr_ratio)``.
    """
    drop = _require_float(dropout, "--dropout")
    if not 0.0 <= drop < 1.0:
        raise SFTConfigError(
            f"--dropout must be at least 0 and below 1, got {dropout!r}"
        )
    if grad_checkpoint and drop > 0.0:
        raise SFTConfigError(CHECKPOINT_DROPOUT)
    iters_i = _require_int(iters, "--iters", minimum=1)
    _require_int(batch_size, "--batch-size", minimum=1)
    _require_int(max_seq_length, "--max-seq-length", minimum=2)
    if rank is not None:
        _require_int(rank, "--rank", minimum=1)
    if scale is not None:
        sc = _require_float(scale, "--scale")
        if sc <= 0.0:
            raise SFTConfigError(
                f"--scale must be finite and above 0, got {scale!r}"
            )
    if num_layers is not None:
        _require_int(num_layers, "--num-layers", minimum=0)
    if val_batches is not None:
        _require_int(val_batches, "--val-batches", minimum=-1)
    if steps_per_report is not None:
        _require_int(steps_per_report, "--steps-per-report", minimum=1)
    if steps_per_eval is not None:
        _require_int(steps_per_eval, "--steps-per-eval", minimum=1)
    lr = _require_float(learning_rate, "--learning-rate")
    if lr <= 0.0:
        raise SFTConfigError(
            f"--learning-rate must be finite and above 0, got {learning_rate}"
        )
    if lr_schedule not in _LR_SCHEDULE_CHOICES:
        raise SFTConfigError(
            f"--lr-schedule must be 'constant' or 'cosine', got {lr_schedule!r}"
        )
    warm_i = _require_int(warmup_steps, "--warmup-steps", minimum=0)
    if warm_i > 0 and warm_i >= iters_i:
        raise SFTConfigError(
            f"--warmup-steps ({warm_i}) must be less than --iters ({iters_i})"
        )
    if min_lr_ratio is not None:
        if lr_schedule != "cosine":
            raise SFTConfigError("--min-lr-ratio requires --lr-schedule cosine")
        ratio = _require_float(min_lr_ratio, "--min-lr-ratio")
        if not 0.0 <= ratio <= 1.0:
            raise SFTConfigError(
                f"--min-lr-ratio must be finite and in [0, 1], got {min_lr_ratio}"
            )
    else:
        ratio = 0.1
    clip = _require_float(grad_clip, "--grad-clip")
    if clip < 0.0:
        raise SFTConfigError(
            f"--grad-clip must be finite and >= 0, got {grad_clip}"
        )
    if thinking is not None and thinking not in _THINKING_CHOICES:
        raise SFTConfigError(
            f"--thinking must be 'on', 'off', or 'adaptive', got {thinking!r}"
        )
    if reasoning_effort is not None and (
        not isinstance(reasoning_effort, str) or not reasoning_effort.strip()
    ):
        raise SFTConfigError(
            f"--reasoning-effort must be a non-empty string, got {reasoning_effort!r}"
        )
    norm_keys = normalize_sft_keys(keys)
    return norm_keys, ratio


def _common_prefix_len_str(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def _probe_messages_for_template(
    template: str,
    extra: dict[str, Any],
    *,
    bos_token: str = "",
    eos_token: str = "",
) -> list[dict[str, Any]]:
    from jinja2 import TemplateError
    from transformers.utils.chat_template_utils import render_jinja_template

    plain = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "y"},
    ]
    try:
        render_jinja_template(
            [plain],
            chat_template=template,
            add_generation_prompt=False,
            bos_token=bos_token,
            eos_token=eos_token,
            **extra,
        )
        return plain
    except TemplateError:
        with_rc = [
            {"role": "user", "content": "x"},
            {"role": "assistant", "content": "y", "reasoning_content": "r"},
        ]
        try:
            render_jinja_template(
                [with_rc],
                chat_template=template,
                add_generation_prompt=False,
                bos_token=bos_token,
                eos_token=eos_token,
                **extra,
            )
            return with_rc
        except TemplateError:
            return plain


def _render_sft_signature(
    template: str,
    probe_msgs: list[dict[str, Any]],
    extra: dict[str, Any],
    *,
    mask_prompt: bool,
    bos_token: str = "",
    eos_token: str = "",
) -> tuple[str, ...]:
    from transformers.utils.chat_template_utils import render_jinja_template

    full = render_jinja_template(
        [probe_msgs],
        chat_template=template,
        add_generation_prompt=False,
        bos_token=bos_token,
        eos_token=eos_token,
        **extra,
    )[0][0]
    if not mask_prompt:
        return (full,)
    pref = render_jinja_template(
        [probe_msgs[:-1]],
        chat_template=template,
        add_generation_prompt=True,
        bos_token=bos_token,
        eos_token=eos_token,
        **extra,
    )[0][0]
    return (full, full[: _common_prefix_len_str(full, pref)])


def _clean_control_warning(msg: str) -> str:
    msg = msg.removesuffix(" - ignored")
    msg = msg.removesuffix("; the thinking control is likely a no-op")
    msg = msg.removesuffix("; reasoning_effort is likely a no-op")
    if "only gmlx chat can turn it on" in msg:
        return (
            "this model's thinking is adaptive and has no chat-template "
            "switch variable for gmlx train"
        )
    return msg


def validate_sft_template_controls(
    template: str | None,
    *,
    thinking: str | None = None,
    reasoning_effort: str | None = None,
    mask_prompt: bool = False,
    bos_token: str = "",
    eos_token: str = "",
) -> dict[str, Any]:
    """Validate ``--thinking`` and ``--reasoning-effort`` against ``template``.

    Returns the mapped ``apply_chat_template`` keyword arguments, or raises
    ``SFTConfigError`` if either control is unsupported, conflicting, or a
    silent no-op on ``template`` for SFT rendering.
    """
    if thinking is None and reasoning_effort is None:
        return {}
    if thinking is not None and thinking not in _THINKING_CHOICES:
        raise SFTConfigError(
            f"--thinking must be 'on', 'off', or 'adaptive', got {thinking!r}"
        )
    if reasoning_effort is not None and (
        not isinstance(reasoning_effort, str) or not reasoning_effort.strip()
    ):
        raise SFTConfigError(
            f"--reasoning-effort must be a non-empty string, got {reasoning_effort!r}"
        )

    from jinja2 import TemplateError
    from transformers.utils.chat_template_utils import render_jinja_template

    from gmlx.tui.reasoning import map_thinking_controls

    extra_e: dict[str, Any] = {}
    if reasoning_effort is not None:
        from gmlx.tune.rl import validate_reasoning_effort_for_template

        try:
            validate_reasoning_effort_for_template(
                reasoning_effort,
                template,
                thinking=thinking,
                bos_token=bos_token,
                eos_token=eos_token,
            )
        except ValueError as exc:
            raise SFTConfigError(str(exc)) from None
        extra_e = map_thinking_controls({}, None, reasoning_effort, template or "")

    extra_t: dict[str, Any] = {}
    if thinking is not None:
        if not isinstance(template, str) or not template.strip():
            raise SFTConfigError(
                "cannot apply --thinking: this model has no chat template"
            )
        warnings: list[str] = []
        extra_t = map_thinking_controls(
            {}, thinking, None, template, warn=warnings.append
        )
        if warnings:
            raise SFTConfigError(_clean_control_warning(warnings[0]))
        if not extra_t:
            raise SFTConfigError(
                f"cannot apply --thinking {thinking!r}: this model's chat template "
                "has no switch variable for it"
            )

    tmpl_str = template or ""
    extra = map_thinking_controls({}, thinking, reasoning_effort, tmpl_str)

    # Detect silent overrides when both --thinking and --reasoning-effort are given.
    if thinking is not None and reasoning_effort is not None:
        off_efforts = {"none", "off", "no_think"}
        for k, v in extra_t.items():
            if extra.get(k) != v:
                if (
                    thinking == "on"
                    and k in ("reasoning_effort", "reasoning_strength")
                    and str(extra.get(k, "")).strip().lower() not in off_efforts
                ):
                    continue
                raise SFTConfigError(
                    f"conflicting --thinking {thinking!r} and "
                    f"--reasoning-effort {reasoning_effort!r} for this chat template"
                )
        for k, v in extra_e.items():
            if extra.get(k) != v:
                raise SFTConfigError(
                    f"conflicting --thinking {thinking!r} and "
                    f"--reasoning-effort {reasoning_effort!r} for this chat template"
                )

    if reasoning_effort is None:
        try:
            render_jinja_template(
                [[{"role": "user", "content": "x"}]],
                chat_template=tmpl_str,
                add_generation_prompt=True,
                bos_token=bos_token,
                eos_token=eos_token,
                **extra,
            )
        except TemplateError as exc:
            raise SFTConfigError(
                f"unsupported --thinking {thinking!r} for chat template: {exc}"
            ) from exc

    # Verify the requested controls actually affect SFT rendering (not a silent
    # no-op or silent fallback to the template default).
    probe_msgs = _probe_messages_for_template(
        tmpl_str, extra, bos_token=bos_token, eos_token=eos_token
    )
    try:
        sig = _render_sft_signature(
            tmpl_str,
            probe_msgs,
            extra,
            mask_prompt=mask_prompt,
            bos_token=bos_token,
            eos_token=eos_token,
        )
    except TemplateError as exc:
        raise SFTConfigError(
            f"chat template failed during SFT render probe: {exc}"
        ) from exc

    if thinking is not None:
        alt_modes = [m for m in ("off", "on", "adaptive") if m != thinking]
        base_sig = (
            _render_sft_signature(
                tmpl_str,
                probe_msgs,
                extra_t,
                mask_prompt=mask_prompt,
                bos_token=bos_token,
                eos_token=eos_token,
            )
            if reasoning_effort is not None
            else sig
        )
        differs = False
        for alt in alt_modes:
            alt_w: list[str] = []
            alt_extra = map_thinking_controls({}, alt, None, tmpl_str, warn=alt_w.append)
            if alt_w or alt_extra == extra_t:
                continue
            try:
                alt_sig = _render_sft_signature(
                    tmpl_str,
                    probe_msgs,
                    alt_extra,
                    mask_prompt=mask_prompt,
                    bos_token=bos_token,
                    eos_token=eos_token,
                )
            except TemplateError:
                continue
            if alt_sig != base_sig:
                differs = True
                break
        if not differs:
            try:
                default_sig = _render_sft_signature(
                    tmpl_str,
                    probe_msgs,
                    {},
                    mask_prompt=mask_prompt,
                    bos_token=bos_token,
                    eos_token=eos_token,
                )
                if default_sig != base_sig:
                    differs = True
            except TemplateError:
                pass
        if not differs:
            if not mask_prompt:
                # Check if --mask-prompt would activate it so the error tells the user what to do.
                try:
                    sig_mp = _render_sft_signature(
                        tmpl_str,
                        probe_msgs,
                        extra_t,
                        mask_prompt=True,
                        bos_token=bos_token,
                        eos_token=eos_token,
                    )
                    for alt in alt_modes:
                        alt_w2: list[str] = []
                        alt_e2 = map_thinking_controls(
                            {}, alt, None, tmpl_str, warn=alt_w2.append
                        )
                        if alt_w2 or alt_e2 == extra_t:
                            continue
                        if (
                            _render_sft_signature(
                                tmpl_str,
                                probe_msgs,
                                alt_e2,
                                mask_prompt=True,
                                bos_token=bos_token,
                                eos_token=eos_token,
                            )
                            != sig_mp
                        ):
                            raise SFTConfigError(
                                f"--thinking {thinking!r} has no effect on this chat "
                                "template without --mask-prompt; pass --mask-prompt "
                                "or omit --thinking"
                            )
                except TemplateError:
                    pass
            raise SFTConfigError(
                f"--thinking {thinking!r} has no effect on this chat template during "
                "SFT training; omit --thinking"
            )

    if reasoning_effort is not None:
        eff_key = next(
            (k for k in ("reasoning_effort", "reasoning_strength") if k in extra),
            None,
        )
        if eff_key is not None:
            eff_val = extra[eff_key]
            full_sig = sig[0]
            bad_extra = dict(extra)
            bad_extra[eff_key] = _UNSUPPORTED_EFFORT_SENTINEL
            sentinel_raised = False
            sentinel_full: str | None = None
            try:
                render_jinja_template(
                    [probe_msgs[:-1]],
                    chat_template=tmpl_str,
                    add_generation_prompt=True,
                    bos_token=bos_token,
                    eos_token=eos_token,
                    **bad_extra,
                )
                sentinel_full = _render_sft_signature(
                    tmpl_str,
                    probe_msgs,
                    bad_extra,
                    mask_prompt=False,
                    bos_token=bos_token,
                    eos_token=eos_token,
                )[0]
            except TemplateError:
                sentinel_raised = True

            any_alt_diff = False
            saw_other_valid = False
            for cand in _PROBE_EFFORT_LEVELS:
                if str(cand) == str(eff_val):
                    continue
                alt_e = dict(extra)
                alt_e[eff_key] = cand
                try:
                    render_jinja_template(
                        [probe_msgs[:-1]],
                        chat_template=tmpl_str,
                        add_generation_prompt=True,
                        bos_token=bos_token,
                        eos_token=eos_token,
                        **alt_e,
                    )
                    alt_full = _render_sft_signature(
                        tmpl_str,
                        probe_msgs,
                        alt_e,
                        mask_prompt=False,
                        bos_token=bos_token,
                        eos_token=eos_token,
                    )[0]
                except TemplateError:
                    continue
                saw_other_valid = True
                if alt_full != full_sig:
                    any_alt_diff = True
                    break

            if not sentinel_raised and sentinel_full == full_sig:
                val_str = str(eff_val)
                val_literal = (
                    f"'{val_str}'" in tmpl_str or f'"{val_str}"' in tmpl_str
                )
                if not any_alt_diff:
                    raise SFTConfigError(
                        f"--reasoning-effort {reasoning_effort!r} has no effect on "
                        "this chat template for the active SFT settings"
                    )
                if not val_literal:
                    raise SFTConfigError(
                        f"unsupported --reasoning-effort {reasoning_effort!r} for "
                        "this chat template (silently falls back to the template default)"
                    )
            elif sentinel_raised and saw_other_valid and not any_alt_diff:
                raise SFTConfigError(
                    f"--reasoning-effort {reasoning_effort!r} has no effect on this "
                    "chat template during SFT training"
                )

    return extra


_DEFAULT_EAGER_TOKENIZE_LIMIT = 512


def locate_local_jsonl_error(data: str, fallback: json.JSONDecodeError) -> str:
    """Return a file-and-line diagnostic for malformed JSON in a local dataset dir."""
    data_dir = os.path.expanduser(data)
    if os.path.isdir(data_dir):
        for fname in ("train.jsonl", "valid.jsonl", "test.jsonl"):
            fpath = os.path.join(data_dir, fname)
            if not os.path.isfile(fpath):
                continue
            try:
                with open(fpath, encoding="utf-8") as fh:
                    for lineno, line in enumerate(fh, 1):
                        try:
                            json.loads(line)
                        except json.JSONDecodeError as exc:
                            return (
                                f"{fname} line {lineno}: invalid JSON "
                                f"({exc.msg}, column {exc.colno})"
                            )
            except OSError:
                continue
    return f"invalid JSON in dataset ({fallback.msg}, line {fallback.lineno} column {fallback.colno})"


def check_local_sft_dataset_compat(
    data: str,
    *,
    mask_prompt: bool,
    thinking: str | None,
    reasoning_effort: str | None,
) -> None:
    """Validate first-row JSON and refuse plain-text local JSONL with chat flags."""
    data_dir = os.path.expanduser(data)
    if not os.path.isdir(data_dir):
        return
    need_chat = mask_prompt or thinking is not None or reasoning_effort is not None
    for fname in ("train.jsonl", "valid.jsonl", "test.jsonl"):
        fpath = os.path.join(data_dir, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            with open(fpath, encoding="utf-8") as fh:
                first_line = fh.readline()
        except OSError:
            continue
        if not first_line:
            raise SFTConfigError(f"{fname} is empty")
        try:
            rec = json.loads(first_line)
        except json.JSONDecodeError as exc:
            raise SFTConfigError(
                f"{fname} line 1: invalid JSON "
                f"({exc.msg}, column {exc.colno})"
            ) from None
        if not isinstance(rec, dict):
            raise SFTConfigError(
                f"{fname} line 1: expected a JSON object, got {type(rec).__name__}"
            )
        if not need_chat or (fname == "test.jsonl" and not mask_prompt):
            continue
        has_chat = "messages" in rec
        has_comp = "prompt" in rec and "completion" in rec
        has_text = "text" in rec
        if has_text and not has_chat and not has_comp:
            if mask_prompt:
                raise SFTConfigError(
                    f"--mask-prompt is not supported for plain 'text' records in "
                    f"{fname}; use 'messages' or 'prompt'/'completion' records"
                )
            raise SFTConfigError(
                f"--thinking and --reasoning-effort require 'messages' or "
                f"'prompt'/'completion' records, not plain 'text' records in {fname}"
            )


def _common_prefix_len(full_ids: list[int], prefix_ids: list[int]) -> int:
    """Return the longest matching prefix between full and generation-prompt ids.

    Prevents ``offset`` from overshooting into completion tokens on templates
    whose ``add_generation_prompt=True`` appends thinking tags that the rendered
    assistant turn omits (for example Gemma 4 12B or Nemotron Bolt).
    """
    limit = min(len(full_ids), len(prefix_ids))
    idx = 0
    while idx < limit and full_ids[idx] == prefix_ids[idx]:
        idx += 1
    return idx


def _encode_chat_messages(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: Any = None,
    add_generation_prompt: bool = False,
    template_kwargs: dict[str, Any] | None = None,
) -> list[int]:
    from jinja2 import TemplateError

    from gmlx.gen.generation import encode_prompt

    kw = dict(template_kwargs or {})
    if tools is not None:
        kw["tools"] = tools
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **kw,
        )
    except (TemplateError, ValueError, TypeError, KeyError, IndexError) as exc:
        raise SFTConfigError(f"chat template rendering failed: {exc}") from exc
    return [int(t) for t in encode_prompt(tokenizer, rendered)]


def _masked_chat_offset(
    tokenizer: Any,
    tokens: list[int],
    messages: list[dict[str, Any]],
    *,
    tools: Any,
    template_kwargs: dict[str, Any],
    max_seq_length: int | None,
) -> int:
    history = _encode_chat_messages(
        tokenizer,
        messages[:-1],
        tools=tools,
        add_generation_prompt=False,
        template_kwargs=template_kwargs,
    )
    prefix = _encode_chat_messages(
        tokenizer,
        messages[:-1],
        tools=tools,
        add_generation_prompt=True,
        template_kwargs=template_kwargs,
    )
    offset = _common_prefix_len(tokens, prefix)
    if offset < len(history) or tokens[: len(history)] != history:
        raise SFTConfigError(
            "--mask-prompt: chat template rewrote earlier conversation turns "
            "when rendering the final assistant turn, so the prompt boundary "
            "cannot be masked safely"
        )
    if offset >= len(tokens):
        raise SFTConfigError(
            "--mask-prompt: final assistant turn produced zero completion tokens"
        )
    if max_seq_length is not None and offset >= max_seq_length:
        raise SFTConfigError(
            f"--mask-prompt: prompt length ({offset} tokens) leaves no "
            f"completion tokens within --max-seq-length {max_seq_length}; "
            "raise --max-seq-length or shorten the prompt"
        )
    return offset


class TemplatedChatDataset:
    """Chat dataset with template controls, single-BOS encoding, and prompt masking."""

    def __init__(
        self,
        data: Any,
        tokenizer: Any,
        *,
        chat_key: str = "messages",
        mask_prompt: bool = False,
        template_kwargs: dict[str, Any] | None = None,
        max_seq_length: int | None = None,
    ):
        self._data = data
        self.tokenizer = tokenizer
        self.chat_key = chat_key
        self.mask_prompt = mask_prompt
        self.template_kwargs = dict(template_kwargs or {})
        self.max_seq_length = max_seq_length

    def process(self, d: dict[str, Any]) -> tuple[list[int], int]:
        if not isinstance(d, dict) or self.chat_key not in d:
            raise SFTConfigError(f"missing required key {self.chat_key!r}")
        messages = d[self.chat_key]
        if not isinstance(messages, list) or not messages:
            raise SFTConfigError("chat training record has empty or non-list 'messages'")
        for m in messages:
            if not isinstance(m, dict) or not isinstance(m.get("role"), str):
                raise SFTConfigError(
                    "each message must be an object with a string 'role'"
                )
            if "content" in m and m["content"] is None and not m.get("tool_calls"):
                raise SFTConfigError("message 'content' must not be null")
        tools = d.get("tools", None)
        tokens = _encode_chat_messages(
            self.tokenizer,
            messages,
            tools=tools,
            add_generation_prompt=False,
            template_kwargs=self.template_kwargs,
        )
        if len(tokens) < 2:
            raise SFTConfigError("tokenized row has fewer than 2 tokens")
        if not self.mask_prompt:
            return (tokens, 0)
        if messages[-1].get("role") != "assistant":
            raise SFTConfigError(
                "--mask-prompt requires each 'messages' record to end with an "
                "'assistant' turn"
            )
        if len(messages) < 2:
            raise SFTConfigError(
                "--mask-prompt requires at least one prompt message before the "
                "final 'assistant' turn"
            )
        offset = _masked_chat_offset(
            self.tokenizer,
            tokens,
            messages,
            tools=tools,
            template_kwargs=self.template_kwargs,
            max_seq_length=self.max_seq_length,
        )
        return (tokens, offset)

    def __getitem__(self, idx: int) -> Any:
        return self._data[idx]

    def __len__(self) -> int:
        return len(self._data)


class TemplatedCompletionsDataset:
    """Prompt-completion dataset with template controls and prompt masking."""

    def __init__(
        self,
        data: Any,
        tokenizer: Any,
        *,
        prompt_key: str = "prompt",
        completion_key: str = "completion",
        mask_prompt: bool = False,
        template_kwargs: dict[str, Any] | None = None,
        max_seq_length: int | None = None,
    ):
        self._data = data
        self.tokenizer = tokenizer
        self.prompt_key = prompt_key
        self.completion_key = completion_key
        self.mask_prompt = mask_prompt
        self.template_kwargs = dict(template_kwargs or {})
        self.max_seq_length = max_seq_length

    def process(self, d: dict[str, Any]) -> tuple[list[int], int]:
        if not isinstance(d, dict):
            raise SFTConfigError("prompt/completion record must be a JSON object")
        if self.prompt_key not in d:
            raise SFTConfigError(f"missing required key {self.prompt_key!r}")
        if self.completion_key not in d:
            raise SFTConfigError(f"missing required key {self.completion_key!r}")
        prompt_val = d[self.prompt_key]
        comp_val = d[self.completion_key]
        if not isinstance(prompt_val, str):
            raise SFTConfigError(f"{self.prompt_key!r} must be a string")
        if not isinstance(comp_val, str):
            raise SFTConfigError(f"{self.completion_key!r} must be a string")
        tools = d.get("tools", None)
        messages = [
            {"role": "user", "content": prompt_val},
            {"role": "assistant", "content": comp_val},
        ]
        tokens = _encode_chat_messages(
            self.tokenizer,
            messages,
            tools=tools,
            add_generation_prompt=False,
            template_kwargs=self.template_kwargs,
        )
        if len(tokens) < 2:
            raise SFTConfigError("tokenized row has fewer than 2 tokens")
        if not self.mask_prompt:
            return (tokens, 0)
        offset = _masked_chat_offset(
            self.tokenizer,
            tokens,
            messages,
            tools=tools,
            template_kwargs=self.template_kwargs,
            max_seq_length=self.max_seq_length,
        )
        return (tokens, offset)

    def __getitem__(self, idx: int) -> Any:
        return self._data[idx]

    def __len__(self) -> int:
        return len(self._data)


def wrap_sft_dataset(
    dataset: Any,
    tokenizer: Any,
    *,
    mask_prompt: bool = False,
    template_kwargs: dict[str, Any] | None = None,
    max_seq_length: int | None = None,
) -> Any:
    """Wrap vendored mlx-lm datasets to apply template controls and prompt masking."""
    if not dataset:
        return dataset
    from gmlx._vendor.mlx_lm.tuner.datasets import (
        ChatDataset,
        CompletionsDataset,
        ConcatenatedDataset,
        TextDataset,
    )

    extra = dict(template_kwargs or {})
    if isinstance(dataset, ConcatenatedDataset):
        wrapped_parts = [
            wrap_sft_dataset(
                part,
                tokenizer,
                mask_prompt=mask_prompt,
                template_kwargs=extra,
                max_seq_length=max_seq_length,
            )
            for part in dataset._data
        ]
        return ConcatenatedDataset(wrapped_parts)
    if isinstance(dataset, TextDataset):
        if mask_prompt:
            raise SFTConfigError(
                "--mask-prompt is not supported for plain 'text' datasets; "
                "use 'messages' or 'prompt'/'completion' records"
            )
        if extra:
            raise SFTConfigError(
                "--thinking and --reasoning-effort require a chat ('messages') "
                "or prompt/completion dataset, not plain 'text' records"
            )
        return dataset
    if not mask_prompt and not extra:
        return dataset
    if isinstance(dataset, (ChatDataset, CompletionsDataset)):
        tmpl = getattr(tokenizer, "chat_template", None)
        if not isinstance(tmpl, str) or not tmpl.strip():
            raise SFTConfigError(
                "cannot apply --mask-prompt or chat-template controls: "
                "this model has no chat template"
            )
    if isinstance(dataset, ChatDataset):
        return TemplatedChatDataset(
            dataset._data,
            tokenizer,
            chat_key=dataset.chat_key,
            mask_prompt=mask_prompt,
            template_kwargs=extra,
            max_seq_length=max_seq_length,
        )
    if isinstance(dataset, CompletionsDataset):
        return TemplatedCompletionsDataset(
            dataset._data,
            tokenizer,
            prompt_key=dataset.prompt_key,
            completion_key=dataset.completion_key,
            mask_prompt=mask_prompt,
            template_kwargs=extra,
            max_seq_length=max_seq_length,
        )
    return dataset


def _validate_row_structure(
    dataset: Any, raw_row: Any, *, split_name: str, row_num: int
) -> None:
    from gmlx._vendor.mlx_lm.tuner.datasets import (
        ChatDataset,
        CompletionsDataset,
        TextDataset,
    )

    prefix = f"{split_name} row {row_num}"
    if isinstance(dataset, (TemplatedChatDataset, ChatDataset)):
        chat_key = getattr(dataset, "chat_key", "messages")
        mask_prompt = bool(getattr(dataset, "mask_prompt", False))
        if not isinstance(raw_row, dict) or chat_key not in raw_row:
            raise SFTConfigError(f"{prefix}: missing required key {chat_key!r}")
        messages = raw_row[chat_key]
        if not isinstance(messages, list) or not messages:
            raise SFTConfigError(
                f"{prefix}: chat training record has empty or non-list 'messages'"
            )
        for msg in messages:
            if not isinstance(msg, dict) or not isinstance(msg.get("role"), str):
                raise SFTConfigError(
                    f"{prefix}: each message must be an object with a string 'role'"
                )
            if "content" in msg and msg["content"] is None and not msg.get("tool_calls"):
                raise SFTConfigError(f"{prefix}: message 'content' must not be null")
        if mask_prompt:
            if messages[-1].get("role") != "assistant":
                raise SFTConfigError(
                    f"{prefix}: --mask-prompt requires each 'messages' record to "
                    "end with an 'assistant' turn"
                )
            if len(messages) < 2:
                raise SFTConfigError(
                    f"{prefix}: --mask-prompt requires at least one prompt message "
                    "before the final 'assistant' turn"
                )
    elif isinstance(dataset, (TemplatedCompletionsDataset, CompletionsDataset)):
        prompt_key = getattr(dataset, "prompt_key", "prompt")
        comp_key = getattr(dataset, "completion_key", "completion")
        if not isinstance(raw_row, dict):
            raise SFTConfigError(
                f"{prefix}: prompt/completion record must be a JSON object"
            )
        if prompt_key not in raw_row:
            raise SFTConfigError(f"{prefix}: missing required key {prompt_key!r}")
        if comp_key not in raw_row:
            raise SFTConfigError(f"{prefix}: missing required key {comp_key!r}")
        if not isinstance(raw_row[prompt_key], str):
            raise SFTConfigError(f"{prefix}: {prompt_key!r} must be a string")
        if not isinstance(raw_row[comp_key], str):
            raise SFTConfigError(f"{prefix}: {comp_key!r} must be a string")
    elif isinstance(dataset, TextDataset):
        text_key = getattr(dataset, "text_key", "text")
        if not isinstance(raw_row, dict) or text_key not in raw_row:
            raise SFTConfigError(f"{prefix}: missing required key {text_key!r}")
        val = raw_row[text_key]
        if not isinstance(val, str) or not val:
            raise SFTConfigError(f"{prefix}: {text_key!r} must be a non-empty string")


def _validate_dataset_structure(
    dataset: Any, *, split_name: str, start_row: int = 1
) -> int:
    from gmlx._vendor.mlx_lm.tuner.datasets import ConcatenatedDataset

    row_num = start_row
    if isinstance(dataset, ConcatenatedDataset):
        for part in dataset._data:
            row_num = _validate_dataset_structure(
                part, split_name=split_name, start_row=row_num
            )
        return row_num
    for idx in range(len(dataset)):
        _validate_row_structure(
            dataset, dataset[idx], split_name=split_name, row_num=row_num
        )
        row_num += 1
    return row_num


def _process_row_checked(dataset: Any, idx: int, *, split_name: str) -> Any:
    from jinja2 import TemplateError

    try:
        item = dataset.process(dataset[idx])
    except SFTConfigError as exc:
        raise SFTConfigError(f"{split_name} row {idx + 1}: {exc}") from None
    except KeyError as exc:
        raise SFTConfigError(
            f"{split_name} row {idx + 1}: missing required key {exc}"
        ) from None
    except (TypeError, ValueError, IndexError, TemplateError) as exc:
        raise SFTConfigError(f"{split_name} row {idx + 1}: {exc}") from None
    if isinstance(item, tuple) and len(item) == 2 and len(item[0]) < 2:
        raise SFTConfigError(
            f"{split_name} row {idx + 1}: tokenized row has fewer than 2 tokens"
        )
    return item


def validate_and_cache_sft_dataset(
    dataset: Any,
    *,
    split_name: str,
    eager_limit: int = _DEFAULT_EAGER_TOKENIZE_LIMIT,
) -> Any:
    """Wrap ``dataset`` in a row-numbered ``CacheDataset`` with bounded pre-tokenization.

    Checks keys, roles, null content, and non-empty text across every row
    without tokenizing, eagerly tokenizes up to ``eager_limit`` rows before
    step 1, and tokenizes later rows lazily on demand while preserving the
    1-based row number in any error.
    """
    from gmlx._vendor.mlx_lm.tuner.datasets import (
        CacheDataset,
        ChatDataset,
        CompletionsDataset,
        ConcatenatedDataset,
        TextDataset,
    )

    if not isinstance(
        dataset,
        (
            TemplatedChatDataset,
            TemplatedCompletionsDataset,
            ChatDataset,
            CompletionsDataset,
            TextDataset,
            ConcatenatedDataset,
        ),
    ):
        return CacheDataset(dataset)

    _validate_dataset_structure(dataset, split_name=split_name)

    class _RowIndexedCacheDataset(CacheDataset):
        def __init__(self, inner: Any, name: str):
            super().__init__(inner)
            self._split_name = name

        def __getitem__(self, idx: int) -> Any:
            if self._proc_data[idx] is None:
                self._proc_data[idx] = _process_row_checked(
                    self._data, idx, split_name=self._split_name
                )
            return self._proc_data[idx]

    cached = _RowIndexedCacheDataset(dataset, split_name)
    limit = min(len(cached), max(0, int(eager_limit)))
    for idx in range(limit):
        _ = cached[idx]
    return cached


def sft_loss(model: Any, batch: Any, lengths: Any) -> tuple[Any, Any]:
    """Cross-entropy loss over real target tokens, excluding padded slots.

    Vendored ``default_loss`` uses ``steps <= lengths[:, 1:]`` where
    ``lengths[:, 1]`` is the sequence length ``L``, which includes the first
    padding token at target index ``L - 1`` whenever a batch is padded past
    ``L``. Strict ``steps < lengths[:, 1:]`` scores only real target tokens
    from ``offset`` through ``L - 1``.
    """
    import mlx.core as mx
    import mlx.nn as nn

    inputs = batch[:, :-1]
    targets = batch[:, 1:]
    logits = model(inputs)
    steps = mx.arange(1, targets.shape[1] + 1)
    mask = mx.logical_and(steps >= lengths[:, 0:1], steps < lengths[:, 1:])
    ce = nn.losses.cross_entropy(logits, targets) * mask
    ntoks = mask.sum()
    ce = ce.astype(mx.float32).sum() / ntoks
    return ce, ntoks


def build_sft_lr_schedule(
    learning_rate: float,
    *,
    iters: int,
    lr_schedule: str = "constant",
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
) -> float | Callable[[Any], Any]:
    """Build an MLX learning-rate value or schedule callable for ``gmlx train``."""
    import mlx.core as mx

    lr = float(learning_rate)
    warm = int(warmup_steps)
    total = int(iters)
    if lr_schedule == "constant" and warm == 0:
        return lr
    ratio = float(min_lr_ratio)
    decay_start = max(0, warm - 1)
    decay_denom = float(max(1, (total - 1) - decay_start))

    def schedule(step: Any) -> Any:
        s = (
            step.astype(mx.float32)
            if isinstance(step, mx.array)
            else mx.array(float(step), dtype=mx.float32)
        )
        if lr_schedule == "cosine":
            progress = mx.clip((s - float(decay_start)) / decay_denom, 0.0, 1.0)
            decay = lr * (
                ratio + (1.0 - ratio) * 0.5 * (1.0 + mx.cos(math.pi * progress))
            )
        else:
            decay = mx.array(lr, dtype=mx.float32)
        if warm > 0:
            warm_lr = lr * (s + 1.0) / float(warm)
            return mx.where(s < float(warm), warm_lr, decay).astype(mx.float32)
        return decay.astype(mx.float32)

    return schedule


def build_sft_optimizer(
    *,
    learning_rate: float,
    iters: int,
    lr_schedule: str = "constant",
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
    grad_clip: float = 0.0,
) -> Any:
    """Create the Adam optimizer with optional schedule and gradient clipping."""
    import mlx.optimizers as optim

    sched = build_sft_lr_schedule(
        learning_rate,
        iters=iters,
        lr_schedule=lr_schedule,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
    )
    clip = float(grad_clip)
    if clip > 0.0:

        class _ClippedAdam(optim.Adam):
            def __init__(self, lr_sched: Any, max_norm: float):
                super().__init__(learning_rate=lr_sched)
                self._max_norm = max_norm

            def update(self, model: Any, gradients: Any) -> Any:
                clipped, _ = optim.clip_grad_norm(gradients, max_norm=self._max_norm)
                return super().update(model, clipped)

        return _ClippedAdam(sched, clip)
    return optim.Adam(learning_rate=sched)
