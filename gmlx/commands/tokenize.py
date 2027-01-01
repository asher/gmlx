"""``gmlx tokenize``: offline GGUF tokenization, detokenization, and symbolic
bias-rule preview.

Reads only the GGUF header metadata to construct the model's exact tokenizer,
without loading model weights.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any


def _build_parser(prog: str = "gmlx tokenize") -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Tokenize or decode text offline using a GGUF model's tokenizer "
            "(no weights loaded), or preview which tokens a symbolic bias rule "
            "or text-bias map matches."
        ),
    )
    ap.add_argument(
        "model",
        metavar="MODEL",
        help="GGUF path, or a model id or alias from the server config.",
    )
    ap.add_argument(
        "text",
        nargs="?",
        default=None,
        metavar="TEXT",
        help=(
            "Text to tokenize (or '-' to read stdin). Omit when using --file, "
            "--decode, --preview-rule, or --text-bias."
        ),
    )
    ap.add_argument(
        "--file",
        default=None,
        metavar="PATH",
        help="Read the input text from PATH instead of the positional TEXT.",
    )
    ap.add_argument(
        "--decode",
        default=None,
        metavar="IDS",
        help="Decode comma- or space-separated token ids back to text.",
    )
    ap.add_argument(
        "--chat",
        action="store_true",
        help=(
            "Render input through the GGUF's chat template (with optional "
            "--system and --think/--no-think) before tokenizing."
        ),
    )
    ap.add_argument(
        "--system",
        default=None,
        metavar="TEXT",
        help="System message used with --chat (default: none).",
    )
    ap.add_argument(
        "--think",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "With --chat, render with thinking on (--think) or off "
            "(--no-think) via the template's switch (default: template default)."
        ),
    )
    ap.add_argument(
        "--chat-template",
        default=None,
        metavar="STR|PATH",
        help="Inline Jinja chat template or path to a .jinja/.txt file for --chat.",
    )
    ap.add_argument(
        "--special",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Include special tokens such as BOS when encoding plain text "
            "(default: --no-special, ignored with --chat)."
        ),
    )
    ap.add_argument(
        "--preview-rule",
        action="append",
        default=None,
        metavar="RULE",
        help=(
            "Preview a symbolic bias preset (no_emoji, ascii_only, no_cjk, or "
            "PRESET:SCOPE) or an inline JSON rule object such as "
            "'{\"preset\":\"no_emoji\",\"bias\":0}' or "
            "'{\"text\":\"As an AI\",\"bias\":-100,\"scope\":\"answer\","
            "\"match\":\"exact\"}'. Repeatable."
        ),
    )
    ap.add_argument(
        "--text-bias",
        default=None,
        metavar="JSON",
        help=(
            "Preview compiled single-token and multi-token phrase matches for "
            "a text-bias JSON object mapping text to numbers or "
            "{bias, scope, match} objects, e.g. "
            "'{\"Wait\": {\"bias\": -1.5, \"scope\": \"thinking\"}, "
            "\"As an AI\": -100}'."
        ),
    )
    ap.add_argument(
        "--limit",
        type=int,
        default=25,
        metavar="N",
        help=(
            "Maximum matched tokens to display per previewed rule "
            "(default: 25, 0 shows all)."
        ),
    )
    ap.add_argument(
        "--export-logit-bias",
        action="store_true",
        help=(
            "With --preview-rule or --text-bias, print only the compiled "
            "static {token_id: bias} JSON map ready for --logit-bias."
        ),
    )
    ap.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help=(
            "Server config to resolve a model id against when MODEL is not a "
            "file path (default: first existing default config)."
        ),
    )
    ap.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON output instead of a text table.",
    )
    return ap


def _resolve_model(raw: str, config_path: str | None) -> tuple[str, str | None]:
    expanded = os.path.abspath(os.path.expanduser(raw))
    if os.path.isfile(expanded):
        return expanded, None
    if "/" in raw or os.sep in raw or raw.lower().endswith(".gguf"):
        raise FileNotFoundError(f"GGUF file not found: {raw}")

    import gmlx.config as cfgmod
    from gmlx.load.discovery import fill_families, merge_discovered

    cfg, _ = cfgmod.load_cli_config(config_path)
    if cfg is None:
        raise FileNotFoundError(f"no such file or configured model: {raw}")
    if raw.split("@", 1)[0] not in cfg.models and raw not in cfg.aliases:
        merge_discovered(cfg)
    fill_families(cfg)
    rm = cfgmod.resolve_cli_model(raw, cfg)
    if rm is None:
        raise FileNotFoundError(f"no such file or configured model: {raw}")
    return rm.path, getattr(rm, "chat_template", None)


def _load_offline_tokenizer(gguf_path: str, chat_template: str | None = None) -> tuple[Any, str]:
    import contextlib
    import io

    from gmlx.distill.tokens import llamacpp_bos_default
    from gmlx.load.config_synth import GGUF_ARCH_TO_MODEL_TYPE
    from gmlx.load.headerscan import scan_gguf
    from gmlx.load.loader import _resolve_chat_template
    from gmlx.load.preflight import find_split_shards
    from gmlx.load.tokenizer import (
        bundled_chat_template_for_arch,
        finish_gguf_tokenizer,
        load_tokenizer_from_gguf,
    )

    resolved_override = (
        _resolve_chat_template(chat_template) if chat_template is not None else None
    )
    # Tokenizer KV metadata lives in shard 1 of a split GGUF.
    shards = find_split_shards(gguf_path)
    meta_path = shards[0] if shards else gguf_path

    with contextlib.redirect_stdout(io.StringIO()):
        # Read full tokenizer KV arrays (tokens, merges, scores, token_type).
        scan = scan_gguf(meta_path, include_tensors=False, array_limit=1 << 62)
        kv = scan.kv
        arch = str(kv.get("general.architecture") or "")
        tmpl = (
            resolved_override
            if resolved_override is not None
            else bundled_chat_template_for_arch(arch)
        )
        tok = load_tokenizer_from_gguf(kv, arch, chat_template_override=tmpl)
        finish_gguf_tokenizer(tok, GGUF_ARCH_TO_MODEL_TYPE.get(arch))
        llamacpp_bos_default(tok, kv)
    return tok, arch


def _parse_id_list(raw: str) -> list[int]:
    parts = raw.replace(",", " ").split()
    if not parts:
        raise ValueError("--decode requires at least one integer token id")
    out: list[int] = []
    for p in parts:
        try:
            tid = int(p)
        except ValueError as e:
            raise ValueError(f"--decode: invalid token id {p!r}") from e
        if tid < 0:
            raise ValueError(f"--decode: token id must be >= 0, got {tid}")
        out.append(tid)
    return out


def _cmd_preview(args: argparse.Namespace, tok: Any) -> int:
    from gmlx.gen.bias_rules import MAX_BIAS, normalize_bias_rules, preview_bias_rule

    try:
        specs = normalize_bias_rules(args.preview_rule, args.text_bias)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.limit < 0:
        print(f"error: --limit must be >= 0, got {args.limit}", file=sys.stderr)
        return 2

    previews = [preview_bias_rule(tok, spec) for spec in specs]
    if args.export_logit_bias:
        merged: dict[str, float] = {}
        dropped_phrases = 0
        dropped_scopes: list[str] = []
        dropped_guards = 0
        dropped_completion_phrases = 0
        dropped_completion_bounds = 0
        for pv in previews:
            is_preset = pv.rule.preset is not None
            if pv.rule.scope != "all":
                dropped_scopes.append(pv.rule.scope)
            if pv.phrase_sequences:
                dropped_phrases += len(pv.phrase_sequences)
            if pv.has_utf8_guard:
                dropped_guards += 1
            if pv.has_completion_guard:
                if pv.completion_prefixes:
                    dropped_completion_phrases += 1
                else:
                    dropped_completion_bounds += 1
            for tid, _piece, bias in pv.static_tokens:
                key = str(tid)
                if is_preset:
                    if key not in merged or abs(bias) > abs(merged[key]):
                        merged[key] = bias
                else:
                    merged[key] = max(
                        -MAX_BIAS, min(MAX_BIAS, merged.get(key, 0.0) + bias)
                    )
        notes: list[str] = []
        if dropped_phrases:
            notes.append(f"{dropped_phrases} multi-token phrase sequence(s) omitted")
        if dropped_scopes:
            notes.append(
                f"scope ({', '.join(sorted(set(dropped_scopes)))}) flattened to all"
            )
        if dropped_guards:
            notes.append("UTF-8 byte-fallback continuation guard omitted")
        if dropped_completion_phrases:
            notes.append("multi-token phrase and split-completion guard omitted")
        elif dropped_completion_bounds:
            notes.append("byte-suffix boundary guard omitted")
        if notes:
            print(
                "note: --export-logit-bias writes a static token-id map only ("
                + ", ".join(notes)
                + "). Pass --bias-rule or --text-bias at runtime to keep them.",
                file=sys.stderr,
            )
        print(json.dumps(merged, indent=2))
        return 0

    if args.json:
        payload = []
        for pv in previews:
            rows = pv.static_tokens if args.limit == 0 else pv.static_tokens[: args.limit]
            payload.append({
                "rule": pv.rule.to_dict(),
                "static_count": len(pv.static_tokens),
                "phrase_count": len(pv.phrase_sequences),
                "has_utf8_guard": pv.has_utf8_guard,
                "utf8_guard_prefixes": pv.utf8_guard_prefixes,
                "has_completion_guard": pv.has_completion_guard,
                "completion_prefixes": pv.completion_prefixes,
                "static_sample": [
                    {"id": tid, "text": piece, "bias": bias}
                    for tid, piece, bias in rows
                ],
                "phrases": [
                    {
                        "prefix_ids": list(pref),
                        "final_id": final,
                        "text": text,
                        "bias": bias,
                    }
                    for pref, final, text, bias in pv.phrase_sequences
                ],
            })
        print(json.dumps(payload, indent=2))
        return 0

    for pv in previews:
        label = (
            f"preset={pv.rule.preset}"
            if pv.rule.preset is not None
            else f"text={pv.rule.text!r}"
        )
        guard_parts: list[str] = []
        if pv.has_utf8_guard:
            guard_parts.append(f"utf8_guard={pv.utf8_guard_prefixes} prefixes")
        if pv.has_completion_guard:
            if pv.completion_prefixes:
                guard_parts.append(
                    f"completion_guard={pv.completion_prefixes} prefixes"
                )
            else:
                guard_parts.append("completion_guard=boundary-only")
        guard_str = f", {', '.join(guard_parts)}" if guard_parts else ""
        print(
            f"rule {label} (scope={pv.rule.scope}, bias={pv.rule.bias:g}): "
            f"{len(pv.static_tokens)} static token(s), "
            f"{len(pv.phrase_sequences)} multi-token phrase(s){guard_str}"
        )
        shown = pv.static_tokens if args.limit == 0 else pv.static_tokens[: args.limit]
        for tid, piece, bias in shown:
            print(f"  {tid:>7d}  {bias:>10.2g}  {piece!r}")
        if args.limit and len(pv.static_tokens) > args.limit:
            rem = len(pv.static_tokens) - args.limit
            print(f"  ... ({rem} more static tokens, pass --limit 0 to list all)")
        for pref, final, text, bias in pv.phrase_sequences:
            seq_str = ",".join(str(t) for t in (*pref, final))
            print(f"  phrase [{seq_str}]  {bias:>10.2g}  {text!r}")
    return 0


def _read_input_text(args: argparse.Namespace) -> str:
    if args.file is not None:
        if args.text is not None:
            raise ValueError("pass TEXT or --file, not both")
        with open(os.path.expanduser(args.file), encoding="utf-8") as fh:
            return fh.read()
    if args.text == "-":
        return sys.stdin.read()
    if args.text is not None:
        return args.text
    raise ValueError(
        "provide TEXT, --file PATH, --decode IDS, --preview-rule, or --text-bias"
    )


def cmd_tokenize(argv: list[str] | None = None, *, prog: str = "gmlx tokenize") -> int:
    ap = _build_parser(prog)
    args = ap.parse_args(argv)

    preview_mode = bool(args.preview_rule) or args.text_bias is not None
    if args.export_logit_bias and not preview_mode:
        print(
            "error: --export-logit-bias requires --preview-rule or --text-bias",
            file=sys.stderr,
        )
        return 2
    if preview_mode and (args.decode is not None or args.text is not None or args.file is not None):
        print(
            "error: --preview-rule/--text-bias cannot be combined with TEXT, --file, or --decode",
            file=sys.stderr,
        )
        return 2
    if args.decode is not None and (args.text is not None or args.file is not None or args.chat):
        print(
            "error: --decode cannot be combined with TEXT, --file, or --chat",
            file=sys.stderr,
        )
        return 2

    try:
        gguf_path, cfg_template = _resolve_model(args.model, args.config)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}", file=sys.stderr)
        return 2

    effective_template = (
        args.chat_template if args.chat_template is not None else cfg_template
    )
    try:
        tok, arch = _load_offline_tokenizer(gguf_path, chat_template=effective_template)
    except (FileNotFoundError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001
        print(f"error: failed to load tokenizer from {gguf_path}: {e}", file=sys.stderr)
        return 1

    if preview_mode:
        return _cmd_preview(args, tok)

    if args.decode is not None:
        try:
            ids = _parse_id_list(args.decode)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        vocab_size = len(tok)
        bad = [tid for tid in ids if tid >= vocab_size]
        if bad:
            print(
                f"error: --decode token id {bad[0]} is out of range for vocab size {vocab_size}",
                file=sys.stderr,
            )
            return 2
        try:
            text = tok.decode(ids, skip_special_tokens=False)
        except Exception as e:  # noqa: BLE001
            print(f"error: failed to decode token ids: {e}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps({"tokens": ids, "text": text}, indent=2))
        else:
            print(text)
        return 0

    try:
        raw_text = _read_input_text(args)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    rendered = raw_text
    if args.chat:
        if not getattr(tok, "chat_template", None):
            print(
                f"error: {os.path.basename(gguf_path)} has no chat template; "
                "pass --chat-template or omit --chat",
                file=sys.stderr,
            )
            return 2
        messages: list[dict[str, str]] = []
        if args.system is not None:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": raw_text})
        kwargs: dict[str, Any] = {}
        if args.think is not None:
            from gmlx.tui.reasoning import map_thinking_controls

            kwargs = map_thinking_controls(
                {}, "on" if args.think else "off", None, str(tok.chat_template)
            )
        try:
            rendered = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, **kwargs
            )
        except Exception as e:  # noqa: BLE001
            print(f"error: chat template render failed: {e}", file=sys.stderr)
            return 2
        from gmlx.gen.generation import encode_prompt

        ids = [int(t) for t in encode_prompt(tok, rendered)]
    else:
        ids = [int(t) for t in tok.encode(rendered, add_special_tokens=bool(args.special))]

    pieces = [tok.decode([tid], skip_special_tokens=False) for tid in ids]
    vocab_size = len(tok)

    if args.json:
        payload: dict[str, Any] = {
            "model": os.path.basename(gguf_path),
            "arch": arch,
            "vocab_size": vocab_size,
            "count": len(ids),
            "tokens": ids,
            "pieces": pieces,
        }
        if args.chat:
            payload["rendered"] = rendered
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"model: {os.path.basename(gguf_path)} (arch={arch or '?'}, "
        f"vocab={vocab_size}, tokens={len(ids)})"
    )
    print(f"ids: {ids}")
    for i, (tid, piece) in enumerate(zip(ids, pieces)):
        print(f"  {i:>4d}  {tid:>7d}  {piece!r}")
    return 0
