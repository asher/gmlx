# Vendored from mlx-lm 0.31.3 (mlx_lm/tool_parsers/mistral.py).
# Copyright © 2026 Apple Inc.

import json
from typing import Any

import regex as re

# Mistral emits two official tool-call shapes after the [TOOL_CALLS] marker:
#   - v11/tekken tokenizer: ``name[ARGS]{json}`` (Mistral-Small-3.x, Devstral, NemoChonk)
#   - classic v3 tokenizer: a JSON array ``[{"name": ..., "arguments": ...}]``
#     (Mistral-7B-v0.3, Mixtral, Ministral-8B)
# gmlx: accept hyphenated and dotted function names, and use raw_decode so
# multiple same-line [TOOL_CALLS]name[ARGS]{...} calls and nested braces parse
# cleanly without greedy matching across calls.
_call_head_regex = re.compile(r"\s*([A-Za-z0-9_.-]+)\s*\[ARGS\]\s*")
_malformed_head_regex = re.compile(r"[ \t]*([A-Za-z0-9_.-]+)[ \t]*\[ARGS\]")
_decoder = json.JSONDecoder()

tool_call_start = "[TOOL_CALLS]"
tool_call_end = ""


def _scan_one_after_marker(text: str, pos: int) -> tuple[int, dict | list[dict]] | None:
    """Parse one tool call body starting right after ``[TOOL_CALLS]`` at ``pos``."""
    m = _call_head_regex.match(text, pos)
    if m is not None:
        try:
            args, end = _decoder.raw_decode(text, m.end())
        except json.JSONDecodeError:
            return None
        if not isinstance(args, dict):
            return None
        return end, dict(name=m.group(1), arguments=args)

    j = pos
    n = len(text)
    while j < n and text[j].isspace():
        j += 1
    if j < n and text[j] in "[{":
        try:
            parsed, end = _decoder.raw_decode(text, j)
        except json.JSONDecodeError:
            return None
        calls = parsed if isinstance(parsed, list) else [parsed]
        if calls and all(isinstance(c, dict) and "name" in c for c in calls):
            return end, [
                dict(name=c["name"], arguments=c.get("arguments", {}))
                for c in calls
            ]
    return None


def _malformed_call_end(text: str, pos: int) -> int | None:
    """Return the span end when ``text[pos:]`` begins a malformed call body."""
    m = _malformed_head_regex.match(text, pos)
    if m is not None:
        search_from = m.end()
        j = search_from
        while j < len(text) and text[j] in " \t\r":
            j += 1
        if j < len(text) and text[j] == "\n":
            k = j + 1
            while k < len(text) and text[k] in " \t\r":
                k += 1
            if k < len(text) and text[k] == "{":
                search_from = k
    else:
        j = pos
        n = len(text)
        while j < n and text[j] in " \t\r":
            j += 1
        if j >= n or text.startswith(tool_call_start, j):
            return None
        if text[j] == "{":
            search_from = j + 1
        elif text[j] == "[":
            k = j + 1
            while k < n and text[k] in " \t\r\n":
                k += 1
            if k < n and text[k] == "{":
                search_from = k + 1
            else:
                return None
        else:
            return None
    end = len(text)
    next_marker = text.find(tool_call_start, search_from)
    if next_marker >= 0:
        end = min(end, next_marker)
    nl = text.find("\n", search_from)
    if nl >= 0:
        end = min(end, nl)
    return end


# gmlx: include malformed [TOOL_CALLS]name[ARGS]... / JSON spans so extractor
# logs a warning and strips them instead of silently leaking broken call text.
def find_tool_calls(text: str) -> list[tuple[int, int]]:
    """Return ``(start, end)`` spans of each ``[TOOL_CALLS]...`` call in ``text``."""
    spans: list[tuple[int, int]] = []
    pos = 0
    marker_len = len(tool_call_start)
    while True:
        idx = text.find(tool_call_start, pos)
        if idx < 0:
            break
        body_pos = idx + marker_len
        hit = _scan_one_after_marker(text, body_pos)
        if hit is None:
            bad_end = _malformed_call_end(text, body_pos)
            if bad_end is not None:
                spans.append((idx, bad_end))
                pos = bad_end
                continue
            pos = body_pos
            continue
        end, _ = hit
        spans.append((idx, end))
        pos = end
    return spans


def parse_tool_call(text: str, tools: Any | None = None):
    s = text.strip()
    if s.startswith(tool_call_start):
        spans = find_tool_calls(s)
        if spans:
            out: list[dict] = []
            for start, _ in spans:
                hit = _scan_one_after_marker(s, start + len(tool_call_start))
                if hit is None:
                    raise ValueError(f"Could not parse tool call from: {text}")
                _, item = hit
                if isinstance(item, list):
                    out.extend(item)
                else:
                    out.append(item)
            if out:
                return out[0] if len(out) == 1 else out
        s = s[len(tool_call_start) :].lstrip()

    # Direct body (marker already stripped by a caller).
    calls_out: list[dict] = []
    pos = 0
    while pos < len(s):
        if s.startswith(tool_call_start, pos):
            pos += len(tool_call_start)
        hit = _scan_one_after_marker(s, pos)
        if hit is None:
            break
        end, item = hit
        if isinstance(item, list):
            calls_out.extend(item)
        else:
            calls_out.append(item)
        pos = end
        while pos < len(s) and s[pos].isspace():
            pos += 1
    if calls_out:
        return calls_out[0] if len(calls_out) == 1 else calls_out

    m = _call_head_regex.search(s)
    if m is not None:
        try:
            args, _ = _decoder.raw_decode(s, m.end())
        except json.JSONDecodeError as exc:
            raise ValueError(f"Could not parse tool call from: {text}") from exc
        if isinstance(args, dict):
            return dict(name=m.group(1), arguments=args)
        raise ValueError(f"Could not parse tool call from: {text}")

    try:
        parsed = json.loads(s)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse tool call from: {text}") from exc

    calls = parsed if isinstance(parsed, list) else [parsed]
    if calls and all(isinstance(c, dict) and "name" in c for c in calls):
        return [dict(name=c["name"], arguments=c.get("arguments", {})) for c in calls]
    raise ValueError(f"Could not parse tool call from: {text}")
