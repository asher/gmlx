# Copyright © 2026 Apple Inc.

import json
from typing import Any

import regex as re

# gmlx: accept hyphenated and dotted function names and parse balanced JSON
# with raw_decode so multiple same-line [TOOL_CALLS]name[ARGS]{...} calls work.
_call_head_regex = re.compile(r"\s*([A-Za-z0-9_.-]+)\s*\[ARGS\]\s*")
_decoder = json.JSONDecoder()

tool_call_start = "[TOOL_CALLS]"
tool_call_end = ""


def parse_tool_call(text: str, tools: Any | None = None):
    s = text.strip()
    calls_out: list[dict] = []
    pos = 0
    while pos < len(s):
        if s.startswith(tool_call_start, pos):
            pos += len(tool_call_start)
        m = _call_head_regex.match(s, pos)
        if m is None:
            break
        try:
            func_args, end = _decoder.raw_decode(s, m.end())
        except json.JSONDecodeError:
            break
        if not isinstance(func_args, dict):
            break
        calls_out.append(dict(name=m.group(1), arguments=func_args))
        pos = end
        while pos < len(s) and s[pos].isspace():
            pos += 1
    if calls_out:
        return calls_out[0] if len(calls_out) == 1 else calls_out

    match = _call_head_regex.search(s)
    if match is None:
        raise ValueError(f"Could not parse tool call from: {text}")
    try:
        func_args, _ = _decoder.raw_decode(s, match.end())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse tool call from: {text}") from exc
    if not isinstance(func_args, dict):
        raise ValueError(f"Could not parse tool call from: {text}")
    return dict(name=match.group(1), arguments=func_args)
