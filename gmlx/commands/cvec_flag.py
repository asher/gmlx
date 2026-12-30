"""Shared ``--control-vector`` and ``--control-vector-layer-range`` flags.

Mirrors ``gmlx/commands/adapter_flag.py``: the text after the last colon is
parsed as a float strength (negative values allowed) when valid, so file paths
containing colons still work. The default strength is 1.0.
"""
from __future__ import annotations

import argparse
import math
import os


def parse_control_vector(text: str) -> tuple[str, float]:
    """Parse ``PATH`` or ``PATH:STRENGTH`` into ``(path, strength)``."""
    head, sep, tail = text.rpartition(":")
    path, strength = text, 1.0
    if sep and head:
        try:
            path, strength = head, float(tail)
        except ValueError:
            path, strength = text, 1.0
        else:
            if "_" in tail:
                raise argparse.ArgumentTypeError(
                    f"a strength is written without underscores, got "
                    f"{tail!r} in {text!r}"
                )
    if not path or not math.isfinite(strength):
        raise argparse.ArgumentTypeError(
            "a control vector file with an optional finite strength, as PATH "
            f"or PATH:STRENGTH, is required, got {text!r}"
        )
    return path, strength


def format_control_vector(path: str, strength: float) -> str:
    """Format ``(path, strength)`` so it parses back identically."""
    return f"{path}:{float(strength)!r}"


def add_cvec_flags(p: argparse.ArgumentParser, *, help: str,
                   range_help: str | None = None,
                   mode_help: str | None = None) -> None:
    """Add ``--control-vector``, ``--control-vector-layer-range``, and
    ``--control-vector-mode``."""
    from gmlx.load.cvec import CVEC_APPLY_MODES

    p.add_argument(
        "--control-vector",
        action="append",
        type=parse_control_vector,
        default=None,
        metavar="PATH[:STRENGTH]",
        help=help,
    )
    p.add_argument(
        "--control-vector-layer-range",
        nargs=2,
        type=int,
        default=None,
        metavar=("START", "END"),
        help=range_help
        or (
            "Apply control vectors only to 0-based blocks START..END "
            "inclusive (valid range 1..n_layer-1, matching llama.cpp, "
            "default: all layers in the file). Requires --control-vector."
        ),
    )
    p.add_argument(
        "--control-vector-mode",
        choices=CVEC_APPLY_MODES,
        default=None,
        help=mode_help
        or (
            "How to apply --control-vector to each steered residual stream: "
            "add (h + s*v, default), project (h - s*(h.u)*u, directional "
            "orthogonalization), or clamp (h - s*max(0, h.u)*u for s >= 0, "
            "suppressing only activations aligned with the direction). "
            "Requires --control-vector."
        ),
    )


def cvec_paths(items) -> list[str]:
    """Extract file paths from ``args.control_vector``."""
    return [p for p, _s in items or ()]


def duplicate_cvec(items) -> str | None:
    """Return a path listed twice in ``items`` (normalized), or None."""
    seen: set[str] = set()
    for p, _s in items or ():
        key = os.path.normpath(os.path.abspath(os.path.expanduser(p)))
        if key in seen:
            return p
        seen.add(key)
    return None


def resolve_layer_range(raw, n_layer: int | None = None) -> tuple[int, int] | None:
    """Validate ``args.control_vector_layer_range`` into ``(start, end)``."""
    if raw is None:
        return None
    from gmlx.load.cvec import parse_layer_range

    return parse_layer_range(raw[0], raw[1], n_layer)
