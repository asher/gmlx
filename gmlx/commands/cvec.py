"""``gmlx cvec``: build and inspect llama.cpp-compatible control-vector GGUFs.

Subcommands:

- ``gmlx cvec make``: compute per-layer mean differences from a
  ``gmlx capture`` safetensors file and write a ``controlvector`` GGUF.
- ``gmlx cvec inspect``: print metadata and per-layer L2 norms of a
  ``controlvector`` GGUF without loading a base model.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

from gmlx.load.cvec import (
    inspect_control_vector,
    parse_layer_spec,
    save_control_vector,
)


def _build_parser(prog: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Build and inspect llama.cpp-compatible control-vector GGUF files.",
    )
    sub = ap.add_subparsers(dest="action", metavar="<action>")

    mk = sub.add_parser(
        "make",
        help="Build a control-vector GGUF from a gmlx capture safetensors file.",
        description=(
            "Compute per-layer mean differences (pos.mean - neg.mean) from a "
            "gmlx capture safetensors file and write a llama.cpp-compatible "
            "control-vector GGUF. Capture row L maps directly to direction.L "
            "(for 0-based block L in 1..n_layer-1)."
        ),
    )
    mk.add_argument(
        "capture",
        metavar="CAPTURE",
        help="Path to a safetensors file written by gmlx capture.",
    )
    mk.add_argument(
        "--pos",
        required=True,
        metavar="SET",
        help="Positive prompt set name (reads <SET>.mean from CAPTURE).",
    )
    mk.add_argument(
        "--neg",
        required=True,
        metavar="SET",
        help="Negative prompt set name (reads <SET>.mean from CAPTURE).",
    )
    mk.add_argument(
        "--out",
        required=True,
        metavar="FILE",
        help="Output path for the control-vector GGUF file.",
    )
    mk.add_argument(
        "--layers",
        default=None,
        metavar="SPEC",
        help=(
            "0-based block indices or inclusive ranges to export, such as "
            "10-24 or 8,12-20 (valid range 1..n_layer-1, default: all "
            "steerable layers 1..n_layer-1)."
        ),
    )
    mk.add_argument(
        "--arch",
        default=None,
        metavar="ARCH",
        help=(
            "Base GGUF architecture hint written to controlvector.model_hint "
            "(default: read from the capture file metadata)."
        ),
    )
    mk.add_argument(
        "--no-normalize",
        action="store_true",
        help=(
            "Keep raw mean differences instead of scaling each layer vector "
            "to unit L2 length 1.0 (default: normalize to length 1.0, "
            "matching llama-cvector-generator)."
        ),
    )

    ins = sub.add_parser(
        "inspect",
        help="Show metadata and per-layer norms of a control-vector GGUF.",
        description=(
            "Print metadata (model_hint, layer_count, hidden size, sha256) "
            "and per-layer L2 norms of a control-vector GGUF without loading "
            "a base model."
        ),
    )
    ins.add_argument(
        "path",
        metavar="CVEC",
        help="Path to a control-vector GGUF file.",
    )
    ins.add_argument(
        "--json",
        action="store_true",
        help="Print the inspection report as JSON (default: text table).",
    )
    return ap


def _cmd_make(args: argparse.Namespace) -> int:
    from safetensors import SafetensorError, safe_open

    cap_path = os.path.abspath(os.path.expanduser(args.capture))
    if not os.path.isfile(cap_path):
        print(f"error: capture file not found: {args.capture}", file=sys.stderr)
        return 2
    if args.pos == args.neg:
        print("error: --pos and --neg must name different sets", file=sys.stderr)
        return 2

    pos_key = f"{args.pos}.mean"
    neg_key = f"{args.neg}.mean"
    try:
        with safe_open(cap_path, framework="numpy") as f:
            meta = f.metadata() or {}
            keys = set(f.keys())
            if pos_key not in keys:
                avail = sorted(k[:-5] for k in keys if k.endswith(".mean"))
                print(
                    f"error: {pos_key!r} not found in {args.capture} "
                    f"(available sets: {', '.join(avail) or 'none'})",
                    file=sys.stderr,
                )
                return 2
            if neg_key not in keys:
                avail = sorted(k[:-5] for k in keys if k.endswith(".mean"))
                print(
                    f"error: {neg_key!r} not found in {args.capture} "
                    f"(available sets: {', '.join(avail) or 'none'})",
                    file=sys.stderr,
                )
                return 2
            pos_mean = np.asarray(f.get_tensor(pos_key), dtype=np.float64)
            neg_mean = np.asarray(f.get_tensor(neg_key), dtype=np.float64)
    except (OSError, SafetensorError) as e:
        print(f"error: cannot read {args.capture}: {e}", file=sys.stderr)
        return 1

    if pos_mean.ndim != 2 or neg_mean.ndim != 2 or pos_mean.shape != neg_mean.shape:
        print(
            f"error: expected matching 2D [n_layer, n_embd] tensors, got "
            f"{pos_key}={pos_mean.shape} and {neg_key}={neg_mean.shape}",
            file=sys.stderr,
        )
        return 1

    n_layer, n_embd = int(pos_mean.shape[0]), int(pos_mean.shape[1])
    if n_layer < 2:
        print(
            f"error: capture has {n_layer} layer(s); control vectors require "
            "at least 2 layers (indices 1..n_layer-1)",
            file=sys.stderr,
        )
        return 1

    try:
        selected = (
            parse_layer_spec(args.layers, n_layer)
            if args.layers is not None
            else tuple(range(1, n_layer))
        )
    except ValueError as e:
        print(f"error: --layers: {e}", file=sys.stderr)
        return 2

    arch = args.arch or meta.get("arch") or None
    normalize = not args.no_normalize

    layers_out: dict[int, np.ndarray] = {}
    skipped: list[int] = []
    norm_rows: list[tuple[int, float, float]] = []
    for k in selected:
        diff = pos_mean[k] - neg_mean[k]
        if not np.all(np.isfinite(diff)):
            print(
                f"error: layer {k} difference contains NaN or Inf",
                file=sys.stderr,
            )
            return 1
        raw_norm = float(np.linalg.norm(diff))
        if not math.isfinite(raw_norm) or raw_norm == 0.0:
            skipped.append(k)
            norm_rows.append((k, 0.0, 0.0))
            continue
        vec = (diff / raw_norm) if normalize else diff
        vec32 = np.ascontiguousarray(vec, dtype=np.float32)
        if not np.all(np.isfinite(vec32)):
            print(
                f"error: layer {k} vector overflows float32",
                file=sys.stderr,
            )
            return 1
        out_norm = float(np.linalg.norm(vec32.astype(np.float64)))
        layers_out[k] = vec32
        norm_rows.append((k, raw_norm, out_norm))

    if skipped:
        print(
            f"warning: skipped {len(skipped)} layer(s) with zero difference: "
            f"{skipped[:8]}",
            file=sys.stderr,
        )
    if not layers_out:
        print(
            f"error: all selected layers had zero difference between "
            f"{args.pos!r} and {args.neg!r}; nothing written",
            file=sys.stderr,
        )
        return 1

    try:
        n_written = save_control_vector(
            layers_out, args.out, base_arch=arch, n_layer=n_layer
        )
    except (OSError, ValueError) as e:
        print(f"error: failed to write {args.out}: {e}", file=sys.stderr)
        return 1

    print(
        f"wrote {n_written} direction tensor(s) (n_embd={n_embd}, "
        f"arch={arch or '?'}, normalize={'on' if normalize else 'off'}) -> "
        f"{args.out}"
    )
    print("  layer   raw_l2    out_l2")
    for k, raw_n, out_n in norm_rows:
        mark = "  (skipped)" if raw_n == 0.0 else ""
        print(f"  {k:>5d}  {raw_n:>8.4f}  {out_n:>8.4f}{mark}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    try:
        info = inspect_control_vector(args.path)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(info, indent=2))
        return 0
    print(f"control vector: {info['path']}")
    print(f"  model_hint:  {info['model_hint'] or '(none)'}")
    print(f"  layer_count: {info['layer_count'] if info['layer_count'] is not None else '(unset)'}")
    print(f"  n_embd:      {info['n_embd']}")
    print(f"  tensors:     {info['n_tensors']}")
    print(f"  size:        {info['nbytes']} bytes")
    print(f"  sha256:      {info['sha256']}")
    print("  layer       l2        min        max")
    for row in info["layers"]:
        print(
            f"  {row['layer']:>5d}  {row['norm']:>8.4f}  "
            f"{row['min']:>9.4f}  {row['max']:>9.4f}"
        )
    return 0


def main(argv: list[str] | None = None, *, prog: str = "gmlx cvec") -> int:
    ap = _build_parser(prog)
    args = ap.parse_args(argv)
    if args.action is None:
        ap.print_help()
        return 2
    if args.action == "make":
        return _cmd_make(args)
    if args.action == "inspect":
        return _cmd_inspect(args)
    ap.print_help()
    return 2
