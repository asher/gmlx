"""``gmlx cvec``: build, merge, inspect and calibrate control-vector GGUFs.

``make``, ``merge`` and ``inspect`` run without loading a base model. ``preset``
and ``auto`` load the base model to capture activations, select a layer band
and run KLD strength calibration.

Subcommands:

- ``gmlx cvec make``: compute per-layer steering directions from a
  ``gmlx capture`` safetensors file without loading a base model.
- ``gmlx cvec merge``: combine two or more ``controlvector`` GGUFs linearly
  with per-input weights without loading a base model.
- ``gmlx cvec inspect``: print metadata and per-layer L2 norms of a
  ``controlvector`` GGUF without loading a base model.
- ``gmlx cvec preset``: load a base model, capture a built-in contrast pack
  and calibrate a ``controlvector`` GGUF with KLD.
- ``gmlx cvec auto``: load a base model, capture custom positive and negative
  JSONL prompt files and calibrate a ``controlvector`` GGUF with KLD.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys

import numpy as np

from gmlx.commands.cvec_flag import parse_control_vector
from gmlx.load.cvec import (
    inspect_control_vector,
    load_control_vector,
    parse_layer_spec,
    save_control_vector,
    scan_control_vector_header,
)


def _build_parser(prog: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Build, merge, and inspect llama.cpp-compatible control-vector GGUF files.",
    )
    sub = ap.add_subparsers(dest="action", metavar="<action>")

    mk = sub.add_parser(
        "make",
        help="Build a control-vector GGUF from a gmlx capture safetensors file.",
        description=(
            "Compute per-layer steering directions from a gmlx capture "
            "safetensors file and write a llama.cpp-compatible control-vector "
            "GGUF. With --method mean (default), uses pos.mean - neg.mean. "
            "With --method pca, computes the first principal component of "
            "line-for-line paired prompt differences (pos[i] - neg[i]) from "
            "<pos>.rows and <neg>.rows, so positive and negative prompt files "
            "must align line by line. Capture row L maps directly to "
            "direction.L (for 0-based block L in 1..n_layer-1)."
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
        help=(
            "Positive prompt set name (reads <SET>.mean for --method mean "
            "or <SET>.rows for --method pca)."
        ),
    )
    mk.add_argument(
        "--neg",
        required=True,
        metavar="SET",
        help=(
            "Negative prompt set name (reads <SET>.mean for --method mean "
            "or <SET>.rows for --method pca)."
        ),
    )
    mk.add_argument(
        "--out",
        required=True,
        metavar="FILE",
        help="Output path for the control-vector GGUF file.",
    )
    mk.add_argument(
        "--method",
        choices=("mean", "pca"),
        default="mean",
        help=(
            "Direction extraction method: mean (pos.mean - neg.mean) or pca "
            "(first principal component of line-for-line paired differences "
            "pos[i] - neg[i] from <pos>.rows and <neg>.rows, requiring "
            "gmlx capture --rows <pos>,<neg> and matching prompt order). "
            "Default: mean."
        ),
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
            "matching llama-cvector-generator, refused with --method pca)."
        ),
    )

    mg = sub.add_parser(
        "merge",
        help="Combine two or more control-vector GGUFs linearly.",
        description=(
            "Combine two or more llama.cpp-compatible control-vector GGUF "
            "files as a weighted linear sum per layer (sum of w_i * v_i) and "
            "write a new control-vector GGUF. Each input takes the form "
            "CVEC or CVEC:WEIGHT (default weight 1.0, negative weights "
            "subtract)."
        ),
    )
    mg.add_argument(
        "inputs",
        nargs="+",
        type=parse_control_vector,
        metavar="CVEC[:WEIGHT]",
        help=(
            "Two or more input control-vector GGUF paths with optional finite "
            "weights as CVEC or CVEC:WEIGHT (default weight: 1.0, negative "
            "weights allowed)."
        ),
    )
    mg.add_argument(
        "--out",
        required=True,
        metavar="FILE",
        help="Output path for the merged control-vector GGUF file.",
    )
    mg.add_argument(
        "--layers",
        default=None,
        metavar="SPEC",
        help=(
            "0-based block indices or inclusive ranges to export, such as "
            "10-24 or 8,12-20 (valid range 1..n_layer-1, default: all "
            "layers selected by --layer-policy)."
        ),
    )
    mg.add_argument(
        "--arch",
        default=None,
        metavar="ARCH",
        help=(
            "Base GGUF architecture hint written to controlvector.model_hint "
            "(default: read from the input files)."
        ),
    )
    mg.add_argument(
        "--normalize",
        action="store_true",
        help=(
            "Scale each surviving output layer vector to unit L2 length 1.0 "
            "(default: off, preserving weighted sums verbatim)."
        ),
    )
    mg.add_argument(
        "--layer-policy",
        choices=("union", "intersect"),
        default="union",
        help=(
            "How to combine layer sets across inputs: union (missing layers "
            "contribute zero) or intersect (keep only layers present in every "
            "input). Default: union."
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

    from gmlx.commands.cli import _DtypeAction
    from gmlx.load.cvec import CVEC_APPLY_MODES

    def _add_recipe_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "-o",
            "--out",
            default=None,
            metavar="FILE",
            help="Output path for the generated control-vector GGUF.",
        )
        p.add_argument(
            "--method",
            choices=("mean", "pca"),
            default="mean",
            help="Direction extraction method: mean or pca (default: mean).",
        )
        p.add_argument(
            "--layers",
            default=None,
            metavar="SPEC",
            help=(
                "Override automatic layer-band selection with explicit 0-based "
                "block indices or ranges such as 10-20 (default: automatic)."
            ),
        )
        p.add_argument(
            "--mode",
            choices=CVEC_APPLY_MODES,
            default="add",
            help=(
                "Control-vector application mode used during KLD calibration: "
                "add, project, or clamp (default: add)."
            ),
        )
        p.add_argument(
            "--target-kld",
            type=float,
            default=0.01,
            metavar="X",
            help=(
                "Maximum held-out 10%% trimmed mean KLD used to pick the "
                "recommended strength during calibration (default: 0.01)."
            ),
        )
        p.add_argument(
            "--no-calibrate",
            action="store_true",
            help="Skip the KLD strength-calibration sweep after writing the vector.",
        )
        p.add_argument(
            "--text",
            default=None,
            metavar="FILE",
            help=(
                "Optional UTF-8 reference text for KLD calibration (default: "
                "built-in prose and code passage)."
            ),
        )
        p.add_argument(
            "--limit",
            type=int,
            default=None,
            metavar="N",
            help="Use only the first N contrast prompts (default: all).",
        )
        p.add_argument(
            "--think",
            action=argparse.BooleanOptionalAction,
            default=None,
            help=(
                "Render prompts with thinking on (--think) or off (--no-think) "
                "(default: preset setting or template default)."
            ),
        )
        p.add_argument(
            "--chat-template",
            default=None,
            metavar="STR|PATH",
            help="Inline Jinja chat template or path to a .jinja/.txt file.",
        )
        p.add_argument(
            "--config",
            default=None,
            metavar="FILE",
            help=(
                "Server config to resolve a model id against when MODEL is not "
                "a file path (default: first existing default config)."
            ),
        )
        placement = p.add_mutually_exclusive_group()
        placement.add_argument(
            "--stream-experts",
            action="store_true",
            help="Stream routed-expert stacks of a MoE model from disk.",
        )
        placement.add_argument(
            "--stream-cpu",
            action="store_true",
            help="Run the model on the CPU device streamed from the page cache.",
        )
        p.add_argument(
            "--dtype",
            choices=("auto", "bfloat16", "float16"),
            default=None,
            action=_DtypeAction,
            metavar="DTYPE",
            help="Activation dtype (default: auto).",
        )
        p.add_argument(
            "-v",
            "--verbose",
            action="store_true",
            help="Full load diagnostics instead of the progress spinner.",
        )
        p.add_argument(
            "--json",
            action="store_true",
            help="Print the build and calibration report as JSON.",
        )

    pre = sub.add_parser(
        "preset",
        help="Build and calibrate a control vector from a built-in contrast pack.",
        description=(
            "Capture a curated contrast prompt pack on MODEL, automatically "
            "pick the highest-separation layer band, write a control-vector "
            "GGUF, and calibrate recommended strengths with KLD in one load."
        ),
    )
    pre.add_argument(
        "preset",
        nargs="?",
        default=None,
        metavar="PRESET",
        help="Built-in preset name (run `gmlx cvec preset --list` to view all).",
    )
    pre.add_argument(
        "model",
        nargs="?",
        default=None,
        metavar="MODEL",
        help="GGUF path, or a model id or alias from the server config.",
    )
    pre.add_argument(
        "--list",
        action="store_true",
        help="List built-in control-vector presets and exit.",
    )
    _add_recipe_flags(pre)

    auto = sub.add_parser(
        "auto",
        help="Build and calibrate a control vector from custom prompt JSONL files.",
        description=(
            "Capture custom positive and negative JSONL prompt files on MODEL, "
            "automatically choose the highest-separation layer band, write a "
            "control-vector GGUF, and calibrate strengths with KLD in one load."
        ),
    )
    auto.add_argument(
        "model",
        metavar="MODEL",
        help="GGUF path, or a model id or alias from the server config.",
    )
    auto.add_argument(
        "--pos",
        required=True,
        metavar="FILE",
        help="Positive prompt JSONL file (one JSON string per line).",
    )
    auto.add_argument(
        "--neg",
        required=True,
        metavar="FILE",
        help="Negative prompt JSONL file (one JSON string per line).",
    )
    auto.add_argument(
        "--pos-system",
        default=None,
        metavar="TEXT",
        help="Optional system message applied when rendering --pos prompts.",
    )
    auto.add_argument(
        "--neg-system",
        default=None,
        metavar="TEXT",
        help="Optional system message applied when rendering --neg prompts.",
    )
    _add_recipe_flags(auto)
    return ap


def _cmd_make_mean(
    args: argparse.Namespace,
    cap_path: str,
) -> int:
    from safetensors import SafetensorError, safe_open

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
        if not math.isfinite(raw_norm):
            print(
                f"error: layer {k} difference norm is non-finite",
                file=sys.stderr,
            )
            return 1
        if raw_norm == 0.0:
            skipped.append(k)
            norm_rows.append((k, 0.0, 0.0))
            continue
        vec = (diff / raw_norm) if normalize else diff
        with np.errstate(over="ignore"):
            vec32 = np.ascontiguousarray(vec, dtype=np.float32)
        if not np.all(np.isfinite(vec32)):
            print(
                f"error: layer {k} vector overflows float32",
                file=sys.stderr,
            )
            return 1
        out_norm = float(np.linalg.norm(vec32.astype(np.float64)))
        if out_norm == 0.0:
            skipped.append(k)
            norm_rows.append((k, 0.0, 0.0))
            continue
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

    skipped_set = set(skipped)
    print(
        f"wrote {n_written} direction tensor(s) (method=mean, n_embd={n_embd}, "
        f"arch={arch or '?'}, normalize={'on' if normalize else 'off'}) -> "
        f"{args.out}"
    )
    print("  layer   raw_l2    out_l2")
    for k, raw_n, out_n in norm_rows:
        mark = "  (skipped)" if k in skipped_set else ""
        print(f"  {k:>5d}  {raw_n:>8.4f}  {out_n:>8.4f}{mark}")
    return 0


def _cmd_make_pca(
    args: argparse.Namespace,
    cap_path: str,
) -> int:
    from safetensors import SafetensorError, safe_open

    pos_key = f"{args.pos}.rows"
    neg_key = f"{args.neg}.rows"
    layers_out: dict[int, np.ndarray] = {}
    skipped: list[int] = []
    norm_rows: list[tuple[int, float, float, float]] = []
    try:
        with safe_open(cap_path, framework="numpy") as f:
            meta = f.metadata() or {}
            keys = set(f.keys())
            missing = [k for k in (pos_key, neg_key) if k not in keys]
            if missing:
                avail = sorted(k[:-5] for k in keys if k.endswith(".rows"))
                print(
                    f"error: --method pca requires {', '.join(repr(k) for k in missing)} "
                    f"in {args.capture} (available row sets: {', '.join(avail) or 'none'}). "
                    f"Re-run capture with: gmlx capture ... --rows {args.pos},{args.neg}",
                    file=sys.stderr,
                )
                return 2
            pos_slice = f.get_slice(pos_key)
            neg_slice = f.get_slice(neg_key)
            pos_shape = tuple(int(d) for d in pos_slice.get_shape())
            neg_shape = tuple(int(d) for d in neg_slice.get_shape())

            if len(pos_shape) != 3 or len(neg_shape) != 3:
                print(
                    f"error: expected 3D [n_layer, n_prompts, n_embd] tensors, got "
                    f"{pos_key}={pos_shape} and {neg_key}={neg_shape}",
                    file=sys.stderr,
                )
                return 1
            if pos_shape != neg_shape:
                if pos_shape[0] == neg_shape[0] and pos_shape[2] == neg_shape[2]:
                    print(
                        f"error: --method pca pairs prompts line by line and requires "
                        f"matching prompt counts, got {pos_key}={pos_shape[1]} "
                        f"and {neg_key}={neg_shape[1]}",
                        file=sys.stderr,
                    )
                    return 2
                print(
                    f"error: expected matching 3D [n_layer, n_prompts, n_embd] tensors, "
                    f"got {pos_key}={pos_shape} and {neg_key}={neg_shape}",
                    file=sys.stderr,
                )
                return 1

            n_layer, n_prompts, n_embd = pos_shape
            if n_layer < 2:
                print(
                    f"error: capture has {n_layer} layer(s); control vectors require "
                    "at least 2 layers (indices 1..n_layer-1)",
                    file=sys.stderr,
                )
                return 1
            if n_prompts < 2:
                print(
                    f"error: --method pca requires at least 2 paired prompts, got {n_prompts}",
                    file=sys.stderr,
                )
                return 2
            if n_embd < 1:
                print(
                    f"error: capture has invalid hidden size n_embd={n_embd}",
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

            for k in selected:
                diff = (
                    np.asarray(pos_slice[k], dtype=np.float64)
                    - np.asarray(neg_slice[k], dtype=np.float64)
                )
                if not np.all(np.isfinite(diff)):
                    print(
                        f"error: layer {k} paired differences contain NaN or Inf",
                        file=sys.stderr,
                    )
                    return 1
                try:
                    _u, s, vt = np.linalg.svd(diff, full_matrices=False)
                except np.linalg.LinAlgError as e:
                    print(f"error: layer {k} SVD failed: {e}", file=sys.stderr)
                    return 1
                if s.size > 0 and not math.isfinite(float(s[0])):
                    print(
                        f"error: layer {k} top singular value is non-finite",
                        file=sys.stderr,
                    )
                    return 1
                if s.size == 0 or float(s[0]) == 0.0:
                    skipped.append(k)
                    norm_rows.append((k, 0.0, 0.0, 0.0))
                    continue

                v = vt[0].copy()
                mu = diff.mean(axis=0)
                raw_norm = float(np.linalg.norm(mu))
                if not math.isfinite(raw_norm):
                    print(
                        f"error: layer {k} mean difference norm is non-finite",
                        file=sys.stderr,
                    )
                    return 1
                dot = float(np.dot(v, mu))
                if dot < 0.0 or (
                    dot == 0.0
                    and int((diff @ v < 0.0).sum()) > int((diff @ v > 0.0).sum())
                ):
                    v = -v
                    dot = -dot

                cos_mean = (dot / raw_norm) if raw_norm > 0.0 else 0.0
                with np.errstate(over="ignore"):
                    vec32 = np.ascontiguousarray(v, dtype=np.float32)
                if not np.all(np.isfinite(vec32)):
                    print(
                        f"error: layer {k} vector overflows float32",
                        file=sys.stderr,
                    )
                    return 1
                out_norm = float(np.linalg.norm(vec32.astype(np.float64)))
                layers_out[k] = vec32
                norm_rows.append((k, raw_norm, cos_mean, out_norm))
    except (OSError, SafetensorError) as e:
        print(f"error: cannot read {args.capture}: {e}", file=sys.stderr)
        return 1

    if skipped:
        print(
            f"warning: skipped {len(skipped)} layer(s) with zero variance: "
            f"{skipped[:8]}",
            file=sys.stderr,
        )
    if not layers_out:
        print(
            f"error: all selected layers had zero variance between "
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

    skipped_set = set(skipped)
    print(
        f"wrote {n_written} direction tensor(s) (method=pca, pairs={n_prompts}, "
        f"n_embd={n_embd}, arch={arch or '?'}, normalize=on) -> {args.out}"
    )
    print("  layer   raw_l2  cos_mean    out_l2")
    for k, raw_n, cos_m, out_n in norm_rows:
        mark = "  (skipped)" if k in skipped_set else ""
        print(f"  {k:>5d}  {raw_n:>8.4f}  {cos_m:>8.4f}  {out_n:>8.4f}{mark}")
    return 0


def _paths_same_file(in_abs: str, out_abs: str) -> bool:
    if os.path.exists(in_abs) and os.path.exists(out_abs) and os.path.samefile(in_abs, out_abs):
        return True
    return os.path.realpath(in_abs) == os.path.realpath(out_abs)


def _cmd_make(args: argparse.Namespace) -> int:
    cap_path = os.path.abspath(os.path.expanduser(args.capture))
    if not os.path.isfile(cap_path):
        print(f"error: capture file not found: {args.capture}", file=sys.stderr)
        return 2
    out_abs = os.path.abspath(os.path.expanduser(args.out))
    if _paths_same_file(cap_path, out_abs):
        print(
            f"error: --out ({args.out}) must not overwrite input capture "
            f"file {args.capture}",
            file=sys.stderr,
        )
        return 2
    if args.pos == args.neg:
        print("error: --pos and --neg must name different sets", file=sys.stderr)
        return 2
    if args.method == "pca" and args.no_normalize:
        print(
            "error: --no-normalize cannot be used with --method pca "
            "(a principal component is unit-length by definition)",
            file=sys.stderr,
        )
        return 2
    if args.method == "pca":
        return _cmd_make_pca(args, cap_path)
    return _cmd_make_mean(args, cap_path)


def _cmd_merge(args: argparse.Namespace) -> int:
    if len(args.inputs) < 2:
        print(
            "error: merge requires at least 2 input control vectors",
            file=sys.stderr,
        )
        return 2

    out_abs = os.path.abspath(os.path.expanduser(args.out))

    resolved_inputs: list[tuple[str, str, float]] = []
    for raw_path, weight in args.inputs:
        in_abs = os.path.abspath(os.path.expanduser(raw_path))
        if not os.path.isfile(in_abs):
            print(
                f"error: control vector file not found: {raw_path}",
                file=sys.stderr,
            )
            return 2
        if _paths_same_file(in_abs, out_abs):
            print(
                f"error: --out ({args.out}) must not overwrite input "
                f"control vector {raw_path}",
                file=sys.stderr,
            )
            return 2
        resolved_inputs.append((raw_path, in_abs, float(weight)))

    cvs = []
    eff_n_layers: list[int] = []
    for raw_path, in_abs, _weight in resolved_inputs:
        try:
            hdr = scan_control_vector_header(in_abs)
            cv = load_control_vector(in_abs)
        except (OSError, ValueError) as e:
            print(f"error: cannot read {raw_path}: {e}", file=sys.stderr)
            return 1
        lc = hdr.get("layer_count")
        in_n_layer = max(
            (int(lc) + 1) if lc is not None else 0,
            max(cv.layers) + 1,
        )
        eff_n_layers.append(in_n_layer)
        cvs.append(cv)

    eff_n_layer = max(eff_n_layers)
    n_embd = cvs[0].n_embd
    for (raw_path, _in_abs, _w), cv in zip(resolved_inputs[1:], cvs[1:]):
        if cv.n_embd != n_embd:
            print(
                f"error: hidden size mismatch: {resolved_inputs[0][0]} has "
                f"n_embd={n_embd}, but {raw_path} has n_embd={cv.n_embd}",
                file=sys.stderr,
            )
            return 1

    hints = list(dict.fromkeys(cv.model_hint for cv in cvs if cv.model_hint))
    if args.arch:
        arch = args.arch
    else:
        if len(hints) > 1:
            print(
                f"warning: input control vectors declare different model_hint "
                f"values ({', '.join(hints)}); using {hints[0]!r} "
                "(pass --arch to override)",
                file=sys.stderr,
            )
        arch = hints[0] if hints else None

    layer_sets = [set(cv.layers.keys()) for cv in cvs]
    if args.layer_policy == "union":
        candidate_layers = sorted(set().union(*layer_sets))
    else:
        candidate_layers = sorted(set.intersection(*layer_sets))

    if args.layers is not None:
        try:
            spec_layers = set(parse_layer_spec(args.layers, eff_n_layer))
        except ValueError as e:
            print(f"error: --layers: {e}", file=sys.stderr)
            return 2
        selected = [k for k in candidate_layers if k in spec_layers]
    else:
        selected = candidate_layers

    if not selected:
        print(
            "error: no layers remain after applying --layer-policy and "
            "--layers; nothing written",
            file=sys.stderr,
        )
        return 1

    weights = [w for _raw, _abs, w in resolved_inputs]
    layers_out: dict[int, np.ndarray] = {}
    skipped: list[int] = []
    norm_rows: list[tuple[int, float]] = []
    for k in selected:
        acc = np.zeros(n_embd, dtype=np.float64)
        for cv, weight in zip(cvs, weights):
            if k in cv.layers:
                acc += weight * np.asarray(cv.layers[k], dtype=np.float64)
        if not np.all(np.isfinite(acc)):
            print(
                f"error: layer {k} merged vector contains NaN or Inf",
                file=sys.stderr,
            )
            return 1
        raw_norm = float(np.linalg.norm(acc))
        if not math.isfinite(raw_norm):
            print(
                f"error: layer {k} merged vector norm is non-finite",
                file=sys.stderr,
            )
            return 1
        if raw_norm == 0.0:
            skipped.append(k)
            norm_rows.append((k, 0.0))
            continue
        vec = (acc / raw_norm) if args.normalize else acc
        with np.errstate(over="ignore"):
            vec32 = np.ascontiguousarray(vec, dtype=np.float32)
        if not np.all(np.isfinite(vec32)):
            print(
                f"error: layer {k} merged vector overflows float32",
                file=sys.stderr,
            )
            return 1
        out_norm = float(np.linalg.norm(vec32.astype(np.float64)))
        if out_norm == 0.0:
            skipped.append(k)
            norm_rows.append((k, 0.0))
            continue
        layers_out[k] = vec32
        norm_rows.append((k, out_norm))

    if skipped:
        print(
            f"warning: skipped {len(skipped)} layer(s) with zero norm after "
            f"merge: {skipped[:8]}",
            file=sys.stderr,
        )
    if not layers_out:
        print(
            "error: all selected layers had zero norm after merge; "
            "nothing written",
            file=sys.stderr,
        )
        return 1

    try:
        n_written = save_control_vector(
            layers_out, args.out, base_arch=arch, n_layer=eff_n_layer
        )
    except (OSError, ValueError) as e:
        print(f"error: failed to write {args.out}: {e}", file=sys.stderr)
        return 1

    skipped_set = set(skipped)
    print(
        f"merged {len(cvs)} control vector(s) -> {n_written} direction "
        f"tensor(s) (n_embd={n_embd}, arch={arch or '?'}, "
        f"policy={args.layer_policy}, "
        f"normalize={'on' if args.normalize else 'off'}) -> {args.out}"
    )
    print("  layer    out_l2")
    for k, out_n in norm_rows:
        mark = "  (skipped)" if k in skipped_set else ""
        print(f"  {k:>5d}  {out_n:>8.4f}{mark}")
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


def _resolve_recipe_model(raw: str, config_path: str | None) -> tuple[str, object]:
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
    return rm.path, rm


def _run_recipe(
    args: argparse.Namespace,
    *,
    label: str,
    pos_prompts: list[str],
    neg_prompts: list[str],
    pos_system: str | None,
    neg_system: str | None,
    default_think: bool | None,
) -> int:
    from gmlx.commands import capture as cap_cmd
    from gmlx.commands.cli import (
        ROPE_FLAGS,
        _TEMPLATE_TOKENS,
        _apply_resolved_to_args,
        _decide_table_cap,
        _ensure_stream_cb_caps,
        preload_wire_check,
        stream_placement,
    )
    from gmlx.commands.tool_preflight import check_or_exit
    from gmlx.load.cvec import cvec_arch_refusal
    from gmlx.memory.ceiling import apply_local_cache_limit
    from gmlx.tune.cvec_presets import (
        DEFAULT_CALIBRATION_TEXT,
        calibrate_cvec_kld,
        capture_contrast_rows,
        extract_directions,
        layer_probe_stats,
        pick_recommended_strength,
        select_layer_band,
    )

    if not args.out:
        print("error: --out FILE is required", file=sys.stderr)
        return 2
    if args.target_kld is None or not math.isfinite(args.target_kld) or args.target_kld <= 0.0:
        print(
            f"error: --target-kld must be a finite number > 0, got {args.target_kld!r}",
            file=sys.stderr,
        )
        return 2
    if args.limit is not None and args.limit < 2:
        print(f"error: --limit must be >= 2, got {args.limit}", file=sys.stderr)
        return 2

    try:
        gguf_path, rm = _resolve_recipe_model(args.model, args.config)
    except Exception as e:  # noqa: BLE001
        print(f"error: {e}", file=sys.stderr)
        return 2

    out_abs = os.path.abspath(os.path.expanduser(args.out))
    input_paths: list[tuple[str, str]] = [("model", gguf_path)]
    if args.text is not None:
        input_paths.append(("--text", os.path.abspath(os.path.expanduser(args.text))))
    for flag_name, attr_name in (("--pos", "pos"), ("--neg", "neg")):
        val = getattr(args, attr_name, None)
        if val is not None:
            input_paths.append((flag_name, os.path.abspath(os.path.expanduser(val))))
    for src_label, src_abs in input_paths:
        if _paths_same_file(src_abs, out_abs):
            print(
                f"error: --out ({args.out}) cannot overwrite input {src_label} ({src_abs})",
                file=sys.stderr,
            )
            return 2

    facts = cap_cmd.gguf_facts(gguf_path)
    arch = facts.get("arch")
    n_layer_hdr = facts.get("n_layer")
    refusal = cvec_arch_refusal(arch)
    if refusal is not None:
        print(f"error: {refusal}", file=sys.stderr)
        return 2
    if args.layers is not None and n_layer_hdr is not None:
        try:
            parse_layer_spec(args.layers, int(n_layer_hdr))
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    cal_text = DEFAULT_CALIBRATION_TEXT
    if args.text is not None:
        try:
            with open(os.path.expanduser(args.text), encoding="utf-8") as fh:
                cal_text = fh.read()
        except OSError as e:
            print(f"error: cannot read --text {args.text}: {e}", file=sys.stderr)
            return 2

    if args.limit is not None:
        pos_prompts = pos_prompts[: args.limit]
        neg_prompts = neg_prompts[: args.limit]

    load_kwargs: dict[str, object] = {
        "gguf": gguf_path,
        "chat_template": args.chat_template,
        "stream_cpu": bool(args.stream_cpu),
        "stream_experts": bool(args.stream_experts),
        "no_speculative": True,
        "prefill_feeder": None,
        "decode_feeder": None,
        "tables": None,
        "stream_fast_disk": None,
        "moe_experts": None,
        "moe_expert_mass": None,
        "moe_expert_probe": False,
        "moe_miss_shed": None,
        "moe_layer_shed": None,
        "moe_prestage": "ranked",
        "adapter": None,
        "control_vector": None,
        "control_vector_layer_range": None,
        "control_vector_mode": None,
        "verbose": bool(args.verbose),
    }
    for dest in ROPE_FLAGS:
        load_kwargs[dest] = None
    load_ns = argparse.Namespace(**load_kwargs)
    if rm is not None:
        explicit: set[str] = set()
        if args.stream_cpu:
            explicit.add("stream_cpu")
        if args.stream_experts:
            explicit.add("stream_experts")
        if args.chat_template is not None:
            explicit.add("chat_template")
        _apply_resolved_to_args(load_ns, rm, explicit)
        if getattr(rm, "prefill_feeder", None) is not None:
            load_ns.prefill_feeder = rm.prefill_feeder
        # Always capture and calibrate against the bare base model (no drafter).
        load_ns.no_speculative = True
        load_ns.adapter = None
        load_ns.control_vector = None
        load_ns.control_vector_layer_range = None
        load_ns.control_vector_mode = None
        load_ns._cvec_ranges = None
        load_ns._cvec_modes = None

    # Keep stdout clean for machine-readable --json output while preflight,
    # load UI, activation capture, and KLD calibration run.
    stdout_ctx = (
        contextlib.redirect_stdout(sys.stderr)
        if args.json
        else contextlib.nullcontext()
    )
    model = None
    with stdout_ctx:
        try:
            # Whole-machine memory preflight before loading weights (mirrors capture/run).
            sys_bytes = max(
                len((pos_system or "").encode("utf-8")),
                len((neg_system or "").encode("utf-8")),
            )
            longest = max(
                (len(p.encode("utf-8")) for p in (*pos_prompts, *neg_prompts)),
                default=256,
            )
            preflight_depth = max(longest + sys_bytes + _TEMPLATE_TOKENS, 256)
            _decide_table_cap(load_ns)
            preload_wire_check(load_ns, depth=preflight_depth)
            check_or_exit(
                gguf_path,
                ctx_tokens=preflight_depth,
                streaming=bool(load_ns.stream_experts or load_ns.stream_cpu),
            )
            _ensure_stream_cb_caps(load_ns)
            apply_local_cache_limit(
                (gguf_path,),
                verbose=bool(args.verbose),
                stream=stream_placement(load_ns),
            )
            cap_cmd.install_render_fixes()
            try:
                model, processor, config = cap_cmd.load(load_ns)
            except Exception as e:  # noqa: BLE001
                print(f"error: failed to load {gguf_path}: {e}", file=sys.stderr)
                return 1

            think_choice = args.think if args.think is not None else default_think
            template_kwargs: dict = {}
            if think_choice is not None:
                from gmlx.gen.thinking_budget import processor_template
                from gmlx.tui.reasoning import map_thinking_controls

                tmpl = processor_template(processor)
                template_kwargs = map_thinking_controls(
                    {}, "on" if think_choice else "off", None, tmpl
                )

            try:
                pos_rows, neg_rows = capture_contrast_rows(
                    model,
                    processor,
                    config,
                    pos_prompts=pos_prompts,
                    neg_prompts=neg_prompts,
                    pos_system=pos_system,
                    neg_system=neg_system,
                    template_kwargs=template_kwargs,
                    n_layer=n_layer_hdr,
                )
            except Exception as e:  # noqa: BLE001
                print(f"error: activation capture failed: {e}", file=sys.stderr)
                return 1

            n_layer = int(pos_rows.shape[0])
            n_embd = int(pos_rows.shape[2])
            raw_stats = layer_probe_stats(pos_rows, neg_rows)

            try:
                if args.layers is not None:
                    selected = parse_layer_spec(args.layers, n_layer)
                    chosen_set = set(selected)
                    from gmlx.tune.cvec_presets import LayerStat, score_layer_stats

                    layer_stats = [
                        LayerStat(
                            layer=k,
                            raw_l2=l2,
                            auroc=auroc,
                            score=sc,
                            selected=(k in chosen_set),
                            fisher=fisher,
                        )
                        for k, l2, auroc, fisher, sc in score_layer_stats(raw_stats)
                    ]
                else:
                    selected, layer_stats = select_layer_band(raw_stats, n_layer)
            except ValueError as e:
                print(f"error: layer selection failed: {e}", file=sys.stderr)
                return 2

            try:
                directions = extract_directions(
                    pos_rows, neg_rows, selected, method=args.method, normalize=True
                )
                n_written = save_control_vector(
                    directions, args.out, base_arch=arch, n_layer=n_layer
                )
            except (OSError, ValueError) as e:
                print(f"error: failed to build control vector: {e}", file=sys.stderr)
                return 1

            cal_points = []
            rec_strength = None
            if not args.no_calibrate:
                tokenizer = getattr(processor, "tokenizer", processor)
                try:
                    cal_points = calibrate_cvec_kld(
                        model,
                        tokenizer,
                        config,
                        args.out,
                        base_arch=str(arch or ""),
                        apply_mode=args.mode,
                        text=cal_text,
                        target_kld=float(args.target_kld),
                    )
                    rec_strength = pick_recommended_strength(
                        cal_points, target_kld=float(args.target_kld)
                    )
                except Exception as e:  # noqa: BLE001
                    print(f"warning: KLD calibration skipped ({e})", file=sys.stderr)
        finally:
            from gmlx.stream import budget as bmod

            bmod.set_wire_room_depth(None)
            if model is not None:
                from gmlx.stream.installs import release
                from gmlx.stream.pagecache import release_streaming_for

                release(model)
                release_streaming_for(gguf_path)

    if args.json:
        payload = {
            "recipe": label,
            "model": os.path.basename(gguf_path),
            "arch": arch,
            "n_layer": n_layer,
            "n_embd": n_embd,
            "method": args.method,
            "mode": args.mode,
            "out": os.path.abspath(args.out),
            "n_written": n_written,
            "selected_layers": list(selected),
            "layers": [
                {
                    "layer": s.layer,
                    "raw_l2": round(s.raw_l2, 6),
                    "auroc": round(s.auroc, 4),
                    "fisher": round(s.fisher, 4) if math.isfinite(s.fisher) else None,
                    "selected": s.selected,
                }
                for s in layer_stats
            ],
            "target_kld": float(args.target_kld),
            "recommended_strength": rec_strength,
            "calibration": [
                {
                    "strength": p.strength,
                    "mean_kld": (
                        round(p.mean_kld, 6) if math.isfinite(p.mean_kld) else None
                    ),
                    "trimmed_kld": (
                        round(
                            p.trimmed_kld if p.trimmed_kld is not None else p.mean_kld,
                            6,
                        )
                        if math.isfinite(
                            p.trimmed_kld if p.trimmed_kld is not None else p.mean_kld
                        )
                        else None
                    ),
                    "stderr": round(p.stderr, 6) if math.isfinite(p.stderr) else None,
                    "same_top_p": round(p.same_top_p, 4),
                    "within_target": p.within_target,
                }
                for p in cal_points
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0

    def _format_layers(layers: tuple[int, ...]) -> str:
        if not layers:
            return "none"
        runs: list[str] = []
        lo = hi = layers[0]
        for k in layers[1:]:
            if k == hi + 1:
                hi = k
            else:
                runs.append(f"{lo}-{hi}" if hi > lo else str(lo))
                lo = hi = k
        runs.append(f"{lo}-{hi}" if hi > lo else str(lo))
        return ",".join(runs)

    band = _format_layers(selected)
    print(
        f"built {label} control vector -> {args.out} "
        f"({n_written} layers [{band}], method={args.method}, "
        f"arch={arch or '?'}, n_embd={n_embd})"
    )
    print("  layer   raw_l2   auroc  fisher  selected")
    for s in layer_stats:
        mark = "*" if s.selected else ""
        fisher_s = f"{s.fisher:>6.2f}" if math.isfinite(s.fisher) else f"{'inf':>6s}"
        print(f"  {s.layer:>5d}  {s.raw_l2:>8.4f}  {s.auroc:>6.3f}  {fisher_s}  {mark}")
    if cal_points:
        print(
            f"\nKLD calibration (mode={args.mode}, "
            f"trimmed target<={args.target_kld:g}):"
        )
        print("  strength  mean_kld  trim_kld   stderr  same_top_p  status")
        for p in cal_points:
            trim_v = p.trimmed_kld if p.trimmed_kld is not None else p.mean_kld
            status = "ok" if p.within_target else "high-drift"
            print(
                f"  {p.strength:>8.4g}  {p.mean_kld:>8.5f}  {trim_v:>8.5f}  "
                f"{p.stderr:>7.5f}  {p.same_top_p * 100:>9.1f}%  {status}"
            )
    if rec_strength is not None:
        mode_flag = (
            f" --control-vector-mode {args.mode}" if args.mode != "add" else ""
        )
        print(
            f"\nrecommended: gmlx run {args.model} "
            f"--control-vector {args.out}:{rec_strength:g}{mode_flag}"
        )
    elif cal_points:
        finite_points = [
            p
            for p in cal_points
            if math.isfinite(p.trimmed_kld if p.trimmed_kld is not None else p.mean_kld)
        ]
        if finite_points:
            lowest = min(
                finite_points,
                key=lambda p: p.trimmed_kld if p.trimmed_kld is not None else p.mean_kld,
            )
            lowest_trim = (
                lowest.trimmed_kld if lowest.trimmed_kld is not None else lowest.mean_kld
            )
            print(
                f"\nno tested strength stayed within target trimmed KLD <= {args.target_kld:g} "
                f"(lowest drift: {lowest.strength:g} at trim_kld={lowest_trim:.5f}, "
                f"mean_kld={lowest.mean_kld:.5f}). Raise --target-kld or pick a "
                "narrower --layers band"
            )
        else:
            print(
                f"\nno tested strength produced finite KLD drift against target "
                f"<= {args.target_kld:g}. Pick a narrower --layers band or smaller strength"
            )
    return 0


def _cmd_preset(args: argparse.Namespace) -> int:
    from gmlx.tune.cvec_presets import CVEC_PRESETS

    if args.list:
        if args.json:
            payload = [
                {
                    "name": p.name,
                    "description": p.description,
                    "prompts": len(p.prompts),
                    "think": p.think,
                }
                for p in CVEC_PRESETS.values()
            ]
            print(json.dumps(payload, indent=2))
            return 0
        print("built-in control-vector presets:")
        for p in CVEC_PRESETS.values():
            think_note = "think" if p.think else "no-think"
            print(
                f"  {p.name:<16s}  ({len(p.prompts)} pairs, {think_note})  "
                f"{p.description}"
            )
        return 0

    if not args.preset or not args.model:
        print(
            "error: preset and MODEL are required (or pass --list)",
            file=sys.stderr,
        )
        return 2
    preset = CVEC_PRESETS.get(args.preset)
    if preset is None:
        avail = ", ".join(sorted(CVEC_PRESETS))
        print(
            f"error: unknown preset {args.preset!r} (available: {avail})",
            file=sys.stderr,
        )
        return 2

    return _run_recipe(
        args,
        label=f"preset:{preset.name}",
        pos_prompts=list(preset.prompts),
        neg_prompts=list(preset.prompts),
        pos_system=preset.pos_system,
        neg_system=preset.neg_system,
        default_think=preset.think,
    )


def _cmd_auto(args: argparse.Namespace) -> int:
    from gmlx.tune.cvec_presets import load_prompt_jsonl

    try:
        pos_prompts = load_prompt_jsonl(args.pos, limit=args.limit)
        neg_prompts = load_prompt_jsonl(args.neg, limit=args.limit)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if args.method == "pca":
        if len(pos_prompts) != len(neg_prompts):
            print(
                f"error: --method pca requires equal prompt counts, got "
                f"--pos={len(pos_prompts)} and --neg={len(neg_prompts)}",
                file=sys.stderr,
            )
            return 2
        if len(pos_prompts) < 2:
            print(
                f"error: --method pca requires at least 2 prompt pairs, got "
                f"{len(pos_prompts)}",
                file=sys.stderr,
            )
            return 2

    return _run_recipe(
        args,
        label="auto",
        pos_prompts=pos_prompts,
        neg_prompts=neg_prompts,
        pos_system=args.pos_system,
        neg_system=args.neg_system,
        default_think=None,
    )


def main(argv: list[str] | None = None, *, prog: str = "gmlx cvec") -> int:
    ap = _build_parser(prog)
    args = ap.parse_args(argv)
    if args.action is None:
        ap.print_help()
        return 2
    if args.action == "make":
        return _cmd_make(args)
    if args.action == "merge":
        return _cmd_merge(args)
    if args.action == "inspect":
        return _cmd_inspect(args)
    if args.action == "preset":
        return _cmd_preset(args)
    if args.action == "auto":
        return _cmd_auto(args)
    ap.print_help()
    return 2
