"""``gmlx cvec``: build, merge, and inspect llama.cpp-compatible control-vector GGUFs.

Subcommands:

- ``gmlx cvec make``: compute per-layer steering directions (mean difference or
  paired PCA) from a ``gmlx capture`` safetensors file and write a
  ``controlvector`` GGUF.
- ``gmlx cvec merge``: combine two or more ``controlvector`` GGUFs linearly
  with per-input weights and write a ``controlvector`` GGUF.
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
    out_exists = os.path.exists(out_abs)
    if out_exists and os.path.samefile(in_abs, out_abs):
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
    ap.print_help()
    return 2
