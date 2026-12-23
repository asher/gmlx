#!/usr/bin/env python3
"""Generate docs/arch-coverage.md from arch_table.py intersected with the
mlx-lm that gmlx carries (gmlx._vendor.mlx_lm).

Walks ``gmlx/_vendor/mlx_lm/models/*.py`` for modules defining ``class
Model`` (the loadable model_types), intersects with
``arch_table.ARCH_TABLE``, and writes a Markdown status table. ``--check`` verifies the committed doc is up to date (CI);
``--strict`` exits non-zero on an inconsistency - an arch with a synthesizer
whose mlx-lm ``class Model`` is missing, or that isn't in the table.

  python scripts/check-coverage.py            # (re)write docs/arch-coverage.md
  python scripts/check-coverage.py --check     # fail if the doc is stale
  python scripts/check-coverage.py --strict    # fail on a coverage inconsistency
"""

from __future__ import annotations

import argparse
import re
import sys
import textwrap
from pathlib import Path

# Run from a source checkout without installing the package.
_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
_ALIAS = re.compile(r"^import (gmlx\.[\w.]+) as _owned$", re.MULTILINE)

import gmlx.load.arch_table as arch_table  # noqa: E402
import gmlx.load.config_synth as config_synth  # noqa: E402
from gmlx.models.owned import OWNED_LM_MODELS  # noqa: E402


def mlx_lm_model_types() -> dict[str, bool]:
    """Map every ``gmlx/_vendor/mlx_lm/models/<stem>.py`` to whether it
    defines ``class Model`` (the ~10 utility modules without one are the
    non-loadable filter). A file that is an alias of an owned gmlx module
    counts by that module's source."""
    import gmlx._vendor.mlx_lm.models as models_pkg

    models_dir = Path(models_pkg.__file__).parent
    out: dict[str, bool] = {}
    for path in sorted(models_dir.glob("*.py")):
        if path.stem.startswith("_"):
            continue
        text = path.read_text(encoding="utf-8")
        alias = _ALIAS.search(text)
        if alias is not None:
            text = (_REPO / (alias.group(1).replace(".", "/") + ".py")
                    ).read_text(encoding="utf-8")
        out[path.stem] = "class Model" in text
    return out


def _has_model_class(e, have_class: dict[str, bool]) -> bool:
    """Does the backend ship ``class Model`` for this arch? Almost every arch
    is mlx-lm; a few are mlx-vlm, and the encoder embedders are gmlx's own
    classes, so consult the right package."""
    if e.backend == "mlx-vlm":
        return arch_table.mlx_vlm_has_model(e.model_type)
    if e.backend == "gmlx":
        return arch_table.gmlx_has_model(e.gguf_arch)
    if e.model_type in OWNED_LM_MODELS:
        # gmlx owns the model type, and the vendored loader resolves it to
        # the gmlx module, so it counts as backed.
        return arch_table.mlx_lm_has_model(e.model_type)
    return have_class.get(e.model_type, False)


def build_rows():
    from gmlx.cluster import contract as cluster_contract

    have_class = mlx_lm_model_types()
    rows = []
    for arch, e in sorted(arch_table.ARCH_TABLE.items()):
        cls = _has_model_class(e, have_class)
        synth = arch_table.has_synth(arch)
        if arch in config_synth.DISABLED_ARCHES:
            status = "disabled (no known-good GGUF)"
        elif not cls:
            status = f"needs {e.backend}"
        elif synth:
            status = "loadable"
        else:
            status = "needs synth (hf_source)"
        cluster = cluster_contract.adapter_for(e.model_type) is not None
        rows.append({
            "arch": arch, "model_type": e.model_type, "family": e.family,
            "backend": e.backend, "cls": cls, "synth": synth, "status": status,
            "cluster": cluster, "caveat": e.caveat,
        })
    return rows, have_class


def render_md(rows) -> str:
    loadable = sum(1 for r in rows if r["status"] == "loadable")
    all_loadable = loadable == len(rows)
    cluster_count = sum(1 for r in rows if r["cluster"])

    def para(text: str) -> str:
        return textwrap.fill(text, width=79, break_long_words=False,
                             break_on_hyphens=False)

    lines = [
        "# Supported architectures",
        "",
        para(f"gmlx maps {len(rows)} GGUF architectures to model types, and "
             f"{'all ' if all_loadable else ''}{loadable} of them load "
             f"end-to-end with no `hf_source`. {cluster_count} of them split "
             "across paired Macs in [cluster mode](cluster.md). "
             "`scripts/check-coverage.py` generates this page from the "
             "architecture table, the cluster registry and the mlx-lm that "
             "gmlx carries, so do not edit it by hand."),
        "",
        para("A GGUF loads when gmlx maps its `general.architecture` to a model "
             "type, the backend has a model class for that type, and a config "
             "synthesizer exists for the architecture. The backend is the "
             "mlx-lm that gmlx carries for most architectures, the mlx-vlm it "
             "carries for a few, and gmlx itself for the encoder embedders."),
        "",
    ]
    if not all_loadable:
        lines += [
            para("Without a synthesizer, pass `hf_source` to supply a "
                 "config.json. The status column says which case applies:"),
            "",
            "| Status | Meaning |",
            "|--------|---------|",
            "| loadable | The model class and the synthesizer are both present. |",
            "| needs synth (hf_source) | The model class is present and no synthesizer exists, so pass `hf_source`. |",
            "| needs mlx-lm (or another backend) | The backend has no model class for the architecture. |",
            "| disabled (no known-good GGUF) | The code is complete, but each available GGUF is broken at conversion, so the loader refuses the architecture. |",
            "",
            para("The cluster column marks architectures that split across "
                 "paired Macs. The caveat column names the limit a user is most "
                 "likely to hit, and an empty cell means none is known. Each "
                 "mapped GGUF architecture has one row, with its family, "
                 "backend, status, cluster support and caveat:"),
            "",
            "| GGUF arch | Family | Backend | Status | Cluster | Caveat |",
            "|-----------|--------|---------|--------|---------|--------|",
        ]
        for r in rows:
            lines.append(
                f"| `{r['arch']}` | {r['family']} | {r['backend']} | "
                f"{r['status']} | {'yes' if r['cluster'] else 'no'} | {r['caveat']} |")
    else:
        lines += [
            para("The cluster column marks architectures that split across "
                 "paired Macs. The caveat column names the limit a user is most "
                 "likely to hit, and an empty cell means none is known. Each "
                 "mapped GGUF architecture has one row, with its family, "
                 "backend, cluster support and caveat:"),
            "",
            "| GGUF arch | Family | Backend | Cluster | Caveat |",
            "|-----------|--------|---------|---------|--------|",
        ]
        for r in rows:
            lines.append(
                f"| `{r['arch']}` | {r['family']} | {r['backend']} | "
                f"{'yes' if r['cluster'] else 'no'} | {r['caveat']} |")
    lines.append("")
    return "\n".join(lines)


def strict_problems(rows, have_class) -> list[str]:
    """Coverage inconsistencies that should fail CI."""
    problems = []
    for arch in sorted(config_synth.supported_arches()):
        e = arch_table.ARCH_TABLE.get(arch)
        if e is None:
            problems.append(
                f"{arch!r}: has a synthesizer but is missing from ARCH_TABLE")
        elif not _has_model_class(e, have_class):
            problems.append(
                f"{arch!r}: synthesizer present but {e.backend} has "
                f"no `class Model` for model_type {e.model_type!r}")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", default=str(_REPO / "docs" / "arch-coverage.md"),
                    help="output path (default: docs/arch-coverage.md)")
    ap.add_argument("--check", action="store_true",
                    help="don't write; exit non-zero if the doc is stale")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero on a coverage inconsistency")
    args = ap.parse_args(argv)

    rows, have_class = build_rows()
    md = render_md(rows)
    out = Path(args.output)

    rc = 0
    if args.strict:
        problems = strict_problems(rows, have_class)
        if problems:
            print("COVERAGE INCONSISTENCIES:", file=sys.stderr)
            for p in problems:
                print(f"  - {p}", file=sys.stderr)
            rc = 1

    if args.check:
        current = out.read_text(encoding="utf-8") if out.exists() else ""
        if current != md:
            print(f"{out} is stale - re-run scripts/check-coverage.py",
                  file=sys.stderr)
            return rc or 1
        print(f"{out} is up to date ({len(rows)} architectures)")
        return rc

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    loadable = sum(1 for r in rows if r["status"] == "loadable")
    print(f"wrote {out}: {len(rows)} architectures, {loadable} loadable")
    return rc


if __name__ == "__main__":
    sys.exit(main())
