#!/usr/bin/env python3
"""Check that every job required by test-summary passed or was skipped.

  python scripts/ci_tests.py verdict

`verdict` reads the results of the jobs a job needs, as JSON in $NEEDS
(`toJSON(needs)`), and fails when any of them failed or was cancelled, so
one required check covers every CI leg.

Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def verdict(a) -> int:
    """Fail when a needed job failed or was cancelled."""
    try:
        needs = json.loads(os.environ.get("NEEDS") or "")
    except ValueError:
        needs = None
    if not isinstance(needs, dict) or not needs:
        print("::error title=Required jobs::no job results in NEEDS")
        return 1
    bad = []
    for job, info in sorted(needs.items()):
        result = info.get("result") if isinstance(info, dict) else None
        print(f"{job}: {result}")
        if result not in ("success", "skipped"):
            bad.append(f"{job} {result}")
    for line in bad:
        print(f"::error title=Required jobs::{line}")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verdict")
    a = ap.parse_args(argv)
    return {"verdict": verdict}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
