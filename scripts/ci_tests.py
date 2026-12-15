#!/usr/bin/env python3
"""Run the CI test step, keep the flake record, and report suite growth.

  python scripts/ci_tests.py run --select full|docs [--skip-numerics | --only-numerics] [--shard K/N] [--nightly]
  python scripts/ci_tests.py merge --in-dir shards [--junit junit.xml] [--flaky-out flaky.json]
  python scripts/ci_tests.py issues --flaky flaky.json --junit junit.xml [--count] [--daily]
  python scripts/ci_tests.py growth --junit junit.xml [--baseline main.xml]
  python scripts/ci_tests.py verdict

`run` runs pytest once with a junit report. When only tests failed, it
reruns them alone, serially. A test that passes on the rerun is flaky: the
step passes with a warning, and its id goes to flaky.json for `issues`.
`--shard K/N` partitions the selected test files into N size-balanced
slices and runs slice K (1-indexed).

`merge` combines the per-shard junit.xml and flaky.json files under
`--in-dir` into one report for `issues`, `growth` and the main baseline.

`issues` opens or reopens one GitHub issue labelled `flaky` per flaky test.
With `--count` it also counts, for each open issue, the runs where the test
passed, and closes the issue after 20 in a row. With `--daily`, a run that
does not contain the test counts towards closing it after 5, since a daily
run deselects nothing.

`growth` writes the test count, total test time and the slowest tests to
the job summary, with the change against the main baseline.

`verdict` reads the results of the jobs a job needs, as JSON in $NEEDS
(`toJSON(needs)`), and fails when any of them failed or was cancelled, so
one required check covers every leg.

Stdlib only; `issues` needs the gh CLI.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from changed_paths import DOCS_TESTS, NUMERICS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LASTFAILED = ROOT / ".pytest_cache" / "v" / "cache" / "lastfailed"
MESSAGE_LINES, MESSAGE_WIDTH = 12, 300     # of the failure an issue quotes
GREEN_TO_CLOSE = 20
ABSENT_TO_CLOSE = 5
NOTICE_CASES = 100
NOTICE_SECONDS = 60.0
LABEL = "flaky"
_ID = re.compile(r"<!-- flaky-id: (.+?) -->")
_STATE = re.compile(r"<!-- flaky-state: (\{.*?\}) -->")
_NON_COLLECTED = frozenset({"e2e", "invariant_probes", "comfyui_pack", "fixtures"})


def parse_shard(spec: str) -> tuple[int, int]:
    """Parse a 1-indexed ``K/N`` shard specification."""
    parts = spec.split("/")
    if len(parts) != 2:
        raise ValueError(f"invalid shard {spec!r}; expected K/N (for example 1/2)")
    try:
        idx, total = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ValueError(f"invalid shard {spec!r}; expected integer K/N") from exc
    if total < 1 or not (1 <= idx <= total):
        raise ValueError(f"invalid shard {spec!r}; expected 1 <= K <= N")
    return idx, total


def _test_files(*, skip_numerics: bool, only_numerics: bool) -> list[str]:
    """Sorted test file paths matching pytest's default file patterns."""
    tests = ROOT / "tests"
    patterns = ("test_*.py", "*_test.py")
    if only_numerics:
        roots = [tests / d for d in NUMERICS if (tests / d).is_dir()]
        found = {
            p.relative_to(ROOT).as_posix()
            for folder in roots
            for pat in patterns
            for p in folder.rglob(pat)
            if "__pycache__" not in p.parts
        }
        return sorted(found)
    excluded = _NON_COLLECTED | (frozenset(NUMERICS) if skip_numerics else frozenset())
    found = set()
    for pat in patterns:
        for p in tests.rglob(pat):
            if "__pycache__" in p.parts:
                continue
            rel = p.relative_to(tests)
            if len(rel.parts) > 1 and rel.parts[0] in excluded:
                continue
            found.add(p.relative_to(ROOT).as_posix())
    return sorted(found)


def _file_size(rel: str) -> int:
    try:
        return (ROOT / rel).stat().st_size
    except OSError:
        return 0


def _shard_files(files: list[str], idx: int, total: int) -> list[str]:
    """Greedy size-balanced partition of ``files`` into ``total`` disjoint
    bins; returns bin ``idx`` (1-indexed) grouped by directory so each
    directory's files stay consecutive."""
    bins: list[list[str]] = [[] for _ in range(total)]
    loads = [0] * total
    for rel in sorted(files, key=lambda r: (-_file_size(r), r)):
        slot = min(range(total), key=lambda i: (loads[i], i))
        bins[slot].append(rel)
        loads[slot] += _file_size(rel)
    return sorted(bins[idx - 1], key=lambda r: (Path(r).parent.parts, r))


def selection(
    select: str,
    *,
    skip_numerics: bool = False,
    only_numerics: bool = False,
    nightly: bool = False,
    shard: str = "",
) -> list[str]:
    """The pytest arguments that pick the tests, without output options."""
    if skip_numerics and only_numerics:
        raise ValueError("cannot combine --skip-numerics and --only-numerics")
    if select == "docs":
        files = sorted(str(p.relative_to(ROOT)) for g in DOCS_TESTS for p in ROOT.glob(g))
        if shard:
            idx, total = parse_shard(shard)
            files = _shard_files(files, idx, total)
        return files
    args = [] if nightly else ["-m", "not nightly"]
    if shard:
        idx, total = parse_shard(shard)
        files = _test_files(skip_numerics=skip_numerics, only_numerics=only_numerics)
        return args + _shard_files(files, idx, total)
    if skip_numerics:
        args += [f"--ignore=tests/{d}" for d in NUMERICS]
    elif only_numerics:
        args += [f"tests/{d}" for d in NUMERICS]
    return args


def junit_key(nodeid: str) -> tuple[str, str]:
    """The (classname, name) pair pytest's junit report gives a node id."""
    path, bracket, params = nodeid.partition("[")
    names = path.split("::")
    names[0] = re.sub(r"\.py$", "", names[0].replace("/", "."))
    names[-1] += bracket + params
    return ".".join(names[:-1]), names[-1]


def read_junit(path: Path) -> dict[tuple[str, str], tuple[str, float]]:
    """Each test case's outcome (passed, failed, skipped) and time."""
    out = {}
    for case in ET.parse(path).iter("testcase"):
        tags = {child.tag for child in case}
        outcome = ("failed" if tags & {"failure", "error"}
                   else "skipped" if "skipped" in tags else "passed")
        out[(case.get("classname", ""), case.get("name", ""))] = (outcome, float(case.get("time") or 0))
    return out


def junit_messages(path: Path) -> dict[tuple[str, str], str]:
    """Each failed test case's first failure message."""
    out = {}
    for case in ET.parse(path).iter("testcase"):
        for child in case:
            if child.tag in ("failure", "error"):
                out[(case.get("classname", ""), case.get("name", ""))] = (
                    child.get("message") or (child.text or "").strip())
                break
    return out


def _quoted(message: str) -> str:
    """A failure message as a short fenced block, or nothing."""
    lines = message.strip().splitlines()[:MESSAGE_LINES]
    text = "\n".join(line[:MESSAGE_WIDTH] for line in lines)
    return f"\n\n```\n{text}\n```" if text else ""


def _summary(text: str) -> None:
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a") as f:
            f.write(text + "\n")


def _lastfailed() -> list[str]:
    try:
        return sorted(json.loads(LASTFAILED.read_text()))
    except (OSError, ValueError):
        return []


def _pytest(args: list[str]) -> int:
    print("+ python -m pytest " + " ".join(args), flush=True)
    return subprocess.run([sys.executable, "-m", "pytest", *args], cwd=ROOT).returncode


def run(a) -> int:
    shard = getattr(a, "shard", "")
    picked = selection(
        a.select,
        skip_numerics=a.skip_numerics,
        only_numerics=getattr(a, "only_numerics", False),
        nightly=a.nightly,
        shard=shard,
    )
    if shard and not any(p.endswith(".py") for p in picked):
        print(f"shard {shard}: no test files assigned", flush=True)
        merge_junit([], Path(a.junit))
        Path(a.flaky_out).write_text(json.dumps({"flaky": []}))
        return 0
    report = ["-q", "-rfE", "--durations=25"]
    LASTFAILED.unlink(missing_ok=True)
    code = _pytest([*report, "-n", "auto", "--dist", "worksteal", f"--junitxml={a.junit}", *picked])
    failed = _lastfailed()
    Path(a.flaky_out).write_text(json.dumps({"flaky": []}))
    if code != 1 or not failed:
        return code
    print(f"\n{len(failed)} failed; rerunning them alone to tell flaky from broken", flush=True)
    rerun = _pytest([*report, "-p", "no:xdist", "--lf", "--lfnf=none",
                     f"--junitxml={Path(a.junit).with_suffix('.rerun.xml')}", *picked])
    if rerun != 0:
        return rerun
    try:
        messages = junit_messages(Path(a.junit))
    except (OSError, ET.ParseError):
        messages = {}
    Path(a.flaky_out).write_text(json.dumps({"flaky": failed, "messages": {
        n: messages[junit_key(n)] for n in failed if messages.get(junit_key(n))}}))
    rows = ["### Flaky tests", "", "Failed, then passed when rerun alone:", ""]
    for nodeid in failed:
        print(f"::warning title=Flaky test::{nodeid} failed, then passed when rerun alone")
        rows.append(f"- `{nodeid}`")
    _summary("\n".join(rows))
    return 0


def _gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def parse_issue(body: str) -> tuple[str | None, dict]:
    nodeid = _ID.search(body or "")
    state = _STATE.search(body or "")
    return (nodeid.group(1) if nodeid else None,
            json.loads(state.group(1)) if state else {"green": 0, "absent": 0})


def issue_body(nodeid: str, state: dict, note: str) -> str:
    return (f"`{nodeid}` failed in CI, then passed when rerun alone.\n\n{note}\n\n"
            f"This issue closes after {GREEN_TO_CLOSE} green runs in a row on main, or after "
            f"{ABSENT_TO_CLOSE} daily runs without the test.\n\n"
            f"<!-- flaky-id: {nodeid} -->\n<!-- flaky-state: {json.dumps(state)} -->\n")


def tally(state: dict, outcome: str | None, *, daily: bool) -> tuple[dict, str | None]:
    """The counters after one run, and why the issue closes, if it does.
    ``outcome`` is the test's junit outcome in this run, None when absent."""
    green, absent = state.get("green", 0), state.get("absent", 0)
    if outcome == "passed":
        green, absent = green + 1, 0
    elif outcome == "failed":
        green, absent = 0, 0
    elif outcome is None and daily:
        absent += 1
    new = {"green": green, "absent": absent}
    if green >= GREEN_TO_CLOSE:
        return new, f"passed in {GREEN_TO_CLOSE} runs in a row"
    if absent >= ABSENT_TO_CLOSE:
        return new, f"missing from {ABSENT_TO_CLOSE} daily runs: removed, renamed or consolidated"
    return new, None


def issues(a) -> int:
    found = json.loads(Path(a.flaky).read_text()) if Path(a.flaky).exists() else {}
    flaky, messages = found.get("flaky", []), found.get("messages", {})
    if not flaky and not a.count:
        return 0
    run_url = a.run_url or "this run"
    listed = json.loads(_gh("issue", "list", "--label", LABEL, "--state", "all", "--limit", "1000",
                            "--json", "number,state,body"))
    known = {}
    for issue in listed:
        nodeid, state = parse_issue(issue["body"])
        if nodeid:
            known[nodeid] = (issue, state)
    if flaky:
        _gh("label", "create", LABEL, "--color", "d93f0b", "--force",
            "--description", "A test that failed in CI, then passed when rerun alone")
    for nodeid in flaky:
        quoted = _quoted(messages.get(nodeid, ""))
        note = f"Last seen: {run_url}.{quoted}"
        fresh = {"green": 0, "absent": 0}
        if nodeid in known:
            number = str(known[nodeid][0]["number"])
            if known[nodeid][0]["state"] != "OPEN":
                _gh("issue", "reopen", number)
            _gh("issue", "edit", number, "--body", issue_body(nodeid, fresh, note))
            _gh("issue", "comment", number, "--body", f"Flaky again in {run_url}.{quoted}")
        else:
            _gh("issue", "create", "--label", LABEL, "--title", f"flaky: {nodeid}"[:250],
                "--body", issue_body(nodeid, fresh, note))
    if not a.count:
        return 0
    outcomes = {k: v[0] for k, v in read_junit(Path(a.junit)).items()}
    for nodeid, (issue, state) in known.items():
        if issue["state"] != "OPEN" or nodeid in flaky:
            continue
        new, reason = tally(state, outcomes.get(junit_key(nodeid)), daily=a.daily)
        if new == state and reason is None:
            continue
        number = str(issue["number"])
        _gh("issue", "edit", number, "--body", issue_body(nodeid, new, f"Last counted: {run_url}."))
        if reason:
            _gh("issue", "close", number, "--comment", f"Closed: the test {reason}.")
    return 0


def growth_report(cases: dict, base: dict | None, *, slowest: int = 25) -> tuple[str, str | None]:
    """The summary markdown and the notice text, if the change is large."""
    total = sum(t for _, t in cases.values())
    lines = ["### Test suite size", ""]
    notice = None
    if base is None:
        lines.append(f"{len(cases)} tests, {total:.0f} s of test time. No main baseline to compare.")
    else:
        new = [k for k in cases if k not in base]
        new_time = sum(cases[k][1] for k in new)
        base_total = sum(t for _, t in base.values())
        delta = len(cases) - len(base)
        lines += ["| | main | this run | change |", "|---|---|---|---|",
                  f"| tests | {len(base)} | {len(cases)} | {delta:+d} |",
                  f"| test time | {base_total:.0f} s | {total:.0f} s | {total - base_total:+.0f} s |",
                  "", f"{len(new)} tests are new here; they take {new_time:.0f} s."]
        if delta >= NOTICE_CASES or new_time >= NOTICE_SECONDS:
            notice = f"This change adds {delta:+d} tests; the {len(new)} new ones take {new_time:.0f} s."
    top = sorted(cases.items(), key=lambda kv: -kv[1][1])[:slowest]
    lines += ["", f"Slowest {len(top)}:", "", "| s | test |", "|---|---|"]
    lines += [f"| {t:.1f} | `{c}::{n}` |" for (c, n), (_, t) in top]
    return "\n".join(lines), notice


def merge_junit(paths: list[Path], out: Path) -> None:
    """Combine test cases from ``paths`` into one junit XML report at ``out``."""
    suites = ET.Element("testsuites")
    suite = ET.SubElement(suites, "testsuite", name="pytest")
    tests = errors = failures = skipped = 0
    total_time = 0.0
    for path in paths:
        try:
            tree = ET.parse(path)
            parsed = []
            for case in tree.iter("testcase"):
                parsed.append((case, float(case.get("time") or 0)))
        except (OSError, ET.ParseError, ValueError) as exc:
            print(f"warning: skipping unreadable junit report {path}: {exc}", file=sys.stderr)
            continue
        for case, elapsed in parsed:
            suite.append(case)
            tests += 1
            tags = {child.tag for child in case}
            if "error" in tags:
                errors += 1
            elif "failure" in tags:
                failures += 1
            elif "skipped" in tags:
                skipped += 1
            total_time += elapsed
    suite.set("tests", str(tests))
    suite.set("errors", str(errors))
    suite.set("failures", str(failures))
    suite.set("skipped", str(skipped))
    suite.set("time", f"{total_time:.3f}")
    ET.ElementTree(suites).write(out, encoding="utf-8", xml_declaration=True)


def merge_flaky(paths: list[Path], out: Path) -> None:
    """Combine flaky test records from ``paths`` into one JSON file at ``out``."""
    flaky: set[str] = set()
    messages: dict[str, str] = {}
    for path in paths:
        try:
            data = json.loads(path.read_text())
            if not isinstance(data, dict):
                raise TypeError(f"expected object, got {type(data).__name__}")
            raw_flaky = data.get("flaky") or []
            raw_msgs = data.get("messages") or {}
            if not isinstance(raw_flaky, list) or not isinstance(raw_msgs, dict):
                raise TypeError("flaky must be a list and messages a dict")
            flaky.update(str(item) for item in raw_flaky)
            for nodeid, msg in raw_msgs.items():
                if msg:
                    messages.setdefault(str(nodeid), str(msg))
        except (OSError, ValueError, TypeError) as exc:
            print(f"warning: skipping unreadable flaky record {path}: {exc}", file=sys.stderr)
            continue
    out.write_text(json.dumps({"flaky": sorted(flaky), "messages": messages}))


def merge(a) -> int:
    in_dir = Path(a.in_dir)
    out_junit = Path(a.junit)
    out_flaky = Path(a.flaky_out)
    skip = {out_junit.resolve(), out_flaky.resolve()}
    junits = sorted(
        p for p in in_dir.rglob("junit*.xml")
        if not p.name.endswith(".rerun.xml") and p.resolve() not in skip
    )
    flakys = sorted(
        p for p in in_dir.rglob("flaky*.json")
        if p.resolve() not in skip
    )
    merge_junit(junits, out_junit)
    merge_flaky(flakys, out_flaky)
    return 0


def growth(a) -> int:
    cases = read_junit(Path(a.junit))
    base = read_junit(Path(a.baseline)) if a.baseline and Path(a.baseline).exists() else None
    text, notice = growth_report(cases, base)
    _summary(text)
    if notice:
        print(f"::notice title=Suite growth::{notice}")
    return 0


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
    r = sub.add_parser("run")
    r.add_argument("--select", choices=["full", "docs"], default="full")
    r.add_argument("--skip-numerics", action="store_true")
    r.add_argument("--only-numerics", action="store_true")
    r.add_argument("--shard", default="", help="1-indexed K/N file slice to run")
    r.add_argument("--nightly", action="store_true", help="also run the tests marked nightly")
    r.add_argument("--junit", default="junit.xml")
    r.add_argument("--flaky-out", default="flaky.json")
    m = sub.add_parser("merge")
    m.add_argument("--in-dir", required=True, help="folder holding per-shard junit and flaky files")
    m.add_argument("--junit", default="junit.xml")
    m.add_argument("--flaky-out", default="flaky.json")
    i = sub.add_parser("issues")
    i.add_argument("--flaky", default="flaky.json")
    i.add_argument("--junit", default="junit.xml")
    i.add_argument("--count", action="store_true", help="count green runs for open issues")
    i.add_argument("--daily", action="store_true", help="a run that deselects nothing")
    i.add_argument("--run-url", default="")
    g = sub.add_parser("growth")
    g.add_argument("--junit", default="junit.xml")
    g.add_argument("--baseline", default="")
    sub.add_parser("verdict")
    a = ap.parse_args(argv)
    return {"run": run, "merge": merge, "issues": issues, "growth": growth,
            "verdict": verdict}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
