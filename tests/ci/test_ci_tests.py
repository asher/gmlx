"""scripts/ci_tests.py: test selection, the flaky rerun, the flake-issue
counters and the growth report. gh and pytest are replaced by fakes."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from _pytest.junitxml import mangle_test_address

_ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("_ci_tests", _ROOT / "scripts" / "ci_tests.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ct = _load()


@pytest.mark.parametrize("nodeid", [
    "tests/ci/test_x.py::test_a",
    "tests/ci/test_x.py::TestK::test_b[1-x.y]",
    "tests/test_x.py::test_c[a::b]",
])
def test_junit_keys_match_pytest(nodeid):
    names = mangle_test_address(nodeid)
    assert ct.junit_key(nodeid) == (".".join(names[:-1]), names[-1])


def test_the_docs_selection_is_the_docs_tests():
    picked = ct.selection("docs", skip_numerics=False, nightly=False)
    assert "tests/test_docs_cli.py" in picked and "tests/test_mkdocs_hooks.py" in picked
    assert all(p.startswith("tests/test_") for p in picked)


def test_the_311_leg_skips_the_numerics_folders():
    picked = ct.selection("full", skip_numerics=True, nightly=False)
    assert picked[:2] == ["-m", "not nightly"]
    assert picked[2:] == [f"--ignore=tests/{d}" for d in ct.NUMERICS]
    assert "--ignore=tests/load" in picked and "--ignore=tests/stream" in picked


def test_each_numerics_folder_exists():
    """A renamed folder would drop out of the skip list and the gate set."""
    missing = [d for d in ct.NUMERICS if not (_ROOT / "tests" / d).is_dir()]
    assert not missing, missing


def test_a_daily_leg_runs_the_nightly_tests():
    assert ct.selection("full", skip_numerics=False, nightly=True) == []


def test_only_numerics_selects_every_numerics_folder():
    picked = ct.selection("full", only_numerics=True, nightly=False)
    assert picked[:2] == ["-m", "not nightly"]
    assert picked[2:] == [f"tests/{d}" for d in ct.NUMERICS]


def test_skip_and_only_numerics_cannot_combine():
    with pytest.raises(ValueError, match="combine"):
        ct.selection("full", skip_numerics=True, only_numerics=True)


@pytest.mark.parametrize("bad", ["", "1", "0/2", "3/2", "1/0", "a/b", "1/2/3"])
def test_parse_shard_refuses_invalid_specs(bad):
    with pytest.raises(ValueError):
        ct.parse_shard(bad)


def test_numerics_shards_partition_every_numerics_file_without_overlap():
    s1 = ct.selection("full", only_numerics=True, shard="1/2")
    s2 = ct.selection("full", only_numerics=True, shard="2/2")
    assert s1[:2] == ["-m", "not nightly"] and s2[:2] == ["-m", "not nightly"]
    f1, f2 = s1[2:], s2[2:]
    assert f1 and f2
    assert f1 == sorted(f1, key=lambda r: (Path(r).parent.parts, r))
    assert f2 == sorted(f2, key=lambda r: (Path(r).parent.parts, r))
    assert not (set(f1) & set(f2))
    expected = ct._test_files(skip_numerics=False, only_numerics=True)
    assert sorted(f1 + f2) == expected


def test_empty_shard_skips_pytest_and_writes_empty_reports(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ct, "_pytest", calls.append)
    out_junit = tmp_path / "junit.xml"
    out_flaky = tmp_path / "flaky.json"
    a = SimpleNamespace(select="docs", skip_numerics=False, only_numerics=False,
                        nightly=False, shard="99/99",
                        junit=str(out_junit), flaky_out=str(out_flaky))
    assert ct.run(a) == 0
    assert calls == []
    assert ct.read_junit(out_junit) == {}
    assert json.loads(out_flaky.read_text()) == {"flaky": []}


def _run(tmp_path, monkeypatch, codes, failed, junit=None):
    calls = []
    lastfailed = tmp_path / "lastfailed"
    monkeypatch.setattr(ct, "LASTFAILED", lastfailed)

    def fake(args):
        calls.append(args)
        if len(calls) == 1 and failed:
            lastfailed.write_text(json.dumps({n: True for n in failed}))
        if len(calls) == 1 and junit:
            (tmp_path / "junit.xml").write_text(junit)
        return codes[len(calls) - 1]

    monkeypatch.setattr(ct, "_pytest", fake)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    a = SimpleNamespace(select="full", skip_numerics=False, nightly=False,
                        junit=str(tmp_path / "junit.xml"), flaky_out=str(tmp_path / "flaky.json"))
    code = ct.run(a)
    return code, calls, json.loads((tmp_path / "flaky.json").read_text())


def test_a_test_that_passes_alone_is_flaky(tmp_path, monkeypatch, capsys):
    code, calls, found = _run(tmp_path, monkeypatch, [1, 0], ["tests/t.py::test_a"])
    assert code == 0 and found["flaky"] == ["tests/t.py::test_a"]
    assert "--lf" in calls[1] and "no:xdist" in calls[1] and "-n" not in calls[1]
    assert "::warning title=Flaky test::tests/t.py::test_a" in capsys.readouterr().out


def test_a_test_that_fails_alone_fails_the_step(tmp_path, monkeypatch):
    code, _, found = _run(tmp_path, monkeypatch, [1, 1], ["tests/t.py::test_a"])
    assert code == 1 and found["flaky"] == []


@pytest.mark.parametrize("first, failed", [(2, ["tests/t.py::test_a"]), (1, [])])
def test_no_rerun_without_failed_tests(tmp_path, monkeypatch, first, failed):
    code, calls, _ = _run(tmp_path, monkeypatch, [first], failed)
    assert code == first and len(calls) == 1


_FAILED_JUNIT = ('<testsuites><testsuite><testcase classname="tests.t" name="test_a" time="1"'
                 '><failure message="AssertionError: assert 0 == -9">long trace</failure></te'
                 'stcase></testsuite></testsuites>')


def test_the_flaky_record_carries_the_failure_message(tmp_path, monkeypatch, capsys):
    _, _, found = _run(tmp_path, monkeypatch, [1, 0], ["tests/t.py::test_a"], junit=_FAILED_JUNIT)
    assert found["messages"] == {"tests/t.py::test_a": "AssertionError: assert 0 == -9"}


def test_counters_close_after_twenty_green_runs():
    state = {"green": 0, "absent": 0}
    for _ in range(ct.GREEN_TO_CLOSE - 1):
        state, reason = ct.tally(state, "passed", daily=False)
        assert reason is None
    assert ct.tally(state, "passed", daily=False)[1] is not None


def test_a_failure_resets_the_green_count():
    assert ct.tally({"green": 7, "absent": 0}, "failed", daily=False) == ({"green": 0, "absent": 0}, None)


def test_a_missing_test_closes_after_five_daily_runs():
    state = {"green": 3, "absent": ct.ABSENT_TO_CLOSE - 1}
    assert ct.tally(state, None, daily=False) == (state, None)
    assert "removed" in ct.tally(state, None, daily=True)[1]


def _issues(tmp_path, monkeypatch, listed, flaky, *, junit=None, count=False, messages=None):
    calls = []

    def gh(*args):
        calls.append(args)
        return json.dumps(listed) if args[:2] == ("issue", "list") else ""

    monkeypatch.setattr(ct, "_gh", gh)
    (tmp_path / "flaky.json").write_text(json.dumps({"flaky": flaky, "messages": messages or {}}))
    junit_path = tmp_path / "junit.xml"
    junit_path.write_text(junit or "<testsuites/>")
    ct.issues(SimpleNamespace(flaky=str(tmp_path / "flaky.json"), junit=str(junit_path),
                              count=count, daily=False, run_url="RUN"))
    return calls


def test_a_new_flaky_test_opens_an_issue(tmp_path, monkeypatch):
    calls = _issues(tmp_path, monkeypatch, [], ["tests/t.py::test_a"])
    create = next(c for c in calls if c[:2] == ("issue", "create"))
    assert "flaky: tests/t.py::test_a" in create
    assert ct.parse_issue(create[-1]) == ("tests/t.py::test_a", {"green": 0, "absent": 0})


def test_a_known_flaky_test_reopens_its_issue(tmp_path, monkeypatch):
    body = ct.issue_body("tests/t.py::test_a", {"green": 5, "absent": 0}, "")
    calls = _issues(tmp_path, monkeypatch, [{"number": 4, "state": "CLOSED", "body": body}],
                    ["tests/t.py::test_a"])
    assert ("issue", "reopen", "4") in calls
    assert not any(c[:2] == ("issue", "create") for c in calls)


def test_a_flaky_issue_quotes_the_failure(tmp_path, monkeypatch):
    message = "AssertionError: assert 0 == -9\n" + "x" * 400 + "\n" + "more\n" * 20
    calls = _issues(tmp_path, monkeypatch, [], ["tests/t.py::test_a"],
                    messages={"tests/t.py::test_a": message})
    body = next(c for c in calls if c[:2] == ("issue", "create"))[-1]
    quoted = body.split("```")[1].splitlines()[1:]
    assert quoted[0] == "AssertionError: assert 0 == -9"
    assert len(quoted[1]) == ct.MESSAGE_WIDTH and len(quoted) == ct.MESSAGE_LINES
    assert ct.parse_issue(body) == ("tests/t.py::test_a", {"green": 0, "absent": 0})


def test_a_flaky_issue_without_a_message_has_no_quote(tmp_path, monkeypatch):
    body = ct.issue_body("tests/t.py::test_a", {"green": 5, "absent": 0}, "")
    calls = _issues(tmp_path, monkeypatch, [{"number": 4, "state": "OPEN", "body": body}],
                    ["tests/t.py::test_a"])
    comment = next(c for c in calls if c[:2] == ("issue", "comment"))[-1]
    assert comment == "Flaky again in RUN."


def test_a_green_run_closes_an_issue_at_the_count(tmp_path, monkeypatch):
    body = ct.issue_body("tests/t.py::test_a", {"green": ct.GREEN_TO_CLOSE - 1, "absent": 0}, "")
    junit = '<testsuites><testsuite><testcase classname="tests.t" name="test_a" time="1"/></testsuite></testsuites>'
    calls = _issues(tmp_path, monkeypatch, [{"number": 4, "state": "OPEN", "body": body}], [],
                    junit=junit, count=True)
    assert any(c[:3] == ("issue", "close", "4") for c in calls)


def _cases(n, t=1.0, prefix="t"):
    return {("tests.x", f"{prefix}{i}"): ("passed", t) for i in range(n)}


def test_growth_names_a_large_addition():
    base = _cases(10)
    _, notice = ct.growth_report({**base, **_cases(ct.NOTICE_CASES, prefix="n")}, base)
    assert notice and f"+{ct.NOTICE_CASES}" in notice


def test_growth_names_slow_new_tests():
    base = _cases(10)
    _, notice = ct.growth_report({**base, **_cases(1, t=ct.NOTICE_SECONDS, prefix="n")}, base)
    assert notice


def test_growth_is_quiet_for_a_small_change():
    base = _cases(10)
    text, notice = ct.growth_report({**base, **_cases(3, prefix="n")}, base)
    assert notice is None and "| tests | 10 | 13 | +3 |" in text


def test_merge_combines_shard_junits_and_flaky_records_ignoring_reruns(tmp_path):
    s1 = tmp_path / "shards" / "junit-3.14-logic"
    s2 = tmp_path / "shards" / "junit-3.14-numerics-1"
    s1.mkdir(parents=True)
    s2.mkdir(parents=True)
    (s1 / "junit.xml").write_text(
        '<testsuites><testsuite><testcase classname="tests.a" name="test_ok" time="1.5"/>'
        '<testcase classname="tests.a" name="test_flaky" time="2.0">'
        '<failure message="boom">trace</failure></testcase></testsuite></testsuites>'
    )
    (s1 / "junit.rerun.xml").write_text(
        '<testsuites><testsuite><testcase classname="tests.a" name="test_flaky" time="0.5"/>'
        '</testsuite></testsuites>'
    )
    (s1 / "flaky.json").write_text(json.dumps({
        "flaky": ["tests/a.py::test_flaky"],
        "messages": {"tests/a.py::test_flaky": "boom"},
    }))
    (s2 / "junit.xml").write_text(
        '<testsuites><testsuite><testcase classname="tests.models.b" name="test_m" time="3.25"/>'
        '<testcase classname="tests.models.b" name="test_s" time="0.0"><skipped/></testcase>'
        '</testsuite></testsuites>'
    )
    (s2 / "flaky.json").write_text(json.dumps({"flaky": []}))

    out_junit = tmp_path / "junit.xml"
    out_flaky = tmp_path / "flaky.json"
    assert ct.merge(SimpleNamespace(in_dir=str(tmp_path / "shards"),
                                    junit=str(out_junit), flaky_out=str(out_flaky))) == 0
    cases = ct.read_junit(out_junit)
    assert cases == {
        ("tests.a", "test_ok"): ("passed", 1.5),
        ("tests.a", "test_flaky"): ("failed", 2.0),
        ("tests.models.b", "test_m"): ("passed", 3.25),
        ("tests.models.b", "test_s"): ("skipped", 0.0),
    }
    assert json.loads(out_flaky.read_text()) == {
        "flaky": ["tests/a.py::test_flaky"],
        "messages": {"tests/a.py::test_flaky": "boom"},
    }


def test_merge_handles_missing_shard_dir(tmp_path):
    out_junit = tmp_path / "junit.xml"
    out_flaky = tmp_path / "flaky.json"
    assert ct.merge(SimpleNamespace(in_dir=str(tmp_path / "missing"),
                                    junit=str(out_junit), flaky_out=str(out_flaky))) == 0
    assert ct.read_junit(out_junit) == {}
    assert json.loads(out_flaky.read_text()) == {"flaky": [], "messages": {}}


def test_merge_skips_malformed_inputs_and_own_outputs(tmp_path):
    in_dir = tmp_path / "shards"
    in_dir.mkdir()
    (in_dir / "junit-good.xml").write_text(
        '<testsuites><testsuite><testcase classname="tests.a" name="test_ok" time="1.0"/>'
        '</testsuite></testsuites>'
    )
    (in_dir / "junit-bad-time.xml").write_text(
        '<testsuites><testsuite><testcase classname="tests.a" name="test_bad" time="nan-x"/>'
        '</testsuite></testsuites>'
    )
    (in_dir / "flaky-bad.json").write_text("null")
    (in_dir / "flaky-good.json").write_text(json.dumps({"flaky": ["tests/a.py::test_f"]}))
    out_junit = in_dir / "junit.xml"
    out_flaky = in_dir / "flaky.json"
    # Pre-existing outputs inside in_dir must not be ingested into themselves.
    out_junit.write_text(
        '<testsuites><testsuite><testcase classname="tests.old" name="test_stale" time="9.0"/>'
        '</testsuite></testsuites>'
    )
    out_flaky.write_text(json.dumps({"flaky": ["tests/old.py::test_stale"]}))
    assert ct.merge(SimpleNamespace(in_dir=str(in_dir),
                                    junit=str(out_junit), flaky_out=str(out_flaky))) == 0
    assert ct.read_junit(out_junit) == {("tests.a", "test_ok"): ("passed", 1.0)}
    assert json.loads(out_flaky.read_text()) == {"flaky": ["tests/a.py::test_f"], "messages": {}}


@pytest.mark.parametrize("results, code", [
    ({"changes": "success", "test": "success", "lint": "success"}, 0),
    ({"changes": "success", "test": "success", "comfyui-pack": "skipped"}, 0),
    ({"changes": "success", "test": "failure"}, 1),
    ({"changes": "success", "test": "cancelled"}, 1),
    ({"changes": "failure", "test": "skipped"}, 1),
    ({}, 1),
])
def test_the_verdict_fails_when_a_needed_job_did_not_pass(monkeypatch, capsys, results, code):
    monkeypatch.setenv("NEEDS", json.dumps({j: {"result": r, "outputs": {}}
                                            for j, r in results.items()}))
    assert ct.verdict(SimpleNamespace()) == code
    if code:
        assert "::error" in capsys.readouterr().out


def test_the_verdict_fails_without_results(monkeypatch):
    monkeypatch.delenv("NEEDS", raising=False)
    assert ct.verdict(SimpleNamespace()) == 1
