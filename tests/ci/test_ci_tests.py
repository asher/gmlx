"""scripts/ci_tests.py: verdict check for test-summary."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("_ci_tests", _ROOT / "scripts" / "ci_tests.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


ct = _load()


@pytest.mark.parametrize("results, code", [
    ({"changes": "success", "guest-entry": "success", "lint": "success"}, 0),
    ({"changes": "success", "guest-entry": "success", "comfyui-pack": "skipped"}, 0),
    ({"changes": "success", "lint": "failure"}, 1),
    ({"changes": "success", "lint": "cancelled"}, 1),
    ({"changes": "success", "lint": "abandoned"}, 1),
    ({"changes": "failure", "lint": "skipped"}, 1),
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
