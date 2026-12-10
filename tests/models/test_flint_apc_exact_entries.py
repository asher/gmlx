"""The exact tier's entry count a config gives when the prompt cache is on,
through the serve's batch generator, on a tiny random Flint.

Each conversation's turn stores a whole-prompt copy. At the old default of
4, a chat came back after a few other conversations had a turn and found
its copy evicted, so it prefilled its whole history again.
"""

from __future__ import annotations

import numpy as np
import pytest

from test_flint_apc_lone_warm import _lm, _manager, _serve


def _entries_env(monkeypatch, cache):
    import gmlx.config as cfgmod

    env = cfgmod.env_for(cfgmod.ResolvedModel(
        id="x", path="/p", sampling={}, load={}, cache=cache, system=None,
        speculative=False, mmproj=None, draft_gguf=None, pin=False,
        ttl_s=None))
    monkeypatch.delenv("APC_CHECKPOINT_ENTRIES", raising=False)
    monkeypatch.setenv("APC_EXACT_CACHE_ENTRIES",
                       env["APC_EXACT_CACHE_ENTRIES"])
    return int(env["APC_EXACT_CACHE_ENTRIES"])


@pytest.mark.parametrize("cache, hit", [
    ({"enabled": True}, True),
    ({"enabled": True, "exact_entries": 4}, False),
])
def test_a_chat_hits_after_seven_other_conversations_take_a_turn(
        monkeypatch, cache, hit):
    entries = _entries_env(monkeypatch, cache)
    assert entries == (16 if "exact_entries" not in cache else 4)
    lm = _lm(monkeypatch)
    rng = np.random.default_rng(3)
    chat = rng.integers(1, 48, 80).tolist()
    manager = _manager()
    _, out = _serve(monkeypatch, lm, manager, [chat])
    for _ in range(7):
        _serve(monkeypatch, lm, manager, [rng.integers(1, 48, 80).tolist()])
    before = manager.stats_snapshot()["exact_hits"]
    turn2 = chat + out[0] + rng.integers(1, 48, 24).tolist()
    ran, _ = _serve(monkeypatch, lm, manager, [turn2])
    hits = manager.stats_snapshot()["exact_hits"] - before
    if hit:
        assert hits == 1
        assert ran < len(turn2) - len(chat) + 16
    else:
        assert hits == 0
        assert ran >= len(turn2) - 1
