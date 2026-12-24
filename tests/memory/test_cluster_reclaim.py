"""Tests for cluster Op.RECLAIM protocol, capability negotiation, and skew fallback."""

from __future__ import annotations

from types import SimpleNamespace

from gmlx.cluster import coordinator, hop as hop_mod, host as host_mod, identity, protocol
from gmlx.cluster.errors import ClusterRemoteError, Status
from gmlx.memory import ceiling, policy, reclaim

GB = 10**9


def test_reclaim_opcode_and_proto_version():
    """Op.RECLAIM is 18, PROTO remains 1, and Op.RECLAIM carries no payload tensors."""
    assert protocol.PROTO == 1
    assert protocol.Op.RECLAIM == 18
    assert protocol.Op.RECLAIM not in protocol.PAYLOAD_OPS


def test_reclaim_capability_is_post_auth_boolean():
    """reclaim capability lives in post-AUTH NODE_FIELDS (never HELLO_FIELDS)
    and peer_node_fields parses it strictly as bool (never truthy strings)."""
    assert "reclaim" not in identity.HELLO_FIELDS
    assert "reclaim" in identity.NODE_FIELDS

    info = identity.node_info("node-1", "mac-a")
    assert info["reclaim"] is True

    parsed_true = identity.peer_node_fields({"node": {"gmlx": "0.9", "ram": 1024, "reclaim": True}})
    assert parsed_true is not None and parsed_true["reclaim"] is True

    parsed_missing = identity.peer_node_fields({"node": {"gmlx": "0.9", "ram": 1024}})
    assert parsed_missing is not None and parsed_missing["reclaim"] is False

    parsed_false = identity.peer_node_fields({"node": {"gmlx": "0.9", "ram": 1024, "reclaim": False}})
    assert parsed_false is not None and parsed_false["reclaim"] is False

    parsed_str = identity.peer_node_fields({"node": {"gmlx": "0.9", "ram": 1024, "reclaim": "yes"}})
    assert parsed_str is not None and parsed_str["reclaim"] is False


def test_hosting_reclaim_validation_and_caller_exclusion(monkeypatch):
    """Hosting._reclaim validates req.model, want_bytes, and stages, and excludes
    the caller's own segment entry when calling follower_reclaim."""
    hosting = object.__new__(host_mod.Hosting)
    hosting._lock = __import__("threading").Lock()
    hosting._links = {}
    hosting.listener = SimpleNamespace(name="beta")

    entry_caller = SimpleNamespace(name="caller-seg")
    link = SimpleNamespace(models={7: entry_caller})
    sess = object()
    hosting._links[sess] = link

    monkeypatch.setattr(ceiling, "macos_gpu_limit_bytes", lambda: 100.0 * GB)

    seen: list = []

    def fake_follower_reclaim(want, stages, *, exclude_entry=None):
        seen.append((want, list(stages), exclude_entry))
        return {
            "freed_bytes": 2 * GB,
            "pending_bytes": 1 * GB,
            "headroom_bytes": 12 * GB,
            "snapshots_ready_bytes": 0,
            "by_stage": {"c": 3 * GB},
        }

    monkeypatch.setattr(policy, "follower_reclaim", fake_follower_reclaim)

    def _frame(model: int, meta: dict):
        return protocol.Frame(op=protocol.Op.RECLAIM, seq=1, model=model, meta=meta)

    # Valid call passes caller entry as exclude_entry.
    rep = hosting._serve(sess, _frame(7, {"want_bytes": 3 * GB, "stages": ["c"]}))
    assert rep is not None and rep.status == Status.OK
    assert rep.meta["freed_bytes"] == 2 * GB
    assert rep.meta["pending_bytes"] == 1 * GB
    assert seen == [(3 * GB, ["c"], entry_caller)]

    # Unknown model id on link -> E_NOT_FOUND.
    bad_mid = hosting._serve(sess, _frame(99, {"want_bytes": GB, "stages": ["c"]}))
    assert bad_mid is not None and bad_mid.status == Status.E_NOT_FOUND

    # Bool / negative / oversized want_bytes -> E_PROTO.
    for bad_want in (True, False, 0, -5, int(200 * GB), "100"):
        r = hosting._serve(sess, _frame(7, {"want_bytes": bad_want, "stages": ["c"]}))
        assert r is not None and r.status == Status.E_PROTO

    # Bad stages -> E_PROTO.
    for bad_stages in ([], ["a"], ["c", "e"], "c"):
        r = hosting._serve(sess, _frame(7, {"want_bytes": GB, "stages": bad_stages}))
        assert r is not None and r.status == Status.E_PROTO


def test_hop_reclaim_skew_fallback_without_dropping_link():
    """Hop.reclaim skips RPC when peer lacks reclaim capability and falls back
    cleanly on E_PROTO without closing or marking the hop broken."""
    closed: list[str] = []

    class _OldLink:
        peer = "old-mac"
        remote = {"reclaim": False}
        draining = False
        on_evicted = None

        def request(self, *a, **k):
            raise AssertionError("must not send Op.RECLAIM to peer without capability")

        def close(self, why=""):
            closed.append(why)

    h_old = hop_mod.Hop(_OldLink(), model_id=1, start=0, end=4)
    res = h_old.reclaim(2 * GB, ["c"])
    assert res["freed_bytes"] == 0 and res["supported"] is False
    assert h_old.broken is None and closed == []

    class _SkewLink:
        peer = "skew-mac"
        remote = {"reclaim": True}
        draining = False
        on_evicted = None

        def request(self, *a, **k):
            raise ClusterRemoteError(Status.E_PROTO, "unknown op 18", peer="skew-mac")

        def close(self, why=""):
            closed.append(why)

    h_skew = hop_mod.Hop(_SkewLink(), model_id=1, start=0, end=4)
    res2 = h_skew.reclaim(2 * GB, ["c"])
    assert res2["freed_bytes"] == 0 and res2["supported"] is False
    assert h_skew.broken is None and closed == []


def test_split_reclaim_peers_waits_briefly_when_pending_on_step_c(monkeypatch):
    """When follower reports pending_bytes > 0 on Step c, Split.reclaim_peers
    waits briefly so the coordinator does not immediately jump to Step d."""
    slept: list[float] = []
    monkeypatch.setattr(coordinator.time, "sleep", lambda dt: slept.append(dt))
    monkeypatch.setenv("GMLX_PREFILL_WAIT_S", "0.2")

    fake_hop = SimpleNamespace(
        broken=None,
        headroom_bytes=0,
        reclaim=lambda want, stages, reason="": {"freed_bytes": 0, "pending_bytes": 4 * GB},
    )
    split = object.__new__(coordinator.Split)
    split.closed = False
    split.hops = [fake_hop]

    freed, pending = split.reclaim_peers(4 * GB, ["c"])
    assert freed == 0 and pending == 4 * GB
    assert slept == [0.2]


def test_follower_reclaim_checks_own_headroom_before_step_d(monkeypatch):
    """follower_reclaim runs Step c first and skips Step d when headroom already covers want."""
    order: list[str] = []
    room = [1.0 * GB]
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda: room[0])

    def fake_c(want, *, exclude_entry=None, wait_tables=True):
        order.append(f"c:{exclude_entry}:{wait_tables}")
        room[0] = 5.0 * GB
        return 2 * GB, 0

    monkeypatch.setattr(reclaim, "run_step_c", fake_c)
    monkeypatch.setattr(reclaim, "run_step_d", lambda w: order.append("d") or (0, 0))

    rep = policy.follower_reclaim(3 * GB, ["c", "d"], exclude_entry="seg-7")
    assert order == ["c:seg-7:False"]
    assert rep["freed_bytes"] == 2 * GB
    assert reclaim.peer_reclaim_stats()["served_total"] == 1


def test_hop_reclaim_clamps_want_to_follower_ram():
    """Coordinator clamps want_bytes to follower's advertised RAM to avoid E_PROTO."""
    sent_meta: list[dict] = []

    class _RamLink:
        peer = "small-mac"
        remote = {"reclaim": True, "ram": 64 * GB}
        draining = False
        on_evicted = None

        def request(self, op, *, model, meta):
            sent_meta.append(dict(meta))
            return SimpleNamespace(meta={"freed_bytes": 1 * GB, "pending_bytes": 0})

    h = hop_mod.Hop(_RamLink(), model_id=1, start=0, end=4)
    res = h.reclaim(200 * GB, ["c"])
    assert res["freed_bytes"] == 1 * GB
    assert sent_meta[0]["want_bytes"] == 64 * GB


def test_prefill_follower_no_room_at_min_step_calls_peer_reclaim(monkeypatch):
    """When follower returns E_NO_ROOM during prefill at min_step, tick_guard
    asks followers for Step c then Step d before permanently failing."""
    from gmlx.serve import tick_guard as tg

    calls: list[list[str]] = []

    class _FakeSplit:
        def reclaim_peers(self, want, stages, *, reason=""):
            calls.append(list(stages))
            if stages == ["c"]:
                return (0, 0)
            return (2 * GB, 0)

    model = SimpleNamespace(_gmlx_split=_FakeSplit())
    pb = SimpleNamespace(uids=[5], prefill_step_size=256)
    gen = SimpleNamespace(
        model=model,
        _generation_batch=SimpleNamespace(uids=[]),
        _prompt_batch=pb,
        _unprocessed_sequences=[],
    )
    st = tg._state(gen)
    st.ledger[5] = tg._Row([1, 2, 3], 16, {}, None, None)
    monkeypatch.setenv("GMLX_PREFILL_MIN_STEP", "256")
    monkeypatch.setattr(tg, "_drop_prompt_batch", lambda g, e: setattr(g, "_prompt_batch", None))

    from gmlx.cluster.errors import ClusterNoRoomError

    err = ClusterNoRoomError(Status.E_NO_ROOM, "follower out of room")
    err._kq_prefill_broken = [5]
    assert tg._rebuild_broken(gen, st, err) is True
    # Step c returned 0, escalated to Step d which freed 2 GB, and requeued row 5.
    assert calls == [["c"], ["d"]]
    assert gen._unprocessed_sequences[0][0] == 5
    assert 5 in st.ledger


def test_segment_host_admit_off_engine_skips_arena_and_cache_cap(monkeypatch):
    """SegmentHost._admit runs on the segment thread: must call run_step_a with
    include_arena=False and set_cache_cap=False."""
    import pytest
    from gmlx.cluster.host import SegmentHost, SegmentOpError

    seen_kw: list[dict] = []

    def spy_step_a(want, **kw):
        seen_kw.append(dict(kw))
        return 0, 0

    monkeypatch.setattr(reclaim, "run_step_a", spy_step_a)
    monkeypatch.setattr(host_mod, "_clear_cache", lambda: None)
    host = object.__new__(SegmentHost)
    host.spec = SimpleNamespace(kv_bytes=0, start=0, end=4)
    host.live_bytes = 0
    host.cache_bytes = 0
    host.headroom = lambda: 0
    host.snapshot_room = None

    with pytest.raises(SegmentOpError):
        host._admit(1 * GB, "test-alloc")
    assert seen_kw == [
        {"include_arena": False, "include_peer_snapshots": False, "set_cache_cap": False}
    ]
    assert reclaim._STEP_A_CAP_HELD is False


def test_split_reclaim_peers_evaluates_can_cover_per_hop(monkeypatch):
    """Two hops with small pending bytes do not sum across hops to trigger a
    stall when neither hop individually covers want."""
    slept: list[float] = []
    monkeypatch.setattr(coordinator.time, "sleep", lambda dt: slept.append(dt))
    monkeypatch.setenv("GMLX_PREFILL_WAIT_S", "0.2")

    h1 = SimpleNamespace(
        broken=None,
        headroom_bytes=1 * GB,
        reclaim=lambda want, stages, reason="": {"freed_bytes": 0, "pending_bytes": 2 * GB},
    )
    h2 = SimpleNamespace(
        broken=None,
        headroom_bytes=1 * GB,
        reclaim=lambda want, stages, reason="": {"freed_bytes": 0, "pending_bytes": 2 * GB},
    )
    split = object.__new__(coordinator.Split)
    split.closed = False
    split.hops = [h1, h2]

    # Sum across hops is 4 GB (>= want=4 GB), but each hop has headroom 1 GB + pending 2 GB = 3 GB < 4 GB.
    freed, pending = split.reclaim_peers(4 * GB, ["c"])
    assert freed == 0 and pending == 4 * GB
    assert slept == []


def test_prefill_chunk_guard_skips_peer_reclaim_when_followers_have_room(monkeypatch):
    """A coordinator-only local shortfall must not stall on remote peer reclaim
    when all followers report ample headroom."""
    monkeypatch.setenv("GMLX_PREFILL_WAIT_S", "0")
    peer_calls: list = []

    class _FakeSplit:
        def peer_headrooms(self):
            return [("follower-1", 40 * GB)]

        def reclaim_peers(self, *a, **k):
            peer_calls.append(a)
            return (0, 0)

    model = SimpleNamespace(_gmlx_split=_FakeSplit())
    batch = SimpleNamespace(uids=[1], model=model, prompt_cache=[], prefill_step_size=256)
    monkeypatch.setattr(ceiling, "macos_headroom_bytes", lambda m=None: -0.5 * GB)
    monkeypatch.setattr(ceiling, "macos_gpu_limit_bytes", lambda: 100 * GB)
    monkeypatch.setattr(reclaim, "run_step_a", lambda *a, **k: (0, 0))
    monkeypatch.setattr(reclaim, "run_step_c", lambda *a, **k: (0, 0))
    monkeypatch.setattr(reclaim, "run_step_d", lambda *a, **k: (0, 0))

    import pytest

    with pytest.raises(policy.PrefillMemoryError):
        policy._prefill_chunk_guard(batch, 256)
    assert peer_calls == []
