"""The cluster's part of a server's stop gives its advert, listener and
hosting the time left of its budget. Stubs only: nothing listens or
advertises."""
from __future__ import annotations

import time

from gmlx.serve.patches import cluster as sc


class _Advert:
    def __init__(self):
        self.timeouts = []

    def stop(self, timeout=None):
        self.timeouts.append(timeout)


class _Listener:
    name = "studio"

    def __init__(self):
        self.deadlines = []

    def stop(self, deadline=None):
        self.deadlines.append(deadline)


class _Hosting:
    def __init__(self):
        self.deadlines = []

    def close(self, deadline=None):
        self.deadlines.append(deadline)


def _node():
    adv, lst, hosting = _Advert(), _Listener(), _Hosting()
    return sc.ServeNode(lst, hosting, advert=adv), adv, lst, hosting


class _Clock:
    """Reads ``start`` once, then ``start + spent`` on every later read."""

    def __init__(self, start, spent):
        self.reads = iter([start])
        self.later = start + spent

    def monotonic(self):
        return next(self.reads, self.later)


def test_a_server_stop_gives_its_advert_the_cluster_stop_time_left(monkeypatch):
    monkeypatch.setattr(sc, "time", _Clock(100.0, 0.5))
    node, adv, lst, hosting = _node()
    node.stop()
    assert adv.timeouts == [sc.STOP_S - 0.5]
    assert lst.deadlines == [100.0 + sc.STOP_S]
    assert hosting.deadlines == [100.0 + sc.STOP_S]


def test_a_stop_whose_time_is_used_up_gives_its_advert_no_time():
    node, adv, lst, hosting = _node()
    deadline = time.monotonic() - 1
    node._stop_rest(deadline)
    assert adv.timeouts == [0.0]
    assert lst.deadlines == [deadline] and hosting.deadlines == [deadline]


# M27: listening() clears waiting only after Splits succeeds, and wait_for_port
# catches exceptions so ServeNode transitions cleanly to off instead of getting
# stuck in waiting or reporting enabled=True with splits=None.

def test_wait_for_port_transitions_to_off_on_splits_or_try_port_error(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from gmlx.cluster.pairing import ClusterHome, PairingError
    from gmlx.config import ClusterCfg

    class _RetryingListener(_Listener):
        port = 8790

        def __init__(self):
            super().__init__()
            self.stopped = 0

        def start(self, **kw):
            return True

        def stop(self, deadline=None):
            self.stopped += 1
            super().stop(deadline=deadline)

    class _ClosedHosting(_Hosting):
        def __init__(self):
            super().__init__()
            self.closed = 0

        def close(self, deadline=None):
            self.closed += 1
            super().close(deadline=deadline)

    # Case 1: Splits(...) raises PairingError inside listening() via wait_for_port.
    home = ClusterHome(tmp_path / "bad-home")
    home.path.mkdir(parents=True)
    home.node_path.write_text("{ corrupt")
    lst, hosting = _RetryingListener(), _ClosedHosting()
    pool = SimpleNamespace(splits=None, drain_wait_s=0.0)
    node = sc.ServeNode(lst, hosting, pool=pool, home=home,
                        ccfg=ClusterCfg(discover=False), name="studio")
    node.waiting = "waiting for pairing"
    node.wait_for_port(retry_s=0.001)
    assert node._retries_done.wait(5)
    node._retry.join(5)
    assert not node.bound.is_set()
    assert node.splits is None and pool.splits is None
    assert node.waiting is None and node.off is not None
    assert node.reason() == node.off
    assert lst.stopped >= 1 and hosting.closed >= 1

    # Direct listening() failure also leaves waiting intact (not cleared before Splits).
    node2 = sc.ServeNode(_RetryingListener(), _ClosedHosting(), pool=pool, home=home,
                         ccfg=ClusterCfg(discover=False), name="studio")
    node2.waiting = "still waiting"
    try:
        node2.listening()
    except PairingError:
        pass
    else:
        raise AssertionError("expected PairingError from corrupt node.json")
    assert node2.waiting == "still waiting" and node2.splits is None

    # Case 2: _try_port raises OSError inside wait_for_port.
    lst3, hosting3 = _RetryingListener(), _ClosedHosting()
    node3 = sc.ServeNode(lst3, hosting3, home=home, ccfg=ClusterCfg(discover=False), name="studio")
    node3.waiting = "waiting for pairing"
    monkeypatch.setattr(node3, "_try_port", lambda: (_ for _ in ()).throw(OSError("boom")))
    node3.wait_for_port(retry_s=0.001)
    assert node3._retries_done.wait(5)
    node3._retry.join(5)
    assert node3.waiting is None and node3.off is not None and "boom" in node3.off
    assert node3.reason() == node3.off
    assert hosting3.closed >= 1


# L11: _start must not invoke _ask_local_network when _NODE.off is set.

def test_start_skips_local_network_prompt_when_node_is_off(monkeypatch):
    import importlib
    from types import SimpleNamespace

    from gmlx.config import ClusterCfg

    asked = []
    monkeypatch.setattr(sc, "_ask_local_network", lambda ccfg: asked.append(ccfg))
    monkeypatch.setattr(sc, "_NODE", None)
    monkeypatch.setattr(sc, "_OFF", None)

    off_node = SimpleNamespace(off="port is taken")
    monkeypatch.setattr(sc, "start_cluster", lambda *a, **kw: off_node)
    srv_mod = importlib.import_module(sc._SERVER)
    monkeypatch.setattr(srv_mod, "_kq_residency_pool", object(), raising=False)

    cfg = SimpleNamespace(cluster=ClusterCfg(enabled=True))
    sc._start(cfg)
    assert asked == []
    assert sc._NODE is off_node

    live_node = SimpleNamespace(off=None)
    monkeypatch.setattr(sc, "start_cluster", lambda *a, **kw: live_node)
    sc._start(cfg)
    assert asked == [cfg.cluster]
    monkeypatch.setattr(sc, "_NODE", None)
