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
