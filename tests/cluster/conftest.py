"""Two cluster nodes in one process: each a ClusterHome in a tmp folder, a
listener on loopback port 0, and a pairing between them over loopback."""
from __future__ import annotations

import time

import pytest

from gmlx.cluster import identity, localnet, pairing
from gmlx.cluster.link import open_link, pair_with
from gmlx.cluster.listener import LOOPBACK, Listener
from gmlx.cluster.transport import TcpTransport


@pytest.fixture(autouse=True)
def _fixed_host(monkeypatch):
    """HELLO and STAT fields that never read this Mac's chip, GPU or RAM."""
    monkeypatch.setattr(identity, "chip", lambda: "Apple M1")
    monkeypatch.setattr(identity, "gpu_cores", lambda: 8)
    monkeypatch.setattr(identity, "warm", lambda: None)
    monkeypatch.setattr(identity, "ram_bytes", lambda: 8 << 30)


@pytest.fixture(autouse=True)
def _no_local_network_prompt(monkeypatch):
    """No test makes macOS ask for the Local Network permission."""
    monkeypatch.setattr(localnet, "raise_prompt", lambda: False)


@pytest.fixture(autouse=True)
def _no_local_server(monkeypatch):
    """No test reads a gmlx server running on this Mac or builds its gmlx
    app: the pair commands' first-pairing step and the status command's
    read of the server touch nothing. A test of either calls the real
    one, kept here."""
    from gmlx.cluster import cli

    real = {"after": getattr(cli, "_after_first_pairing", None),
            "state": getattr(cli, "_server_state", None)}
    monkeypatch.setattr(cli, "_after_first_pairing", lambda path: None, raising=False)
    monkeypatch.setattr(cli, "_server_state", lambda cfg, config: None, raising=False)
    return real


class Node:
    def __init__(self, root, name: str):
        self.name = name
        self.home = pairing.ClusterHome(root / name)
        self.listener: Listener | None = None

    def mine(self, port: int = 0) -> dict:
        return {**identity.node_info(self.home.node_id(), self.name), "port": port}

    def listen(self) -> Listener:
        lst = Listener(self.home, name=self.name, port=0, addresses=[LOOPBACK])
        assert lst.start()
        self.listener = lst
        return lst

    def pair_to(self, other: "Node") -> pairing.PeerRecord:
        """Pair this node with ``other``'s listener, as `gmlx cluster pair CODE`
        does on this side and `gmlx cluster pair` does on the other."""
        lst = other.listener
        code = pairing.new_code()
        lst.expect_pairing(pairing.pair_key(code, other.home.node_id()), time.time() + 600)
        key, theirs = pair_with(TcpTransport(), LOOPBACK, lst.port, code, mine=self.mine())
        assert lst.paired.wait(10)
        return self.home.add_peer(pairing.PeerRecord(
            node_id=theirs["node_id"], name=theirs["name"], key=key.hex(), host=LOOPBACK,
            port=lst.port, paired_at=time.time()))

    def settle(self) -> None:
        """Wait until every connection this node's listener serves has ended,
        its log lines written."""
        lst = self.listener
        with lst._conns_lock:
            threads = list(lst._conns.values())
        for t in threads:
            t.join(30)
            assert not t.is_alive()

    def link_to(self, other: "Node", **kw):
        peer = self.home.find(other.name)
        return open_link(TcpTransport(), LOOPBACK, other.listener.port, peer=peer,
                         mine=self.mine(), **kw)


@pytest.fixture
def make_node(tmp_path):
    """A factory of nodes in this test's tmp folder; their listeners stop at
    teardown."""
    made = []

    def make(name: str) -> Node:
        made.append(Node(tmp_path, name))
        return made[-1]
    yield make
    for n in made:
        if n.listener is not None:
            n.listener.stop()


@pytest.fixture
def nodes(tmp_path):
    """``(a, b)``: b listens, a has paired with it."""
    a, b = Node(tmp_path, "alpha"), Node(tmp_path, "beta")
    b.listen()
    a.pair_to(b)
    yield a, b
    for n in (a, b):
        if n.listener is not None:
            n.listener.stop()
