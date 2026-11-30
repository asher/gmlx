"""Pairing: codes, key derivation, the proofs, a pairing over loopback and
the peer store's files. CPU only."""
from __future__ import annotations

import errno
import json
import logging
import stat
import time

import pytest

from gmlx.cluster import identity, pairing
from gmlx.cluster import protocol as P
from gmlx.cluster.errors import ClusterLinkError, ClusterRemoteError, Status
from gmlx.cluster.link import pair_with
from gmlx.cluster.listener import LOOPBACK
from gmlx.cluster.transport import TcpTransport


def test_a_new_code_is_ten_unambiguous_characters():
    for _ in range(20):
        code = pairing.new_code()
        assert len(code) == 10 and set(code) <= set(pairing.CODE_ALPHABET)
    assert not set("ILOU") & set(pairing.CODE_ALPHABET)


def test_a_typed_code_is_normalized():
    assert pairing.normalize_code("k7qd-2mx9 pt") == "K7QD2MX9PT"
    assert pairing.normalize_code("OIL0000000") == "0110000000"
    for bad in ("K7QD2MX9P", "K7QD2MX9PTX", "K7QD2MX9P!"):
        with pytest.raises(pairing.PairingError, match="10 letters"):
            pairing.normalize_code(bad)


def test_the_key_depends_on_the_code_and_the_waiting_node():
    k = pairing.pair_key("K7QD2MX9PT", "node-a")
    assert k == pairing.pair_key("k7qd-2mx9pt", "node-a") and len(k) == 32
    assert k != pairing.pair_key("K7QD2MX9PV", "node-a")
    assert k != pairing.pair_key("K7QD2MX9PT", "node-b")


def test_a_proof_names_its_role_and_both_sides():
    k = pairing.pair_key("K7QD2MX9PT", "s")
    args = ("nc", "ns", "c", "s")
    mac = pairing.proof(k, "client", *args)
    assert pairing.verify(k, "client", *args, mac)
    assert not pairing.verify(k, "server", *args, mac)
    assert not pairing.verify(k, "client", "nc", "ns", "c", "x", mac)
    assert not pairing.verify(pairing.pair_key("K7QD2MX9PV", "s"), "client", *args, mac)
    assert not pairing.verify(k, "client", *args, None)


def test_pairing_stores_one_key_on_both_sides(nodes):
    a, b = nodes
    on_a, on_b = a.home.find("beta"), b.home.find(a.home.node_id())
    assert on_b is not None and on_b.name == "alpha"
    assert on_a.node_id == b.home.node_id()
    assert on_a.key == on_b.key and len(on_a.key_bytes()) == 32
    assert on_b.host == LOOPBACK and b.listener.paired_record.node_id == a.home.node_id()


def test_the_peer_store_is_private(nodes):
    a, _ = nodes
    assert stat.S_IMODE(a.home.peers_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(a.home.node_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(a.home.path.stat().st_mode) == 0o700


def test_a_wrong_code_pairs_nothing(make_node):
    a, b = make_node("alpha"), make_node("beta")
    lst = b.listen()
    lst.expect_pairing(pairing.pair_key("K7QD2MX9PT", b.home.node_id()), time.time() + 600)
    with pytest.raises(ClusterRemoteError, match="does not match") as e:
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PV", mine=a.mine())
    assert e.value.status == Status.E_AUTH
    assert not lst.paired.is_set()
    assert b.home.peers() == [] and a.home.peers() == []


@pytest.mark.parametrize("refuser", ["alpha", "beta"])
def test_a_pairing_either_side_refuses_is_stored_on_neither(make_node, monkeypatch,
                                                            refuser):
    """Each side checks the other's node fields, as when only one of them
    sets the skew switch. The joiner (alpha) checks first and sends its own
    only when it takes the waiting Mac's, and the waiting Mac (beta) stores
    the pairing only once its own check has passed."""
    a, b = make_node("alpha"), make_node("beta")
    lst = b.listen()
    lst.expect_pairing(pairing.pair_key("K7QD2MX9PT", b.home.node_id()), time.time() + 600)
    real_check = identity.version_refusal

    def check(mine, theirs, **kw):
        if mine.get("name") == refuser:
            return Status.E_SKEW, f"{refuser} refuses the other Mac"
        return real_check(mine, theirs, **kw)
    monkeypatch.setattr(identity, "version_refusal", check)
    with pytest.raises(ClusterRemoteError) as e:
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
    assert e.value.status == Status.E_SKEW and refuser in e.value.message
    b.settle()
    assert not lst.paired.is_set()
    assert b.home.peers() == [] and a.home.peers() == []


def test_a_pairing_the_waiting_mac_cannot_store_is_stored_on_neither(make_node, caplog,
                                                                     monkeypatch):
    a, b = make_node("alpha"), make_node("beta")
    lst = b.listen()
    lst.expect_pairing(pairing.pair_key("K7QD2MX9PT", b.home.node_id()), time.time() + 600)

    def damaged(rec):
        raise pairing.PairingError("peers.json is damaged")
    monkeypatch.setattr(b.home, "add_peer", damaged)
    with caplog.at_level(logging.INFO, logger="gmlx.cluster.listener"):
        with pytest.raises(ClusterRemoteError, match="could not store the pairing") as e:
            pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
        b.settle()
    assert e.value.status == Status.E_INTERNAL
    assert e.value.message == "beta could not store the pairing: peers.json is damaged"
    assert not lst.paired.is_set() and lst.pair_error == e.value.message
    assert b.home.peers() == [] and a.home.peers() == []
    (rec,) = [r for r in caplog.records if r.name == "gmlx.cluster.listener"]
    assert rec.levelno == logging.WARNING and rec.exc_info is None


def test_a_repairing_whose_ok_does_not_go_out_keeps_the_old_record(nodes, monkeypatch):
    """The waiting Mac stores the pairing before its OK; when the OK
    cannot be sent, the store is taken back and the record it replaced
    returns."""
    a, b = nodes
    lst = b.listener
    old = b.home.find("alpha")
    lst.expect_pairing(pairing.pair_key("K7QD2MX9PT", b.home.node_id()), time.time() + 600)
    real = lst._send

    def send(conn, frame):
        if frame.op == P.Op.AUTH | P.REPLY and not frame.meta:
            conn.hang_up()
            raise ClusterLinkError("the joiner is gone")
        real(conn, frame)
    monkeypatch.setattr(lst, "_send", send)
    with pytest.raises(ClusterLinkError):
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
    b.settle()
    assert not lst.paired.is_set()
    assert [(p.node_id, p.name, p.key) for p in b.home.peers()] == [
        (old.node_id, old.name, old.key)]


@pytest.mark.parametrize("fails_from", [2, 3])
def test_a_repairing_taken_back_on_a_failing_disk_keeps_a_record(nodes, monkeypatch, caplog,
                                                                  fails_from):
    """The take-back is one write. When the disk refuses writes from the
    one after the store's, the old record returns whole; when it refuses
    the take-back itself, the new record stays and the log says so."""
    a, b = nodes
    lst = b.listener
    old = b.home.find("alpha")
    lst.expect_pairing(pairing.pair_key("K7QD2MX9PT", b.home.node_id()), time.time() + 600)
    real_send, real_save = lst._send, pairing.ClusterHome._save
    saves = []

    def send(conn, frame):
        if frame.op == P.Op.AUTH | P.REPLY and not frame.meta:
            conn.hang_up()
            raise ClusterLinkError("the joiner is gone")
        real_send(conn, frame)

    def save(self, peers):
        saves.append(len(peers))
        if len(saves) >= fails_from:
            raise OSError(errno.ENOSPC, "No space left on device")
        real_save(self, peers)
    monkeypatch.setattr(lst, "_send", send)
    monkeypatch.setattr(pairing.ClusterHome, "_save", save)
    with caplog.at_level(logging.WARNING, logger="gmlx.cluster.listener"):
        with pytest.raises(ClusterLinkError):
            pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
        b.settle()
    (rec,) = b.home.peers()
    assert (rec.node_id, rec.name) == (old.node_id, old.name)
    lines = [r.getMessage() for r in caplog.records if "take back" in r.getMessage()]
    if fails_from == 3:
        assert rec.key == old.key and lines == []
    else:
        assert rec.key != old.key
        assert lines == ["cluster: could not take back the pairing with alpha ([Errno 28] "
                         "No space left on device); this Mac keeps the new key for alpha, "
                         "which that Mac did not store; pair the two Macs again"]


def test_a_take_back_goes_by_node_id_and_spares_a_record_paired_again(tmp_path):
    home = pairing.ClusterHome(tmp_path)
    home.add_peer(_rec("n2", "n1"))                # named as the other's node id
    first = home.add_peer(_rec("n1", "studio"))
    home.add_peer(pairing.PeerRecord(node_id="n1", name="studio", key="11" * 32))
    assert not home.revert_peer(first, None)       # paired again since: left alone
    again = home.find_id("n1")
    assert again.key == "11" * 32
    assert home.revert_peer(again, None)
    assert [(p.node_id, p.name) for p in home.peers()] == [("n2", "n1")]


def test_pairing_without_a_waiting_code_is_refused(make_node):
    a, b = make_node("alpha"), make_node("beta")
    lst = b.listen()
    with pytest.raises(ClusterRemoteError, match="no pairing is waiting"):
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())


def test_an_expired_code_is_refused(make_node):
    a, b = make_node("alpha"), make_node("beta")
    lst = b.listen()
    lst.expect_pairing(pairing.pair_key("K7QD2MX9PT", b.home.node_id()), time.time() - 1)
    with pytest.raises(ClusterRemoteError, match="no pairing is waiting"):
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())


def test_a_pairing_handed_over_in_the_pending_folder_is_honored(make_node):
    """The waiting command could not bind the port, so the listener of
    another process reads the key from its document in the pending folder,
    claims it and writes the outcome back."""
    a, b = make_node("alpha"), make_node("beta")
    lst = b.listen()
    key = pairing.pair_key("K7QD2MX9PT", b.home.node_id())
    b.home.write_pending(key, time.time() + 600, name="laptop")
    (path,) = b.home.pending_dir.iterdir()
    assert path.name == f"{b.home.pending_id(key)}.json" and key.hex() not in path.name
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(b.home.pending_dir.stat().st_mode) == 0o700
    pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
    b.settle()
    assert b.home.find("laptop").node_id == a.home.node_id()
    # The outcome waits in the document for the command that wrote it, the
    # code cannot be used again, and the listener's own event stays clear.
    doc = b.home.read_pending(key)
    assert doc["paired"] == a.home.node_id() and "claimed" in doc
    assert b.home.pending_keys() == [] and not lst.paired.is_set()


def test_a_code_withdrawn_during_the_handshake_pairs_nothing(make_node, monkeypatch):
    """The command stops (Ctrl-C, or its code expires) while a joiner is in
    the handshake: the listener's claim finds no document and refuses."""
    a, b = make_node("alpha"), make_node("beta")
    lst = b.listen()
    key = pairing.pair_key("K7QD2MX9PT", b.home.node_id())
    b.home.write_pending(key, time.time() + 600)
    real = identity.version_refusal

    def check(mine, theirs, **kw):
        if mine.get("name") == "beta":          # the listener's own check
            assert b.home.withdraw_pending(key) is not None
        return real(mine, theirs, **kw)
    monkeypatch.setattr(identity, "version_refusal", check)
    with pytest.raises(ClusterRemoteError, match="the pairing code was withdrawn") as e:
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
    b.settle()
    assert e.value.status == Status.E_AUTH
    assert b.home.peers() == [] and a.home.peers() == []
    assert b.home.read_pending(key) is None


def test_a_handed_pairing_whose_ok_does_not_go_out_can_be_proved_again(make_node,
                                                                        monkeypatch):
    a, b = make_node("alpha"), make_node("beta")
    lst = b.listen()
    key = pairing.pair_key("K7QD2MX9PT", b.home.node_id())
    b.home.write_pending(key, time.time() + 600)
    real = lst._send

    def send(conn, frame):
        if frame.op == P.Op.AUTH | P.REPLY and not frame.meta:
            conn.hang_up()
            raise ClusterLinkError("the joiner is gone")
        real(conn, frame)
    monkeypatch.setattr(lst, "_send", send)
    with pytest.raises(ClusterLinkError):
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
    b.settle()
    assert b.home.peers() == [] and "claimed" not in b.home.read_pending(key)
    monkeypatch.setattr(lst, "_send", real)
    pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
    b.settle()
    assert b.home.read_pending(key)["paired"] == a.home.node_id()


def test_a_settle_that_finds_no_document_logs_one_line(make_node, monkeypatch, caplog):
    a, b = make_node("alpha"), make_node("beta")
    lst = b.listen()
    key = pairing.pair_key("K7QD2MX9PT", b.home.node_id())
    b.home.write_pending(key, time.time() + 600)
    real = pairing.ClusterHome.add_peer

    def add(self, rec):
        self.pending_file(key).unlink()         # removed by hand while it stores
        return real(self, rec)
    monkeypatch.setattr(pairing.ClusterHome, "add_peer", add)
    with caplog.at_level(logging.WARNING, logger="gmlx.cluster.listener"):
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
        b.settle()
    lines = [r.getMessage() for r in caplog.records if "was gone" in r.getMessage()]
    assert lines == ["cluster: the document of a pairing handed over by `gmlx cluster pair` "
                     f"was gone when it ended (paired {a.home.node_id()})"]


def test_the_pending_folder_sweeps_expired_documents_and_caps_the_rest(tmp_path):
    home = pairing.ClusterHome(tmp_path)
    old = pairing.pair_key("K7QD2MX9PT", home.node_id())
    home.write_pending(old, time.time() - 1)
    assert home.pending_keys() == [] and not home.pending_file(old).exists()
    keys = [bytes([i]) * 32 for i in range(pairing.PENDING_MAX)]
    for k in keys:
        home.write_pending(k, time.time() + 600)
    assert sorted(k for k, _ in home.pending_keys()) == keys
    with pytest.raises(pairing.PairingError, match=f"^{pairing.PENDING_MAX} pairings already "
                       "wait on this Mac; finish or stop one of them first$"):
        home.write_pending(b"z" * 32, time.time() + 600)
    assert home.withdraw_pending(keys[0]) is not None
    home.write_pending(b"z" * 32, time.time() + 600)


def test_a_pending_json_of_an_earlier_gmlx_is_never_read(make_node):
    a, b = make_node("alpha"), make_node("beta")
    lst = b.listen()
    b.home.path.mkdir(parents=True, exist_ok=True)
    (b.home.path / "pending.json").write_text(json.dumps(
        {"key": pairing.pair_key("K7QD2MX9PT", b.home.node_id()).hex(),
         "expires": time.time() + 600, "name": None}))
    with pytest.raises(ClusterRemoteError, match="no pairing is waiting"):
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())


def _rec(node_id, name):
    return pairing.PeerRecord(node_id=node_id, name=name, key="00" * 32)


def test_a_repaired_node_replaces_its_record_and_names_stay_unique(tmp_path):
    home = pairing.ClusterHome(tmp_path)
    home.add_peer(_rec("n1", "studio"))
    assert home.add_peer(_rec("n2", "studio")).name == "studio-2"
    home.add_peer(pairing.PeerRecord(node_id="n1", name="studio", key="11" * 32))
    peers = {p.node_id: p for p in home.peers()}
    assert len(peers) == 2 and peers["n1"].key == "11" * 32
    assert home.remove_peer("studio-2").node_id == "n2"
    assert home.remove_peer("n1").name == "studio"
    assert home.remove_peer("studio") is None and not home.has_peers()


def test_the_node_id_is_made_once(tmp_path):
    home = pairing.ClusterHome(tmp_path)
    nid = home.node_id()
    assert len(nid) == 32 and pairing.ClusterHome(tmp_path).node_id() == nid


def test_a_damaged_peer_store_is_an_error_not_an_empty_list(tmp_path):
    home = pairing.ClusterHome(tmp_path)
    tmp_path.mkdir(exist_ok=True)
    home.peers_path.write_text("{not json")
    with pytest.raises(pairing.PairingError, match="not JSON"):
        home.peers()
    assert not home.has_peers()
    home.peers_path.write_text(json.dumps({"peers": [{"name": "x"}]}))
    with pytest.raises(pairing.PairingError, match="does not parse"):
        home.peers()


def test_the_public_record_has_no_key():
    assert "key" not in _rec("n1", "studio").public()


def test_the_store_follows_xdg_data_home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    assert pairing.ClusterHome().path == tmp_path / "gmlx" / "cluster"


def test_verify_takes_only_a_mac_of_the_issued_form():
    """A peer's mac is checked for 64 lowercase hex before any compare, so
    a value of another type or alphabet is a failed proof, never an
    error."""
    k = pairing.pair_key("K7QD2MX9PT", "s")
    args = ("nc", "ns", "c", "s")
    mac = pairing.proof(k, "client", *args)
    assert pairing.is_nonce(mac) and pairing.verify(k, "client", *args, mac)
    for bad in (mac.upper(), mac[:-1], mac + "0", "\u00e9" * 64, "\ud800" * 64, 5, None,
                [mac]):
        assert not pairing.verify(k, "client", *args, bad)


def test_nonces_and_node_ids_have_the_issued_forms(tmp_path):
    assert pairing.is_nonce(pairing.new_nonce())
    assert pairing.is_node_id(pairing.ClusterHome(tmp_path).node_id())
    for bad in ("", "a" * 31, "A" * 32, "n-beta", "a/b", "a b", "\ud800", "\u00e9", 5,
                None):
        assert not pairing.is_node_id(bad)
        assert not pairing.is_nonce(bad)


def test_a_node_id_of_another_form_is_made_again(tmp_path):
    home = pairing.ClusterHome(tmp_path)
    first = home.node_id()
    home.node_path.write_text(json.dumps({"node_id": "../x"}))
    again = home.node_id()
    assert again != first and pairing.is_node_id(again) and home.node_id() == again


def test_the_peer_store_is_read_again_only_when_it_changes(tmp_path, monkeypatch):
    home = pairing.ClusterHome(tmp_path)
    home.add_peer(_rec("n1", "studio"))
    reads = []
    real = home._read_json

    def counted(path, default):
        reads.append(path)
        return real(path, default)
    monkeypatch.setattr(home, "_read_json", counted)
    for _ in range(3):
        assert [p.name for p in home.peers()] == ["studio"]
    home.peers()[0].name = "changed"            # each call hands out copies
    assert home.find_id("n1").name == "studio"
    assert reads.count(home.peers_path) == 1
    pairing.ClusterHome(tmp_path).add_peer(_rec("n2", "laptop"))   # another process
    assert {p.name for p in home.peers()} == {"studio", "laptop"}
    assert reads.count(home.peers_path) == 2
    home.peers_path.write_text("{not json")
    for _ in range(2):
        with pytest.raises(pairing.PairingError, match="not JSON"):
            home.peers()
    assert reads.count(home.peers_path) == 3
    home.peers_path.unlink()
    assert home.peers() == []


def test_find_id_matches_a_node_id_and_never_a_name(tmp_path):
    home = pairing.ClusterHome(tmp_path)
    home.add_peer(_rec("n1", "studio"))
    home.add_peer(_rec("studio-x", "laptop"))
    assert home.find_id("n1").name == "studio"
    assert home.find_id("studio") is None and home.find_id("laptop") is None
    assert home.find("studio").node_id == "n1"
