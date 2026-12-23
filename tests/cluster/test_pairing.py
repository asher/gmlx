"""Pairing: codes, key derivation, the proofs, a pairing over loopback and
the peer store's files. CPU only."""
from __future__ import annotations

import errno
import json
import logging
import os
import stat
import subprocess
import threading
import time

import pytest

from gmlx.cluster import identity, pairing
from gmlx.cluster import protocol as P
from gmlx.cluster.errors import ClusterLinkError, ClusterRemoteError, Status
from gmlx.cluster.link import pair_with
from gmlx.cluster.listener import LOOPBACK, Listener
from gmlx.cluster.transport import TcpTransport
from gmlx.process_start import process_start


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


@pytest.mark.parametrize("handed", [True, False])
def test_a_pairing_the_waiting_mac_cannot_store_is_stored_on_neither(make_node, caplog,
                                                                     monkeypatch, handed):
    """The store fails and the pairing ends with that error; a joiner
    that proves the code after is told so, not that another Mac took
    it."""
    a, b, c = make_node("alpha"), make_node("beta"), make_node("gamma")
    lst = b.listen()
    key = pairing.pair_key("K7QD2MX9PT", b.home.node_id())
    if handed:
        b.home.write_pending(key, time.time() + 600)
    else:
        lst.expect_pairing(key, time.time() + 600)

    def damaged(rec, **kw):
        raise pairing.PairingError("peers.json is damaged")
    monkeypatch.setattr(b.home, "add_peer", damaged)
    with caplog.at_level(logging.INFO, logger="gmlx.cluster.listener"):
        with pytest.raises(ClusterRemoteError, match="could not store the pairing") as e:
            pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
        b.settle()
    assert e.value.status == Status.E_INTERNAL
    assert e.value.message == "beta could not store the pairing: peers.json is damaged"
    if handed:
        assert b.home.read_pending(key)["error"] == e.value.message
    else:
        assert not lst.paired.is_set() and lst.pair_error == e.value.message
    assert b.home.peers() == [] and a.home.peers() == []
    (rec,) = [r for r in caplog.records if r.name == "gmlx.cluster.listener"]
    assert rec.levelno == logging.WARNING and rec.exc_info is None
    monkeypatch.undo()
    with pytest.raises(ClusterRemoteError) as late:
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=c.mine())
    b.settle()
    assert late.value.status == Status.E_AUTH and late.value.message == (
        "beta could not store the pairing with this code; start a new pairing")
    assert b.home.peers() == [] and c.home.peers() == []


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
    # The outcome waits in the document for the command that wrote it, and
    # the listener's own event stays clear.
    doc = b.home.read_pending(key)
    assert doc["paired"] == a.home.node_id() and "claimed" in doc
    assert not lst.paired.is_set()


@pytest.mark.parametrize("handed", [True, False])
def test_a_late_joiner_of_a_code_another_mac_took_is_told_so(make_node, handed):
    """One joiner paired with the code; a second that proves it after is
    told another Mac took it, and nothing changes in either store."""
    a, b, c = make_node("alpha"), make_node("beta"), make_node("gamma")
    lst = b.listen()
    key = pairing.pair_key("K7QD2MX9PT", b.home.node_id())
    if handed:
        b.home.write_pending(key, time.time() + 600, name="laptop")
    else:
        lst.expect_pairing(key, time.time() + 600, name="laptop")
    pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
    b.settle()
    with pytest.raises(ClusterRemoteError,
                       match="another Mac took the pairing code first") as e:
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=c.mine())
    b.settle()
    assert e.value.status == Status.E_AUTH and c.home.peers() == []
    assert [(p.name, p.node_id) for p in b.home.peers()] == [("laptop", a.home.node_id())]
    if handed:
        assert b.home.read_pending(key)["paired"] == a.home.node_id()
    else:
        assert lst.paired_record.node_id == a.home.node_id()


@pytest.mark.parametrize("race", ["withdrawn", "taken"])
def test_a_code_withdrawn_or_taken_during_the_handshake_pairs_nothing(make_node,
                                                                    monkeypatch, race):
    """While a joiner is in the handshake, the command stops (Ctrl-C, or
    its code expires), or another joiner's listener claims the code: the
    claim refuses, saying which."""
    a, b = make_node("alpha"), make_node("beta")
    lst = b.listen()
    key = pairing.pair_key("K7QD2MX9PT", b.home.node_id())
    b.home.write_pending(key, time.time() + 600)
    real = identity.version_refusal

    def check(mine, theirs, **kw):
        if mine.get("name") == "beta":          # the listener's own check
            if race == "withdrawn":
                assert b.home.withdraw_pending(key) is not None
            else:
                assert b.home.claim_pending(key) is None
        return real(mine, theirs, **kw)
    monkeypatch.setattr(identity, "version_refusal", check)
    want = ("the pairing code was withdrawn" if race == "withdrawn"
            else "another Mac took the pairing code first")
    with pytest.raises(ClusterRemoteError, match=want) as e:
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
    b.settle()
    assert e.value.status == Status.E_AUTH
    assert b.home.peers() == [] and a.home.peers() == []
    doc = b.home.read_pending(key)
    assert doc is None if race == "withdrawn" else ("claimed" in doc and "paired" not in doc)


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


@pytest.mark.parametrize("handed", [True, False])
def test_a_pairing_not_taken_back_ends_with_the_error_and_spends_the_code(make_node,
                                                                         monkeypatch,
                                                                         handed):
    """The OK does not go out and the disk refuses the take-back too: the
    pairing ends with that error, and no second joiner can prove the code
    while this Mac keeps the first one's key."""
    a, b, c = make_node("alpha"), make_node("beta"), make_node("gamma")
    lst = b.listen()
    key = pairing.pair_key("K7QD2MX9PT", b.home.node_id())
    if handed:
        b.home.write_pending(key, time.time() + 600)
    else:
        lst.expect_pairing(key, time.time() + 600)
    real = lst._send

    def send(conn, frame):
        if frame.op == P.Op.AUTH | P.REPLY and not frame.meta:
            conn.hang_up()
            raise ClusterLinkError("the joiner is gone")
        real(conn, frame)

    def revert(self, rec, old):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(lst, "_send", send)
    monkeypatch.setattr(pairing.ClusterHome, "revert_peer", revert)
    with pytest.raises(ClusterLinkError):
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
    b.settle()
    why = ("beta stored the pairing, its answer did not reach the other Mac, and it could "
           "not take the pairing back: this Mac keeps a pairing with alpha that Mac did "
           "not store; run `gmlx cluster remove alpha`")
    if handed:
        assert b.home.read_pending(key)["error"] == why
    else:
        assert lst.pair_error == why and not lst.paired.is_set()
    monkeypatch.setattr(lst, "_send", real)
    with pytest.raises(ClusterRemoteError, match="another Mac took the pairing code first"):
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=c.mine())
    assert [p.name for p in b.home.peers()] == ["alpha"]


def test_a_settle_that_finds_no_document_logs_one_line(make_node, monkeypatch, caplog):
    a, b = make_node("alpha"), make_node("beta")
    lst = b.listen()
    key = pairing.pair_key("K7QD2MX9PT", b.home.node_id())
    b.home.write_pending(key, time.time() + 600)
    real = pairing.ClusterHome.add_peer

    def add(self, rec, **kw):
        self.pending_file(key).unlink()         # removed by hand while it stores
        return real(self, rec, **kw)
    monkeypatch.setattr(pairing.ClusterHome, "add_peer", add)
    with caplog.at_level(logging.WARNING, logger="gmlx.cluster.listener"):
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
        b.settle()
    lines = [r.getMessage() for r in caplog.records if "was gone" in r.getMessage()]
    assert lines == ["cluster: the document of a pairing handed over by `gmlx cluster pair` "
                     f"was gone when it ended (paired {a.home.node_id()})"]


def test_the_pending_folder_sweeps_expired_documents_and_caps_the_rest(tmp_path):
    """An expired document is offered to no joiner and counts for no cap;
    a listing removes it once the grace after its expiry has passed."""
    home = pairing.ClusterHome(tmp_path)
    old = pairing.pair_key("K7QD2MX9PT", home.node_id())
    gone = pairing.pair_key("M3RT8WX2KD", home.node_id())
    home.write_pending(old, time.time() - 1)
    home.write_pending(gone, time.time() - pairing.PENDING_GRACE_S - 1)
    assert home.pending_keys() == [] and not home.pending_file(gone).exists()
    assert home.pending_file(old).exists()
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


def _bad_file(path, kind) -> None:
    """Put a file at ``path`` that no store file may be read as."""
    if kind == "bytes":
        path.write_bytes(b"\xff\xfe{}")
    elif kind == "nesting":
        path.write_text("[" * 20000 + "]" * 20000)
    elif kind == "fifo":
        os.mkfifo(path)
    elif kind == "symlink":
        path.symlink_to("/dev/zero")
    else:                                       # a document past the size cap
        path.write_text(json.dumps({"key": "ab" * 32, "expires": time.time() + 600,
                                    "name": "x" * pairing.PENDING_DOC_MAX}))


def _in_time(fn, path):
    """``fn()`` in a thread: its result, or the exception it raised. Fails
    the test, after letting it go, when it waits on a FIFO at ``path``."""
    out = []

    def run():
        try:
            out.append(fn())
        except Exception as e:  # noqa: BLE001
            out.append(e)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(30)
    if t.is_alive():
        os.close(os.open(path, os.O_WRONLY | os.O_NONBLOCK))
        t.join(30)
        pytest.fail(f"reading the store waited on the FIFO at {path}")
    return out[0]


@pytest.mark.parametrize("kind", ["bytes", "nesting", "fifo", "symlink", "oversized"])
def test_a_bad_file_in_the_pending_folder_is_swept_and_pairing_goes_on(make_node, kind):
    """Nothing in the pending folder is followed, waited on or read whole,
    and what does not read as a document is removed, whether a joiner
    proves a handed code or the listener's own."""
    a, b, c = make_node("alpha"), make_node("beta"), make_node("gamma")
    lst = b.listen()
    handed = pairing.pair_key("K7QD2MX9PT", b.home.node_id())
    b.home.write_pending(handed, time.time() + 600)
    bad = b.home.pending_dir / ("ab" * 16 + ".json")
    if kind == "oversized":
        bad = b.home.pending_dir / f"{b.home.pending_id(bytes.fromhex('ab' * 32))}.json"
    _bad_file(bad, kind)
    assert _in_time(b.home.pending_keys, bad) == [(handed, None)]
    assert not os.path.lexists(bad)
    _bad_file(bad, kind)
    lst.expect_pairing(pairing.pair_key("H4RW8NC3JV", b.home.node_id()), time.time() + 600)
    pair_with(TcpTransport(), LOOPBACK, lst.port, "H4RW8NC3JV", mine=c.mine())
    pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
    b.settle()
    assert {p.name for p in b.home.peers()} == {"alpha", "gamma"}
    assert not os.path.lexists(bad)


@pytest.mark.parametrize("which", ["node", "peers"])
@pytest.mark.parametrize("kind", ["fifo", "symlink", "oversized"])
def test_the_store_files_are_read_only_as_small_regular_files(tmp_path, which, kind):
    home = pairing.ClusterHome(tmp_path)
    home.node_id()
    home.add_peer(_rec("n1", "studio"))
    path = home.node_path if which == "node" else home.peers_path
    path.unlink()
    if kind == "oversized":
        cap = pairing.NODE_FILE_MAX if which == "node" else pairing.PEERS_FILE_MAX
        path.write_text(json.dumps({"node_id": "ab" * 16, "peers": [], "pad": "x" * cap}))
        want = f"is larger than {cap} bytes; remove it and pair again"
    elif kind == "symlink":
        _bad_file(path, kind)
        want = "is a symbolic link; gmlx writes this file itself, so replace the link with the file"
    else:
        _bad_file(path, kind)
        want = "is not a regular file; remove it and pair again"
    got = _in_time(home.node_id if which == "node" else home.peers, path)
    assert isinstance(got, pairing.PairingError)
    assert str(got) == f"{path} {want}"


@pytest.mark.parametrize("kind", ["bytes", "nesting"])
def test_a_damaged_peers_json_refuses_a_link_in_one_line(nodes, caplog, kind):
    """Bytes that are not UTF-8, or JSON nested 20000 deep, read as a
    damaged store: the link is refused, and the listener logs one line
    that names the file, with no traceback. The party, which has proved
    no key, is told the store cannot be read and never its path. The
    reason for the nesting depends on the Python: 3.12 stops parsing it,
    3.14 parses it and finds no peers list."""
    a, b = nodes
    _bad_file(b.home.peers_path, kind)
    with caplog.at_level(logging.INFO, logger="gmlx.cluster.listener"):
        with pytest.raises(ClusterRemoteError) as e:
            a.link_to(b)
        b.settle()
    assert e.value.status == Status.E_AUTH
    assert e.value.message == "the pairing store on beta cannot be read; its log says why"
    (rec,) = [r for r in caplog.records if r.name == "gmlx.cluster.listener"]
    assert rec.levelno == logging.WARNING and rec.exc_info is None
    assert f"{b.home.peers_path} " in rec.getMessage()
    assert rec.getMessage().endswith("; remove it and pair again")


def test_a_peer_store_past_its_cap_is_refused_on_write(tmp_path, monkeypatch):
    """gmlx never writes a peers.json it would then refuse to read."""
    home = pairing.ClusterHome(tmp_path)
    home.add_peer(_rec("n1", "studio"))
    before = home.peers_path.read_bytes()
    monkeypatch.setattr(pairing, "PEERS_FILE_MAX", len(before) + 10)
    with pytest.raises(pairing.PairingError) as e:
        home.add_peer(_rec("n2", "laptop"))
    assert str(e.value) == (f"2 peers do not fit the {len(before) + 10} bytes of "
                            f"{home.peers_path}; remove the ones this Mac no longer uses "
                            "with `gmlx cluster remove NAME`")
    assert home.peers_path.read_bytes() == before
    assert [p.name for p in home.peers()] == ["studio"]


def test_a_settled_error_is_cut_so_its_document_stays_readable(tmp_path):
    home = pairing.ClusterHome(tmp_path)
    key = b"k" * 32
    home.write_pending(key, time.time() + 600, name="m" * 63)
    assert home.claim_pending(key) is None
    assert home.settle_pending(key, {"error": "\U0001f4a5" * 5000})
    doc = home.read_pending(key)
    assert doc["error"] == "\U0001f4a5" * pairing.PENDING_ERROR_CHARS
    assert home.pending_file(key).stat().st_size <= pairing.PENDING_DOC_MAX


def test_a_joiners_hello_lists_the_pending_folder_only_when_it_changed(make_node,
                                                                       monkeypatch):
    a, b = make_node("alpha"), make_node("beta")
    lst = b.listen()
    b.home.write_pending(pairing.pair_key("K7QD2MX9PT", b.home.node_id()), time.time() + 600)
    listings = []
    real = pairing.ClusterHome._pending_docs

    def counted(self):
        listings.append(1)
        return real(self)
    monkeypatch.setattr(pairing.ClusterHome, "_pending_docs", counted)
    for _ in range(3):
        with pytest.raises(ClusterRemoteError, match="the pairing code does not match"):
            pair_with(TcpTransport(), LOOPBACK, lst.port, "H4RW8NC3JV", mine=a.mine())
    assert len(listings) == 1
    b.home.withdraw_pending(pairing.pair_key("K7QD2MX9PT", b.home.node_id()))
    with pytest.raises(ClusterRemoteError, match="no pairing is waiting"):
        pair_with(TcpTransport(), LOOPBACK, lst.port, "K7QD2MX9PT", mine=a.mine())
    assert len(listings) == 2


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

    def counted(path, default, cap):
        reads.append(path)
        return real(path, default, cap)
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


def _dropped_after_a_read(name):
    """A cache another connection thread drops right after this one finds
    it filled by an earlier call, as a stat that finds the file gone
    does."""
    def get(self):
        v, fresh = self.__dict__.get(name, (None, False))
        self.__dict__[name] = (None if v is not None and not fresh else v, False)
        return v

    def put(self, v):
        self.__dict__[name] = (v, True)
    return property(get, put)


class _RacedHome(pairing.ClusterHome):
    _peers_cache = _dropped_after_a_read("_raced_peers")
    _pending_cache = _dropped_after_a_read("_raced_pending")


def test_a_cache_another_thread_drops_meanwhile_still_answers(tmp_path):
    """The listener shares one home across its connection threads: a read
    of the peers or the pending folder that finds its cache dropped
    between the test and the use still answers from what it read."""
    home = _RacedHome(tmp_path)
    home.add_peer(_rec("n1", "studio"))
    key = pairing.pair_key("K7QD2MX9PT", home.node_id())
    home.write_pending(key, time.time() + 600)
    for _ in range(3):
        assert [p.name for p in home.peers()] == ["studio"]
        assert home.pending_keys() == [(key, None)]


def test_a_code_set_while_the_folder_is_listed_hides_no_handed_pairing(tmp_path):
    """The listener filters the handed pairings by the code it read under
    its lock, so a code set while the pending folder is listed neither
    lists the old code twice nor hides the new one."""
    home = pairing.ClusterHome(tmp_path / "beta")
    lst = Listener(home, name="beta", port=0, addresses=[LOOPBACK])
    old, new = b"o" * 32, b"n" * 32
    lst.expect_pairing(old, time.time() + 600)

    def listed():
        lst.expect_pairing(new, time.time() + 600)
        return [(old, None), (new, None)]
    home.pending_keys = listed
    assert lst._pairing_keys() == [(old, None, False), (new, None, True)]


def test_find_id_matches_a_node_id_and_never_a_name(tmp_path):
    home = pairing.ClusterHome(tmp_path)
    home.add_peer(_rec("n1", "studio"))
    home.add_peer(_rec("studio-x", "laptop"))
    assert home.find_id("n1").name == "studio"
    assert home.find_id("studio") is None and home.find_id("laptop") is None
    assert home.find("studio").node_id == "n1"


def test_a_waiting_commands_hold_of_its_port_lasts_while_it_runs_and_its_code_holds(
        tmp_path):
    """A server whose port is taken waits for it only while this note names
    a live command whose code has not expired; a command that died, a
    process that got its pid since, or a code past its expiry and the
    grace, leaves it nothing to wait for."""
    home = pairing.ClusterHome(tmp_path)
    assert home.pairing_holds(8790) is None
    expires = time.time() + 600
    home.hold_port(8790, expires)
    assert home.pairing_holds(8790) == expires and home.pairing_holds(8791) is None
    home.hold_port(8790, time.time() - pairing.PORT_HOLD_GRACE_S - 1)
    assert home.pairing_holds(8790) is None
    done = subprocess.run(["/bin/sh", "-c", "echo $$"], capture_output=True, text=True,
                          check=True)
    home.port_hold_file(8790).write_text(json.dumps(
        {"pid": int(done.stdout), "port": 8790, "expires": expires}))
    assert home.pairing_holds(8790) is None
    home.release_port(8790)                  # another process's note stays
    assert home.port_hold_file(8790).exists()
    home.hold_port(8790, expires)
    home.release_port(8790)
    assert not home.port_hold_file(8790).exists()
    me = os.getpid()
    home.port_hold_file(8790).write_text(json.dumps(
        {"pid": me, "pid_start": process_start(me) + 1, "port": 8790, "expires": expires}))
    assert home.pairing_holds(8790) is None


@pytest.mark.parametrize("text", ["a" * 62 + "-b", "x" * 62 + " yz", "-" + "q" * 70])
def test_a_clean_name_is_clean_again(text):
    """The cut to 63 characters leaves no dash at the end, so the name
    is one cluster.name takes."""
    name = identity.clean_name(text)
    assert len(name) <= 63 and not name.endswith("-") and identity.clean_name(name) == name


def test_a_stored_key_that_is_not_text_refuses_the_link_as_damaged(nodes, caplog):
    a, b = nodes
    doc = json.loads(b.home.peers_path.read_text())
    doc["peers"][0]["key"] = 1234
    b.home.peers_path.write_text(json.dumps(doc))
    with caplog.at_level(logging.INFO, logger="gmlx.cluster.listener"):
        with pytest.raises(ClusterRemoteError) as e:
            a.link_to(b)
        b.settle()
    assert e.value.status == Status.E_AUTH
    assert e.value.message == "the key beta keeps for alpha is damaged; pair the two Macs again"
    assert not [r for r in caplog.records if r.exc_info]


def test_a_mac_never_pairs_with_itself(make_node):
    """Both sides refuse a node id equal to their own, so a Mac does not
    store itself as a peer, and two Macs with one copied node.json do
    not pair."""
    a = make_node("alpha")
    lst = a.listen()
    code = pairing.new_code()
    lst.expect_pairing(pairing.pair_key(code, a.home.node_id()), time.time() + 600)
    with pytest.raises(ClusterRemoteError) as e:
        pair_with(TcpTransport(), LOOPBACK, lst.port, code, mine=a.mine())
    assert e.value.status == Status.E_AUTH
    assert e.value.message.startswith("alpha has the node id of alpha: ")
    # A Mac with a copied node.json reads which of the two it is.
    with pytest.raises(ClusterRemoteError) as e:
        pair_with(TcpTransport(), LOOPBACK, lst.port, code, mine={**a.mine(), "name": "beta"})
    assert e.value.message.startswith("beta has the node id of alpha: ")
    assert a.home.peers() == [] and not lst.paired.is_set()


# M1: ClusterHome.peers() and peers_stamp() use os.lstat and include mode/ctime
# so symlink replacement, dangling symlinks, and symlink-to-file recovery all
# invalidate the stamp and enforce O_NOFOLLOW.

def test_peers_and_stamp_use_lstat_for_symlink_refusal_and_recovery(tmp_path):
    home = pairing.ClusterHome(tmp_path)
    rec = pairing.PeerRecord(node_id="b" * 32, name="beta", key="00" * 32,
                             host="127.0.0.1", port=8790)
    home.add_peer(rec)
    assert [p.name for p in home.peers()] == ["beta"]
    stamp_real = home.peers_stamp()

    # Replacing cached peers.json with a symlink to the same inode must fail.
    bak = tmp_path / "peers.bak"
    home.peers_path.rename(bak)
    home.peers_path.symlink_to(bak)
    assert home.peers_stamp() != stamp_real
    with pytest.raises(pairing.PairingError):
        home.peers()

    # Replacing the symlink back with the real file must clear the cached error.
    home.peers_path.unlink()
    bak.rename(home.peers_path)
    assert [p.name for p in home.peers()] == ["beta"]

    # A dangling symlink must fail with PairingError rather than returning [].
    home.peers_path.unlink()
    home.peers_path.symlink_to(tmp_path / "missing-target.json")
    assert home.peers_stamp() is not None
    with pytest.raises(pairing.PairingError):
        home.peers()


def test_release_port_suppresses_lock_oserror_on_unwritable_home(tmp_path, monkeypatch):
    home = pairing.ClusterHome(tmp_path / "ro")

    def deny():
        raise PermissionError("read-only cluster home")

    monkeypatch.setattr(home, "locked", deny)
    # Must not raise out of a finally block when the lock file cannot be opened.
    home.release_port(8790)


def test_pairing_finite_timestamps_peer_types_and_no_code_echo(tmp_path):
    """normalize_code must not echo mistyped secrets; _pending_doc and
    pairing_holds reject non-finite floats; _parse_peers validates field types."""
    with pytest.raises(pairing.PairingError) as e:
        pairing.normalize_code("SECRET-BAD!")
    assert "SECRET-BAD!" not in str(e.value)

    good_key = "ab" * 32
    for bad in (float("nan"), float("inf"), float("-inf")):
        assert pairing._pending_doc({"key": good_key, "expires": bad}) is None
        assert pairing._pending_doc({"key": good_key, "expires": 100.0, "claimed": bad}) is None

    home = pairing.ClusterHome(tmp_path / "h")
    home._ensure()
    home.port_hold_file(8790).write_text(
        json.dumps({"port": 8790, "pid": os.getpid(), "expires": float("inf")}, allow_nan=True)
    )
    assert home.pairing_holds(8790) is None

    for bad_row in (
        "not-a-dict",
        {"node_id": 123, "name": "b", "key": "00" * 32},
        {"node_id": "b" * 32, "name": "b", "key": "00" * 32, "port": True},
        {"node_id": "b" * 32, "name": "b", "key": "00" * 32, "paired_at": float("inf")},
        {"node_id": "b" * 32, "name": "b", "key": "00" * 32, "extra": []},
    ):
        with pytest.raises(pairing.PairingError):
            home._parse_peers({"peers": [bad_row]})


