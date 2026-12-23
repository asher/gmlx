"""`gmlx cluster push` between two nodes in this process over loopback:
where a pushed file lands, the names and the disk space a push is
refused for, a push that resumes from its part file, and a file a push
never overwrites. Chunks are a few KiB, so a small GGUF takes many."""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gmlx.cluster import cli, identity, pairing, push
from gmlx.cluster import protocol as P
from gmlx.cluster.errors import ClusterLinkError, ClusterRemoteError, Status
from gmlx.cluster.host import resolve_in
from gmlx.cluster.identity import gguf_identity
from gmlx.config import ClusterCfg
from gmlx.safe_path import tilde

CHUNK = 4096


def _gguf(path, seed: int, *, rows: int = 1024) -> str:
    """A GGUF of three float32 tensors of random values, about 48 KiB."""
    import gguf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    w = gguf.GGUFWriter(str(path), "llama")
    for i in range(3):
        w.add_tensor(f"blk.{i}.attn_q.weight", rng.standard_normal((rows, 4)).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


@pytest.fixture
def pushing(nodes, tmp_path, monkeypatch):
    """alpha paired with beta, which takes pushes into ``folder`` with no
    disk space kept free."""
    monkeypatch.setattr(push, "CHUNK", CHUNK)
    monkeypatch.setattr(push, "SYNC_EVERY", 2 * CHUNK)
    a, b = nodes
    folder = tmp_path / "pushed"
    return SimpleNamespace(a=a, b=b, folder=folder, src=tmp_path / "src",
                           rx=push.Receiver(b.listener, str(folder), 0))


def _send(p, path, **kw) -> dict:
    link = p.a.link_to(p.b)
    try:
        return push.send(link, str(path), **kw)
    finally:
        link.bye()
        p.b.settle()


def _stat(p, names, *, size: int = 10):
    """The receiver's refusal of a FILE_STAT naming ``names``."""
    link = p.a.link_to(p.b)
    try:
        with pytest.raises(ClusterRemoteError) as e:
            link.request(P.Op.FILE_STAT, meta={"identity": "ab" * 32, "files": [
                {"name": n, "size": size} for n in names]})
    finally:
        link.bye()
        p.b.settle()
    return e.value


class _Stop(Exception):
    pass


def _stop_after(nbytes: int):
    def progress(sent, _total):
        if sent >= nbytes:
            raise _Stop
    return progress


@pytest.mark.parametrize("push_dir, dirs, want", [
    ("~/pushed", ["/m1"], "~/pushed"), (None, ["/m1", "/m2"], "/m1"), (None, [], None)],
    ids=["push-dir", "first-model-dir", "none"])
def test_a_push_goes_to_the_push_dir_else_the_first_model_dir(push_dir, dirs, want):
    cfg = SimpleNamespace(cluster=ClusterCfg(push_dir=push_dir), model_dirs=dirs)
    assert push.push_folder(cfg) == (want and os.path.abspath(os.path.expanduser(want)))


def test_a_mac_with_no_push_folder_refuses_a_push(pushing):
    p = pushing
    push.Receiver(p.b.listener, None, 0)
    e = _stat(p, ["tiny.gguf"])
    assert (e.status, e.message) == (Status.E_REFUSED, (
        "beta: this Mac has no folder for pushed files: set cluster.push_dir or "
        "server.model_dirs there"))


def test_an_old_record_of_a_placed_shard_survives_the_sweep_so_the_push_resumes(
        pushing, monkeypatch):
    p = pushing
    names = [f"big-{i:05d}-of-00002.gguf" for i in (1, 2)]
    shards = [_gguf(p.src / n, i) for i, n in enumerate(names)]
    real = push.Receiver._place

    def stop_at_the_first(self, push_, i):
        if i == 0:
            raise OSError(push.errno.EIO, "Input/output error")
        return real(self, push_, i)

    monkeypatch.setattr(push.Receiver, "_place", stop_at_the_first)
    with pytest.raises(ClusterRemoteError):
        _send(p, shards[0])
    monkeypatch.setattr(push.Receiver, "_place", real)
    old = time.time() - push.PART_MAX_AGE_S - 60
    for n in (names[0] + push.PART, names[0] + push.RECORD):
        os.utime(p.folder / n, (old, old))
    _send(p, _gguf(p.src / "tiny.gguf", 3))
    assert sorted(os.listdir(p.folder)) == sorted(
        [names[1], names[0] + push.RECORD, "tiny.gguf"])
    got = _send(p, shards[0])
    assert got == {"have": False, "sent": os.path.getsize(shards[0]),
                   "resumed": os.path.getsize(shards[1]), "path": names[0]}
    assert sorted(os.listdir(p.folder)) == sorted([*names, "tiny.gguf"])
    for n, src in zip(names, shards):
        assert (p.folder / n).read_bytes() == Path(src).read_bytes()


def test_a_push_lands_in_the_push_folder_under_its_name(pushing, tmp_path):
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    before = sorted(os.listdir(tmp_path))
    got = _send(p, src)
    size = os.path.getsize(src)
    assert got == {"have": False, "sent": size, "resumed": 0, "path": "tiny.gguf"}
    assert sorted(os.listdir(p.folder)) == ["tiny.gguf"]
    assert (p.folder / "tiny.gguf").read_bytes() == Path(src).read_bytes()
    assert sorted(os.listdir(tmp_path)) == sorted([*before, "pushed"])
    # A LOAD of the file on this Mac finds the pushed copy.
    assert resolve_in([str(p.folder)])(gguf_identity(src), "tiny.gguf") == str(
        p.folder / "tiny.gguf")


def test_a_split_gguf_sends_every_shard(pushing):
    p = pushing
    names = [f"big-{i:05d}-of-00002.gguf" for i in (1, 2)]
    shards = [_gguf(p.src / n, i) for i, n in enumerate(names)]
    got = _send(p, shards[0])
    assert got["sent"] == sum(map(os.path.getsize, shards))
    assert sorted(os.listdir(p.folder)) == names
    for n, s in zip(names, shards):
        assert (p.folder / n).read_bytes() == Path(s).read_bytes()
    assert gguf_identity(str(p.folder / names[0])) == gguf_identity(shards[0])


@pytest.mark.parametrize("names, said", [
    (["../tiny.gguf"], "'../tiny.gguf' is not a file name; a push names a file, with no "
                       "folder"),
    (["sub/tiny.gguf"], "'sub/tiny.gguf' is not a file name; a push names a file, with no "
                        "folder"),
    ([".."], "'..' is not a file name; a push names a file, with no folder"),
    (["tiny\n.gguf"], "'tiny\\\\n.gguf' is not a file name; a push names a file, with no "
                      "folder"),
    (["tiny.bin"], "tiny.bin is not a GGUF; a push sends .gguf files only"),
    ([".gguf"], "'.gguf' is a hidden name; a push sends a GGUF whose name does not start "
                "with a dot"),
    (["out.gguf"], "out.gguf resolves outside the push folder"),
    (["big-00002-of-00002.gguf", "big-00001-of-00002.gguf"],
     "the files named (big-00002-of-00002.gguf, big-00001-of-00002.gguf) are not one "
     "GGUF's: its one file, or every shard of a split one in order"),
    (["big-00001-of-00002.gguf"],
     "the files named (big-00001-of-00002.gguf) are not one GGUF's: its one file, or every "
     "shard of a split one in order"),
    (["big-00002-of-00002.GGUF"],
     "the files named (big-00002-of-00002.GGUF) are not one GGUF's: its one file, or every "
     "shard of a split one in order"),
], ids=["parent", "folder", "dot-dot", "newline", "not-gguf", "bare-suffix", "link-outside",
        "out-of-order",
        "one-shard", "shard-in-another-case"])
def test_a_name_that_is_not_one_ggufs_file_in_the_folder_is_refused(pushing, tmp_path,
                                                                     names, said):
    p = pushing
    p.folder.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (p.folder / "out.gguf").symlink_to(elsewhere / "out.gguf")
    e = _stat(p, names)
    assert e.status == Status.E_REFUSED
    assert e.message == "beta: " + said.format(folder=tilde(str(p.folder)))
    assert os.listdir(p.folder) == ["out.gguf"] and os.listdir(elsewhere) == []
    assert sorted(os.listdir(tmp_path)) == sorted(["alpha", "beta", "pushed", "elsewhere"])


def test_a_push_short_of_disk_space_is_refused_with_both_numbers(pushing):
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    size, reserve = os.path.getsize(src), 20 << 30
    free = {"bytes": size + reserve - 1}
    push.Receiver(p.b.listener, str(p.folder), reserve, free=lambda _folder: free["bytes"])
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src)
    assert e.value.status == Status.E_NO_ROOM
    assert e.value.message == (
        f"beta: no room for tiny.gguf: it needs 20.0 GB, {size} bytes still to come and "
        f"20.0 GB kept free (cluster.push_reserve_gb), and the disk has 20.0 GB free")
    assert os.listdir(p.folder) == []
    free["bytes"] += 1
    assert _send(p, src)["sent"] == size


def test_a_push_resumes_from_the_verified_length_of_its_part_file(pushing):
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    data, size = Path(src).read_bytes(), os.path.getsize(src)
    with pytest.raises(_Stop):
        _send(p, src, on_progress=_stop_after(3 * CHUNK))
    part = p.folder / "tiny.gguf.push.part"
    record = json.loads((p.folder / "tiny.gguf.push.json").read_text())
    # Three chunks written, two of them synced and recorded with their
    # CRC-32s.
    assert part.read_bytes() == data[:3 * CHUNK]
    assert record == {"identity": gguf_identity(src), "block": CHUNK, "files": [
        {"name": "tiny.gguf", "size": size, "verified": 2 * CHUNK,
         "crcs": [push.zlib.crc32(data[k * CHUNK:(k + 1) * CHUNK]) for k in (0, 1)]}]}
    sent = []
    got = _send(p, src, on_progress=lambda n, total: sent.append((n, total)))
    assert (got["resumed"], got["sent"]) == (2 * CHUNK, size - 2 * CHUNK)
    assert sent[-1] == (size - 2 * CHUNK, size - 2 * CHUNK)
    assert sorted(os.listdir(p.folder)) == ["tiny.gguf"]
    assert (p.folder / "tiny.gguf").read_bytes() == data


@pytest.mark.parametrize("left", ["another-gguf", "no-record"])
def test_a_part_file_of_another_push_starts_over(pushing, left):
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    if left == "another-gguf":
        other = _gguf(p.src / "other" / "tiny.gguf", 2)
        with pytest.raises(_Stop):
            _send(p, other, on_progress=_stop_after(3 * CHUNK))
        assert json.loads((p.folder / "tiny.gguf.push.json").read_text())["identity"] == (
            gguf_identity(other))
    else:
        p.folder.mkdir()
        (p.folder / "tiny.gguf.push.part").write_bytes(Path(src).read_bytes()[:3 * CHUNK])
    got = _send(p, src)
    assert (got["resumed"], got["sent"]) == (0, os.path.getsize(src))
    assert sorted(os.listdir(p.folder)) == ["tiny.gguf"]
    assert (p.folder / "tiny.gguf").read_bytes() == Path(src).read_bytes()


@pytest.mark.parametrize("there", ["same-gguf", "other-gguf", "other-size", "appears"])
def test_a_push_never_overwrites_a_file(pushing, there):
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    size = os.path.getsize(src)
    dest = p.folder / "tiny.gguf"
    old = src if there == "same-gguf" else _gguf(p.src / "o" / "tiny.gguf", 2, rows=(
        512 if there == "other-size" else 1024))
    old_bytes = Path(old).read_bytes()
    progress = None
    if there == "appears":
        def progress(sent, total):
            if sent == total:            # before FILE_END
                dest.write_bytes(old_bytes)
    else:
        p.folder.mkdir()
        dest.write_bytes(old_bytes)
    mtime = dest.stat().st_mtime_ns if dest.exists() else None
    if there == "same-gguf":
        got = _send(p, src)
        assert got == {"have": True, "sent": 0, "resumed": 0, "path": "tiny.gguf",
                       "in": "push"}
        assert dest.stat().st_mtime_ns == mtime
        return
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src, on_progress=progress)
    assert e.value.status == Status.E_REFUSED
    assert e.value.message == "beta: " + {
        "other-gguf": "tiny.gguf on beta is another file of the same size; a push never "
                      "overwrites a file: remove or rename it there first",
        "other-size": f"tiny.gguf on beta is another file ({len(old_bytes)} bytes, {size} "
                      "bytes sent); a push never overwrites a file: remove or rename it "
                      "there first",
        "appears": "tiny.gguf appeared on beta during the push; a push never overwrites a "
                   "file, so the copy received stays in tiny.gguf.push.part"}[there]
    assert dest.read_bytes() == old_bytes
    if there == "appears":
        assert (p.folder / "tiny.gguf.push.part").read_bytes() == Path(src).read_bytes()
    else:
        assert os.listdir(p.folder) == ["tiny.gguf"]


def test_a_name_another_mac_is_pushing_is_busy_until_that_push_ends(pushing, make_node):
    p = pushing
    gamma = make_node("gamma")
    gamma.pair_to(p.b)
    src = _gguf(p.src / "tiny.gguf", 1)
    meta = {"identity": gguf_identity(src), "files": [
        {"name": "tiny.gguf", "size": os.path.getsize(src)}]}
    first, second = p.a.link_to(p.b), gamma.link_to(p.b)
    try:
        first.request(P.Op.FILE_STAT, meta=meta)
        with pytest.raises(ClusterRemoteError) as e:
            second.request(P.Op.FILE_STAT, meta=meta)
        assert (e.value.status, e.value.message) == (
            Status.E_BUSY, "beta: tiny.gguf is being received from alpha")
    finally:
        first.bye()
        second.bye()
        p.b.settle()
    assert _send(p, src)["sent"] == os.path.getsize(src)


def test_a_new_link_of_the_same_mac_takes_over_the_push_its_old_link_left(pushing):
    """A link whose sender lost power waits between two frames with no
    end in sight. The same Mac's next push of the name takes it over,
    hangs the old link up, and counts none of its bytes against the
    disk."""
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    data = Path(src).read_bytes()
    meta = {"identity": gguf_identity(src), "files": [{"name": "tiny.gguf",
                                                      "size": len(data)}]}
    old, new = p.a.link_to(p.b), p.a.link_to(p.b)
    try:
        old.request(P.Op.FILE_STAT, meta=meta)
        _send_chunks(old, 0, data[:2 * CHUNK])
        got = new.request(P.Op.FILE_STAT, meta=meta).meta
        assert got["offsets"] == [2 * CHUNK]
        assert p.rx._in_flight(None, os.stat(p.folder).st_dev, True) == len(data) - 2 * CHUNK
        with pytest.raises(ClusterLinkError):
            old.ping()
    finally:
        old.close("test")
        new.bye()
        p.b.settle()
    got = _send(p, src)
    assert (got["resumed"], got["sent"]) == (2 * CHUNK, len(data) - 2 * CHUNK)
    assert (p.folder / "tiny.gguf").read_bytes() == data


def test_a_link_silent_past_the_timeout_gives_its_push_up_to_any_mac(pushing, make_node):
    """A link whose sender lost power holds its push only until it has
    sent no FILE op for cluster.timeout_s: then a push of another GGUF to
    that disk no longer counts its bytes, and another Mac may push its
    name. Its link is hung up, and its part stays for a rerun. A check,
    or a push of other names to another disk, ends no link."""
    p = pushing
    gamma = make_node("gamma")
    gamma.pair_to(p.b)
    src = _gguf(p.src / "tiny.gguf", 1)
    data = Path(src).read_bytes()
    meta = {"identity": gguf_identity(src), "files": [{"name": "tiny.gguf",
                                                      "size": len(data)}]}
    dev = lambda: os.stat(p.folder).st_dev  # noqa: E731
    old = p.a.link_to(p.b)
    try:
        old.request(P.Op.FILE_STAT, meta=meta)
        _send_chunks(old, 0, data[:2 * CHUNK])
        left = len(data) - 2 * CHUNK
        assert p.rx._in_flight(None, dev(), True) == left
        late = p.rx.listener.timeouts.timeout_s + 1
        now = p.rx._clock
        p.rx._clock = lambda: now() + late
        # A check leaves its bytes out but ends nothing; a push of other
        # names to another disk does not end it either.
        assert p.rx._in_flight(None, dev(), True) == 0
        other = SimpleNamespace(name="probe")
        keys = ((str(p.folder), "other.gguf"),)
        p.rx._claim(other, keys, [SimpleNamespace(name="other.gguf")])
        p.rx._release(other, keys)
        assert p.rx._in_flight(None, dev() + 1, False) == 0
        old.ping()
        assert p.rx._in_flight(None, dev(), False) == 0
        with pytest.raises(ClusterLinkError):
            old.ping()
    finally:
        old.close("test")
        p.b.settle()
    old = p.a.link_to(p.b)
    p.rx._clock = now
    try:
        assert old.request(P.Op.FILE_STAT, meta=meta).meta["offsets"] == [2 * CHUNK]
        p.rx._clock = lambda: now() + late
        got = _send(SimpleNamespace(a=gamma, b=p.b), src)
        assert (got["resumed"], got["sent"]) == (2 * CHUNK, left)
        with pytest.raises(ClusterLinkError):
            old.ping()
    finally:
        old.close("test")
        p.b.settle()
    assert (p.folder / "tiny.gguf").read_bytes() == data


def test_a_push_inside_a_file_op_keeps_its_names_from_its_own_mac(pushing):
    """Only a link that waits between two FILE ops gives its names up."""
    p = pushing
    hung = []

    class Session:
        def __init__(self, name):
            self.name, self.peer = name, SimpleNamespace(node_id="n" * 64)
            self.conn = SimpleNamespace(hang_up=lambda: hung.append(name))

    old, new = Session("old"), Session("new")
    keys, files = (("f", "tiny.gguf"),), [push.FileSpec("tiny.gguf", 10)]
    p.rx._claim(old, keys, files)
    p.rx._inside[old] = 1
    with pytest.raises(push.PushError) as e:
        p.rx._claim(new, keys, files)
    assert (e.value.status, e.value.message) == (
        Status.E_BUSY, "tiny.gguf is being received from old")
    del p.rx._inside[old]
    p.rx._claim(new, keys, files)
    assert p.rx._busy == {keys[0]: new} and hung == ["old"]


def _send_chunks(link, i: int, data: bytes) -> None:
    arr = np.frombuffer(data, dtype=np.uint8)
    for at in range(0, len(data), CHUNK):
        chunk = arr[at:at + CHUNK]
        link.request(P.Op.FILE_DATA, meta={"file": i, "offset": at,
                                           "crc32": push.zlib.crc32(chunk)},
                     tensors=[P.Tensor.from_numpy(chunk, P.ROLE_FILE)])


def test_a_push_holds_the_name_of_every_file_it_names(pushing, monkeypatch, make_node):
    """A split GGUF in flight holds its second shard's name too, in any
    case, so no other Mac's link writes that shard's part, even past the
    name check. A push refused for one of its names holds none of them."""
    p = pushing
    gamma = make_node("gamma")
    gamma.pair_to(p.b)
    names = [f"big-{i:05d}-of-00002.gguf" for i in (1, 2)]
    shards = [_gguf(p.src / n, i) for i, n in enumerate(names)]
    data = [Path(s).read_bytes() for s in shards]
    other = _gguf(p.src / "other.gguf", 3)
    # The name check alone refuses a shard's name in another case; this
    # takes it out of the way.
    real_check = push.check_names
    monkeypatch.setattr(push, "check_names", lambda names_, folder: None)
    first, second = p.a.link_to(p.b), gamma.link_to(p.b)
    try:
        first.request(P.Op.FILE_STAT, meta={"identity": identity.shards_identity(shards),
                                            "files": [{"name": n, "size": len(d)}
                                                      for n, d in zip(names, data)]})
        for i, d in enumerate(data):
            _send_chunks(first, i, d)
        with pytest.raises(ClusterRemoteError) as e:
            second.request(P.Op.FILE_STAT, meta={"identity": "cd" * 32, "files": [
                {"name": "other.gguf", "size": os.path.getsize(other)},
                {"name": "BIG-00002-of-00002.gguf", "size": len(data[1])}]})
        assert (e.value.status, e.value.message) == (
            Status.E_BUSY, "beta: BIG-00002-of-00002.gguf is being received from alpha")
        monkeypatch.setattr(push, "check_names", real_check)
        third = gamma.link_to(p.b)
        try:
            assert push.send(third, other)["sent"] == os.path.getsize(other)
        finally:
            third.bye()
        first.request(P.Op.FILE_END, meta={"identity": identity.shards_identity(shards)})
    finally:
        first.bye()
        second.bye()
        p.b.settle()
    for n, d in zip(names, data):
        assert (p.folder / n).read_bytes() == d


@pytest.mark.parametrize("check", [False, True], ids=["push", "verify-only"])
def test_a_long_read_back_keeps_the_push_alive_by_the_bytes_read(pushing, monkeypatch, check):
    """A resume reads its part back before FILE_STAT answers. Each CONTINUE
    meanwhile carries the bytes read back so far, so the sender's stall
    clock, which counts a byte count above the last as progress, sees a
    read-back of any length move. Here each piece read waits for a frame
    that carries it."""
    p = pushing
    monkeypatch.setattr(push, "CONTINUE_EVERY_S", 0.05)
    src = _gguf(p.src / "tiny.gguf", 1)
    with pytest.raises(_Stop):
        _send(p, src, on_progress=_stop_after(5 * CHUNK))
    said, heard = [], threading.Condition()
    real = push.Receiver._read_back

    def on_continue(state, nbytes):
        with heard:
            said.append((state, nbytes))
            heard.notify_all()

    def read_back(dir_fd, part, verified, block, crcs, seen):
        done = [0]

        def counted(n):
            seen(n)
            done[0] += n
            with heard:
                assert heard.wait_for(lambda: (P.STATE_WRITING, done[0]) in said, 20)

        return real(dir_fd, part, verified, block, crcs, counted)

    monkeypatch.setattr(push.Receiver, "_read_back", staticmethod(read_back))
    meta = {"identity": identity.shards_identity([src]),
            "files": [{"name": "tiny.gguf", "size": os.path.getsize(src)}]}
    if check:
        meta["check"] = True
    link = p.a.link_to(p.b)
    try:
        got = link.request(P.Op.FILE_STAT, meta=meta, on_continue=on_continue).meta
    finally:
        link.bye()
        p.b.settle()
    assert got["offsets"] == [4 * CHUNK]
    counts = [n for _state, n in said]
    assert counts == sorted(counts)
    assert {k * CHUNK for k in (1, 2, 3, 4)} <= set(counts)


def test_a_damaged_chunk_closes_the_link_and_the_push_resumes(pushing):
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    data = Path(src).read_bytes()
    link = p.a.link_to(p.b)
    try:
        link.request(P.Op.FILE_STAT, meta={"identity": gguf_identity(src), "files": [
            {"name": "tiny.gguf", "size": len(data)}]})
        # Two chunks reach the disk and the record; the third is damaged.
        for at in (0, CHUNK, 2 * CHUNK):
            chunk = np.frombuffer(data[at:at + CHUNK], dtype=np.uint8)
            crc = push.zlib.crc32(chunk) ^ (at == 2 * CHUNK)
            meta = {"file": 0, "offset": at, "crc32": crc}
            if at < 2 * CHUNK:
                link.request(P.Op.FILE_DATA, meta=meta,
                             tensors=[P.Tensor.from_numpy(chunk, P.ROLE_FILE)])
                continue
            with pytest.raises(ClusterRemoteError) as e:
                link.request(P.Op.FILE_DATA, meta=meta,
                             tensors=[P.Tensor.from_numpy(chunk, P.ROLE_FILE)])
        assert (e.value.status, e.value.message) == (Status.E_PROTO, (
            f"beta: the chunk of tiny.gguf at byte {2 * CHUNK} arrived damaged: its CRC-32 "
            "does not match"))
        with pytest.raises(ClusterLinkError):
            link.ping()
    finally:
        link.bye()
        p.b.settle()
    got = _send(p, src)
    assert (got["resumed"], got["sent"]) == (2 * CHUNK, len(data) - 2 * CHUNK)
    assert (p.folder / "tiny.gguf").read_bytes() == data


def test_the_identity_check_at_the_end_keeps_the_push_alive(pushing, monkeypatch):
    p = pushing
    monkeypatch.setattr(push, "CONTINUE_EVERY_S", 0.05)
    src = _gguf(p.src / "tiny.gguf", 1)
    heard, real = threading.Event(), identity.shards_identity
    said = []

    def held(paths):
        if any(str(x).startswith("/dev/fd/") for x in paths):
            assert heard.wait(60)        # a CONTINUE reached the sender first
        return real(paths)

    def on_continue(state, nbytes):
        said.append((state, nbytes))
        heard.set()

    monkeypatch.setattr(identity, "shards_identity", held)
    got = _send(p, src, on_continue=on_continue)
    assert got["sent"] == os.path.getsize(src)
    assert said[0] == (P.STATE_WRITING, os.path.getsize(src) + 1)
    assert (p.folder / "tiny.gguf").read_bytes() == Path(src).read_bytes()


def test_checks_at_the_end_that_outlast_the_timeout_keep_the_push_alive(pushing,
                                                                        monkeypatch):
    """The checks of FILE_END on a large or slow model library can take
    longer than cluster.timeout_s; each CONTINUE counts one more, so the
    sender's stall clock sees them move."""
    import time

    from gmlx.cluster.link import Timeouts

    p = pushing
    monkeypatch.setattr(push, "CONTINUE_EVERY_S", 0.05)
    src = _gguf(p.src / "tiny.gguf", 1)
    real, timeout = identity.shards_identity, 0.4
    done = threading.Event()
    started: list[float | None] = [None]
    continues: list[tuple[str, int]] = []

    def slow(paths):
        if any(str(x).startswith("/dev/fd/") for x in paths):
            started[0] = time.monotonic()
            assert done.wait(60)
        return real(paths)

    def on_continue(state, nbytes):
        continues.append((state, nbytes))
        if started[0] is not None and len(continues) >= 3 and (
                time.monotonic() - started[0]) > timeout:
            done.set()

    monkeypatch.setattr(identity, "shards_identity", slow)
    link = p.a.link_to(p.b, timeouts=Timeouts(timeout_s=timeout))
    try:
        got = push.send(link, src, on_continue=on_continue)
    finally:
        done.set()
        link.bye()
        p.b.settle()
    assert len(continues) >= 3
    assert [n for _, n in continues] == sorted(n for _, n in continues)
    assert continues[-1][1] > continues[0][1]
    assert got["sent"] == os.path.getsize(src)
    assert (p.folder / "tiny.gguf").read_bytes() == Path(src).read_bytes()


def test_a_sender_that_hangs_up_during_the_checks_logs_no_traceback(pushing, monkeypatch,
                                                                     caplog):
    import time

    p = pushing
    monkeypatch.setattr(push, "CONTINUE_EVERY_S", 0.02)
    src = _gguf(p.src / "tiny.gguf", 1)
    real, gone, sends = identity.shards_identity, threading.Event(), [0]
    frame = push.protocol.continue_frame

    def counted(*a, **kw):
        sends[0] += 1
        return frame(*a, **kw)

    def held(paths):
        if any(str(x).startswith("/dev/fd/") for x in paths):
            assert gone.wait(20)
            # Until the CONTINUE frames stop: a send failed on the closed link.
            last, end = -1, time.monotonic() + 20
            while sends[0] != last and time.monotonic() < end:
                last = sends[0]
                time.sleep(0.2)
        return real(paths)

    def hang_up(_state, _nbytes):
        gone.set()
        raise KeyboardInterrupt

    monkeypatch.setattr(push.protocol, "continue_frame", counted)
    monkeypatch.setattr(identity, "shards_identity", held)
    link = p.a.link_to(p.b)
    with pytest.raises(KeyboardInterrupt):
        push.send(link, src, on_continue=hang_up)
    p.b.settle()
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    assert (p.folder / "tiny.gguf").read_bytes() == Path(src).read_bytes()


@pytest.mark.parametrize("peers, to, said", [
    (["beta"], None, "beta"),
    (["beta", "gamma"], "gamma", "gamma"),
    (["beta", "gamma"], None, "2 Macs are paired (beta, gamma); name one with --to"),
    ([], None, "no Mac is paired; run `gmlx cluster pair` first"),
    (["beta"], "delta", "no paired Mac named 'delta' (paired: beta)"),
], ids=["only-one", "named", "two-unnamed", "none", "unknown"])
def test_a_push_goes_to_the_mac_named_or_the_only_one(peers, to, said):
    recs = [pairing.PeerRecord(node_id=f"n{i}", name=n, key="00") for i, n in enumerate(peers)]
    try:
        got = cli.push_peer(recs, to).name
    except ValueError as e:
        got = str(e)
    assert got == said


def test_the_push_command_sends_says_where_and_verifies(pushing, monkeypatch, tmp_path,
                                                       capsys):
    p = pushing
    monkeypatch.setattr(pairing, "default_home", lambda: p.a.home.path)
    monkeypatch.setattr(identity, "default_name", lambda: "alpha")
    cfg = tmp_path / "gmlx.yaml"
    cfg.write_text(json.dumps({"cluster": {"name": "alpha"}}))
    src = _gguf(p.src / "tiny.gguf", 1)
    args = ["push", src, "--config", str(cfg)]
    assert cli.cmd_cluster([*args, "--verify-only"]) == 1
    p.b.settle()
    assert capsys.readouterr().out == "beta does not hold tiny.gguf\n"
    assert not p.folder.exists()
    assert cli.cmd_cluster(args) == 0
    p.b.settle()
    assert capsys.readouterr().out == (
        f"sent tiny.gguf to beta: {push.size_text(os.path.getsize(src))}; it is in the push "
        "folder of beta\n")
    assert cli.cmd_cluster([*args, "--to", "beta", "--verify-only"]) == 0
    p.b.settle()
    assert capsys.readouterr().out == (
        "beta holds tiny.gguf already, in its push folder; nothing was sent\n")
    # A copy in another of beta's model folders: said so, with no folder named.
    m2 = tmp_path / "m2"
    push.Receiver(p.b.listener, str(p.folder), 0, model_dirs=[str(p.folder), str(m2)])
    held = _gguf(p.src / "held.gguf", 3)
    _gguf(m2 / "held.gguf", 3)
    assert cli.cmd_cluster(["push", held, "--config", str(cfg)]) == 0
    p.b.settle()
    assert capsys.readouterr().out == (
        "beta holds held.gguf already, in another of its model folders; nothing was sent\n")
    assert not (p.folder / "held.gguf").exists()


# What a push may not change, and what it keeps through a failure.

@pytest.mark.parametrize("there", ["same-gguf", "other-gguf", "appears"])
def test_a_pushed_name_never_changes_what_a_configured_name_loads(pushing, tmp_path, there):
    """The push folder is the first of the model_dirs, and a later one
    holds big.gguf: a configured bare path finds that one, and a push of
    big.gguf never changes it."""
    from gmlx.config import resolve_path

    p = pushing
    m2 = tmp_path / "m2"
    dirs = [str(p.folder), str(m2)]
    push.Receiver(p.b.listener, str(p.folder), 0, model_dirs=dirs)
    src = _gguf(p.src / "big.gguf", 1)
    held = m2 / "big.gguf"
    old = Path(src).read_bytes() if there == "same-gguf" else Path(
        _gguf(p.src / "o" / "big.gguf", 2)).read_bytes()
    progress = None
    if there == "appears":
        def progress(sent, total):
            if sent == total:            # before FILE_END
                held.write_bytes(old)
        m2.mkdir()
    else:
        _gguf(held, 1 if there == "same-gguf" else 2)
    if there == "same-gguf":
        # The name alone: a FILE_STAT names no folder of the receiver.
        assert _send(p, src) == {"have": True, "sent": 0, "resumed": 0,
                                 "path": "big.gguf", "in": "models"}
        assert not p.folder.exists()
    else:
        with pytest.raises(ClusterRemoteError) as e:
            _send(p, src, on_progress=progress)
        assert e.value.status == Status.E_REFUSED
        assert e.value.message == "beta: " + {
            "other-gguf": "big.gguf on beta is another file in one of its model_dirs, which a "
                          "bare path loads; a push never changes what a bare path loads: "
                          "remove or rename it there first",
            "appears": "big.gguf appeared in one of its model_dirs on beta during the push; a "
                       "push never changes what a bare path loads, so the copy received stays "
                       "in big.gguf.push.part"}[there]
        want = ["big.gguf.push.json", "big.gguf.push.part"] if there == "appears" else None
        assert (sorted(os.listdir(p.folder)) if p.folder.exists() else None) == want
    assert held.read_bytes() == old
    assert resolve_path("big.gguf", dirs) == str(held)


@pytest.mark.parametrize("held", ["push-dir-outside", "earlier-dir"])
def test_a_push_that_changes_what_no_bare_path_loads_is_taken(pushing, tmp_path, held):
    """Another GGUF named big.gguf in a model folder: a push of big.gguf
    lands when a bare path big.gguf goes on loading that file, as with
    a push folder outside model_dirs, or a model folder listed before
    the push folder."""
    from gmlx.config import resolve_path

    p = pushing
    m1 = tmp_path / "m1"
    there = _gguf(m1 / "big.gguf", 2)
    dirs = [str(m1)] + ([str(p.folder)] if held == "earlier-dir" else [])
    push.Receiver(p.b.listener, str(p.folder), 0, model_dirs=dirs)
    src = _gguf(p.src / "big.gguf", 1)
    assert _send(p, src)["sent"] == os.path.getsize(src)
    assert (p.folder / "big.gguf").read_bytes() == Path(src).read_bytes()
    assert resolve_path("big.gguf", dirs) == there


def test_a_push_never_changes_a_bare_path_the_working_folder_answers(pushing, tmp_path,
                                                                     monkeypatch):
    """A bare path no model folder holds is found in the folder the
    server runs in; a push into the first model folder would take its
    place, so it is refused."""
    from gmlx.config import resolve_path

    p = pushing
    cwd = tmp_path / "cwd"
    there = _gguf(cwd / "big.gguf", 2)
    monkeypatch.chdir(cwd)
    dirs = [str(p.folder)]
    push.Receiver(p.b.listener, str(p.folder), 0, model_dirs=dirs)
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, _gguf(p.src / "big.gguf", 1))
    assert (e.value.status, e.value.message) == (Status.E_REFUSED, (
        "beta: big.gguf on beta is another file in the folder its server runs in, which a "
        "bare path loads; a push never changes what a bare path loads: remove or rename it "
        "there first"))
    assert resolve_path("big.gguf", dirs) == str(there)
    assert not p.folder.exists()


def _discovering(p, tmp_path, files: dict):
    """beta's config, which discovers the models of the push folder and
    then of m2, as its server holds it: ``files`` ({path: seed}) in place
    and the models its scan found merged in."""
    from gmlx.config import DiscoverSpec, ServerCfg
    from gmlx.load import discovery

    for path, seed in files.items():
        _gguf(path, seed)
    p.folder.mkdir(exist_ok=True)
    (tmp_path / "m2").mkdir(exist_ok=True)
    cfg = ServerCfg(model_dirs=[str(p.folder), str(tmp_path / "m2")],
                    discover=[DiscoverSpec()])
    discovery.merge_discovered(cfg)
    return cfg


def test_a_push_never_gives_a_discovered_model_id_to_the_pushed_file(pushing, tmp_path):
    """The discover scan reads the push folder first. A pushed
    Foo-Q4_K_M.gguf would take the id foo-q4, which loads the split
    Foo-Q4_K_M of a later model folder now: the push is refused with that
    id and file, and the copy received stays in its part."""
    p = pushing
    m2 = tmp_path / "m2"
    first = m2 / "Foo-Q4_K_M-00001-of-00002.gguf"
    cfg = _discovering(p, tmp_path, {first: 1, m2 / "Foo-Q4_K_M-00002-of-00002.gguf": 2})
    assert os.path.realpath(cfg.models["foo-q4"].path) == os.path.realpath(first)
    push.Receiver(p.b.listener, str(p.folder), 0, model_dirs=cfg.model_dirs, config=cfg)
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, _gguf(p.src / "Foo-Q4_K_M.gguf", 9))
    assert (e.value.status, e.value.message) == (Status.E_REFUSED, (
        "beta: Foo-Q4_K_M.gguf would take the model id foo-q4 on beta, which loads "
        f"{tilde(os.path.realpath(first))} now, at the next reload or restart; a push never "
        "makes a model id load another file, so the copy received stays in "
        "Foo-Q4_K_M.gguf.push.part"))
    assert sorted(os.listdir(p.folder)) == ["Foo-Q4_K_M.gguf.push.json",
                                            "Foo-Q4_K_M.gguf.push.part"]


@pytest.mark.parametrize("case", ["second quant", "no config"])
def test_a_push_that_only_renames_discovered_ids_is_taken(pushing, tmp_path, case):
    """A second quant beside a discovered first renames the first's id
    from foo-q4 to foo-q4-k-m, as copying it by hand does, and takes no
    id: the push lands. A receiver given no config checks no id."""
    p = pushing
    m2 = tmp_path / "m2"
    if case == "second quant":
        cfg = _discovering(p, tmp_path, {p.folder / "Foo-Q4_K_M.gguf": 1})
        name = "Foo-Q4_K_S.gguf"
    else:
        cfg = _discovering(p, tmp_path, {m2 / "Foo-Q4_K_M-00001-of-00002.gguf": 1,
                                         m2 / "Foo-Q4_K_M-00002-of-00002.gguf": 2})
        name = "Foo-Q4_K_M.gguf"
    assert "foo-q4" in cfg.models
    push.Receiver(p.b.listener, str(p.folder), 0, model_dirs=cfg.model_dirs,
                  **({"config": cfg} if case == "second quant" else {}))
    src = _gguf(p.src / name, 9)
    assert _send(p, src)["sent"] == os.path.getsize(src)
    assert (p.folder / name).read_bytes() == Path(src).read_bytes()


def _headed(path, arch: str, kv=None, *, seed: int = 0, tensors=None, gtype=None) -> str:
    """A GGUF of ``arch`` with the keys ``kv`` and ``tensors`` (one of
    random values from ``seed`` when None)."""
    import gguf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(path), arch)
    if gtype:
        w.add_type(gtype)
    for k, v in (kv or {}).items():
        (w.add_uint32 if isinstance(v, int) else w.add_string)(k, v)
    if tensors is None:
        tensors = {"token_embd.weight":
                   np.random.default_rng(seed).standard_normal((64, 4)).astype(np.float32)}
    for name, arr in tensors.items():
        w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


def _muse(path, seed: int = 0) -> str:
    return _headed(path, "muse-glimmer", {"muse-glimmer.embedding_length": 6656}, seed=seed)


def _dflash(path, seed: int) -> str:
    return _headed(path, "dflash", {"dflash.embedding_length": 6656}, seed=seed)


def _served_by(p, dirs, **kw):
    """beta's config, discovering ``dirs`` as its server holds it, with a
    receiver that reads it."""
    from gmlx.config import DiscoverSpec, ServerCfg
    from gmlx.load import discovery

    p.folder.mkdir(exist_ok=True)
    cfg = ServerCfg(model_dirs=[str(d) for d in dirs], discover=[DiscoverSpec()])
    discovery.merge_discovered(cfg)
    push.Receiver(p.b.listener, str(p.folder), 0, model_dirs=cfg.model_dirs,
                  config=kw.get("config", cfg))
    return cfg


_STAYS = "a push never makes a model id load another file, so the copy received stays in "


@pytest.mark.parametrize("part", ["mmproj", "drafter"])
def test_a_push_never_changes_a_file_a_discovered_model_id_pairs_with(pushing, tmp_path, part,
                                                                      capsys):
    """foo-q4 pairs with the mmproj, or the drafter, beside it. A second
    one pushed, whose name sorts first, would pair in its place: the push
    is refused with the id and the file it pairs with now, and the scans
    that tell print nothing."""
    p = pushing
    if part == "mmproj":
        _gguf(p.folder / "Foo-Q4_K_M.gguf", 1)
        there = _gguf(p.folder / "mmproj-F16.gguf", 2)
        src, mid = _gguf(p.src / "mmproj-BF16.gguf", 3), "foo-q4"
    else:
        _muse(p.folder / "Muse-Glimmer-30B-Q4_K_M.gguf")
        there = _dflash(p.folder / "dflash-Muse-Glimmer-30B-Q8_0.gguf", 2)
        src, mid = _dflash(p.src / "dflash-Muse-Glimmer-30B-BF16.gguf", 3), "muse-glimmer-30b-q4"
    cfg = _served_by(p, [p.folder])
    m = cfg.models[mid]
    assert os.path.realpath(m.mmproj if part == "mmproj" else m.draft_gguf) == \
        os.path.realpath(there)
    capsys.readouterr()
    name = os.path.basename(src)
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src)
    assert (e.value.status, e.value.message) == (Status.E_REFUSED, (
        f"beta: {name} would change the {part} of the model id {mid} on beta, which is "
        f"{tilde(os.path.realpath(there))} now, at the next reload or restart; {_STAYS}"
        f"{name}.push.part"))
    assert "[discover]" not in capsys.readouterr().err


@pytest.mark.parametrize("part", ["mmproj", "drafter"])
def test_a_push_that_gives_a_model_id_its_first_mmproj_or_drafter_is_taken(pushing, part):
    """foo-q4 has no mmproj, or no drafter, yet. One pushed after the model
    swaps nothing: the push lands, and the next scan pairs the id with
    it."""
    from gmlx.config import DiscoverSpec, ServerCfg
    from gmlx.load import discovery

    p = pushing
    if part == "mmproj":
        _gguf(p.folder / "Foo-Q4_K_M.gguf", 1)
        src, mid = _gguf(p.src / "mmproj-F16.gguf", 3), "foo-q4"
    else:
        _muse(p.folder / "Muse-Glimmer-30B-Q4_K_M.gguf")
        src, mid = _dflash(p.src / "dflash-Muse-Glimmer-30B-Q8_0.gguf", 3), "muse-glimmer-30b-q4"

    def paired(cfg):
        m = cfg.models[mid]
        return m.mmproj if part == "mmproj" else m.draft_gguf

    assert paired(_served_by(p, [p.folder])) is None
    assert _send(p, src)["sent"] == os.path.getsize(src)
    landed = p.folder / os.path.basename(src)
    assert landed.read_bytes() == Path(src).read_bytes()
    cfg = ServerCfg(model_dirs=[str(p.folder)], discover=[DiscoverSpec()])
    discovery.merge_discovered(cfg)
    assert os.path.realpath(paired(cfg)) == os.path.realpath(landed)


def test_the_scans_of_a_push_that_is_taken_print_nothing(pushing, capsys):
    """A model pushed beside a model and its drafter takes no id, and the
    scans that tell, which pair the drafter again, print nothing."""
    p = pushing
    _muse(p.folder / "Muse-Glimmer-30B-Q4_K_M.gguf")
    _dflash(p.folder / "dflash-Muse-Glimmer-30B-Q8_0.gguf", 2)
    _served_by(p, [p.folder])
    assert "[discover] faster replies paired" in capsys.readouterr().err
    src = _gguf(p.src / "Bar-Q8_0.gguf", 9)
    assert _send(p, src)["sent"] == os.path.getsize(src)
    assert "[discover]" not in capsys.readouterr().err


def test_a_pushed_gguf_whose_header_does_not_classify_is_refused(pushing):
    """A pushed GGUF whose header holds a value of the wrong type: the
    scan with it in place refuses it, naming the error and how to resume,
    and the copy received stays in its part."""
    p = pushing
    _gguf(p.folder / "Foo-Q4_K_M.gguf", 1)
    _served_by(p, [p.folder])
    src = _headed(p.src / "Bad-Q4_K_M.gguf", "llama", {"llama.nextn_predict_layers": "x"}, seed=9)
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src)
    assert e.value.status == Status.E_REFUSED
    assert e.value.message.startswith(
        "beta: the discover scan on beta with Bad-Q4_K_M.gguf in place failed (ValueError: "
        "Bad-Q4_K_M.gguf: its header does not classify: ")
    assert e.value.message.endswith(
        "): fix or remove what fails and send Bad-Q4_K_M.gguf again, which resumes the copy "
        "kept in Bad-Q4_K_M.gguf.push.part")
    assert sorted(os.listdir(p.folder)) == [
        "Bad-Q4_K_M.gguf.push.json", "Bad-Q4_K_M.gguf.push.part", "Foo-Q4_K_M.gguf"]


def test_a_pushed_header_the_memory_free_cannot_hold_is_refused(pushing, tmp_path, monkeypatch):
    """foo-q4 loads m2's split Foo-Q4_K_M. A pushed Foo-Q4_K_M.gguf whose
    string arrays need more memory than is free: the scan with it in
    place cannot tell which id it gives, so the push is refused naming
    what its header needs, never taken as a file that gives no id."""
    import gguf

    from gmlx.load import headerscan

    p = pushing
    m2 = tmp_path / "m2"
    _gguf(m2 / "Foo-Q4_K_M-00001-of-00002.gguf", 1)
    _gguf(m2 / "Foo-Q4_K_M-00002-of-00002.gguf", 2)
    _served_by(p, [p.folder, m2])
    src = p.src / "Foo-Q4_K_M.gguf"
    src.parent.mkdir(parents=True)
    w = gguf.GGUFWriter(str(src), "llama")
    for i in range(4):
        w.add_array(f"tokenizer.extra.{i}", ["y" * 300] * 2048)
    w.add_tensor("blk.0.attn_q.weight", np.zeros((16, 4), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    monkeypatch.setattr(headerscan, "_UNPRICED", 1 << 20)
    monkeypatch.setattr(headerscan, "_free_memory", lambda: headerscan._RESERVE + (1 << 20))
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src)
    assert e.value.status == Status.E_REFUSED
    assert e.value.message.startswith(
        "beta: the discover scan on beta with Foo-Q4_K_M.gguf in place failed (ValueError: "
        "Foo-Q4_K_M.gguf: its header cannot be read: the header needs at least ")
    assert " of memory for its keys, values and tensor entries, 1.0 MiB that any scan may " \
        "hold and " in e.value.message


def _ds4(path, seed: int = 0) -> str:
    return _headed(path, "deepseek4", {"deepseek4.embedding_length": 4096,
                                       "deepseek4.nextn_predict_layers": 1}, seed=seed)


def _dspark(path, seed: int) -> str:
    return _headed(path, "deepseek4-dspark", {"deepseek4-dspark.embedding_length": 4096},
                   seed=seed)


@pytest.mark.parametrize("part", ["drafter", "speech companion"])
def test_a_push_never_changes_a_file_the_load_of_a_model_id_finds(pushing, part):
    """DeepSeek V4's load takes the DSpark companion in MTP/, which the
    scan names as its drafter; Granite Switch's load takes the speech
    companion beside it. A second one pushed beside the model would be taken in its
    place: the push is refused with the file the load takes now."""
    p = pushing
    if part == "drafter":
        target = _ds4(p.folder / "DeepSeek-V4-Flash-Q4_K_M.gguf")
        there = _dspark(p.folder / "MTP" / "DeepSeek-V4-Flash-DSpark-Q8_0.gguf", 1)
        src = _dspark(p.src / "DeepSeek-V4-Flash-DSpark-BF16.gguf", 2)
    else:
        target = _headed(p.folder / "Granite-Switch-Q4_K_M.gguf", "graniteswitch",
                         {"graniteswitch.embedding_length": 64})
        there = _headed(p.folder / "granite-speech-ctc-Q8_0.gguf", "granite-speech5-ctc", seed=1)
        src = _headed(p.src / "granite-speech-ctc-BF16.gguf", "granite-speech5-ctc", seed=2)
    cfg = _served_by(p, [p.folder])
    [mid] = [k for k, m in cfg.models.items()
             if os.path.realpath(m.path) == os.path.realpath(target)]
    draft = cfg.models[mid].draft_gguf
    assert (os.path.realpath(draft) if draft else None) == \
        (os.path.realpath(there) if part == "drafter" else None)
    name = os.path.basename(src)
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src)
    assert (e.value.status, e.value.message) == (Status.E_REFUSED, (
        f"beta: {name} would change the {part} of the model id {mid} on beta, which is "
        f"{tilde(os.path.realpath(there))} now, at the next reload or restart; {_STAYS}"
        f"{name}.push.part"))


@pytest.mark.parametrize("discover", [True, False], ids=["discovering", "no discover"])
@pytest.mark.parametrize("part", ["drafter", "speech companion"])
def test_a_push_never_changes_a_file_the_load_of_a_named_model_finds(pushing, part, discover):
    """DeepSeek V4 named in the config to draft, with no drafter named, and
    Granite Switch named in the config: their loads take the companions
    beside them as a discovered model's do, on a server that discovers
    and on one that does not. A second one pushed beside the model would
    be taken in its place: the push is refused with the file the load
    takes now."""
    from gmlx.config import DiscoverSpec, ModelCfg, ServerCfg
    from gmlx.load import discovery

    p = pushing
    p.folder.mkdir()
    if part == "drafter":
        mid, target = "ds4", _ds4(p.folder / "DeepSeek-V4-Flash-Q4_K_M.gguf")
        there = _dspark(p.folder / "MTP" / "DeepSeek-V4-Flash-DSpark-Q8_0.gguf", 1)
        src = _dspark(p.src / "DeepSeek-V4-Flash-DSpark-BF16.gguf", 2)
        named = ModelCfg(id=mid, path=target, speculative=True)
    else:
        mid = "granite"
        target = _headed(p.folder / "Granite-Switch-Q4_K_M.gguf", "graniteswitch",
                         {"graniteswitch.embedding_length": 64})
        there = _headed(p.folder / "granite-speech-ctc-Q8_0.gguf", "granite-speech5-ctc", seed=1)
        src = _headed(p.src / "granite-speech-ctc-BF16.gguf", "granite-speech5-ctc", seed=2)
        named = ModelCfg(id=mid, path=target)
    cfg = ServerCfg(model_dirs=[str(p.folder)], models={mid: named},
                    discover=[DiscoverSpec()] if discover else [])
    with discovery.quiet():
        discovery.merge_discovered(cfg)
    push.Receiver(p.b.listener, str(p.folder), 0, model_dirs=cfg.model_dirs, config=cfg)
    name = os.path.basename(src)
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src)
    assert (e.value.status, e.value.message) == (Status.E_REFUSED, (
        f"beta: {name} would change the {part} of the model id {mid} on beta, which is "
        f"{tilde(os.path.realpath(there))} now, at the next reload or restart; {_STAYS}"
        f"{name}.push.part"))
    assert not (p.folder / name).exists()


def _beside(p, part):
    """``(model, file its load takes beside it now, file pushed, named
    options)`` in beta's model folder for ``part``: a DeepSeek V4 drafter
    in MTP/, a Granite Switch speech companion, or "nothing", a model
    pushed beside Granite Switch that changes no load."""
    if part == "drafter":
        target = _ds4(p.folder / "DeepSeek-V4-Flash-Q4_K_M.gguf")
        there = _dspark(p.folder / "MTP" / "DeepSeek-V4-Flash-DSpark-Q8_0.gguf", 1)
        src = _dspark(p.src / "DeepSeek-V4-Flash-DSpark-BF16.gguf", 2)
        return target, there, src, {"speculative": True}
    target = _headed(p.folder / "Granite-Switch-Q4_K_M.gguf", "graniteswitch",
                     {"graniteswitch.embedding_length": 64})
    there = _headed(p.folder / "granite-speech-ctc-Q8_0.gguf", "granite-speech5-ctc", seed=1)
    src = (_gguf(p.src / "Bar-Q8_0.gguf", 3) if part == "nothing" else
           _headed(p.src / "granite-speech-ctc-BF16.gguf", "granite-speech5-ctc", seed=2))
    return target, there, src, {}


def _push_beside(p, cfg, part, target, there, src) -> None:
    """Push ``src`` to beta serving ``cfg``, into its push folder: refused
    with ``there``, the file the load of the model at ``target`` takes
    now, or taken for ``part`` "nothing"."""
    from gmlx.load import discovery

    with discovery.quiet():
        discovery.merge_discovered(cfg)
    [mid] = [k for k, m in cfg.models.items()
             if os.path.realpath(m.path) == os.path.realpath(target)]
    push.Receiver(p.b.listener, push.push_folder(cfg), 0, model_dirs=cfg.model_dirs,
                  config=cfg)
    name = os.path.basename(src)
    if part == "nothing":
        assert _send(p, src)["sent"] == os.path.getsize(src)
        assert (p.folder / name).read_bytes() == Path(src).read_bytes()
        return
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src)
    assert (e.value.status, e.value.message) == (Status.E_REFUSED, (
        f"beta: {name} would change the {part} of the model id {mid} on beta, which is "
        f"{tilde(os.path.realpath(there))} now, at the next reload or restart; {_STAYS}"
        f"{name}.push.part"))
    assert not (p.folder / name).exists()


@pytest.mark.parametrize("named", [False, True], ids=["discovered", "named"])
@pytest.mark.parametrize("part", ["drafter", "speech companion", "nothing"])
def test_a_push_into_a_model_folder_reached_through_a_link_is_checked_the_same(
        pushing, tmp_path, part, named):
    """model_dirs names the model folder through a link, as a folder on
    another volume or /tmp on macOS is named, and the push folder is that
    folder by the same spelling. A second drafter or speech companion
    pushed beside a discovered or a named model is refused, as when the
    folder is named by its real path; a push that changes no load is
    taken."""
    from gmlx.config import DiscoverSpec, ModelCfg, ServerCfg

    p = pushing
    p.folder.mkdir()
    link = tmp_path / "models"
    os.symlink(p.folder, link)
    target, there, src, kw = _beside(p, part)
    cfg = ServerCfg(model_dirs=[str(link)],
                    models={"m": ModelCfg(id="m", path=str(link / os.path.basename(target)),
                                          **kw)} if named else {},
                    discover=[] if named else [DiscoverSpec()])
    assert push.push_folder(cfg) == str(link)
    _push_beside(p, cfg, part, target, there, src)


@pytest.mark.parametrize("named", [False, True], ids=["discovered", "named"])
@pytest.mark.parametrize("part", ["drafter", "speech companion", "nothing"])
def test_a_push_into_a_model_folder_named_in_another_case_is_checked_the_same(
        pushing, tmp_path, part, named):
    """model_dirs names the model folder pushed, and cluster.push_dir
    PUSHED, one folder on a volume that ignores case. A second drafter or
    speech companion pushed beside a discovered or a named model is
    refused, as when both name it alike; a push that changes no load is
    taken."""
    from gmlx.config import DiscoverSpec, ModelCfg, ServerCfg

    p = pushing
    p.folder.mkdir()
    upper = tmp_path / "PUSHED"
    if not upper.is_dir():
        pytest.skip("a volume that tells case apart")
    target, there, src, kw = _beside(p, part)
    cfg = ServerCfg(model_dirs=[str(p.folder)],
                    models={"m": ModelCfg(id="m", path=target, **kw)} if named else {},
                    discover=[] if named else [DiscoverSpec()],
                    cluster=ClusterCfg(push_dir=str(upper)))
    assert push.push_folder(cfg) == str(upper)
    _push_beside(p, cfg, part, target, there, src)


def _ds4_headless(path, seed: int = 0) -> str:
    """A DeepSeek V4 GGUF with no NextN head: its load drafts only with a
    companion drafter."""
    return _headed(path, "deepseek4", {"deepseek4.embedding_length": 4096}, seed=seed)


def _mtp_reach(p, tmp_path, reach):
    """``(folder model_dirs names, folder a push writes in)``: beta's model
    folder, with an MTP/ in it, named through a link for both, or named
    in another case for the push."""
    (p.folder / "MTP").mkdir(parents=True)
    if reach == "link":
        link = tmp_path / "models"
        os.symlink(p.folder, link)
        return link, link
    upper = tmp_path / "PUSHED"
    if not upper.is_dir():
        pytest.skip("a volume that tells case apart")
    return p.folder, upper


@pytest.mark.parametrize("pushed", ["drafter", "model"])
@pytest.mark.parametrize("reach", ["link", "case"])
def test_a_file_listed_as_pushed_pairs_a_model_with_its_drafter_in_mtp(
        pushing, tmp_path, reach, pushed):
    """A DeepSeek V4 model with no head drafts with the DSpark companion
    its load finds in MTP/. With the drafter, or the model, listed where
    a push places it, in the model folder reached through a link or
    named in another case, the scan lists the model and pairs it with
    the drafter, read from the file the push writes, and meets no
    error."""
    from gmlx.config import DiscoverSpec, ServerCfg
    from gmlx.load import discovery

    p = pushing
    named, into = _mtp_reach(p, tmp_path, reach)
    model = "DeepSeek-V4-Flash-Q4_K_M.gguf"
    drafter = os.path.join("MTP", "DeepSeek-V4-Flash-DSpark-Q8_0.gguf")
    if pushed == "drafter":
        _ds4_headless(p.folder / model)
        extra = {os.path.realpath(into / drafter): _dspark(p.src / "d.gguf", 1)}
    else:
        _dspark(p.folder / drafter, 1)
        extra = {os.path.realpath(into / model): _ds4_headless(p.src / "m.gguf")}
    cfg = ServerCfg(model_dirs=[str(named)], discover=[DiscoverSpec()])
    with discovery.recording() as met, discovery.quiet(), discovery.as_if(extra):
        found = discovery.discovered_models(cfg, extra=extra, raises=True)
    assert met == []
    assert [(m.path, m.draft_gguf, m.speculative) for m in found] == [
        (str(named / model), str(named / drafter), True)]


@pytest.mark.parametrize("reach", ["link", "case"])
def test_a_drafter_pushed_into_mtp_for_a_model_with_none_is_taken(pushing, tmp_path, reach):
    """A DeepSeek V4 model with no head, in a model folder reached through
    a link or named in another case, loads with no drafter now. Its
    DSpark companion pushed into MTP/ beside it changes no file its load
    opens now: the push is taken, and the model drafts with it."""
    from gmlx.config import DiscoverSpec, ServerCfg
    from gmlx.load import discovery

    p = pushing
    named, into = _mtp_reach(p, tmp_path, reach)
    _ds4_headless(p.folder / "DeepSeek-V4-Flash-Q4_K_M.gguf")
    src = _dspark(p.src / "DeepSeek-V4-Flash-DSpark-Q8_0.gguf", 1)
    cfg = ServerCfg(model_dirs=[str(named)], discover=[DiscoverSpec()],
                    cluster=ClusterCfg(push_dir=str(into / "MTP")))
    with discovery.quiet():
        discovery.merge_discovered(cfg)
    assert [m.draft_gguf for m in cfg.models.values()] == [None]
    push.Receiver(p.b.listener, push.push_folder(cfg), 0, model_dirs=cfg.model_dirs,
                  config=cfg)
    assert _send(p, src)["sent"] == os.path.getsize(src)
    again = ServerCfg(model_dirs=[str(named)], discover=[DiscoverSpec()])
    with discovery.quiet():
        found = discovery.discovered_models(again)
    assert [m.draft_gguf for m in found] == [str(named / "MTP" / os.path.basename(src))]


def test_a_push_beside_the_embeddings_model_reached_through_a_link_keeps_its_projector(
        pushing, tmp_path):
    """The embeddings model is named through a link to its folder, the
    push folder by the same spelling, and pairs with the projector beside
    it. A second one pushed there, whose name sorts first, would pair in
    its place: the push is refused, as when the folder is named by its
    real path."""
    from gmlx.config import ServerCfg

    p = pushing
    p.folder.mkdir()
    link = tmp_path / "models"
    os.symlink(p.folder, link)
    _headed(p.folder / "embed.gguf", "gemma-embedding2", {"gemma-embedding2.embedding_length": 64})
    kv = {"general.type": "mmproj", "clip.has_vision_encoder": 1,
          "clip.vision.projector_type": "gemma4v", "clip.vision.projection_dim": 64}
    there = _headed(p.folder / "mmproj-b.gguf", "clip", kv, seed=1)
    src = _headed(p.src / "mmproj-a.gguf", "clip", kv, seed=2)
    cfg = ServerCfg(model_dirs=[str(link)], embeddings=str(link / "embed.gguf"))
    push.Receiver(p.b.listener, push.push_folder(cfg), 0, model_dirs=cfg.model_dirs,
                  config=cfg)
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src)
    assert (e.value.status, e.value.message) == (Status.E_REFUSED, (
        f"beta: mmproj-a.gguf would change the mmproj of the embeddings model on beta, which "
        f"is {tilde(os.path.realpath(there))} now, at the next reload or restart; {_STAYS}"
        "mmproj-a.gguf.push.part"))
    assert not (p.folder / "mmproj-a.gguf").exists()


# What each state names: from its model folder, or a model folder whole.
_UNREAD = {"a model folder it cannot read": (None, "Permission denied"),
           "a subfolder it cannot read": ("m2/sub", "Permission denied"),
           "a file it cannot read": ("m2/Bar-Q8_0.gguf", "Permission denied"),
           "a link to nothing": ("m2/Gone-Q8_0.gguf", "No such file or directory"),
           "a model folder gone": (None, "No such file or directory"),
           "a model folder the system keeps": (None, "Operation not permitted")}


@pytest.mark.parametrize("state", list(_UNREAD))
def test_a_scan_that_cannot_read_a_folder_or_a_file_refuses_the_push_until_fixed(
        pushing, tmp_path, monkeypatch, state):
    """The discover scans skip what they cannot read, the server's own as
    ever, so a push cannot tell which ids it would change: it is refused
    naming what was not read, from its model folder, a link by its own
    name and a model folder by its whole path. Fixed, the same push
    resumes the copy kept and lands."""
    from gmlx.config import DiscoverSpec, ServerCfg
    from gmlx.load import discovery

    p = pushing
    m2 = tmp_path / "m2"
    _gguf(m2 / "Bar-Q8_0.gguf", 1)
    _gguf(m2 / "sub" / "Baz-Q8_0.gguf", 2)
    p.folder.mkdir()
    cfg = ServerCfg(model_dirs=[str(p.folder), str(m2)], discover=[DiscoverSpec(recursive=True)])
    discovery.merge_discovered(cfg)
    ids = set(cfg.models)
    push.Receiver(p.b.listener, str(p.folder), 0, model_dirs=cfg.model_dirs, config=cfg)
    src = _gguf(p.src / "Foo-Q4_K_M.gguf", 9)
    where, why = _UNREAD[state]
    shut = {"a model folder it cannot read": m2, "a subfolder it cannot read": m2 / "sub",
            "a file it cannot read": m2 / "Bar-Q8_0.gguf"}.get(state)
    if shut is not None:
        mode = shut.stat().st_mode
        shut.chmod(0)
    elif state == "a link to nothing":
        os.symlink(m2 / "nowhere.gguf", m2 / "Gone-Q8_0.gguf")
    elif state == "a model folder the system keeps":
        # As the privacy settings keep a volume the server was not let read.
        import errno

        scandir = os.scandir

        def guarded(path="."):
            if os.fspath(path) == str(m2):
                raise PermissionError(errno.EPERM, "Operation not permitted", os.fspath(path))
            return scandir(path)
        monkeypatch.setattr(os, "scandir", guarded)
    else:
        os.rename(m2, tmp_path / "m2-moved")
    try:
        if shut is not None and os.access(shut, os.R_OK):
            pytest.skip("a user who reads every file")
        with pytest.raises(ClusterRemoteError) as e:
            _send(p, src)
        with discovery.quiet():
            skipped = discovery.discovered_models(discovery.before_discovery(cfg), images=[])
    finally:
        if shut is not None:
            shut.chmod(mode)
        elif state == "a link to nothing":
            os.unlink(m2 / "Gone-Q8_0.gguf")
        elif state == "a model folder the system keeps":
            monkeypatch.undo()
        else:
            os.rename(tmp_path / "m2-moved", m2)
    assert (e.value.status, e.value.message) == (Status.E_REFUSED, (
        f"beta: the discover scan on beta with Foo-Q4_K_M.gguf in place cannot read "
        f"{where or tilde(str(m2))} ({why}): fix or remove it and send Foo-Q4_K_M.gguf again, "
        "which resumes the copy kept in Foo-Q4_K_M.gguf.push.part"))
    assert {m.id for m in skipped} <= ids
    got = _send(p, src)
    assert (got["sent"], got["resumed"]) == (0, os.path.getsize(src))
    assert (p.folder / "Foo-Q4_K_M.gguf").read_bytes() == Path(src).read_bytes()


@pytest.mark.parametrize("state", ["a folder named like a GGUF", "a folder the system keeps",
                                   "a folder another user keeps"])
def test_a_folder_that_can_never_hold_a_model_found_never_refuses_a_push(
        pushing, tmp_path, monkeypatch, state):
    """A pull folder whose name ends in .gguf beside the models, which a
    flat scan reads as a file and skips and a recursive one walks; a
    folder the system keeps from every app whatever its mode, as a
    volume's Spotlight index; and a folder another user owns whose mode
    keeps this one out, which only its owner can open: no scan of this
    server ever finds a model in one, so a push beside it is taken, and
    the scans skip it as before."""
    import errno

    from gmlx.config import DiscoverSpec, ServerCfg
    from gmlx.load import discovery

    p = pushing
    m2 = tmp_path / "m2"
    p.folder.mkdir()
    _gguf(p.folder / "Foo-Q4_K_M.gguf", 1)
    flat = state == "a folder named like a GGUF"
    if flat:
        _gguf(p.folder / "org__Repo-27B-Q4_0.gguf" / "Repo-27B-Q4_0.gguf", 2)
    kept = m2 / (".Spotlight-V100" if state == "a folder the system keeps" else "other")
    _gguf(kept / "Baz-Q8_0.gguf", 3)
    mode = kept.stat().st_mode
    if state == "a folder the system keeps":
        scandir = os.scandir

        def guarded(path="."):
            if os.fspath(path) == str(kept):
                raise PermissionError(errno.EPERM, "Operation not permitted", os.fspath(path))
            return scandir(path)
        monkeypatch.setattr(os, "scandir", guarded)
    elif state == "a folder another user keeps":
        kept.chmod(0)
        owner = kept.stat().st_uid
        monkeypatch.setattr(os, "geteuid", lambda: owner + 1)
    try:
        if state == "a folder another user keeps" and os.access(kept, os.R_OK):
            pytest.skip("a user who reads every folder")
        cfg = ServerCfg(model_dirs=[str(p.folder), str(m2)],
                        discover=[DiscoverSpec(recursive=not flat)])
        with discovery.quiet():
            discovery.merge_discovered(cfg)
        ids = set(cfg.models)
        push.Receiver(p.b.listener, str(p.folder), 0, model_dirs=cfg.model_dirs, config=cfg)
        got = _send(p, _gguf(p.src / "Bar-Q8_0.gguf", 9))
        with discovery.quiet():
            again = discovery.discovered_models(discovery.before_discovery(cfg), images=[])
    finally:
        kept.chmod(mode)
    assert got["sent"] == os.path.getsize(p.src / "Bar-Q8_0.gguf")
    assert (p.folder / "Bar-Q8_0.gguf").is_file()
    assert "baz-q8" not in ids and {m.id for m in again} == ids | {"bar-q8"}


@pytest.mark.parametrize("rule", ["model id", "bare path"])
def test_a_model_folder_named_in_another_case_is_the_push_folder(pushing, tmp_path, rule):
    """The push folder is pushed, and the first model folder PUSHED, one
    folder on a volume that ignores case. A later folder holds the split
    Foo-Q4_K_M of the id foo-q4, or big.gguf that a bare path loads: a
    push that would take either is refused."""
    p = pushing
    p.folder.mkdir()
    upper = tmp_path / "PUSHED"
    if not upper.is_dir():
        pytest.skip("a volume that tells case apart")
    m2 = tmp_path / "m2"
    with pytest.raises(ClusterRemoteError) as e:
        if rule == "model id":
            first = _gguf(m2 / "Foo-Q4_K_M-00001-of-00002.gguf", 1)
            _gguf(m2 / "Foo-Q4_K_M-00002-of-00002.gguf", 2)
            cfg = _served_by(p, [upper, m2])
            assert os.path.realpath(cfg.models["foo-q4"].path) == os.path.realpath(first)
            _send(p, _gguf(p.src / "Foo-Q4_K_M.gguf", 9))
        else:
            _gguf(m2 / "big.gguf", 2)
            push.Receiver(p.b.listener, str(p.folder), 0, model_dirs=[str(upper), str(m2)])
            _send(p, _gguf(p.src / "big.gguf", 1))
    assert (e.value.status, e.value.message) == (Status.E_REFUSED, "beta: " + (
        f"Foo-Q4_K_M.gguf would take the model id foo-q4 on beta, which loads "
        f"{tilde(os.path.realpath(first))} now, at the next reload or restart; {_STAYS}"
        "Foo-Q4_K_M.gguf.push.part" if rule == "model id" else
        "big.gguf on beta is another file in one of its model_dirs, which a bare path loads; "
        "a push never changes what a bare path loads: remove or rename it there first"))


@pytest.mark.parametrize("pushed", ["whole", "split"])
def test_a_push_never_takes_a_discovered_image_model_id(pushing, tmp_path, monkeypatch, pushed):
    """A DiT, its encoder and its VAE in m2 make an image model id. A DiT
    of the same name, whole where m2's is split or split where m2's is
    whole, pushed into the push folder, which the scan reads first, would
    take it: its weights are read from its parts, every shard of them, and
    the push is refused."""
    import mlx.core as mx

    from gmlx.image import fingerprint
    from gmlx.image import text_encoder as te

    p = pushing
    norm = np.random.default_rng(0).standard_normal(64).astype(np.float32)
    row = te.IdentityTensor("blk.0.attn_norm.weight", "x", te._bf16_digest(mx.array(norm)))
    monkeypatch.setitem(te.ENCODERS, "z_image", te.EncoderSpec(
        name="tiny", arch="qwen3", model_type="qwen3", hidden=64, layers=4, tap_layers=(3,),
        template="{}", identity=(row,)))

    def identify(view, **_kw):
        """A lumina2 DiT whose tensors are all there, the second shard's
        included, is Z-Image Turbo."""
        if view.arch != "lumina2" or "blk.1.x.weight" not in view.tensors:
            raise fingerprint.ImageModelError("not a DiT")
        return SimpleNamespace(family=SimpleNamespace(name="z_image"), variant="turbo")

    def dit(folder, split: bool, seed: int) -> list:
        """The DiT's files: one, or two shards that hold a tensor each."""
        halves = [{f"blk.{i}.x.weight": np.full((64, 4), seed + i, np.float32)} for i in (0, 1)]
        if not split:
            return [_headed(folder / "Z-Image.gguf", "lumina2", tensors={**halves[0], **halves[1]})]
        return [_headed(folder / f"Z-Image-{i + 1:05d}-of-00002.gguf", "lumina2", tensors=t)
                for i, t in enumerate(halves)]

    monkeypatch.setattr(fingerprint, "identify", identify)
    m2 = tmp_path / "m2"
    _headed(m2 / "enc.gguf", "qwen3", {"qwen3.embedding_length": 64, "qwen3.block_count": 4},
            tensors={"blk.0.attn_norm.weight": norm,
                     "blk.0.attn_q.weight": np.zeros((64, 64), np.float32)})
    _headed(m2 / "vae.gguf", "autoencoder", {"gmlx.vae.family": "z_image",
                                             "gmlx.vae.source_sha256": "ab" * 32},
            gtype="vae", tensors={"decoder.conv_in.weight": np.zeros((4, 4), np.float32)})
    there = dit(m2, pushed == "whole", 1)[0]
    cfg = _served_by(p, [p.folder, m2])
    [iid] = [k for k, im in cfg.image_models.items()
             if os.path.realpath(im.path) == os.path.realpath(there)]
    src = dit(p.src, pushed == "split", 2)[0]
    name = os.path.basename(src)
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src)
    assert (e.value.status, e.value.message) == (Status.E_REFUSED, (
        f"beta: {name} would take the model id {iid} on beta, which loads "
        f"{tilde(os.path.realpath(there))} now, at the next reload or restart; {_STAYS}"
        f"{name}.push.part"))


def test_the_takeover_reads_the_config_a_reload_left(pushing, tmp_path, monkeypatch):
    """The server starts discovering the push folder alone, and a reload
    adds m2, which holds the split Foo-Q4_K_M of the id foo-q4. The
    receiver reads the config the reload left, so a push of
    Foo-Q4_K_M.gguf is refused."""
    from gmlx.config import DiscoverSpec, ServerCfg
    from gmlx.load import discovery
    from gmlx.serve import bridge_vlm
    from gmlx.serve.patches.cluster import _live_config

    p = pushing
    m2 = tmp_path / "m2"
    first = _gguf(m2 / "Foo-Q4_K_M-00001-of-00002.gguf", 1)
    _gguf(m2 / "Foo-Q4_K_M-00002-of-00002.gguf", 2)
    started = ServerCfg(model_dirs=[str(p.folder)], discover=[DiscoverSpec()])
    monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", started)
    _served_by(p, [p.folder], config=_live_config(started))
    reloaded = ServerCfg(model_dirs=[str(p.folder), str(m2)], discover=[DiscoverSpec()])
    discovery.merge_discovered(reloaded)
    monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", reloaded)
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, _gguf(p.src / "Foo-Q4_K_M.gguf", 9))
    assert (e.value.status, e.value.message) == (Status.E_REFUSED, (
        f"beta: Foo-Q4_K_M.gguf would take the model id foo-q4 on beta, which loads "
        f"{tilde(os.path.realpath(first))} now, at the next reload or restart; {_STAYS}"
        "Foo-Q4_K_M.gguf.push.part"))


def test_two_pushes_at_once_keep_the_reserve(pushing):
    """Each push alone fits with the reserve kept; while one is under way,
    a second counts the bytes the first has still to come."""
    p = pushing
    a, b = _gguf(p.src / "a.gguf", 1), _gguf(p.src / "b.gguf", 2)
    size = os.path.getsize(a)
    reserve = 4 * size
    base = reserve + size + size // 2

    def used() -> int:
        return sum(os.path.getsize(p.folder / n) for n in os.listdir(p.folder)
                   if n.endswith((".gguf", ".part"))) if p.folder.exists() else 0

    push.Receiver(p.b.listener, str(p.folder), reserve, free=lambda _folder: base - used())
    midway, go, box = threading.Event(), threading.Event(), {}

    def progress(sent, _total):
        if sent == CHUNK:
            midway.set()
            assert go.wait(60)

    def first():
        box["got"] = _send(p, a, on_progress=progress)

    t = threading.Thread(target=first)
    t.start()
    try:
        assert midway.wait(60)
        link = p.a.link_to(p.b)
        try:
            checked = push.send(link, b, check=True)
            with pytest.raises(ClusterRemoteError) as e:
                push.send(link, b)
        finally:
            link.bye()
    finally:
        go.set()
        t.join(60)
    # --verify-only counts what the first push has still to come, too.
    assert {k: checked[k] for k in ("need", "others", "free", "reserve")} == {
        "need": size, "others": size - CHUNK, "free": base - CHUNK, "reserve": reserve}
    assert e.value.status == Status.E_NO_ROOM
    assert e.value.message == (
        f"beta: no room for b.gguf: it needs {2 * size - CHUNK + reserve} bytes, {size} bytes "
        f"still to come, {size - CHUNK} bytes the other pushes to that disk have still to "
        f"come and {reserve} bytes kept free (cluster.push_reserve_gb), and the disk has "
        f"{base - CHUNK} bytes free")
    assert box["got"]["sent"] == size
    assert sorted(os.listdir(p.folder)) == ["a.gguf"]
    assert base - used() >= reserve


@pytest.mark.parametrize("block", [1, 3])
def test_a_resumed_part_is_read_back_and_resumes_from_its_first_damaged_block(pushing, block):
    """A byte of the recorded part changed on the disk, which the sampled
    identity at the end may miss: the resume reads the part back against
    its CRC-32s and sends again from the block that holds it."""
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    data, size = Path(src).read_bytes(), os.path.getsize(src)
    with pytest.raises(_Stop):
        _send(p, src, on_progress=_stop_after(5 * CHUNK))
    part = p.folder / "tiny.gguf.push.part"
    assert json.loads((p.folder / "tiny.gguf.push.json").read_text())["files"][0][
        "verified"] == 4 * CHUNK
    at = block * CHUNK + 100
    with open(part, "r+b") as f:
        f.seek(at)
        f.write(bytes([data[at] ^ 0xFF]))
    got = _send(p, src)
    assert (got["resumed"], got["sent"]) == (block * CHUNK, size - block * CHUNK)
    assert (p.folder / "tiny.gguf").read_bytes() == data
    assert sorted(os.listdir(p.folder)) == ["tiny.gguf"]


@pytest.mark.parametrize("volume", ["hard links", "no hard links"])
def test_a_part_replaced_before_it_takes_its_name_is_refused(pushing, tmp_path, monkeypatch,
                                                             volume):
    """A local process swaps NAME.push.part for a link to a file outside the
    folder after the identity check: the name never takes that file."""
    p = pushing
    if volume == "no hard links":
        def no_link(*a, **k):
            raise OSError(push.errno.ENOTSUP, "Operation not supported")
        monkeypatch.setattr(push.os, "link", no_link)
    src = _gguf(p.src / "tiny.gguf", 1)
    outside = tmp_path / "outside.txt"
    outside.write_text("not a model\n")
    real, real_same = push.Receiver._place, push._same_file
    links = []

    def swap(self, push_, i):
        part = os.path.join(push_.folder, push_.files[i].name + push.PART)
        os.unlink(part)
        os.symlink(str(outside), part)
        return real(self, push_, i)

    def same(a, b):
        # Once the name is taken: the link names the symlink itself, so
        # the file outside never gains a name in the push folder.
        links.append(os.stat(outside).st_nlink)
        return real_same(a, b)

    monkeypatch.setattr(push.Receiver, "_place", swap)
    monkeypatch.setattr(push, "_same_file", same)
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src)
    assert (e.value.status, e.value.message) == (Status.E_REFUSED, (
        "beta: tiny.gguf.push.part on beta was replaced during the push, so tiny.gguf was not "
        "given to it; push it again"))
    assert links == [1]
    assert not os.path.lexists(p.folder / "tiny.gguf")
    assert outside.read_text() == "not a model\n" and os.stat(outside).st_nlink == 1


def test_the_identity_is_read_from_the_bytes_the_receiver_wrote(pushing):
    """A local process puts another GGUF at the part's name before FILE_END:
    the identity check reads the part through its descriptor, so it
    passes, and the name is then refused the file that is not the one
    written. The other file stays where it was put."""
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    other = Path(_gguf(p.src / "o" / "tiny.gguf", 2)).read_bytes()
    part = p.folder / "tiny.gguf.push.part"

    def progress(sent, total):
        if sent == total:                # before FILE_END
            put = p.folder / "put"
            put.write_bytes(other)
            os.replace(put, part)

    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src, on_progress=progress)
    assert (e.value.status, e.value.message) == (Status.E_REFUSED, (
        "beta: tiny.gguf.push.part on beta was replaced during the push, so tiny.gguf was not "
        "given to it; push it again"))
    assert part.read_bytes() == other
    assert not os.path.lexists(p.folder / "tiny.gguf")


@pytest.mark.parametrize("volume", ["no hard links", "exfat"])
@pytest.mark.parametrize("there", ["free", "appears"])
def test_a_volume_without_hard_links_renames_a_part_never_over_a_file(pushing, monkeypatch,
                                                                      there, volume):
    """On a volume without hard links the part takes its name by a rename
    that keeps a file, and on one without that either, as exFAT, by a
    look that the name is free and a plain rename."""
    p = pushing

    def no_link(*a, **k):
        raise OSError(push.errno.ENOTSUP, "Operation not supported")

    monkeypatch.setattr(push.os, "link", no_link)
    if volume == "exfat":
        monkeypatch.setattr(push, "_rename_excl", no_link)
    src = _gguf(p.src / "tiny.gguf", 1)
    dest = p.folder / "tiny.gguf"
    if there == "free":
        assert _send(p, src)["sent"] == os.path.getsize(src)
        assert dest.read_bytes() == Path(src).read_bytes()
        assert sorted(os.listdir(p.folder)) == ["tiny.gguf"]
        return

    def progress(sent, total):
        if sent == total:
            dest.write_bytes(b"there first")
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src, on_progress=progress)
    assert e.value.message == (
        "beta: tiny.gguf appeared on beta during the push; a push never overwrites a file, "
        "so the copy received stays in tiny.gguf.push.part")
    assert dest.read_bytes() == b"there first"
    assert (p.folder / "tiny.gguf.push.part").read_bytes() == Path(src).read_bytes()


def test_a_file_data_larger_than_a_chunk_is_refused(pushing):
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    data = np.frombuffer(Path(src).read_bytes(), dtype=np.uint8)
    link = p.a.link_to(p.b)
    try:
        link.request(P.Op.FILE_STAT, meta={"identity": gguf_identity(src), "files": [
            {"name": "tiny.gguf", "size": data.size}]})
        chunk = data[:2 * CHUNK]
        with pytest.raises(ClusterRemoteError) as e:
            link.request(P.Op.FILE_DATA, meta={"file": 0, "offset": 0,
                                               "crc32": push.zlib.crc32(chunk)},
                         tensors=[P.Tensor.from_numpy(chunk, P.ROLE_FILE)])
    finally:
        link.bye()
        p.b.settle()
    assert (e.value.status, e.value.message) == (Status.E_PROTO, (
        f"beta: FILE_DATA of {2 * CHUNK} bytes, more than one chunk ({CHUNK} bytes)"))
    assert (p.folder / "tiny.gguf.push.part").stat().st_size == 0


def test_a_shard_there_before_the_push_is_refused_at_once(pushing):
    """A shard of the same name and size but other bytes: refused before
    a byte is sent, each time, not after sending every shard."""
    p = pushing
    names = [f"big-{i:05d}-of-00002.gguf" for i in (1, 2)]
    shards = [_gguf(p.src / n, i) for i, n in enumerate(names)]
    other = Path(_gguf(p.src / "o" / names[1], 7)).read_bytes()
    p.folder.mkdir()
    (p.folder / names[1]).write_bytes(other)
    for _ in range(2):
        sent = []
        with pytest.raises(ClusterRemoteError) as e:
            _send(p, shards[0], on_progress=lambda n, total: sent.append(n))
        assert (e.value.status, e.value.message) == (Status.E_REFUSED, (
            f"beta: {names[1]} on beta was there before this push, and the other files of "
            "its GGUF are not; a push never overwrites a file: remove or rename it there "
            "first"))
        assert sent == [] and os.listdir(p.folder) == [names[1]]
    assert (p.folder / names[1]).read_bytes() == other


def test_a_push_stopped_between_placing_its_shards_resumes_and_places_the_rest(
        pushing, monkeypatch):
    """Shards take their names last to first, so the first shard, the
    name a split model is listed under, is never there without the rest."""
    p = pushing
    names = [f"big-{i:05d}-of-00002.gguf" for i in (1, 2)]
    shards = [_gguf(p.src / n, i) for i, n in enumerate(names)]
    real = push.Receiver._place

    def stop_at_the_first(self, push_, i):
        if i == 0:
            raise OSError(push.errno.EIO, "Input/output error")
        return real(self, push_, i)

    monkeypatch.setattr(push.Receiver, "_place", stop_at_the_first)
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, shards[0])
    assert e.value.message == "beta: FILE_END failed: Input/output error"
    assert sorted(os.listdir(p.folder)) == sorted([names[1], names[0] + push.PART,
                                                   names[0] + push.RECORD])
    monkeypatch.setattr(push.Receiver, "_place", real)
    total = sum(map(os.path.getsize, shards))
    assert _send(p, shards[0]) == {"have": False, "sent": 0, "resumed": total,
                                   "path": names[0]}
    assert sorted(os.listdir(p.folder)) == names
    for n, s in zip(names, shards):
        assert (p.folder / n).read_bytes() == Path(s).read_bytes()


@pytest.mark.parametrize("left", ["same-file", "same-gguf", "other-gguf", "recorded"])
def test_a_part_left_beside_its_placed_file_is_removed(pushing, left):
    """A push that stopped between the hard link and the unlink leaves the
    part beside the file; the next push of that GGUF removes it, and its
    record, and keeps a part of another GGUF. A part the record of that
    GGUF lists, as one of a push that stopped before the file was placed
    another way, goes whatever it holds."""
    import shutil

    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    _send(p, src)
    dest, part = p.folder / "tiny.gguf", p.folder / "tiny.gguf.push.part"
    size = os.path.getsize(src)
    files: list = []
    if left == "same-file":
        os.link(dest, part)
    elif left == "same-gguf":
        shutil.copyfile(dest, part)
    elif left == "other-gguf":
        _gguf(part, 2)
    else:
        part.write_bytes(Path(src).read_bytes()[:CHUNK])
        files = [{"name": "tiny.gguf", "size": size, "verified": CHUNK,
                  "crcs": [push.zlib.crc32(part.read_bytes())]}]
    (p.folder / "tiny.gguf.push.json").write_text(json.dumps(
        {"identity": gguf_identity(src), "block": CHUNK, "files": files}))
    assert _send(p, src)["have"] is True
    want = ["tiny.gguf"] if left != "other-gguf" else ["tiny.gguf", "tiny.gguf.push.part"]
    assert sorted(os.listdir(p.folder)) == want
    assert dest.read_bytes() == Path(src).read_bytes()


def test_status_lists_the_pushes_that_did_not_finish(pushing, monkeypatch, tmp_path, capsys):
    from gmlx.cluster import discovery

    p = pushing
    monkeypatch.setattr(pairing, "default_home", lambda: p.b.home.path)
    monkeypatch.setattr(discovery, "thunderbolt_bridge", lambda: None)
    src = _gguf(p.src / "tiny.gguf", 1)
    with pytest.raises(_Stop):
        _send(p, src, on_progress=_stop_after(3 * CHUNK))
    # The AppleDouble file macOS writes beside the part on exFAT, FAT and
    # SMB volumes is no push, told by its magic; a part whose name starts
    # the same way is one.
    (p.folder / "._tiny.gguf.push.part").write_bytes(b"\x00\x05\x16\x07" + bytes(28))
    (p.folder / "._x.gguf.push.part").write_bytes(b"GGUF" + bytes(4))
    # A download's part is no push's.
    (p.folder / "other.gguf.part").write_bytes(b"GGUF" + bytes(4))
    cfg = tmp_path / "gmlx.yaml"
    cfg.write_text(json.dumps({"cluster": {"name": "beta", "push_dir": str(p.folder)}}))
    shown = tilde(str(p.folder / "tiny.gguf.push.part"))
    assert cli.cmd_cluster(["status", "--offline", "--json", "--config", str(cfg)]) == 0
    assert json.loads(capsys.readouterr().out)["unfinished_pushes"] == [
        {"name": "._x.gguf.push.part", "path": tilde(str(p.folder / "._x.gguf.push.part")),
         "bytes": 8},
        {"name": "tiny.gguf.push.part", "path": shown, "bytes": 3 * CHUNK}]
    (p.folder / "._x.gguf.push.part").unlink()
    assert cli.cmd_cluster(["status", "--offline", "--config", str(cfg)]) == 0
    assert ("Pushes to this Mac that did not finish (a push of the same GGUF resumes one; "
            f"remove its part file to give it up):\n  {shown}  {3 * CHUNK} bytes\n"
            ) in capsys.readouterr().out


def test_a_dangling_link_at_the_name_is_refused_before_any_byte(pushing):
    p = pushing
    p.folder.mkdir()
    (p.folder / "tiny.gguf").symlink_to("gone.gguf")
    e = _stat(p, ["tiny.gguf"])
    assert (e.status, e.message) == (Status.E_REFUSED, (
        "beta: tiny.gguf on beta is a link to a file that is not there; a push never "
        "overwrites a file: remove the link there first"))
    assert sorted(os.listdir(p.folder)) == ["tiny.gguf"]


def test_the_room_check_counts_a_part_the_push_starts_over_as_free(pushing):
    """A part of another GGUF of the same name, or one with no record, is
    cut to nothing before the push writes: its bytes are room."""
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    size = os.path.getsize(src)
    p.folder.mkdir()
    (p.folder / "tiny.gguf.push.part").write_bytes(bytes(3 * CHUNK))
    free = {"bytes": size - 1}
    push.Receiver(p.b.listener, str(p.folder), 0, free=lambda _folder: free["bytes"])
    got = _send(p, src, check=True)
    assert (got["need"], got["free"]) == (size, size - 1 + 3 * CHUNK)
    assert _send(p, src)["sent"] == size
    assert sorted(os.listdir(p.folder)) == ["tiny.gguf"]


def test_the_refusal_for_room_names_the_part_the_push_starts_over(pushing):
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    size = os.path.getsize(src)
    p.folder.mkdir()
    (p.folder / "tiny.gguf.push.part").write_bytes(bytes(CHUNK))
    push.Receiver(p.b.listener, str(p.folder), 0, free=lambda _folder: size - CHUNK - 1)
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src)
    assert (e.value.status, e.value.message) == (Status.E_NO_ROOM, (
        f"beta: no room for tiny.gguf: it needs {size} bytes, {size} bytes still to come "
        f"and 0 bytes kept free (cluster.push_reserve_gb), and the disk has {size - 1} "
        f"bytes free, {CHUNK} bytes of it in the part files this push starts over"))


def test_a_push_never_touches_a_download_of_the_same_name(pushing):
    """``gmlx pull`` leaves NAME.part, which it resumes by its length: a
    push writes NAME.push.part, so neither mixes the other's bytes in."""
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    p.folder.mkdir()
    pulled = p.folder / "tiny.gguf.part"
    pulled.write_bytes(b"GGUF" + bytes(CHUNK))
    with pytest.raises(_Stop):
        _send(p, src, on_progress=_stop_after(2 * CHUNK))
    assert pulled.read_bytes() == b"GGUF" + bytes(CHUNK)
    assert [u["name"] for u in push.unfinished(str(p.folder))] == ["tiny.gguf.push.part"]
    _send(p, src)
    assert sorted(os.listdir(p.folder)) == ["tiny.gguf", "tiny.gguf.part"]
    assert pulled.read_bytes() == b"GGUF" + bytes(CHUNK)


def test_a_record_removed_during_the_push_still_places_the_file(pushing, monkeypatch):
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    real = push.Receiver._refuse_shadow

    def removed(self, folder, files, *, during):
        if during:
            (p.folder / "tiny.gguf.push.json").unlink()
        return real(self, folder, files, during=during)

    monkeypatch.setattr(push.Receiver, "_refuse_shadow", removed)
    assert _send(p, src)["sent"] == os.path.getsize(src)
    assert sorted(os.listdir(p.folder)) == ["tiny.gguf"]


def test_a_record_write_that_fails_leaves_no_temporary_file(pushing, monkeypatch):
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)

    def full(_fd):
        raise OSError(push.errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(push, "_full_sync", full)
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src)
    assert e.value.status == Status.E_NO_ROOM
    assert not [n for n in os.listdir(p.folder) if n.endswith(".tmp")]


def test_a_failure_names_the_file_and_not_its_folder(pushing, tmp_path):
    p = pushing
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where the push folder's parent should be")
    push.Receiver(p.b.listener, str(blocker / "pushed"), 0)
    e = _stat(p, ["tiny.gguf"])
    assert (e.status, e.message) == (Status.E_INTERNAL,
                                     "beta: FILE_STAT failed: Not a directory: pushed")


@pytest.mark.parametrize("key, one, other", [
    ("llama.rope.freq_base", 10000.0, 500000.0),
    ("llama.attention.layer_norm_rms_epsilon", 1e-5, 1e-6),
    ("general.name", "tiny", "tiny2"),
])
def test_two_copies_whose_metadata_differ_are_two_files(tmp_path, key, one, other):
    """Copies with equal sizes, tensors and data but one header value
    apart, as an in-place metadata edit leaves them, have two identities,
    so a follower never builds its layers under another value. A string
    one byte longer fits in the padding before the data."""
    import gguf

    def mint(name, value):
        path = tmp_path / name
        rng = np.random.default_rng(0)
        w = gguf.GGUFWriter(str(path), "llama")
        if isinstance(value, str):
            w.add_string(key, value)
        else:
            w.add_float32(key, value)
        for i in range(3):
            w.add_tensor(f"blk.{i}.attn_q.weight",
                         rng.standard_normal((64, 4)).astype(np.float32))
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        return str(path)
    a, b = mint("a.gguf", one), mint("b.gguf", other)
    assert os.path.getsize(a) == os.path.getsize(b)
    assert gguf_identity(a) != gguf_identity(b)
    assert gguf_identity(a) == gguf_identity(mint("c.gguf", one))


def test_a_file_stat_names_no_folder_of_the_receiver(pushing):
    """A check and a push's start answer offsets and room, never the push
    folder's path; the sender says "its push folder"."""
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    meta = {"identity": gguf_identity(src),
            "files": [{"name": "tiny.gguf", "size": os.path.getsize(src)}]}
    link = p.a.link_to(p.b)
    try:
        for check in (True, False):
            got = link.request(P.Op.FILE_STAT, meta={**meta, "check": check}).meta
            assert got["have"] is False and "folder" not in got
            assert str(p.folder) not in json.dumps(got)
    finally:
        link.bye()
        p.b.settle()
    assert _send(p, src, check=True)["folder"] == "its push folder"


def test_a_push_removes_parts_left_too_long_and_keeps_its_own_and_young_ones(pushing):
    p = pushing
    p.folder.mkdir()
    old = time.time() - push.PART_MAX_AGE_S - 60
    young = time.time() - push.PART_MAX_AGE_S + 3600
    files = {"gone.gguf.push.part": old, "gone.gguf.push.json": old,
             "young.gguf.push.part": young, "tiny.gguf.push.part": old,
             "._gone.gguf.push.part": old, "other.gguf": old}
    for n, t in files.items():
        (p.folder / n).write_bytes(b"x")
        os.utime(p.folder / n, (t, t))
    src = _gguf(p.src / "tiny.gguf", 1)
    _send(p, src, check=True)
    assert sorted(os.listdir(p.folder)) == sorted(files)     # a check removes nothing
    got = _send(p, src)
    assert got["sent"] == os.path.getsize(src)
    assert sorted(os.listdir(p.folder)) == sorted(
        ["young.gguf.push.part", "._gone.gguf.push.part", "other.gguf", "tiny.gguf"])


# H16: Receiver._sweep must not unlink an old .push.part or .push.json that a
# concurrent _claim marks busy between stat and unlink.

def test_sweep_does_not_unlink_part_claimed_between_stat_and_unlink(pushing, monkeypatch):
    from types import SimpleNamespace

    p = pushing
    p.folder.mkdir()
    old = time.time() - push.PART_MAX_AGE_S - 60
    part = p.folder / "resume.gguf.push.part"
    rec = p.folder / "resume.gguf.push.json"
    for f in (part, rec):
        f.write_bytes(b"old-data")
        os.utime(f, (old, old))

    real_stat = os.stat
    claimed = [False]
    link_a = SimpleNamespace(name="alpha", node_id="a" * 32, conn=SimpleNamespace(hang_up=lambda: None))
    key = (str(p.folder), "resume.gguf")

    def race_stat(path, *a, **kw):
        st = real_stat(path, *a, **kw)
        if not claimed[0] and path in ("resume.gguf.push.part", "resume.gguf.push.json"):
            claimed[0] = True
            # Simulate Link A claiming resume.gguf right after Link B's initial stat.
            with p.rx._lock:
                p.rx._busy[key] = link_a
        return st

    monkeypatch.setattr(os, "stat", race_stat)
    p.rx._sweep(str(p.folder))
    assert claimed[0]
    assert part.exists() and rec.exists()



# M25: check_names must refuse split-shard names whose total exceeds MAX_FILES
# (or is 0) instead of falling back to accepting a single malformed shard.

def test_check_names_refuses_split_shard_total_past_max_files(tmp_path):
    folder = tmp_path / "push"
    folder.mkdir()
    for bad in ("foo-00002-of-02000.gguf", "foo-00001-of-01025.gguf", "foo-00001-of-00000.gguf"):
        with pytest.raises(push.PushError) as exc:
            push.check_names([bad], str(folder))
        assert exc.value.status == Status.E_REFUSED


# M26: Receiver._finish must drop _pushes, _busy, _last and close FDs even when
# _place / _refuse_shadow / _refuse_takeover raises E_REFUSED on a live link.

def test_finish_drops_push_state_and_fds_when_place_refuses(pushing):
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    real_place = p.rx._place

    def race_place(push_obj, i):
        # Simulate another file appearing under the target name during FILE_END.
        (p.folder / push_obj.files[i].name).write_bytes(b"appeared")
        return real_place(push_obj, i)

    p.rx._place = race_place
    link = p.a.link_to(p.b)
    try:
        with pytest.raises(ClusterRemoteError) as exc:
            push.send(link, src)
        assert exc.value.status == Status.E_REFUSED
        with p.rx._lock:
            assert p.rx._pushes == {}
            assert p.rx._busy == {}
            assert p.rx._last == {}
        # Persistent link stays usable for a fresh push of another file.
        p.rx._place = real_place
        other = _gguf(p.src / "other.gguf", 2)
        got = push.send(link, other)
        assert got["sent"] == os.path.getsize(other)
    finally:
        link.bye()
        p.b.settle()


# M31: parts_below must handle same-directory case variants on case-insensitive
# filesystems and strip trailing slashes before walking parents.

def test_parts_below_handles_same_dir_case_variant_and_trailing_slash(tmp_path, monkeypatch):
    from gmlx.load.discovery import parts_below

    folder = tmp_path / "models"
    folder.mkdir()
    assert parts_below(str(folder) + os.sep, str(folder)) == ["."]
    # Simulate a case-insensitive volume where realpath preserves input casing
    # while os.stat reports the same inode for both spellings.
    alt = tmp_path / "Models"
    real_stat = os.stat
    real_realpath = os.path.realpath

    def fake_realpath(p):
        if str(p).startswith(str(alt)):
            return str(p)
        return real_realpath(p)

    def fake_stat(p, *a, **kw):
        if str(p).rstrip(os.sep) == str(alt):
            return real_stat(folder, *a, **kw)
        return real_stat(p, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(os.path, "realpath", fake_realpath)
        mp.setattr(os, "stat", fake_stat)
        assert parts_below(str(alt), str(folder)) == ["."]
        assert parts_below(str(alt) + os.sep, str(folder)) == ["."]
        assert parts_below(str(alt / "a.gguf") + os.sep, str(folder)) == ["a.gguf"]
        # Relative path under case mismatch resolves real_path before walking parents.
        mp.setattr(
            os.path, "realpath",
            lambda p: str(alt / p) if not os.path.isabs(p) else fake_realpath(p),
        )
        assert parts_below("sub/b.gguf", str(folder)) == ["sub", "b.gguf"]

    # <symlink>/.. must resolve the symlink before applying '..' so an escape
    # symlink inside folder cannot falsely match folder via lexical normpath,
    # while a leaf symlink inside folder pointing outside still matches folder.
    outside = tmp_path / "outside"
    outside.mkdir()
    target_sub = outside / "sub"
    target_sub.mkdir()
    escape = folder / "link_out"
    escape.symlink_to(target_sub)
    assert parts_below(str(escape / ".." / "secret.gguf"), str(folder)) is None
    ext_file = outside / "real.gguf"
    ext_file.write_bytes(b"gguf")
    ext_symlink = outside / "secret_link.gguf"
    ext_symlink.symlink_to(ext_file)
    # <symlink>/../<external_symlink> must NOT lexically collapse into folder.
    assert parts_below(str(escape / ".." / "secret_link.gguf"), str(folder)) is None
    leaf_link = folder / "m.gguf"
    leaf_link.symlink_to(ext_file)
    assert parts_below(str(leaf_link), str(folder)) == ["m.gguf"]
    self_link = folder / "self_dir"
    self_link.symlink_to(folder)
    assert parts_below(str(self_link), str(folder)) == ["self_dir"]


# L8: Interleaved multi-shard FILE_DATA syncs all dirty shards before writing
# .push.json so no shard's recorded crcs outrun its verified (synced) length.

def test_interleaved_multi_shard_sync_flushes_all_dirty_shards(pushing, monkeypatch):
    import zlib

    p = pushing
    monkeypatch.setattr(push, "CHUNK", 1024)
    monkeypatch.setattr(push, "SYNC_EVERY", 1024)
    s1 = _gguf(p.src / "m-00001-of-00002.gguf", 1)
    s2 = _gguf(p.src / "m-00002-of-00002.gguf", 2)
    b1, b2 = Path(s1).read_bytes(), Path(s2).read_bytes()
    ident = identity.shards_identity([s1, s2])
    files_meta = [
        {"name": "m-00001-of-00002.gguf", "size": len(b1)},
        {"name": "m-00002-of-00002.gguf", "size": len(b2)},
    ]
    link = p.a.link_to(p.b)
    try:
        rep = link.request(P.Op.FILE_STAT, meta={"identity": ident, "files": files_meta})
        assert rep.meta["have"] is False
        # Write 512 bytes (< SYNC_EVERY) to shard 0, then finish shard 1 in one chunk.
        c0 = b1[:512]
        link.request(P.Op.FILE_DATA,
                     meta={"file": 0, "offset": 0, "crc32": zlib.crc32(c0)},
                     tensors=[P.Tensor.from_numpy(np.frombuffer(c0, dtype=np.uint8), P.ROLE_FILE)])
        off = 0
        while off < len(b2):
            chunk = b2[off:off + 1024]
            link.request(P.Op.FILE_DATA,
                         meta={"file": 1, "offset": off, "crc32": zlib.crc32(chunk)},
                         tensors=[P.Tensor.from_numpy(np.frombuffer(chunk, dtype=np.uint8),
                                                      P.ROLE_FILE)])
            off += len(chunk)
        # The record written when shard 1 synced must also have synced shard 0 (verified == 512).
        rec = json.loads((p.folder / "m-00001-of-00002.gguf.push.json").read_text())
        assert rec["files"][0]["verified"] == 512
        assert len(rec["files"][0]["crcs"]) == 1
    finally:
        link.bye()
        p.b.settle()


# L9: Receiver._held skips non-regular files (such as a 0-byte FIFO named *.gguf).

def test_receiver_held_skips_non_regular_fifo(pushing, tmp_path):
    p = pushing
    other_dir = tmp_path / "other_models"
    other_dir.mkdir()
    fifo = other_dir / "trap.gguf"
    os.mkfifo(fifo)
    from types import SimpleNamespace

    p.rx._model_dirs = (str(other_dir),)
    f = SimpleNamespace(name="trap.gguf", size=0)
    assert p.rx._held(str(p.folder), "0" * 64, [f]) is None


# discovery._pair_images passes sibling shards to catalog.encoder_matches so
# staged multi-shard text encoders (/dev/fd/<N>) are detected.

def test_pair_images_passes_shards_to_encoder_matches(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from gmlx.image import catalog
    from gmlx.load import discovery as load_disc

    dit = str(tmp_path / "flux-dit.gguf")
    enc1 = str(tmp_path / "enc-00001-of-00002.gguf")
    enc2 = str(tmp_path / "enc-00002-of-00002.gguf")
    classified = [
        SimpleNamespace(path=dit, kind="image-dit", arch="flux", n_embd=None),
        SimpleNamespace(path=enc1, kind="model", arch="t5encoder", n_embd=4096),
    ]
    seen_shards: list = []

    monkeypatch.setattr(catalog, "dit_identity", lambda info, *, shards=None: ("flux", "dev"))
    monkeypatch.setattr(catalog, "_spec",
                        lambda fam: SimpleNamespace(arch="t5encoder", hidden=4096))
    monkeypatch.setattr(catalog, "wants_tower", lambda fam: False)

    def spy_encoder_matches(info, fam, *, shards=None):
        seen_shards.append((info, shards))
        return False

    monkeypatch.setattr(catalog, "encoder_matches", spy_encoder_matches)
    load_disc._pair_images(
        classified, chat=[], used_ids=set(), images=[], encoder_ids={},
        sources={enc1: "/dev/fd/91", enc2: "/dev/fd/92"},
    )
    assert seen_shards == [("/dev/fd/91", ["/dev/fd/91", "/dev/fd/92"])]


# Receiver._finish serializes _refuse_shadow, _refuse_takeover and _place
# across concurrent pushes of distinct filenames in the same folder.

def test_finish_serializes_concurrent_distinct_filename_placements(pushing, monkeypatch):
    import threading

    p = pushing
    s1 = _gguf(p.src / "one.gguf", 1)
    s2 = _gguf(p.src / "two.gguf", 2)
    entered_first = threading.Event()
    second_entering = threading.Event()
    second_acquired = threading.Event()
    release_first = threading.Event()
    active = [0]
    overlap = [False]
    lock = threading.Lock()
    real_takeover = p.rx._refuse_takeover
    real_folder_lock = p.rx._folder_lock
    lock_calls = [0]
    seen_locks: list = []
    uncontended = [False]

    class _TrackedLock:
        def __init__(self, inner, is_second):
            self._inner = inner
            self._is_second = is_second

        def __enter__(self):
            if self._is_second:
                # Thread 1 is held inside guarded_takeover while owning the folder
                # lock, so a non-blocking acquire here MUST fail if both pushes
                # share the same lock.
                if self._inner.acquire(blocking=False):
                    uncontended[0] = True
                    second_entering.set()
                    second_acquired.set()
                    return self
                second_entering.set()
                self._inner.acquire()
                second_acquired.set()
                return self
            self._inner.acquire()
            return self

        def __exit__(self, *exc):
            self._inner.release()

    def spy_folder_lock(folder):
        fl = real_folder_lock(folder)
        with lock:
            seen_locks.append(fl)
            lock_calls[0] += 1
            is_second = lock_calls[0] == 2
        return _TrackedLock(fl, is_second)

    def guarded_takeover(push_obj):
        with lock:
            active[0] += 1
            if active[0] > 1:
                overlap[0] = True
        try:
            if push_obj.files[0].name == "one.gguf":
                entered_first.set()
                assert release_first.wait(10)
            return real_takeover(push_obj)
        finally:
            with lock:
                active[0] -= 1

    monkeypatch.setattr(p.rx, "_folder_lock", spy_folder_lock)
    monkeypatch.setattr(p.rx, "_refuse_takeover", guarded_takeover)
    errs: list[BaseException] = []

    def push_one(src):
        link = p.a.link_to(p.b)
        try:
            push.send(link, src)
        except BaseException as e:  # noqa: BLE001 - assert below
            errs.append(e)
        finally:
            link.bye()

    t1 = threading.Thread(target=push_one, args=(s1,))
    t2 = threading.Thread(target=push_one, args=(s2,))
    try:
        t1.start()
        assert entered_first.wait(10)
        t2.start()
        # Thread 2 reaches the same folder lock and must remain blocked while
        # thread 1 holds it inside _refuse_takeover.
        assert second_entering.wait(10)
        assert not second_acquired.is_set()
    finally:
        release_first.set()
        t1.join(30)
        t2.join(30)
        p.b.settle()
    assert second_acquired.is_set()
    assert not uncontended[0]
    assert len(seen_locks) == 2 and seen_locks[0] is seen_locks[1]
    assert not errs and not overlap[0]
    assert (p.folder / "one.gguf").exists() and (p.folder / "two.gguf").exists()


def test_file_stat_drops_opened_push_before_releasing_busy_on_continue_failure(
        pushing, monkeypatch):
    """If sending a CONTINUE frame fails after _stat_in opened and registered a
    _Push in self._pushes, _stat must drop that push before releasing _busy so
    no second link can collide on the same .push.part file."""
    p = pushing
    src = _gguf(p.src / "race.gguf", 1)
    real_while = p.rx._while_writing
    fail_once = [True]

    def fail_after_open(s, req, nbytes, fn):
        if fail_once[0]:
            fail_once[0] = False
            got = fn()
            assert isinstance(got, push._Push)
            assert s in p.rx._pushes
            raise ClusterLinkError("simulated continue send failure")
        return real_while(s, req, nbytes, fn)

    monkeypatch.setattr(p.rx, "_while_writing", fail_after_open)
    link1 = p.a.link_to(p.b)
    try:
        with pytest.raises(ClusterLinkError):
            push.send(link1, src)
    finally:
        link1.bye()
    p.b.settle()
    with p.rx._lock:
        assert not p.rx._pushes
        assert not p.rx._busy

    # A second link pushes cleanly with no lingering _Push or open FD.
    link2 = p.a.link_to(p.b)
    try:
        push.send(link2, src)
    finally:
        link2.bye()
    assert (p.folder / "race.gguf").exists()


def test_push_verify_only_no_double_count_symlink_tidy_takeover_claim_and_sweep(
        pushing, monkeypatch, tmp_path):
    """Verify Batch 5 push hardening: --verify-only does not double-count the
    same file's in-flight push, _tidy preserves symlink-targeted .push.part,
    _finish still runs _refuse_takeover when push.final[0] is True, _stat
    does not kill an older link on pre-validation failure and keeps its space
    reserved across readback, _sweep ages sibling shards together and removes
    stale .push.json.tmp, and _embeddings_files accepts uppercase .GGUF."""
    p = pushing
    src = _gguf(p.src / "alpha.gguf", 1)
    size = os.path.getsize(src)
    other_src = _gguf(p.src / "beta.gguf", 2)

    # 1. --verify-only excludes overlapping in-progress push from others,
    # while still counting an unrelated in-progress push.
    p.folder.mkdir(parents=True, exist_ok=True)
    dir_fd = os.open(str(p.folder), os.O_RDONLY | os.O_DIRECTORY)
    dev = os.fstat(dir_fd).st_dev
    os.close(dir_fd)
    from gmlx.safe_path import folded

    class _Sess:
        def __init__(self, name, node_id="a" * 64, on_hang_up=None):
            self.name = name
            self.peer = SimpleNamespace(node_id=node_id)
            self.conn = SimpleNamespace(hang_up=on_hang_up or (lambda: None))

    fake_link = _Sess("alpha")
    fake_push = SimpleNamespace(
        keys=((str(p.folder), folded("alpha.gguf")),),
        dev=dev,
        left=lambda: size - CHUNK,
        close=lambda: None,
    )
    with p.rx._lock:
        p.rx._pushes[fake_link] = fake_push
        p.rx._last[fake_link] = p.rx._clock()
        p.rx._busy[fake_push.keys[0]] = fake_link
    try:
        link_chk = p.a.link_to(p.b)
        try:
            same_chk = push.send(link_chk, src, check=True)
            other_chk = push.send(link_chk, other_src, check=True)
        finally:
            link_chk.bye()
    finally:
        with p.rx._lock:
            p.rx._pushes.pop(fake_link, None)
            p.rx._last.pop(fake_link, None)
            p.rx._busy.pop(fake_push.keys[0], None)
    assert same_chk["others"] == 0
    assert other_chk["others"] == size - CHUNK

    # 2. _tidy never unlinks model.gguf.push.part when model.gguf is a symlink
    # pointing directly to model.gguf.push.part.
    sym_dir = tmp_path / "sym_tidy"
    sym_dir.mkdir()
    part_file = sym_dir / "sym.gguf.push.part"
    part_file.write_bytes(Path(src).read_bytes())
    target_link = sym_dir / "sym.gguf"
    os.symlink(part_file.name, target_link)
    dfd = os.open(str(sym_dir), os.O_RDONLY | os.O_DIRECTORY)
    try:
        p.rx._tidy(dfd, str(sym_dir), gguf_identity(src),
                   [push.FileSpec("sym.gguf", size)])
    finally:
        os.close(dfd)
    assert part_file.exists() and target_link.exists()

    # 3. _finish runs _refuse_takeover even when push.final[0] is True.
    takeover_called: list[bool] = []
    monkeypatch.setattr(p.rx, "_refuse_shadow", lambda *a, **k: None)
    monkeypatch.setattr(
        p.rx, "_refuse_takeover",
        lambda _push: (takeover_called.append(True),
                       (_ for _ in ()).throw(push.PushError(Status.E_REFUSED, "takeover")))[1],
    )
    shard_dir = tmp_path / "fin_takeover"
    shard_dir.mkdir()
    s0 = shard_dir / "m-00001-of-00002.gguf"
    s1_part = shard_dir / "m-00002-of-00002.gguf.push.part"
    s0.write_bytes(Path(src).read_bytes())
    s1_part.write_bytes(Path(other_src).read_bytes())
    from gmlx.cluster.identity import shards_identity

    ident_both = shards_identity([str(s0), str(s1_part)])
    fd_dir = os.open(str(shard_dir), os.O_RDONLY | os.O_DIRECTORY)
    fd_s1 = os.open(str(s1_part), os.O_RDWR)
    fake_multi = push._Push(
        keys=((str(shard_dir), folded(s0.name)), (str(shard_dir), folded(s1_part.name[:-len(push.PART)]))),
        folder=str(shard_dir), dir_fd=fd_dir, identity=ident_both,
        files=[push.FileSpec(s0.name, s0.stat().st_size),
               push.FileSpec("m-00002-of-00002.gguf", s1_part.stat().st_size)],
        final=[True, False], fds=[None, fd_s1],
        written=[s0.stat().st_size, s1_part.stat().st_size],
        synced=[s0.stat().st_size, s1_part.stat().st_size],
        block=CHUNK, crcs=[[], []], run=[0, 0], tail=[0, 0], dev=dev,
    )
    sess = _Sess("alpha")
    with p.rx._lock:
        p.rx._pushes[sess] = fake_multi
    with pytest.raises(push.PushError, match="takeover"):
        p.rx._finish(sess, fake_multi)
    assert takeover_called == [True]

    # 4. _claim preserves the older link's space reservation across readback,
    # and _stat precheck refuses a wrong-size existing file before _claim.
    hung: list[str] = []
    old_s = _Sess("old", on_hang_up=lambda: hung.append("old"))
    new_s = _Sess("new", on_hang_up=lambda: hung.append("new"))
    k_res = ((str(p.folder), folded("alpha.gguf")),)
    old_push = SimpleNamespace(keys=k_res, dev=dev, left=lambda: 123456, close=lambda: None)
    with p.rx._lock:
        p.rx._pushes[old_s] = old_push
        p.rx._busy[k_res[0]] = old_s
        p.rx._last[old_s] = p.rx._clock()
    p.rx._claim(new_s, k_res, [push.FileSpec("alpha.gguf", size)])
    assert hung == ["old"]
    # Space from old_push stays reserved for other links until _release / _open.
    third_s = _Sess("third", node_id="c" * 64)
    assert p.rx._in_flight(third_s, dev, False) == 123456
    assert p.rx._in_flight(new_s, dev, False) == 0
    p.rx._release(new_s, k_res)
    assert p.rx._in_flight(third_s, dev, False) == 0

    # Wrong-size, same-size identity mismatch, and partial pre-existing shard
    # all fail _precheck_existing before _claim hangs up an older link.
    (p.folder / "existing.gguf").write_bytes(b"short")
    with pytest.raises(push.PushError, match="is another file"):
        p.rx._precheck_existing(str(p.folder), "0" * 64,
                                 [push.FileSpec("existing.gguf", 999)])
    with pytest.raises(push.PushError, match="same size"):
        p.rx._precheck_existing(str(p.folder), "f" * 64,
                                 [push.FileSpec("existing.gguf", 5)])
    with pytest.raises(push.PushError, match="was there before this push"):
        p.rx._precheck_existing(str(p.folder), "f" * 64,
                                 [push.FileSpec("existing.gguf", 5),
                                  push.FileSpec("missing.gguf", 10)])
    (p.folder / "existing.gguf").unlink()

    # 5. _sweep keeps old sibling shard when sibling + record are fresh,
    # sweeps stale .push.json.tmp, keeps fresh .push.json.tmp sibling groups,
    # and unions groups when two records reference a shared .push.part.
    sw_dir = tmp_path / "sweep_siblings"
    sw_dir.mkdir()
    old_t = time.time() - push.PART_MAX_AGE_S - 120
    sh1_part = sw_dir / "multi-00001-of-00002.gguf.push.part"
    sh2_part = sw_dir / "multi-00002-of-00002.gguf.push.part"
    rec_f = sw_dir / "multi-00001-of-00002.gguf.push.json"
    rec_tmp_f = sw_dir / "multi-00001-of-00002.gguf.push.json.tmp"
    tmp_f = sw_dir / "stale.gguf.push.json.tmp"
    sh1_part.write_bytes(b"a")
    sh2_part.write_bytes(b"b")
    rec_f.write_text(json.dumps({
        "identity": "0" * 64, "block": CHUNK,
        "files": [{"name": "multi-00001-of-00002.gguf", "size": 10, "verified": 1, "crcs": [0]},
                  {"name": "multi-00002-of-00002.gguf", "size": 10, "verified": 1, "crcs": [0]}],
    }))
    rec_tmp_f.write_text("{")
    tmp_f.write_text("{")
    os.utime(sh1_part, (old_t, old_t))
    os.utime(rec_tmp_f, (old_t, old_t))
    os.utime(tmp_f, (old_t, old_t))
    # Two records referencing a shared part: record A is busy, record B is stale.
    shared_part = sw_dir / "shared.gguf.push.part"
    rec_a = sw_dir / "rec_a.gguf.push.json"
    rec_b = sw_dir / "rec_b.gguf.push.json"
    shared_part.write_bytes(b"s")
    for rf in (rec_a, rec_b):
        rf.write_text(json.dumps({
            "identity": "1" * 64, "block": CHUNK,
            "files": [{"name": "shared.gguf", "size": 10, "verified": 1, "crcs": [0]}],
        }))
        os.utime(rf, (old_t, old_t))
    os.utime(shared_part, (old_t, old_t))
    busy_key = (str(sw_dir), folded("rec_a.gguf"))
    with p.rx._lock:
        p.rx._busy[busy_key] = _Sess("holder")
    try:
        p.rx._sweep(str(sw_dir))
    finally:
        with p.rx._lock:
            p.rx._busy.pop(busy_key, None)
    assert sh1_part.exists() and sh2_part.exists() and rec_f.exists() and rec_tmp_f.exists()
    assert not tmp_f.exists()
    assert shared_part.exists() and rec_a.exists()

    # 6. _embeddings_files recognizes uppercase .GGUF.
    up = tmp_path / "EMB.GGUF"
    up.write_bytes(b"x")
    monkeypatch.setattr("gmlx.serve.embeddings._paired_mmproj", lambda path, dirs: (None, None))
    assert push._embeddings_files(SimpleNamespace(
        embeddings=str(up), embeddings_mmproj=None, model_dirs=())) == {
        push._EMBEDDINGS: {"mmproj": None}
    }


def test_a_push_finds_a_multi_shard_gguf_in_a_configured_model_subfolder_across_reloads(
        nodes, tmp_path, monkeypatch, capsys):
    """A multi-shard GGUF living in a subfolder of model_dirs (as sync-models
    adds) is used by split loads via segment_dirs: once a config reload adds
    it, push --verify-only exits 0 and push sends nothing."""
    from gmlx.cluster.listener import LOOPBACK
    from gmlx.config import ModelCfg, ServerCfg
    from gmlx.serve import bridge_vlm
    from gmlx.serve.patches import cluster as sc
    from test_residency import make_pool

    a, b = nodes
    b.listener.stop()
    b.listener = None
    src_dir = tmp_path / "src"
    models_root = tmp_path / "models"
    sub = models_root / "org__repo"
    models_root.mkdir()
    names = [f"big-{i:05d}-of-00002.gguf" for i in (1, 2)]
    src_shards = [_gguf(src_dir / n, i + 10) for i, n in enumerate(names)]
    for i, n in enumerate(names):
        _gguf(sub / n, i + 10)

    started = ServerCfg(
        model_dirs=[str(models_root)],
        cluster=ClusterCfg(name="beta", port=0, bind="thunderbolt"),
    )
    monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", started)
    monkeypatch.setattr(bridge_vlm, "_RESOLVED_MODELS", {})
    _, pool, _ = make_pool(64, {})
    node = sc.start_cluster(started, pool, home=b.home, addresses=[LOOPBACK])
    assert node is not None
    try:
        beta_id = a.home.find("beta").node_id
        a.home.update_address(beta_id, LOOPBACK, node.listener.port)
        monkeypatch.setattr(pairing, "default_home", lambda: a.home.path)
        monkeypatch.setattr(identity, "default_name", lambda: "alpha")
        cfg_a = tmp_path / "alpha.yaml"
        cfg_a.write_text(json.dumps({"cluster": {"name": "alpha"}}))
        args = ["push", src_shards[0], "--to", "beta", "--config", str(cfg_a)]

        # Before reload, beta has no configured model in sub, so --verify-only exits 1.
        assert cli.cmd_cluster([*args, "--verify-only"]) == 1
        assert capsys.readouterr().out == f"beta does not hold {names[0]}\n"

        # Simulate sync-models + config reload adding the multi-shard model in sub.
        reloaded = ServerCfg(
            model_dirs=[str(models_root)],
            models={"big": ModelCfg(id="big", path=str(sub / names[0]))},
            cluster=started.cluster,
        )
        monkeypatch.setattr(bridge_vlm, "_SERVER_CFG", reloaded)
        monkeypatch.setattr(
            bridge_vlm,
            "_RESOLVED_MODELS",
            {"big": SimpleNamespace(path=str(sub / names[0]))},
        )

        # After reload, --verify-only exits 0 and push sends nothing.
        assert cli.cmd_cluster([*args, "--verify-only"]) == 0
        assert capsys.readouterr().out == (
            f"beta holds {names[0]} already, in another of its model folders; "
            "nothing was sent\n"
        )
        assert cli.cmd_cluster(args) == 0
        assert capsys.readouterr().out == (
            f"beta holds {names[0]} already, in another of its model folders; "
            "nothing was sent\n"
        )
        assert sorted(os.listdir(models_root)) == ["org__repo"]
    finally:
        node.stop()

    # Fallback (held_dirs=None, config given) also finds the configured subfolder
    # and ignores missing relative model paths instead of pulling in os.getcwd().
    fallback_cfg = ServerCfg(
        model_dirs=[str(models_root)],
        models={
            "big": ModelCfg(id="big", path=f"org__repo/{names[0]}"),
            "ghost": ModelCfg(id="ghost", path="nonexistent-relative.gguf"),
        },
        cluster=started.cluster,
    )
    rx_fb = push.Receiver(
        SimpleNamespace(handle=lambda *a: None, on_session_end=lambda *a: None),
        str(models_root),
        0,
        model_dirs=fallback_cfg.model_dirs,
        config=fallback_cfg,
    )
    held_dirs = rx_fb._held_dirs()
    assert str(sub) in held_dirs
    assert os.path.abspath(os.getcwd()) not in held_dirs
