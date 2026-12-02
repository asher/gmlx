"""`gmlx cluster push` between two nodes in this process over loopback:
where a pushed file lands, the names and the disk space a push is
refused for, a push that resumes from its part file, and a file a push
never overwrites. Chunks are a few KiB, so a small GGUF takes many."""
from __future__ import annotations

import json
import os
import threading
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


def test_a_push_lands_in_the_push_folder_under_its_name(pushing, tmp_path):
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    before = sorted(os.listdir(tmp_path))
    got = _send(p, src)
    size = os.path.getsize(src)
    assert got == {"have": False, "sent": size, "resumed": 0,
                   "path": os.path.join(tilde(str(p.folder)), "tiny.gguf")}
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
    (["out.gguf"], "out.gguf resolves outside {folder}"),
    (["big-00002-of-00002.gguf", "big-00001-of-00002.gguf"],
     "the files named (big-00002-of-00002.gguf, big-00001-of-00002.gguf) are not one "
     "GGUF's: its one file, or every shard of a split one in order"),
    (["big-00001-of-00002.gguf"],
     "the files named (big-00001-of-00002.gguf) are not one GGUF's: its one file, or every "
     "shard of a split one in order"),
], ids=["parent", "folder", "dot-dot", "newline", "not-gguf", "link-outside", "out-of-order",
        "one-shard"])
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
        f"beta: no room for tiny.gguf in {tilde(str(p.folder))}: it needs 20.0 GB, {size} "
        f"bytes still to come and 20.0 GB kept free (cluster.push_reserve_gb), and the disk "
        f"has 20.0 GB free")
    assert os.listdir(p.folder) == []
    free["bytes"] += 1
    assert _send(p, src)["sent"] == size


def test_a_push_resumes_from_the_verified_length_of_its_part_file(pushing):
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    data, size = Path(src).read_bytes(), os.path.getsize(src)
    with pytest.raises(_Stop):
        _send(p, src, on_progress=_stop_after(3 * CHUNK))
    part = p.folder / "tiny.gguf.part"
    record = json.loads((p.folder / "tiny.gguf.part.json").read_text())
    # Three chunks written, two of them synced and recorded.
    assert part.read_bytes() == data[:3 * CHUNK]
    assert record == {"identity": gguf_identity(src), "files": [
        {"name": "tiny.gguf", "size": size, "verified": 2 * CHUNK}]}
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
        assert json.loads((p.folder / "tiny.gguf.part.json").read_text())["identity"] == (
            gguf_identity(other))
    else:
        p.folder.mkdir()
        (p.folder / "tiny.gguf.part").write_bytes(Path(src).read_bytes()[:3 * CHUNK])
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
        assert got == {"have": True, "sent": 0, "resumed": 0,
                       "path": os.path.join(tilde(str(p.folder)), "tiny.gguf")}
        assert dest.stat().st_mtime_ns == mtime
        return
    with pytest.raises(ClusterRemoteError) as e:
        _send(p, src, on_progress=progress)
    folder = tilde(str(p.folder))
    assert e.value.status == Status.E_REFUSED
    assert e.value.message == "beta: " + {
        "other-gguf": "tiny.gguf on beta is another file of the same size; a push never "
                      "overwrites a file: remove or rename it there first",
        "other-size": f"tiny.gguf on beta is another file ({len(old_bytes)} bytes, {size} "
                      "bytes sent); a push never overwrites a file: remove or rename it "
                      "there first",
        "appears": f"tiny.gguf appeared in {folder} during the push; a push never "
                   "overwrites a file, so the copy received stays in tiny.gguf.part"}[there]
    assert dest.read_bytes() == old_bytes
    if there == "appears":
        assert (p.folder / "tiny.gguf.part").read_bytes() == Path(src).read_bytes()
    else:
        assert os.listdir(p.folder) == ["tiny.gguf"]


def test_a_name_another_link_is_pushing_is_busy_until_that_push_ends(pushing):
    p = pushing
    src = _gguf(p.src / "tiny.gguf", 1)
    meta = {"identity": gguf_identity(src), "files": [
        {"name": "tiny.gguf", "size": os.path.getsize(src)}]}
    first, second = p.a.link_to(p.b), p.a.link_to(p.b)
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
        if any(str(x).endswith(".part") for x in paths):
            assert heard.wait(60)        # a CONTINUE reached the sender first
        return real(paths)

    def on_continue(state, nbytes):
        said.append((state, nbytes))
        heard.set()

    monkeypatch.setattr(identity, "shards_identity", held)
    got = _send(p, src, on_continue=on_continue)
    assert got["sent"] == os.path.getsize(src)
    assert said[0] == (P.STATE_WRITING, os.path.getsize(src))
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
    where = os.path.join(tilde(str(p.folder)), "tiny.gguf")
    args = ["push", src, "--config", str(cfg)]
    assert cli.cmd_cluster([*args, "--verify-only"]) == 1
    p.b.settle()
    assert capsys.readouterr().out == "beta does not hold tiny.gguf\n"
    assert not p.folder.exists()
    assert cli.cmd_cluster(args) == 0
    p.b.settle()
    assert capsys.readouterr().out == (
        f"sent tiny.gguf to beta: {push.size_text(os.path.getsize(src))}; it is {where} "
        "there\n")
    assert cli.cmd_cluster([*args, "--to", "beta", "--verify-only"]) == 0
    p.b.settle()
    assert capsys.readouterr().out == (
        f"beta holds tiny.gguf already, at {where}; nothing was sent\n")
