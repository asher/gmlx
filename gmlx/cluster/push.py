"""``gmlx cluster push``: copy a GGUF to a paired Mac.

A push is three ops on one link. FILE_STAT names the files of the GGUF
(the file, or each shard of a split one) with their sizes, and its
identity (:func:`gmlx.cluster.identity.gguf_identity`); the receiver
answers that it holds the GGUF already, or with the byte each file is
sent from. FILE_DATA carries one chunk of one file and its CRC-32.
FILE_END has the receiver check the identity of what it received and
give the files their names, with a CONTINUE frame every
``CONTINUE_EVERY_S`` while it works.

The receiver (:class:`Receiver`, on the listener of a serving process)
writes in its push folder only (:func:`push_folder`), and under these
rules:

- A file keeps the sender's base name, which must end in ``.gguf``. A
  name with a folder in it, or one that resolves outside the push
  folder, is refused, and so is a list of names that is not one GGUF's.
- A name a file in any of this Mac's ``model_dirs`` holds, where a
  configured bare path would find it, makes the push a no-op when that
  file is the same GGUF and refuses it when it is another, so a pushed
  file never changes what a configured name loads.
- Before the first byte, the disk must hold the bytes still to come, the
  bytes the other pushes to that disk have still to come, and
  ``cluster.push_reserve_gb`` more; else the push is refused with the
  numbers.
- Data lands in ``NAME.part``. Beside it, ``FIRST.part.json`` records the
  identity and, for each file, the length that reached the disk and the
  CRC-32 of each ``CHUNK`` of it, synced every ``SYNC_EVERY`` bytes and
  at the end of the file. A push of the same GGUF reads each part back
  against those CRC-32s and resumes it from its first damaged chunk.
- A part takes its name only once the identity, read from the file this
  receiver wrote, checks, and never over a file: a name that holds the
  same GGUF makes the push a no-op, and one that holds another file
  refuses it.
- A refusal names the file, never the folder it is in.
"""
from __future__ import annotations

import contextlib
import errno
import fcntl
import json
import logging
import os
import re
import stat
import threading
import zlib
from dataclasses import dataclass
from typing import Any, Callable

from . import protocol
from .errors import CLOSING, ClusterProtocolError, Status
from .link import CONTINUE_EVERY_S
from .protocol import ROLE_FILE, Dtype, Frame, Op, Tensor

_log = logging.getLogger(__name__)

# The bytes of one FILE_DATA.
CHUNK = 64 << 20
# How many bytes of a part are written between two syncs of its record.
SYNC_EVERY = 1 << 30
PART = ".part"
RECORD = ".part.json"
SUFFIX = ".gguf"
GB = 1 << 30
MAX_FILES = 1024
# The longest file name macOS takes, in bytes; a record's temporary name
# must fit too.
NAME_MAX = 255
RECORD_MAX = 1 << 20
_TMP = ".tmp"
_IDENTITY = re.compile(r"[0-9a-f]{64}")
_U63 = (1 << 63) - 1
_NEVER = "a push never overwrites a file"


def push_folder(cfg) -> str | None:
    """The folder a push to this Mac writes in: ``cluster.push_dir``,
    else the first ``server.model_dirs`` entry, as an absolute path; None
    when neither is set."""
    first = cfg.cluster.push_dir or next(iter(getattr(cfg, "model_dirs", None) or ()), None)
    if not first:
        return None
    return os.path.abspath(os.path.expanduser(os.path.expandvars(str(first))))


class PushError(Exception):
    """A push op the receiver refuses, with the status of its reply."""

    def __init__(self, status: Status, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class FileSpec:
    name: str
    size: int


def size_text(n: int) -> str:
    """``n`` bytes for a person: in GB from 1 GB, else in MB from 1 MB,
    else in bytes."""
    if n >= GB:
        return f"{n / GB:.1f} GB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.1f} MB"
    return f"{n} bytes"


def _count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= _U63


def files_meta(meta: dict) -> tuple[str, list[FileSpec]]:
    """``(identity, files)`` of a FILE_STAT; E_PROTO for a malformed one."""
    identity, files = meta.get("identity"), meta.get("files")
    if not isinstance(identity, str) or not _IDENTITY.fullmatch(identity):
        raise PushError(Status.E_PROTO, "FILE_STAT names no GGUF identity")
    if not isinstance(files, list) or not 0 < len(files) <= MAX_FILES:
        raise PushError(Status.E_PROTO, f"FILE_STAT names 1 to {MAX_FILES} files")
    out = []
    for f in files:
        name = f.get("name") if isinstance(f, dict) else None
        size = f.get("size") if isinstance(f, dict) else None
        if not isinstance(name, str) or not _count(size):
            raise PushError(Status.E_PROTO, "each file of a FILE_STAT has a name and a size")
        out.append(FileSpec(name, size))
    return identity, out


def check_names(names: list[str], folder: str) -> None:
    """Refuse, with :class:`PushError`, names a push may not write in
    ``folder``: one with a folder in it or a character that does not
    print, one that does not end in ``.gguf``, one that resolves outside
    ``folder`` (its part file's name too), and a list that is not the one
    file of a GGUF or every shard of a split one, in order."""
    from gmlx.load.preflight import SPLIT_SHARD_RE
    from gmlx.safe_path import canonical, path_inside

    from .identity import shown

    home = canonical(folder)
    for name in names:
        if (name in ("", ".", "..") or os.path.basename(name) != name
                or not name.isprintable()):
            raise PushError(Status.E_REFUSED, f"{shown(name)!r} is not a file name; a push "
                                              "names a file, with no folder")
        if not name.lower().endswith(SUFFIX):
            raise PushError(Status.E_REFUSED,
                            f"{shown(name)} is not a GGUF; a push sends .gguf files only")
        if len((name + RECORD + _TMP).encode()) > NAME_MAX:
            raise PushError(Status.E_REFUSED, f"{shown(name)} is too long a name to receive")
        for n in (name, name + PART):
            if not path_inside(canonical(os.path.join(folder, n)), home):
                raise PushError(Status.E_REFUSED,
                                f"{shown(n)} resolves outside the push folder")
    m = SPLIT_SHARD_RE.search(names[0])
    total = int(m.group(2)) if m else 1
    want = ([names[0][:m.start()] + f"-{i:05d}-of-{total:05d}.gguf"
             for i in range(1, total + 1)] if m and total <= MAX_FILES else names[:1])
    if names != want:
        listed = ", ".join(shown(n) for n in names[:3]) + (", ..." if len(names) > 3 else "")
        raise PushError(Status.E_REFUSED, f"the files named ({listed}) are not one GGUF's: "
                                          "its one file, or every shard of a split one in "
                                          "order")


@dataclass
class _Push:
    """One link's push in progress: the files of one GGUF, each one's
    part file open, and how far each is written and synced."""

    key: tuple
    folder: str
    dir_fd: int
    identity: str
    files: list
    final: list        # the file holds its name already
    fds: list          # the part file of each file that does not
    written: list
    synced: list
    block: int         # the bytes each CRC-32 of the record covers
    crcs: list         # each file's CRC-32s of its whole blocks written
    run: list          # the CRC-32 of the block each file is writing
    tail: list         # and its bytes written
    dev: int           # the disk of the folder

    def close(self) -> None:
        for fd in self.fds:
            if fd is not None:
                os.close(fd)
        self.fds = [None] * len(self.files)
        os.close(self.dir_fd)

    def left(self) -> int:
        """The bytes still to come."""
        return sum(f.size - w for f, w, fin in zip(self.files, self.written, self.final)
                   if not fin)

    def feed(self, i: int, data, crc: int) -> None:
        """Count ``data``, written at the end of file ``i``, into its
        CRC-32s; ``crc`` is its own CRC-32."""
        view = memoryview(data).cast("B")
        if self.tail[i] == 0 and view.nbytes == self.block:
            self.crcs[i].append(crc)
            return
        while view.nbytes:
            piece = view[:self.block - self.tail[i]]
            self.run[i] = zlib.crc32(piece, self.run[i])
            self.tail[i] += piece.nbytes
            if self.tail[i] == self.block:
                self.crcs[i].append(self.run[i])
                self.run[i], self.tail[i] = 0, 0
            view = view[piece.nbytes:]

    def record(self) -> dict:
        """The record of what reached the disk. Called at a sync, where
        each file's synced length is its written one."""
        return {"identity": self.identity, "block": self.block,
                "files": [{"name": f.name, "size": f.size, "verified": v,
                           "crcs": [*c, *([r] if t else [])]}
                          for f, v, c, r, t in zip(self.files, self.synced, self.crcs,
                                                   self.run, self.tail)]}


def _free_bytes(folder: str) -> int:
    import shutil

    return shutil.disk_usage(folder).free


def _write_all(fd: int, data, at: int) -> None:
    view = memoryview(data).cast("B")
    while view.nbytes:
        n = os.pwrite(fd, view, at)
        view, at = view[n:], at + n


def _full_sync(fd: int) -> None:
    """Flush ``fd`` to the disk itself: F_FULLFSYNC on macOS, where fsync
    leaves the data in the drive's cache; fsync where it is missing or
    the volume refuses it."""
    full = getattr(fcntl, "F_FULLFSYNC", None)
    if full is not None:
        try:
            fcntl.fcntl(fd, full)
            return
        except OSError:
            pass
    os.fsync(fd)


def _rename_excl(src: str, dst: str, dir_fd: int) -> None:
    """Rename ``src`` to ``dst`` in the folder ``dir_fd``, never over a
    file: renameatx_np with RENAME_EXCL on macOS, renameat2 with
    RENAME_NOREPLACE on Linux. FileExistsError when ``dst`` is taken."""
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    fn, flag = getattr(libc, "renameatx_np", None), 0x4
    if fn is None:
        fn, flag = getattr(libc, "renameat2", None), 0x1
    if fn is None:
        raise OSError(errno.ENOTSUP, "this system has no rename that keeps a file")
    fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p,
                   ctypes.c_uint]
    fn.restype = ctypes.c_int
    if fn(dir_fd, os.fsencode(src), dir_fd, os.fsencode(dst), flag) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), dst)


def _same_file(a: os.stat_result, b: os.stat_result) -> bool:
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def _fd_path(fd: int) -> str:
    """A path that opens the file of ``fd`` again, whatever its name now."""
    return f"/dev/fd/{fd}"


def unfinished(folder: str | None) -> list[dict]:
    """The part files of pushes that did not finish in ``folder``: each
    one's ``name``, ``path`` and ``bytes``, by name. A push of the same
    GGUF resumes each."""
    from gmlx.safe_path import tilde

    out = []
    try:
        names = sorted(os.listdir(folder)) if folder else []
    except OSError:
        names = []
    for name in names:
        if not name.endswith(PART):
            continue
        try:
            st = os.stat(os.path.join(folder, name), follow_symlinks=False)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode):
            out.append({"name": name, "path": tilde(os.path.join(folder, name)),
                        "bytes": st.st_size})
    return out


class Receiver:
    """Takes the files paired Macs push to this one, served on ``listener``:
    FILE_STAT, FILE_DATA and FILE_END. ``folder`` is the push folder, None
    when this Mac has none, ``reserve_bytes`` the free disk space a push
    must leave, and ``model_dirs`` the folders a configured bare path is
    found in. ``free(folder)`` gives the free disk space, for tests."""

    def __init__(self, listener, folder: str | None, reserve_bytes: int, *,
                 model_dirs=(), free: Callable[[str], int] | None = None):
        self.listener = listener
        self.folder = folder
        self.reserve = max(0, int(reserve_bytes))
        self.model_dirs = [os.path.abspath(os.path.expanduser(os.path.expandvars(str(d))))
                           for d in model_dirs or () if d]
        self._free = free or _free_bytes
        self._lock = threading.Lock()
        # Held from a push's look at the free space until it is listed in
        # _pushes, so each push counts what the others have still to come.
        self._room = threading.Lock()
        self._pushes: dict = {}
        self._busy: dict = {}
        for op in (Op.FILE_STAT, Op.FILE_DATA, Op.FILE_END):
            listener.handle(op, self._serve)
        listener.on_session_end(self._drop)

    def _serve(self, s, req: Frame) -> Frame:
        op = protocol.op_name(req.op)
        try:
            if req.op == Op.FILE_STAT:
                return self._stat(s, req)
            if req.op == Op.FILE_DATA:
                return self._data(s, req)
            return self._end(s, req)
        except PushError as e:
            if e.status in CLOSING:
                self._drop(s)
            return req.reply(status=e.status,
                             meta={"error": f"{self.listener.name}: {e.message}"})
        except OSError as e:
            self._drop(s)
            full = e.errno in (errno.ENOSPC, errno.EDQUOT)
            _log.warning("cluster: %s from %s failed: %s", op, s.name, e)
            # The file's name only: the peer is not told this Mac's folders.
            said = e.strerror or type(e).__name__
            if e.filename is not None:
                said += f": {os.path.basename(os.fsdecode(e.filename))}"
            return req.reply(status=Status.E_NO_ROOM if full else Status.E_INTERNAL,
                             meta={"error": f"{self.listener.name}: {op} failed: {said}"})
        except Exception as e:  # noqa: BLE001 - the link stays up
            self._drop(s)
            _log.exception("cluster: %s from %s failed", op, s.name)
            return req.reply(status=Status.E_INTERNAL,
                             meta={"error": f"{self.listener.name}: {op} failed "
                                            f"({type(e).__name__}); its log says why"})

    def _drop(self, s) -> None:
        """End the push of ``s``'s link, if any. Its part files and record
        stay for the next push of the same GGUF."""
        with self._lock:
            push = self._pushes.pop(s, None)
            if push is not None and self._busy.get(push.key) is s:
                del self._busy[push.key]
        if push is not None:
            push.close()

    # FILE_STAT.

    def _stat(self, s, req: Frame) -> Frame:
        from gmlx.safe_path import folded, tilde

        meta = req.meta or {}
        identity, files = files_meta(meta)
        check = meta.get("check") is True
        self._drop(s)
        folder = self.folder
        if folder is None:
            raise PushError(Status.E_REFUSED, "this Mac has no folder for pushed files: set "
                                              "cluster.push_dir or server.model_dirs there")
        check_names([f.name for f in files], folder)
        shown_folder = tilde(folder)
        # A push holds its name from before it looks at the folder until
        # its link's push ends, so no two links write one name.
        key = (folder, folded(files[0].name))
        if not check:
            self._claim(s, key, files[0].name)
        out = None
        try:
            # Reading a part back takes a while: CONTINUE frames keep the
            # sender's request alive.
            out = self._while_writing(
                s, req, sum(f.size for f in files),
                lambda: self._stat_in(s, req, key, folder, shown_folder, identity, files,
                                      check))
        finally:
            if not check and not isinstance(out, _Push):
                self._release(s, key)
        if isinstance(out, _Push):
            return req.reply(meta={"have": False, "offsets": list(out.written),
                                   "folder": shown_folder})
        return out

    def _claim(self, s, key: tuple, name: str) -> None:
        with self._lock:
            other = self._busy.get(key)
            if other is not None and other is not s:
                raise PushError(Status.E_BUSY, f"{name} is being received from {other.name}")
            self._busy[key] = s

    def _release(self, s, key: tuple) -> None:
        with self._lock:
            if self._busy.get(key) is s:
                del self._busy[key]

    def _stat_in(self, s, req, key, folder, shown_folder, identity, files, check):
        """The push :meth:`_stat` starts, or its reply when it starts none."""
        from gmlx.safe_path import tilde

        there = self._elsewhere(folder, identity, files)
        if there is not None:
            return req.reply(meta={"have": True, "path": tilde(there)})
        if check and not os.path.isdir(folder):
            return req.reply(meta={"have": False, "offsets": [0] * len(files),
                                   "need": sum(f.size for f in files), "free": None,
                                   "reserve": self.reserve, "folder": shown_folder})
        os.makedirs(folder, exist_ok=True)
        dir_fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        push = None
        try:
            final, offsets, block, sums = self._where(dir_fd, folder, identity, files, check)
            if all(final):
                return req.reply(meta={"have": True,
                                       "path": os.path.join(shown_folder, files[0].name)})
            need = sum(f.size - off for f, off in zip(files, offsets))
            if check:
                return req.reply(meta={"have": False, "offsets": offsets, "need": need,
                                       "free": self._free(folder), "reserve": self.reserve,
                                       "folder": shown_folder})
            with self._room:
                free = self._free(folder)
                others = self._in_flight(s, os.fstat(dir_fd).st_dev)
                if need + others + self.reserve > free:
                    raise PushError(Status.E_NO_ROOM, (
                        f"no room for {files[0].name}: it needs "
                        f"{size_text(need + others + self.reserve)}, {size_text(need)} still "
                        "to come"
                        + (f", {size_text(others)} the other pushes to that disk have still "
                           "to come" if others else "")
                        + f" and {size_text(self.reserve)} kept free "
                        f"(cluster.push_reserve_gb), and the disk has {size_text(free)} free"))
                push = self._open(s, key, dir_fd, identity, files, final, offsets, block,
                                  sums)
        finally:
            if push is None:             # else the push holds the folder open
                os.close(dir_fd)
        return push

    def _in_flight(self, s, dev: int) -> int:
        """The bytes the pushes of links other than ``s`` to the disk
        ``dev`` have still to come."""
        with self._lock:
            pushes = [p for k, p in self._pushes.items() if k is not s]
        return sum(p.left() for p in pushes if p.dev == dev)

    def _elsewhere(self, folder: str, identity: str, files: list) -> str | None:
        """The path of the GGUF that a configured bare path of these names
        finds in a model folder of this Mac other than the push folder,
        when it is this GGUF; None when no such folder holds any of the
        names. Refuses when one holds another file."""
        from .identity import shards_identity

        try:
            home = os.stat(folder)
        except OSError:
            home = None
        for d in self.model_dirs:
            try:
                st = os.stat(d)
            except OSError:
                continue
            if home is not None and _same_file(st, home):
                continue
            held = [f.name for f in files if os.path.lexists(os.path.join(d, f.name))]
            if not held:
                continue
            paths = [os.path.join(d, f.name) for f in files]
            same = False
            if len(held) == len(files):
                try:
                    same = (all(os.stat(p).st_size == f.size for p, f in zip(paths, files))
                            and shards_identity(paths) == identity)
                except Exception:  # noqa: BLE001 - a file that is no GGUF is another file
                    same = False
            if same:
                return paths[0]
            _log.warning("cluster: a push of %s is refused: %s is another file of that name",
                         files[0].name, os.path.join(d, held[0]))
            raise PushError(Status.E_REFUSED, (
                f"{held[0]} on {self.listener.name} is another file in one of its "
                "model_dirs; a push never takes a name a model there loads: remove or rename "
                "it there first"))
        return None

    def _where(self, dir_fd: int, folder: str, identity: str, files: list, check: bool):
        """``(final, offsets, block, sums)``: whether each file holds its
        name already, the byte to send it from, the bytes each CRC-32 of
        the record covers, and the CRC-32s each resumed part keeps. Each
        part is read back against its record. Refuses a name that holds
        another file, and a GGUF some of whose files hold their names
        though no push of it placed them."""
        from .identity import shards_identity

        me = self.listener.name
        final = []
        for f in files:
            try:
                st = os.stat(f.name, dir_fd=dir_fd)
            except FileNotFoundError:
                final.append(False)
                continue
            if not stat.S_ISREG(st.st_mode) or st.st_size != f.size:
                there = f"{st.st_size} bytes" if stat.S_ISREG(st.st_mode) else "not a file"
                raise PushError(Status.E_REFUSED, (
                    f"{f.name} on {me} is another file ({there}, {f.size} bytes sent); "
                    f"{_NEVER}: remove or rename it there first"))
            final.append(True)
        if all(final):
            try:
                same = shards_identity([os.path.join(folder, f.name) for f in files]) == identity
            except Exception:  # noqa: BLE001 - a file that is no GGUF is another file
                same = False
            if not same:
                raise PushError(Status.E_REFUSED, (
                    f"{files[0].name} on {me} is another file of the same size; {_NEVER}: "
                    "remove or rename it there first"))
            if not check:
                self._tidy(dir_fd, folder, identity, files)
            return final, [f.size for f in files], CHUNK, [None] * len(files)
        rec = self._record(folder, files[0].name)
        kept = (rec is not None and rec.get("identity") == identity
                and _count(rec.get("block")) and rec["block"] > 0
                and isinstance(rec.get("files"), list)
                and [(r.get("name"), r.get("size")) if isinstance(r, dict) else None
                     for r in rec["files"]] == [(f.name, f.size) for f in files])
        for i, f in enumerate(files):
            # A file placed by a push of this GGUF that stopped before
            # placing the rest; any other is not this push's to keep.
            if final[i] and not (kept and rec["files"][i].get("verified") == f.size):
                raise PushError(Status.E_REFUSED, (
                    f"{f.name} on {me} was there before this push, and the other files of "
                    f"its GGUF are not; {_NEVER}: remove or rename it there first"))
        block = rec["block"] if kept else CHUNK
        offsets: list = []
        sums: list = []
        for i, f in enumerate(files):
            if final[i]:
                offsets.append(f.size)
                sums.append(None)
                continue
            got = rec["files"][i] if kept else {}
            verified, crcs = got.get("verified"), got.get("crcs")
            try:
                length = os.stat(f.name + PART, dir_fd=dir_fd, follow_symlinks=False).st_size
            except FileNotFoundError:
                length = -1
            ok = (_count(verified) and verified <= min(length, f.size)
                  and isinstance(crcs, list) and len(crcs) == -(-verified // block)
                  and all(_count(c) and c <= 0xFFFFFFFF for c in crcs))
            if not ok:
                offsets.append(0)
                sums.append([])
                continue
            good, kept_crcs = self._read_back(dir_fd, f.name + PART, verified, block, crcs)
            offsets.append(good)
            sums.append(kept_crcs)
        return final, offsets, block, sums

    @staticmethod
    def _read_back(dir_fd: int, part: str, verified: int, block: int,
                   crcs: list) -> tuple[int, list]:
        """``(length, crcs)``: the bytes of ``part`` before its first block
        whose CRC-32 is not the recorded one, and the CRC-32s of the blocks
        before it."""
        try:
            fd = os.open(part, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
                         dir_fd=dir_fd)
        except OSError:
            return 0, []
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return 0, []
            at = 0
            for k, want in enumerate(crcs):
                n = min(block, verified - at)
                crc, got = 0, 0
                while got < n:
                    data = os.pread(fd, min(n - got, 8 << 20), at + got)
                    if not data:
                        return at, crcs[:k]
                    crc = zlib.crc32(data, crc)
                    got += len(data)
                if crc != want:
                    return at, crcs[:k]
                at += n
            return verified, list(crcs)
        finally:
            os.close(fd)

    def _tidy(self, dir_fd: int, folder: str, identity: str, files: list) -> None:
        """For a GGUF whose files hold their names: remove each part file
        that is the file now named, or holds the same GGUF in its place,
        which a push that stopped between the two leaves, and the record."""
        from .identity import shards_identity

        for f in files:
            try:
                pst = os.stat(f.name + PART, dir_fd=dir_fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(pst.st_mode):
                continue
            same = _same_file(pst, os.stat(f.name, dir_fd=dir_fd, follow_symlinks=False))
            if not same and pst.st_size == f.size:
                paths = [os.path.join(folder, g.name + PART if g is f else g.name)
                         for g in files]
                try:
                    same = shards_identity(paths) == identity
                except Exception:  # noqa: BLE001 - what is no GGUF is another file
                    same = False
            if same:
                os.unlink(f.name + PART, dir_fd=dir_fd)
        rec = self._record(folder, files[0].name)
        if rec is not None and rec.get("identity") == identity:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(files[0].name + RECORD, dir_fd=dir_fd)

    def _record(self, folder: str, first: str) -> dict | None:
        from gmlx.safe_path import read_json_object

        return read_json_object(os.path.join(folder, first + RECORD), RECORD_MAX)

    def _open(self, s, key, dir_fd, identity, files, final, offsets, block, sums) -> _Push:
        """The push of ``s``'s link, with each part file open and cut to
        the length it resumes from, and its record written. It holds
        ``dir_fd`` once made."""
        fds: list = []
        try:
            for f, fin, off in zip(files, final, offsets):
                fds.append(None if fin else self._open_part(dir_fd, f.name, off))
            crcs = [list(c[:off // block]) if c else [] for c, off in zip(sums, offsets)]
            tail = [0 if fin else off % block for fin, off in zip(final, offsets)]
            run = [c[-1] if t else 0 for c, t in zip(sums, tail)]
            push = _Push(key, self.folder, dir_fd, identity, list(files), list(final), fds,
                         list(offsets), list(offsets), block, crcs, run, tail,
                         os.fstat(dir_fd).st_dev)
            self._write_record(push)
        except BaseException:
            for fd in fds:
                if fd is not None:
                    os.close(fd)
            raise
        with self._lock:
            self._pushes[s] = push
        return push

    def _open_part(self, dir_fd: int, name: str, offset: int) -> int:
        part = name + PART
        refused = PushError(Status.E_REFUSED, f"{part} on {self.listener.name} is not a file")
        try:
            fd = os.open(part, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
                         | os.O_CLOEXEC, 0o644, dir_fd=dir_fd)
        except OSError as e:
            if e.errno in (errno.ELOOP, errno.ENXIO, errno.EISDIR):
                raise refused from None
            raise
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise refused
            os.ftruncate(fd, offset)
        except BaseException:
            os.close(fd)
            raise
        return fd

    def _write_record(self, push: _Push) -> None:
        """The push's record, replaced whole and on the disk before this
        returns."""
        name = push.files[0].name + RECORD
        tmp = name + _TMP
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW
                     | os.O_NONBLOCK | os.O_CLOEXEC, 0o644, dir_fd=push.dir_fd)
        try:
            _write_all(fd, json.dumps(push.record()).encode(), 0)
            _full_sync(fd)
        finally:
            os.close(fd)
        os.rename(tmp, name, src_dir_fd=push.dir_fd, dst_dir_fd=push.dir_fd)
        with contextlib.suppress(OSError):  # a volume that syncs no folder
            os.fsync(push.dir_fd)

    # FILE_DATA.

    def _data(self, s, req: Frame) -> Frame:
        with self._lock:
            push = self._pushes.get(s)
        if push is None:
            raise PushError(Status.E_PROTO, "FILE_DATA before a FILE_STAT on this link")
        meta = req.meta or {}
        i, at, crc = meta.get("file"), meta.get("offset"), meta.get("crc32")
        if not (_count(i) and i < len(push.files)) or push.final[i]:
            raise PushError(Status.E_PROTO, f"FILE_DATA names file {i!r}, which this push "
                                            "does not write")
        if not _count(at) or not _count(crc):
            raise PushError(Status.E_PROTO, "FILE_DATA names no offset and CRC-32")
        if (len(req.tensors) != 1 or req.tensors[0].role != ROLE_FILE
                or req.tensors[0].dtype != Dtype.UINT8 or len(req.tensors[0].shape) != 1):
            raise PushError(Status.E_PROTO, "FILE_DATA carries one uint8 tensor of file bytes")
        f, data = push.files[i], req.tensors[0].data
        n = req.tensors[0].nbytes
        if n > CHUNK:
            raise PushError(Status.E_PROTO, f"FILE_DATA of {n} bytes, more than one chunk "
                                            f"({CHUNK} bytes)")
        if at != push.written[i]:
            raise PushError(Status.E_PROTO, f"FILE_DATA at byte {at} of {f.name}, where "
                                            f"{push.written[i]} are written")
        if at + n > f.size:
            raise PushError(Status.E_PROTO, f"FILE_DATA past the end of {f.name}: byte "
                                            f"{at + n} of {f.size}")
        if zlib.crc32(data) != crc:
            raise PushError(Status.E_PROTO, f"the chunk of {f.name} at byte {at} arrived "
                                            "damaged: its CRC-32 does not match")
        _write_all(push.fds[i], data, at)
        push.feed(i, data, crc)
        push.written[i] = at + n
        if push.written[i] == f.size or push.written[i] - push.synced[i] >= SYNC_EVERY:
            _full_sync(push.fds[i])
            push.synced[i] = push.written[i]
            self._write_record(push)
        return req.reply(meta={"bytes": push.written[i]})

    # FILE_END.

    def _end(self, s, req: Frame) -> Frame:
        with self._lock:
            push = self._pushes.get(s)
        if push is None:
            raise PushError(Status.E_PROTO, "FILE_END before a FILE_STAT on this link")
        if (req.meta or {}).get("identity") != push.identity:
            raise PushError(Status.E_PROTO, "FILE_END names another GGUF than its FILE_STAT")
        for f, got in zip(push.files, push.written):
            if got != f.size:
                raise PushError(Status.E_PROTO,
                                f"FILE_END with {got} of {f.size} bytes of {f.name} received")
        total = sum(f.size for f in push.files)
        path = self._while_writing(s, req, total, lambda: self._finish(s, push))
        return req.reply(meta={"path": path, "bytes": total})

    def _while_writing(self, s, req: Frame, nbytes: int, fn: Callable[[], Any]) -> Any:
        """``fn()``, run on a thread of its own while this one sends a
        CONTINUE in state writing every CONTINUE_EVERY_S."""
        done = threading.Event()
        box: dict = {}

        def run() -> None:
            try:
                box["out"] = fn()
            except BaseException as e:  # noqa: BLE001 - to the request
                box["error"] = e
            finally:
                done.set()

        threading.Thread(target=run, daemon=True, name="gmlx-push-work").start()
        stall = self.listener.timeouts.timeout_s
        try:
            while not done.wait(CONTINUE_EVERY_S):
                s.conn.send(protocol.continue_frame(req, protocol.STATE_WRITING, nbytes),
                            deadline=None, stall_s=stall)
        except BaseException:
            done.wait()
            raise
        if "error" in box:
            raise box["error"]
        return box["out"]

    def _finish(self, s, push: _Push) -> str:
        """Check the identity of the received files, read through the
        files this receiver wrote, and give each part its name; returns
        the first file's path. A copy whose identity is not the one sent
        is removed."""
        from gmlx.safe_path import tilde

        from .identity import shards_identity

        paths = [os.path.join(push.folder, f.name) if fin else _fd_path(fd)
                 for f, fin, fd in zip(push.files, push.final, push.fds)]
        try:
            got = shards_identity(paths)
        except Exception:  # noqa: BLE001 - what is no GGUF has no identity
            got = None
        first = push.files[0].name
        if got != push.identity:
            for f, fin in zip(push.files, push.final):
                if not fin:
                    os.unlink(f.name + PART, dir_fd=push.dir_fd)
            os.unlink(first + RECORD, dir_fd=push.dir_fd)
            kept = [f.name for f, fin in zip(push.files, push.final) if fin]
            self._drop(s)
            raise PushError(Status.E_REFUSED, (
                f"the copy of {first} received does not have the identity sent, and was "
                "removed" + (f"; {', '.join(kept)}, there before the push, is kept"
                             if kept else "")))
        try:
            elsewhere = self._elsewhere(push.folder, push.identity, push.files) is not None
        except PushError:
            elsewhere = True
        if elsewhere:
            raise PushError(Status.E_REFUSED, (
                f"{first} appeared in one of the model_dirs of {self.listener.name} during the "
                f"push; a push never takes a name a model there loads, so the copy received "
                f"stays in {first}{PART}"))
        for i, fin in enumerate(push.final):
            if not fin:
                self._place(push, i)
        os.unlink(first + RECORD, dir_fd=push.dir_fd)
        self._drop(s)
        return os.path.join(tilde(push.folder), first)

    def _place(self, push: _Push, i: int) -> None:
        """Give file ``i``'s part its name, never over a file, and only
        when the name then holds the file this receiver wrote."""
        name = push.files[i].name
        part, fd, me = name + PART, push.dir_fd, self.listener.name
        mine = os.fstat(push.fds[i])
        appeared = PushError(Status.E_REFUSED, (
            f"{name} appeared on {me} during the push; {_NEVER}, so the copy received stays "
            f"in {part}"))
        linked = True
        try:
            os.link(part, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
        except FileExistsError:
            raise appeared from None
        except OSError as e:
            if e.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM, errno.EXDEV,
                               errno.EMLINK):
                raise
            # A volume without hard links: a rename that keeps a file.
            linked = False
            try:
                _rename_excl(part, name, fd)
            except FileExistsError:
                raise appeared from None
        if not _same_file(os.stat(name, dir_fd=fd, follow_symlinks=False), mine):
            # What took the name is what replaced the part, not the copy.
            os.unlink(name, dir_fd=fd)
            raise PushError(Status.E_REFUSED, (
                f"{part} on {me} was replaced during the push, so {name} was not given to "
                "it; push it again"))
        if linked:
            os.unlink(part, dir_fd=fd)


# The sender.

def _read_exact(f, view: memoryview) -> None:
    got = 0
    while got < view.nbytes:
        n = f.readinto(view[got:])
        if not n:
            raise OSError(f"{f.name} ended at byte {f.tell()}, before its size")
        got += n


def send(link, path: str, *, check: bool = False,
         on_progress: Callable[[int, int], None] | None = None,
         on_continue: Callable[[str, int], None] | None = None) -> dict:
    """Push the GGUF at ``path``, every shard of a split one, over
    ``link``. Returns ``have`` (the peer held it already, so nothing was
    sent), ``sent`` (the bytes sent), ``resumed`` (the bytes the peer had
    kept from an earlier push) and ``path`` (where it is on the peer).
    With ``check`` nothing is written: ``have``, and else ``need``,
    ``free`` and ``reserve``, the bytes a push needs, the peer has free
    and keeps free. ``on_progress(sent, total)`` runs after each chunk.
    Raises ClusterError for a refusal or a link failure, OSError for a
    file that cannot be read."""
    from gmlx.load.preflight import find_split_shards

    from .identity import shards_identity

    shards = find_split_shards(path)
    files = [FileSpec(os.path.basename(p), os.stat(p).st_size) for p in shards]
    identity = shards_identity(shards)
    meta: dict = {"identity": identity,
                  "files": [{"name": f.name, "size": f.size} for f in files]}
    if check:
        meta["check"] = True
    got = link.request(Op.FILE_STAT, meta=meta).meta or {}
    if got.get("have") is True:
        return {"have": True, "sent": 0, "resumed": 0, "path": str(got.get("path"))}
    offsets = got.get("offsets")
    if (not isinstance(offsets, list) or len(offsets) != len(files)
            or not all(_count(o) and o <= f.size for o, f in zip(offsets, files))):
        raise ClusterProtocolError(f"{link.peer}: FILE_STAT answered no offsets",
                                   peer=link.peer)
    resumed = sum(offsets)
    if check:
        return {"have": False, "resumed": resumed, "need": got.get("need"),
                "free": got.get("free"), "reserve": got.get("reserve"),
                "folder": got.get("folder")}
    total = sum(f.size for f in files) - resumed
    buf = memoryview(bytearray(max(1, min(CHUNK, total))))
    sent = 0
    for i, (p, f, at) in enumerate(zip(shards, files, offsets)):
        if at >= f.size:
            continue
        with open(p, "rb") as fh:
            fh.seek(at)
            while at < f.size:
                view = buf[:min(buf.nbytes, f.size - at)]
                _read_exact(fh, view)
                link.request(Op.FILE_DATA,
                             meta={"file": i, "offset": at, "crc32": zlib.crc32(view)},
                             tensors=[Tensor(ROLE_FILE, Dtype.UINT8, (view.nbytes,), view)])
                at += view.nbytes
                sent += view.nbytes
                if on_progress is not None:
                    on_progress(sent, total)
    end = link.request(Op.FILE_END, meta={"identity": identity}, on_continue=on_continue)
    return {"have": False, "sent": sent, "resumed": resumed,
            "path": str((end.meta or {}).get("path"))}
