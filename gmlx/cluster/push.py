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
- Before the first byte, the disk must hold the bytes still to come and
  ``cluster.push_reserve_gb`` more; else the push is refused with both
  numbers.
- Data lands in ``NAME.part``. Beside it, ``FIRST.part.json`` records the
  identity and, for each file, the length that reached the disk, synced
  every ``SYNC_EVERY`` bytes and at the end of the file. A push of the
  same GGUF resumes each part from that length.
- A part takes its name only once the identity checks, and never over a
  file: a name that holds the same GGUF makes the push a no-op, and one
  that holds another file refuses it.
"""
from __future__ import annotations

import errno
import json
import logging
import os
import re
import stat
import threading
import zlib
from dataclasses import dataclass
from typing import Callable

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
    from gmlx.safe_path import canonical, path_inside, tilde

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
                                f"{shown(n)} resolves outside {tilde(home)}")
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

    def close(self) -> None:
        for fd in self.fds:
            if fd is not None:
                os.close(fd)
        self.fds = [None] * len(self.files)
        os.close(self.dir_fd)

    def record(self) -> dict:
        return {"identity": self.identity,
                "files": [{"name": f.name, "size": f.size, "verified": v}
                          for f, v in zip(self.files, self.synced)]}


def _free_bytes(folder: str) -> int:
    import shutil

    return shutil.disk_usage(folder).free


def _write_all(fd: int, data, at: int) -> None:
    view = memoryview(data).cast("B")
    while view.nbytes:
        n = os.pwrite(fd, view, at)
        view, at = view[n:], at + n


def _exists(name: str, dir_fd: int) -> bool:
    try:
        os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return False
    return True


class Receiver:
    """Takes the files paired Macs push to this one, served on ``listener``:
    FILE_STAT, FILE_DATA and FILE_END. ``folder`` is the push folder, None
    when this Mac has none, and ``reserve_bytes`` the free disk space a
    push must leave. ``free(folder)`` gives the free disk space, for
    tests."""

    def __init__(self, listener, folder: str | None, reserve_bytes: int, *,
                 free: Callable[[str], int] | None = None):
        self.listener = listener
        self.folder = folder
        self.reserve = max(0, int(reserve_bytes))
        self._free = free or _free_bytes
        self._lock = threading.Lock()
        self._pushes: dict = {}
        self._busy: dict = {}
        for op in (Op.FILE_STAT, Op.FILE_DATA, Op.FILE_END):
            listener.handle(op, self._serve)
        listener.on_session_end(self._drop)

    def _serve(self, s, req: Frame) -> Frame:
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
            _log.warning("cluster: %s from %s failed: %s", protocol.op_name(req.op), s.name, e)
            return req.reply(status=Status.E_NO_ROOM if full else Status.E_INTERNAL,
                             meta={"error": f"{self.listener.name}: "
                                            f"{protocol.op_name(req.op)} failed: {e}"})
        except Exception as e:  # noqa: BLE001 - the link stays up
            self._drop(s)
            _log.exception("cluster: %s from %s failed", protocol.op_name(req.op), s.name)
            return req.reply(status=Status.E_INTERNAL,
                             meta={"error": f"{self.listener.name}: "
                                            f"{protocol.op_name(req.op)} failed: {e}"})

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
        if check and not os.path.isdir(folder):
            return req.reply(meta={"have": False, "offsets": [0] * len(files),
                                   "need": sum(f.size for f in files), "free": None,
                                   "reserve": self.reserve, "folder": shown_folder})
        # A push holds its name from before it looks at the folder until
        # its link's push ends, so no two links write one name.
        key = (folder, folded(files[0].name))
        if not check:
            self._claim(s, key, files[0].name)
        out = None
        try:
            out = self._stat_in(s, req, key, folder, shown_folder, identity, files, check)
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
        os.makedirs(folder, exist_ok=True)
        dir_fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        push = None
        try:
            final, offsets = self._where(dir_fd, folder, identity, files)
            if all(final):
                return req.reply(meta={"have": True,
                                       "path": os.path.join(shown_folder, files[0].name)})
            need = sum(f.size - off for f, off in zip(files, offsets))
            free = self._free(folder)
            if check:
                return req.reply(meta={"have": False, "offsets": offsets, "need": need,
                                       "free": free, "reserve": self.reserve,
                                       "folder": shown_folder})
            if need + self.reserve > free:
                raise PushError(Status.E_NO_ROOM, (
                    f"no room for {files[0].name} in {shown_folder}: it needs "
                    f"{size_text(need + self.reserve)}, {size_text(need)} still to come and "
                    f"{size_text(self.reserve)} kept free (cluster.push_reserve_gb), and "
                    f"the disk has {size_text(free)} free"))
            push = self._open(s, key, dir_fd, folder, identity, files, final, offsets)
        finally:
            if push is None:             # else the push holds the folder open
                os.close(dir_fd)
        return push

    def _where(self, dir_fd: int, folder: str, identity: str, files: list):
        """``(final, offsets)``: whether each file holds its name already,
        and the byte to send it from. Refuses a name that holds another
        file."""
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
            return final, [f.size for f in files]
        rec = self._record(folder, files[0].name)
        kept = rec is not None and rec.get("identity") == identity and isinstance(
            rec.get("files"), list) and [
            (r.get("name"), r.get("size")) if isinstance(r, dict) else None
            for r in rec["files"]] == [(f.name, f.size) for f in files]
        offsets = []
        for i, f in enumerate(files):
            if final[i]:
                offsets.append(f.size)
                continue
            verified = rec["files"][i].get("verified") if kept else 0
            try:
                length = os.stat(f.name + PART, dir_fd=dir_fd, follow_symlinks=False).st_size
            except FileNotFoundError:
                length = -1
            ok = _count(verified) and verified <= min(length, f.size)
            offsets.append(verified if ok else 0)
        return final, offsets

    def _record(self, folder: str, first: str) -> dict | None:
        from gmlx.safe_path import read_json_object

        return read_json_object(os.path.join(folder, first + RECORD), RECORD_MAX)

    def _open(self, s, key, dir_fd, folder, identity, files, final, offsets) -> _Push:
        """The push of ``s``'s link, with each part file open and cut to
        the length it resumes from, and its record written. It holds
        ``dir_fd`` once made."""
        fds: list = []
        try:
            for f, fin, off in zip(files, final, offsets):
                fds.append(None if fin else self._open_part(dir_fd, folder, f.name, off))
            push = _Push(key, folder, dir_fd, identity, list(files), list(final), fds,
                         list(offsets), list(offsets))
            self._write_record(push)
        except BaseException:
            for fd in fds:
                if fd is not None:
                    os.close(fd)
            raise
        with self._lock:
            self._pushes[s] = push
        return push

    def _open_part(self, dir_fd: int, folder: str, name: str, offset: int) -> int:
        from gmlx.safe_path import tilde

        part = name + PART
        try:
            fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
                         | os.O_CLOEXEC, 0o644, dir_fd=dir_fd)
        except OSError as e:
            if e.errno in (errno.ELOOP, errno.ENXIO, errno.EISDIR):
                raise PushError(Status.E_REFUSED,
                                f"{part} in {tilde(folder)} is not a file") from None
            raise
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                raise PushError(Status.E_REFUSED, f"{part} in {tilde(folder)} is not a file")
            os.ftruncate(fd, offset)
        except BaseException:
            os.close(fd)
            raise
        return fd

    def _write_record(self, push: _Push) -> None:
        """The push's record, replaced whole."""
        name = push.files[0].name + RECORD
        tmp = name + _TMP
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW
                     | os.O_NONBLOCK | os.O_CLOEXEC, 0o644, dir_fd=push.dir_fd)
        try:
            _write_all(fd, json.dumps(push.record()).encode(), 0)
        finally:
            os.close(fd)
        os.rename(tmp, name, src_dir_fd=push.dir_fd, dst_dir_fd=push.dir_fd)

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
        push.written[i] = at + n
        if push.written[i] == f.size or push.written[i] - push.synced[i] >= SYNC_EVERY:
            os.fsync(push.fds[i])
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

    def _while_writing(self, s, req: Frame, nbytes: int, fn: Callable[[], str]) -> str:
        """``fn()``, run on a thread of its own while this one sends a
        CONTINUE in state writing every CONTINUE_EVERY_S."""
        done = threading.Event()
        box: dict = {}

        def run() -> None:
            try:
                box["out"] = fn()
            except BaseException as e:  # noqa: BLE001 - to the FILE_END
                box["error"] = e
            finally:
                done.set()

        threading.Thread(target=run, daemon=True, name="gmlx-push-end").start()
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
        """Check the identity of the received files and give each part its
        name; returns the first file's path. A copy whose identity is not
        the one sent is removed."""
        from gmlx.safe_path import tilde

        from .identity import shards_identity

        names = [f.name if fin else f.name + PART for f, fin in zip(push.files, push.final)]
        try:
            got = shards_identity([os.path.join(push.folder, n) for n in names])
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
        for f, fin in zip(push.files, push.final):
            if not fin:
                self._place(push, f.name)
        os.unlink(first + RECORD, dir_fd=push.dir_fd)
        self._drop(s)
        return os.path.join(tilde(push.folder), first)

    def _place(self, push: _Push, name: str) -> None:
        """Give ``NAME.part`` its name, never over a file."""
        from gmlx.safe_path import tilde

        part, fd = name + PART, push.dir_fd
        appeared = PushError(Status.E_REFUSED, (
            f"{name} appeared in {tilde(push.folder)} during the push; {_NEVER}, so the copy "
            f"received stays in {part}"))
        try:
            os.link(part, name, src_dir_fd=fd, dst_dir_fd=fd)
        except FileExistsError:
            raise appeared from None
        except OSError as e:
            if e.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM, errno.EXDEV,
                               errno.EMLINK):
                raise
            # A volume without hard links: a rename, once the name is free.
            if _exists(name, fd):
                raise appeared from None
            os.rename(part, name, src_dir_fd=fd, dst_dir_fd=fd)
            return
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
