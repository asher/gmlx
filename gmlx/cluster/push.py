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

- A file keeps the sender's base name, which must end in ``.gguf`` and
  must not start with a dot. A name with a folder in it, or one that
  resolves outside the push folder, is refused, and so is a list of
  names that is not one GGUF's. A FILE_STAT or FILE_END reply names no
  folder of this Mac: a file held already or placed is named by its name
  alone. Only a refusal the user acts on there names a path.
- A model folder of this Mac (``model_dirs``) that holds the same GGUF
  under the names sent makes the push a no-op. A push that would change
  what a bare path loads, as ``gmlx.config.resolve_path`` finds it over
  ``model_dirs`` and the working folder, is refused. So is one after
  which a model id the server's ``discover`` scans give now would load
  another file, or open another one in place of a file its load opens
  now beside it (mmproj or speech encoder, drafter, speech companion,
  indexer sidecar, encoder, VAE), each found as its load finds it,
  checked once every byte is in; and one whose scan fails or cannot
  read a folder or a file it lists. An id that is only renamed or gone,
  or whose load would find a file where it finds none now, is not
  refused.
- A link that holds a push and sends no FILE op for ``cluster.timeout_s``
  gives its names up to the next push that names one of them, and its
  bytes still to come to the next push to its disk, and is hung up: its
  sender lost power or its link died half open. A ``--verify-only``
  check ends no link; it only leaves such a link's bytes out of its count.
  Its part and record stay, so a rerun resumes. A part or record no
  push has written for ``PART_MAX_AGE_S`` is removed when a push starts
  in that folder, unless a push holds its name, or it is a record and a
  file it marks as placed holds its name; nothing runs on a timer.
- Before the first byte, the disk must hold the bytes still to come, the
  bytes the other pushes to that disk have still to come, and
  ``cluster.push_reserve_gb`` more; else the push is refused with the
  numbers.
- Data lands in ``NAME.push.part``, a name no download writes (one of
  ``gmlx pull`` is ``NAME.part``). Beside it, ``FIRST.push.json`` records
  the identity and, for each file, the length that reached the disk and
  the CRC-32 of each ``CHUNK`` of it, synced every ``SYNC_EVERY`` bytes
  and at the end of the file. A push of the same GGUF reads each part back
  against those CRC-32s and resumes it from its first damaged chunk.
- A part takes its name only once the identity, read from the file this
  receiver wrote, checks, and never over a file: a name that holds the
  same GGUF makes the push a no-op, and one that holds another file
  refuses it.
- A refusal names the file sent. One that keeps a model id from loading
  another file names the path of the file it loads now too, and one
  whose scan fails names what the scan could not read.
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
import time
import zlib
from dataclasses import dataclass
from typing import Any, Callable

from . import protocol
from .errors import CLOSING, ClusterLinkError, ClusterProtocolError, Status
from .link import CONTINUE_EVERY_S
from .protocol import ROLE_FILE, Dtype, Flag, Frame, Op, Tensor

_log = logging.getLogger(__name__)

# The bytes of one FILE_DATA.
CHUNK = 64 << 20
# How many bytes of a part are written between two syncs of its record.
SYNC_EVERY = 1 << 30
PART = ".push.part"
RECORD = ".push.json"
SUFFIX = ".gguf"
GB = 1 << 30
MAX_FILES = 1024
# A part file or record that no push has written for this long is removed
# by the next push to the folder, unless a push holds its name.
PART_MAX_AGE_S = 7 * 86400
# The longest file name macOS takes, in bytes; a record's temporary name
# must fit too.
NAME_MAX = 255
RECORD_MAX = 1 << 20
_TMP = ".tmp"
_IDENTITY = re.compile(r"[0-9a-f]{64}")
_U63 = (1 << 63) - 1
_NEVER = "a push never overwrites a file"
_APPLE_DOUBLE = b"\x00\x05\x16\x07"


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
    print, one that starts with a dot (a hidden name, ``.gguf`` alone
    too), one that does not end in ``.gguf``, one that resolves outside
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
        if name.startswith("."):
            raise PushError(Status.E_REFUSED, f"{shown(name)!r} is a hidden name; a push "
                                              "sends a GGUF whose name does not start "
                                              "with a dot")
        if not name.lower().endswith(SUFFIX):
            raise PushError(Status.E_REFUSED,
                            f"{shown(name)} is not a GGUF; a push sends .gguf files only")
        if len((name + RECORD + _TMP).encode()) > NAME_MAX:
            raise PushError(Status.E_REFUSED, f"{shown(name)} is too long a name to receive")
        for n in (name, name + PART):
            if not path_inside(canonical(os.path.join(folder, n)), home):
                raise PushError(Status.E_REFUSED,
                                f"{shown(n)} resolves outside the push folder")
    # In any case: on a volume that ignores case, a name that differs from
    # a shard's in case only is that shard's file.
    m = re.compile(SPLIT_SHARD_RE.pattern, re.IGNORECASE).search(names[0])
    if m:
        total = int(m.group(2))
        if not (1 <= total <= MAX_FILES):
            raise PushError(Status.E_REFUSED,
                            f"{shown(names[0])} names {total} shards, and a split push takes "
                            f"1 to {MAX_FILES} shards")
        want = [names[0][:m.start(1)] + f"{i:05d}" + names[0][m.end(1):]
                for i in range(1, total + 1)]
    else:
        want = names[:1]
    if names != want:
        listed = ", ".join(shown(n) for n in names[:3]) + (", ..." if len(names) > 3 else "")
        raise PushError(Status.E_REFUSED, f"the files named ({listed}) are not one GGUF's: "
                                          "its one file, or every shard of a split one in "
                                          "order")


@dataclass
class _Push:
    """One link's push in progress: the files of one GGUF, each one's
    part file open, and how far each is written and synced."""

    keys: tuple        # the name each file holds while it is received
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


def _place_by_rename(part: str, name: str, dir_fd: int) -> None:
    """Rename ``part`` to ``name`` in the folder ``dir_fd``, never over a
    file that is there before the rename starts: :func:`_rename_excl`,
    and on a volume that has no such rename (exFAT), a look that the
    name is free and a plain rename. FileExistsError when it is taken."""
    try:
        _rename_excl(part, name, dir_fd)
        return
    except OSError as e:
        if e.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL):
            raise
    try:
        os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        os.rename(part, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        return
    raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), name)


def _past(dir_fd: int, files: list, final: list, offsets: list) -> int:
    """The bytes the part files of ``files`` hold past ``offsets``, which
    a push cuts before it writes."""
    out = 0
    for f, fin, off in zip(files, final, offsets):
        if fin:
            continue
        try:
            st = os.stat(f.name + PART, dir_fd=dir_fd, follow_symlinks=False)
        except FileNotFoundError:
            continue
        if stat.S_ISREG(st.st_mode):
            out += max(0, min(st.st_size, st.st_blocks * 512) - off)
    return out


def _same_node(a, b) -> bool:
    """Whether the links of sessions ``a`` and ``b`` come from one paired
    Mac."""
    ida = getattr(getattr(a, "peer", None), "node_id", None)
    return ida is not None and ida == getattr(getattr(b, "peer", None), "node_id", None)


def _same_file(a: os.stat_result, b: os.stat_result) -> bool:
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def _recorded(rec: dict | None, identity: str, files: list) -> bool:
    """Whether ``rec`` is the record of a push of this GGUF and these
    files, in order, with their sizes."""
    return (rec is not None and rec.get("identity") == identity
            and _count(rec.get("block")) and rec["block"] > 0
            and isinstance(rec.get("files"), list)
            and [(r.get("name"), r.get("size")) if isinstance(r, dict) else None
                 for r in rec["files"]] == [(f.name, f.size) for f in files])


def _same_path(a: str, b: str) -> bool:
    """Whether two paths name one file: the same file when both exist,
    else the same path."""
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.abspath(a) == os.path.abspath(b)


class _Count:
    """The count a request's CONTINUE frames carry, so the sender's stall
    clock sees its work move: the bytes a FILE_STAT has read back so far."""

    __slots__ = ("n",)

    def __init__(self):
        self.n = 0

    def add(self, n: int) -> None:
        self.n += n


def _fd_path(fd: int) -> str:
    """A path that opens the file of ``fd`` again, whatever its name now."""
    return f"/dev/fd/{fd}"


def _real(v):
    """``v`` as a real path when it is an absolute one, else as it is: a
    model id, or None."""
    v = os.fspath(v) if isinstance(v, os.PathLike) else v
    return os.path.realpath(v) if isinstance(v, str) and os.path.isabs(v) else v


_ABSOLUTE = re.compile(r"(?<![\w.~])/(?:[^\s/:'\",()]+/)*([^\s/:'\",()]+)")


def _bare(text: str) -> str:
    """``text`` with each absolute path cut to its last name, so a
    refusal names no folder of this Mac."""
    return _ABSOLUTE.sub(r"\1", text)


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
        path = os.path.join(folder, name)
        try:
            st = os.stat(path, follow_symlinks=False)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) and not _apple_double(path):
            out.append({"name": name, "path": tilde(path), "bytes": st.st_size})
    return out


def _apple_double(path: str) -> bool:
    """Whether ``path`` is an AppleDouble file, as macOS writes beside a
    file on exFAT, FAT and SMB volumes (``._NAME``), by its magic."""
    try:
        with open(path, "rb") as f:
            return f.read(4) == _APPLE_DOUBLE
    except OSError:
        return False


class _Unread(Exception):
    """A folder or a file the takeover's scans or searches could not read."""

    def __init__(self, path: str, error: OSError):
        super().__init__(path, error)
        self.path, self.error = path, error


# The id the takeover gives the server's embeddings model.
_EMBEDDINGS = "server.embeddings"


def _files_of(m, cfg) -> dict:
    """The files a load of the discovered model ``m`` opens, real paths
    or None: a chat model's (:func:`_load_files`), or an image model's
    model, text encoder, VAE and encoder's projector."""
    if hasattr(m, "vae"):
        got = {"model": m.path, "encoder": m.encoder, "VAE": m.vae,
               "encoder's mmproj": m.encoder_mmproj}
    else:
        got = _load_files(m, cfg)
    return {k: _real(v) for k, v in got.items()}


def _load_files(m, cfg) -> dict:
    """The files a load of the discovered chat model ``m`` opens, each
    found by the function the load finds it with: the model; its
    projector, or the speech encoder serve pairs beside it
    (``find_speech_encoder``); its drafter, the one named or, when it
    drafts, the one its load finds (``companion_drafter``); its speech
    companion (``asr.companion_path``); and its MSA indexer sidecar
    (``loader.indexer_sidecar``)."""
    from gmlx import asr
    from gmlx.load import discovery, loader
    from gmlx.load.config_synth import GGUF_ARCH_TO_MODEL_TYPE

    arch = (discovery.header_meta(m.path) or {}).get("arch")
    mmproj = m.mmproj
    if mmproj is None and getattr(cfg, "family_defaults", True):
        mmproj = discovery.find_speech_encoder(m.path)
    drafter = m.draft_gguf
    if drafter is None and m.speculative:
        drafter = discovery.companion_drafter(GGUF_ARCH_TO_MODEL_TYPE.get(arch or ""), m.path)
    explicit = m.asr if isinstance(m.asr, str) else None
    names: list = []
    if arch in loader._INDEXER_SIDECAR_ARCHS:
        from gmlx.commands.tool_preflight import _shards
        from gmlx.load.headerscan import scan_shards

        names = [t.name for s in scan_shards(_shards(m.path), array_limit=0) for t in s.tensors]
    return {"model": m.path, "mmproj": mmproj, "drafter": drafter,
            "speech companion": asr.companion_path(m.path, explicit, m.asr is False),
            "indexer sidecar": loader.indexer_sidecar(m.path, arch, names)}


def _named_files(cfg) -> dict:
    """The files a load of each chat model the config names opens, by its
    id, as :func:`_load_files` finds them, with its paths and options
    resolved as serve resolves them (``resolve_model``). A model whose
    file is not there, or that does not resolve, loads nothing and is
    left out."""
    from types import SimpleNamespace

    from gmlx.config import resolve_model, resolve_path

    out: dict = {}
    for mid, m in (getattr(cfg, "models", None) or {}).items():
        try:
            if not os.path.isfile(resolve_path(m.path, cfg.model_dirs)):
                continue
            rm = resolve_model(mid, cfg)
        except Exception:  # noqa: BLE001 - serve skips a model that does not resolve
            continue
        load = SimpleNamespace(path=rm.path, mmproj=rm.mmproj, draft_gguf=rm.draft_gguf,
                               speculative=rm.speculative,
                               asr=False if rm.no_asr else rm.asr)
        out[mid] = {k: _real(v) for k, v in _load_files(load, cfg).items()}
    return out


def _embeddings_files(cfg) -> dict:
    """``{_EMBEDDINGS: {"mmproj": file}}`` for a GGUF embeddings model whose
    projector the server pairs at its start (``server.embeddings_mmproj``
    unset), as its start pairs it; else ``{}``."""
    path = getattr(cfg, "embeddings", None)
    if (not isinstance(path, str) or not path.lower().endswith(".gguf")
            or getattr(cfg, "embeddings_mmproj", None) is not None or not os.path.isfile(path)):
        return {}
    from gmlx.serve.embeddings import _paired_mmproj

    return {_EMBEDDINGS: {"mmproj": _real(_paired_mmproj(path, cfg.model_dirs)[0])}}


class Receiver:
    """Takes the files paired Macs push to this one, served on ``listener``:
    FILE_STAT, FILE_DATA and FILE_END. ``folder`` is the push folder, None
    when this Mac has none, ``reserve_bytes`` the free disk space a push
    must leave, and ``model_dirs`` the folders a configured bare path is
    found in. ``config``, the server's config or a call that gives it as
    its last reload left it, gives the ``discover`` scans whose model ids
    a push may not take, and the model folders in place of
    ``model_dirs``; None checks no id. ``held_dirs``, a sequence of
    folders or a callable returning them (such as ``_live_dirs`` from
    ``start_cluster``), names every folder where split loads look for a
    GGUF so :meth:`_held` checks the same places across reloads.
    ``free(folder)`` gives the free disk space, for tests."""

    def __init__(self, listener, folder: str | None, reserve_bytes: int, *,
                 model_dirs=(), held_dirs=None, config=None,
                 free: Callable[[str], int] | None = None):
        self.listener = listener
        self.folder = folder
        self.reserve = max(0, int(reserve_bytes))
        self._model_dirs = model_dirs
        self._held_dirs_src = held_dirs
        self.config = config
        self._free = free or _free_bytes
        self._lock = threading.Lock()
        # Held from a push's look at the free space until it is listed in
        # _pushes, so each push counts what the others have still to come.
        self._room = threading.Lock()
        # Per-folder lock serializing _refuse_shadow, _refuse_takeover and
        # _place across concurrent pushes of distinct filenames.
        self._place_locks: dict[str, threading.Lock] = {}
        self._pushes: dict = {}
        self._busy: dict = {}
        self._push_gen = 0
        # Bytes reserved by an older link taken over in _claim, kept across
        # readback until _open replaces them with _pushes[s] or _release drops.
        self._pending_space: dict = {}
        # The links inside a FILE op now, so a push is taken from a link
        # only while that link waits between two.
        self._inside: dict = {}
        # When each link that holds a push ended its last FILE op.
        self._last: dict = {}
        self._clock = time.monotonic
        for op in (Op.FILE_STAT, Op.FILE_DATA, Op.FILE_END):
            listener.handle(op, self._serve)
        listener.on_session_end(self._drop)

    def _config(self):
        """The server's config now, or None."""
        return self.config() if callable(self.config) else self.config

    @property
    def model_dirs(self) -> list[str]:
        """The model folders of the server's config now, else the ones
        given, each spelled absolute."""
        cfg = self._config()
        dirs = getattr(cfg, "model_dirs", None) if cfg is not None else None
        return [os.path.abspath(os.path.expanduser(os.path.expandvars(str(d))))
                for d in (self._model_dirs if dirs is None else dirs) or () if d]

    def _serve(self, s, req: Frame) -> Frame:
        with self._lock:
            self._inside[s] = self._inside.get(s, 0) + 1
        try:
            return self._serve_in(s, req)
        finally:
            with self._lock:
                n = self._inside.pop(s) - 1
                if n:
                    self._inside[s] = n
                if s in self._pushes:
                    self._last[s] = self._clock()

    def _serve_in(self, s, req: Frame) -> Frame:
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
        except ClusterLinkError:
            # The sender hung up while this Mac worked; the listener logs
            # the link's end.
            self._drop(s)
            raise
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
            self._last.pop(s, None)
            self._pending_space.pop(s, None)
            for key in push.keys if push is not None else ():
                if self._busy.get(key) is s:
                    del self._busy[key]
            if push is not None:
                self._push_gen += 1
        if push is not None:
            push.close()

    def _stale(self, hit) -> list:
        """The links, other than one inside a FILE op, that hold a push,
        have sent no FILE op for ``cluster.timeout_s`` and for which
        ``hit(link, push)`` is true. A live sender sends its next FILE op
        as soon as the last one is answered, so a link this silent has a
        sender that lost power, or died half open. Call under the lock."""
        limit = self.listener.timeouts.timeout_s
        now = self._clock()
        return [o for o, t in self._last.items()
                if not self._inside.get(o) and now - t > limit
                and hit(o, self._pushes.get(o))]

    def _expire(self, hit) -> None:
        """End the push of each link :meth:`_stale` names for ``hit``, and
        hang that link up. Run by a push that needs its names or counts
        room on its disk, never on a timer."""
        with self._lock:
            dead = self._stale(hit)
            pushes = [self._pushes.pop(o, None) for o in dead]
            for o in dead:
                del self._last[o]
            for key in [k for k, v in self._busy.items() if v in dead]:
                del self._busy[key]
            if dead:
                self._push_gen += 1
        for o, p in zip(dead, pushes):
            _log.info("cluster: the push of %s from %s sent nothing for %.0f s; its link "
                      "is hung up and the push ends", p.files[0].name if p else "?",
                      o.name, self.listener.timeouts.timeout_s)
            if p is not None:
                p.close()
            o.conn.hang_up()

    # FILE_STAT.

    def _stat(self, s, req: Frame) -> Frame:
        from gmlx.safe_path import folded

        meta = req.meta or {}
        identity, files = files_meta(meta)
        check = meta.get("check") is True
        self._drop(s)
        folder = self.folder
        if folder is None:
            raise PushError(Status.E_REFUSED, "this Mac has no folder for pushed files: set "
                                              "cluster.push_dir or server.model_dirs there")
        check_names([f.name for f in files], folder)
        # A push holds the name of each of its files from before it looks
        # at the folder until its link's push ends, so no two links write
        # one name, in any case. Pre-validation (_held, _refuse_shadow,
        # existing-file check) runs before _claim inside _stat_in so a
        # rejected FILE_STAT does not kill an older link.
        keys = tuple((folder, folded(f.name)) for f in files)
        out = None
        read = _Count()
        try:
            # Reading a part back takes a while: CONTINUE frames that carry
            # the bytes read back so far keep the sender's request alive.
            out = self._while_writing(
                s, req, lambda: read.n,
                lambda: self._stat_in(s, req, keys, folder, identity, files,
                                      check, read))
        finally:
            if not check and not isinstance(out, _Push):
                self._drop(s)
                self._release(s, keys)
        if isinstance(out, _Push):
            return req.reply(meta={"have": False, "offsets": list(out.written)})
        return out

    def _sweep(self, folder: str) -> None:
        """Remove the part files, records and temp records in ``folder``
        that no push has written for PART_MAX_AGE_S and whose names no push
        holds. Sibling parts and their record age together so a recently
        updated shard keeps earlier shards alive; a record is also kept
        while a file it marks as placed holds its name."""
        from gmlx.safe_path import folded

        rec_tmp = RECORD + _TMP
        # Group sibling parts with their record in O(N) so an active or
        # recently resumed multi-shard push does not age out earlier shards.
        try:
            dir_fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        except OSError:
            return
        try:
            try:
                names = os.listdir(dir_fd)
            except OSError:
                return
            name_set = set(names)
            too_old = time.time() - PART_MAX_AGE_S
            with self._lock:
                gen = self._push_gen
            stats_by_name: dict[str, os.stat_result] = {}
            symlink_target_ids: set[tuple[int, int]] = set()
            for n in names:
                try:
                    st = os.stat(n, dir_fd=dir_fd, follow_symlinks=False)
                except OSError:
                    continue
                stats_by_name[n] = st
                if stat.S_ISLNK(st.st_mode):
                    try:
                        tst = os.stat(n, dir_fd=dir_fd)
                    except OSError:
                        continue
                    symlink_target_ids.add((tst.st_dev, tst.st_ino))
            symlink_targets = {
                n for n, st in stats_by_name.items()
                if stat.S_ISREG(st.st_mode)
                and (st.st_dev, st.st_ino) in symlink_target_ids
            }
            protected: set[str] = set(symlink_targets)
            group_keys: dict[str, set[tuple[str, str]]] = {}
            for n in names:
                if n.startswith(".") or not n.endswith(RECORD):
                    continue
                base = n[:-len(RECORD)]
                rec = self._record(folder, base)
                files_list = rec.get("files") if isinstance(rec, dict) else None
                if not isinstance(files_list, list):
                    continue
                members = [n]
                tmp_rec = base + rec_tmp
                if tmp_rec in name_set:
                    members.append(tmp_rec)
                gkeys = [(folder, folded(base))]
                for r in files_list:
                    fname = r.get("name") if isinstance(r, dict) else None
                    if (not isinstance(fname, str) or os.path.basename(fname) != fname
                            or fname in ("", ".", "..")):
                        continue
                    gkeys.append((folder, folded(fname)))
                    part = fname + PART
                    if part in name_set:
                        members.append(part)
                ktuple = tuple(dict.fromkeys(gkeys))
                with self._lock:
                    any_busy = any(k in self._busy for k in ktuple)
                any_fresh = False
                if not any_busy:
                    for m in members:
                        mst = stats_by_name.get(m)
                        if mst is not None and stat.S_ISREG(mst.st_mode) and mst.st_mtime >= too_old:
                            any_fresh = True
                            break
                if any_busy or any_fresh or any(m in symlink_targets for m in members):
                    protected.update(members)
                for m in members:
                    group_keys.setdefault(m, set()).update(ktuple)
            for n in names:
                if n.startswith("."):
                    continue
                if n.endswith(PART):
                    base = n[:-len(PART)]
                elif n.endswith(RECORD):
                    base = n[:-len(RECORD)]
                elif n.endswith(rec_tmp):
                    base = n[:-len(rec_tmp)]
                else:
                    continue
                if n in protected:
                    continue
                st = stats_by_name.get(n)
                if st is None or not (stat.S_ISREG(st.st_mode) and st.st_mtime < too_old):
                    continue
                key = (folder, folded(base))
                check_keys = group_keys.get(n, (key,))
                with self._lock:
                    if any(k in self._busy for k in check_keys):
                        continue
                if n.endswith(RECORD) and self._places(folder, base):
                    continue
                # Re-check _busy, _push_gen, and file identity/mtime under
                # _lock in O(1) so a concurrent _claim cannot race unlink.
                with self._lock:
                    if self._push_gen != gen or any(k in self._busy for k in check_keys):
                        continue
                    try:
                        st2 = os.stat(n, dir_fd=dir_fd, follow_symlinks=False)
                        if (not stat.S_ISREG(st2.st_mode)
                                or (st2.st_dev, st2.st_ino) != (st.st_dev, st.st_ino)
                                or st2.st_mtime >= too_old):
                            continue
                        os.unlink(n, dir_fd=dir_fd)
                    except OSError:
                        continue
                _log.info("cluster: removed %s, left by a push that has not resumed "
                          "in %d days", n, PART_MAX_AGE_S // 86400)
        finally:
            os.close(dir_fd)

    def _places(self, folder: str, first: str) -> bool:
        """Whether a file the record of ``first`` marks as all received
        holds its name in ``folder``, with the size recorded."""
        rec = self._record(folder, first)
        for r in rec.get("files") if rec is not None and isinstance(
                rec.get("files"), list) else []:
            name = r.get("name") if isinstance(r, dict) else None
            if (not isinstance(name, str) or os.path.basename(name) != name
                    or name in ("", ".", "..") or not _count(r.get("size"))
                    or r.get("verified") != r["size"]):
                continue
            try:
                st = os.stat(os.path.join(folder, name), follow_symlinks=False)
            except OSError:
                continue
            if stat.S_ISREG(st.st_mode) and st.st_size == r["size"]:
                return True
        return False

    def _claim(self, s, keys: tuple, files: list) -> None:
        """Claim the name of each file for ``s``'s link, all or none. A
        name held by an older link of the same Mac that waits between two
        FILE ops is taken from it, and that link is hung up: its sender is
        gone, or sends the same name again on this link. A link of any Mac
        silent past ``cluster.timeout_s`` that holds one of these names
        gives its names up first (:meth:`_expire`)."""
        self._expire(lambda o, _p: any(self._busy.get(k) is o for k in keys))
        old: dict = {}
        with self._lock:
            for key, f in zip(keys, files):
                other = self._busy.get(key)
                if other is None or other is s or other in old:
                    continue
                if not _same_node(other, s) or self._inside.get(other):
                    raise PushError(Status.E_BUSY,
                                    f"{f.name} is being received from {other.name}")
                old[other] = None
            pending: list = []
            for o in old:
                p = self._pushes.pop(o, None)
                old[o] = p
                if p is not None:
                    pending.append((p.dev, p.left(), set(p.keys)))
                self._last.pop(o, None)
                self._pending_space.pop(o, None)
                for key in [k for k, v in self._busy.items() if v is o]:
                    del self._busy[key]
            if pending:
                self._pending_space[s] = pending
            for key in keys:
                self._busy[key] = s
            self._push_gen += 1
        for o, push in old.items():
            _log.info("cluster: a new link from %s takes over the push of %s its older "
                      "link left", s.name, files[0].name)
            if push is not None:
                push.close()
            o.conn.hang_up()

    def _release(self, s, keys: tuple) -> None:
        with self._lock:
            self._pending_space.pop(s, None)
            for key in keys:
                if self._busy.get(key) is s:
                    del self._busy[key]
            # Bump generation so an overlapping _sweep() cannot unlink an older
            # sibling shard against stale stats_by_name after a push refreshes one.
            self._push_gen += 1

    def _precheck_existing(self, folder: str, identity: str, files: list) -> None:
        """Read-only check of existing target files in ``folder`` before
        taking over an older link, so a malformed FILE_STAT does not hang up
        a live push from the same Mac."""
        from .identity import shards_identity

        me = self.listener.name
        try:
            dir_fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        except OSError:
            return
        try:
            final = []
            for f in files:
                try:
                    st = os.stat(f.name, dir_fd=dir_fd)
                except FileNotFoundError:
                    try:
                        os.stat(f.name, dir_fd=dir_fd, follow_symlinks=False)
                    except FileNotFoundError:
                        final.append(False)
                        continue
                    raise PushError(Status.E_REFUSED, (
                        f"{f.name} on {me} is a link to a file that is not there; {_NEVER}: "
                        "remove the link there first")) from None
                if not stat.S_ISREG(st.st_mode) or st.st_size != f.size:
                    there = f"{st.st_size} bytes" if stat.S_ISREG(st.st_mode) else "not a file"
                    raise PushError(Status.E_REFUSED, (
                        f"{f.name} on {me} is another file ({there}, {f.size} bytes sent); "
                        f"{_NEVER}: remove or rename it there first"))
                final.append(True)
            if all(final):
                try:
                    same = (shards_identity([os.path.join(folder, f.name) for f in files])
                            == identity)
                except Exception:  # noqa: BLE001 - a file that is no GGUF is another file
                    same = False
                if not same:
                    raise PushError(Status.E_REFUSED, (
                        f"{files[0].name} on {me} is another file of the same size; {_NEVER}: "
                        "remove or rename it there first"))
            elif any(final):
                rec = self._record(folder, files[0].name)
                kept = rec if rec is not None and _recorded(rec, identity, files) else None
                for i, f in enumerate(files):
                    if final[i] and not (kept and kept["files"][i].get("verified") == f.size):
                        raise PushError(Status.E_REFUSED, (
                            f"{f.name} on {me} was there before this push, and the other files of "
                            f"its GGUF are not; {_NEVER}: remove or rename it there first"))
        finally:
            os.close(dir_fd)

    def _stat_in(self, s, req, keys, folder, identity, files, check, read):
        """The push :meth:`_stat` starts, or its reply when it starts none."""
        there = self._held(folder, identity, files)
        if there is not None:
            return req.reply(meta={"have": True, "path": os.path.basename(there),
                                   "in": "models"})
        self._refuse_shadow(folder, files, during=False)
        if check and not os.path.isdir(folder):
            return req.reply(meta={"have": False, "offsets": [0] * len(files),
                                   "need": sum(f.size for f in files), "free": None,
                                   "others": 0, "reserve": self.reserve})
        if not check:
            if os.path.isdir(folder):
                self._precheck_existing(folder, identity, files)
            self._claim(s, keys, files)
            self._sweep(folder)
        os.makedirs(folder, exist_ok=True)
        dir_fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        push = None
        try:
            final, offsets, block, sums = self._where(dir_fd, folder, identity, files, check,
                                                      read)
            if all(final):
                return req.reply(meta={"have": True, "path": files[0].name, "in": "push"})
            need = sum(f.size - off for f, off in zip(files, offsets))
            # The bytes of parts past where this push resumes them: the
            # push cuts them, so they count as free.
            cut = _past(dir_fd, files, final, offsets)
            if check:
                return req.reply(meta={
                    "have": False, "offsets": offsets, "need": need,
                    "free": self._free(folder) + cut,
                    "others": self._in_flight(s, os.fstat(dir_fd).st_dev, True,
                                              exclude_keys=keys),
                    "reserve": self.reserve})
            with self._room:
                free = self._free(folder) + cut
                others = self._in_flight(s, os.fstat(dir_fd).st_dev, False)
                if need + others + self.reserve > free:
                    raise PushError(Status.E_NO_ROOM, (
                        f"no room for {files[0].name}: it needs "
                        f"{size_text(need + others + self.reserve)}, {size_text(need)} still "
                        "to come"
                        + (f", {size_text(others)} the other pushes to that disk have still "
                           "to come" if others else "")
                        + f" and {size_text(self.reserve)} kept free "
                        f"(cluster.push_reserve_gb), and the disk has {size_text(free)} free"
                        + (f", {size_text(cut)} of it in the part files this push starts "
                           "over" if cut else "")))
                push = self._open(s, keys, dir_fd, identity, files, final, offsets, block,
                                  sums)
        finally:
            if push is None:             # else the push holds the folder open
                os.close(dir_fd)
        return push

    def _in_flight(self, s, dev: int, check: bool, *, exclude_keys=()) -> int:
        """The bytes the pushes of links other than ``s`` to the disk
        ``dev`` have still to come. A link silent past
        ``cluster.timeout_s`` with a push to that disk is not counted: a
        push ends it (:meth:`_expire`), a check (``check``) leaves it be.
        When ``exclude_keys`` is given, any push or readback reservation
        overlapping those file keys is omitted so ``--verify-only`` does not
        count the same file in both ``need`` and ``others``."""
        excl = set(exclude_keys)
        on_dev = lambda o, p: o is not s and p is not None and p.dev == dev  # noqa: E731
        if not check:
            self._expire(on_dev)
        with self._lock:
            stale = set(self._stale(on_dev)) if check else set()
            pushes = [p for k, p in self._pushes.items()
                      if k is not s and k not in stale
                      and not (excl and (excl & set(p.keys)))]
            pending = [left for k, items in self._pending_space.items()
                       if k is not s
                       for pdev, left, pkeys in items
                       if pdev == dev and not (excl and (excl & pkeys))]
        return sum(p.left() for p in pushes if p.dev == dev) + sum(pending)

    def _held_dirs(self) -> list[str]:
        """Folders where split loads look for a GGUF: ``held_dirs`` when
        given (such as ``_live_dirs`` from ``start_cluster``, following
        reloads), else ``model_dirs`` plus each configured model's folder
        from ``config``."""
        if self._held_dirs_src is not None:
            raw = self._held_dirs_src() if callable(self._held_dirs_src) else self._held_dirs_src
            return [os.path.abspath(os.path.expanduser(os.path.expandvars(str(d))))
                    for d in raw or () if d]
        model_dirs = list(self.model_dirs)
        out = list(model_dirs)
        cfg = self._config()
        if cfg is not None:
            from gmlx.config import ConfigError, resolve_path

            ccfg = getattr(cfg, "cluster", None)
            pdir = getattr(ccfg, "push_dir", None) if ccfg is not None else None
            if pdir:
                ap = os.path.abspath(os.path.expanduser(os.path.expandvars(str(pdir))))
                if ap not in out:
                    out.append(ap)
            models = getattr(cfg, "models", None) or {}
            entries = models.values() if isinstance(models, dict) else ()
            for m in entries:
                p = getattr(m, "path", None)
                if not p:
                    continue
                exp = os.path.expanduser(os.path.expandvars(str(p)))
                try:
                    resolved = resolve_path(str(p), model_dirs, cwd=False)
                except (ConfigError, OSError, TypeError):
                    if not os.path.isabs(exp):
                        continue
                    resolved = os.path.abspath(exp)
                d = os.path.dirname(resolved)
                if d and d not in out:
                    out.append(d)
        return out

    def _held(self, folder: str, identity: str, files: list) -> str | None:
        """The path of this GGUF in a model folder of this Mac other than
        the push folder, under the names sent, or None."""
        from .identity import shards_identity

        try:
            home = os.stat(folder)
        except OSError:
            home = None
        seen: set[tuple[int, int]] = set()
        for d in self._held_dirs():
            try:
                st = os.stat(d)
            except OSError:
                continue
            if home is not None and _same_file(st, home):
                continue
            key = (st.st_dev, st.st_ino)
            if key in seen:
                continue
            seen.add(key)
            paths = [os.path.join(d, f.name) for f in files]
            try:
                stats = [os.stat(p) for p in paths]
                if (all(stat.S_ISREG(st.st_mode) and st.st_size == f.size
                        for st, f in zip(stats, files))
                        and shards_identity(paths) == identity):
                    return paths[0]
            except Exception:  # noqa: BLE001 - a file missing or no GGUF is not this one
                continue
        return None

    def _shadowed(self, folder: str, files: list) -> tuple[str, str, bool] | None:
        """``(bare path, file, in_dirs)``: a bare path that loads ``file``
        now, found in ``model_dirs`` (``in_dirs``) or else in the working
        folder, as :func:`gmlx.config.resolve_path` finds it for the
        server, and would load a file of this push once placed in
        ``folder``. None when placing them changes what no bare path
        loads. A placed file is reached through each model folder it lies
        in, by its spelling or by file identity, by its path from there,
        and loads where no folder listed before that one holds the same
        path."""
        from gmlx.config import ConfigError, resolve_path
        from gmlx.load.discovery import parts_below

        roots = list(self.model_dirs)
        home = os.path.realpath(folder)
        for f in files:
            placed = os.path.join(home, f.name)
            for k, root in enumerate(roots):
                parts = parts_below(placed, root)
                if parts is None:
                    continue
                rel = os.path.join(*parts)
                try:
                    now = resolve_path(rel, roots)
                except ConfigError:
                    continue             # it loads nothing now
                try:
                    then = resolve_path(rel, roots[:k], cwd=False)
                except ConfigError:
                    then = placed
                if not _same_path(now, then):
                    try:
                        resolve_path(rel, roots, cwd=False)
                        in_dirs = True
                    except ConfigError:
                        in_dirs = False
                    return rel, now, in_dirs
        return None

    def _refuse_shadow(self, folder: str, files: list, *, during: bool) -> None:
        """Refuse a push that would change what a bare path loads, naming
        the file and never its folder."""
        got = self._shadowed(folder, files)
        if got is None:
            return
        rel, now, in_dirs = got
        name, me = os.path.basename(rel), self.listener.name
        where = "one of its model_dirs" if in_dirs else "the folder its server runs in"
        _log.warning("cluster: a push of %s is refused: the bare path %s loads %s",
                     files[0].name, rel, now)
        if during:
            raise PushError(Status.E_REFUSED, (
                f"{name} appeared in {where} on {me} during the push; a push never changes "
                f"what a bare path loads, so the copy received stays in {files[0].name}{PART}"))
        raise PushError(Status.E_REFUSED, (
            f"{name} on {me} is another file in {where}, which a bare path loads; a push "
            "never changes what a bare path loads: remove or rename it there first"))

    def _takeover(self, push: _Push) -> tuple[str, str, str] | None:
        """``(id, part, now)``: a model id of the server's config, one it
        names or one its discover scans give now, one of whose files would
        change once the pushed files hold their names: ``part`` names it
        ("model", or a file a load of the id opens beside it,
        :func:`_load_files`) and ``now`` what it is now. None when none
        changes; an id the scans no longer give changes none, and a part a
        load of an id finds nothing for now, as a projector pushed after
        its model, is no change. The pushed files are listed under their
        names and read from their parts, the searches of a load see them
        there, and the scans print nothing. Raises :class:`_Unread` for a
        folder or a file the scans or the searches could not read."""
        cfg = self._config()
        if cfg is None:
            return None
        from gmlx.load import discovery

        base = discovery.before_discovery(cfg)
        scans = bool(getattr(base, "discover", None))
        extra = {os.path.realpath(os.path.join(push.folder, f.name)): _fd_path(fd)
                 for f, fin, fd in zip(push.files, push.final, push.fds) if not fin}

        def found(extra) -> dict:
            if not scans:
                return {}
            images: list = []
            chat = discovery.discovered_models(base, images=images, extra=extra, raises=True)
            out: dict = {m.id: m for m in chat}
            out.update({im.id: im for im in images})
            return out

        with discovery.recording() as met, discovery.quiet():
            now = found(None)
            was = {mid: _files_of(m, base) for mid, m in now.items()}
            was.update(_named_files(base))
            was.update(_embeddings_files(cfg))
            with discovery.as_if(extra):
                then = found(extra)
                same = {mid: m for mid, m in then.items()
                        if mid in now and _real(m.path) == was[mid]["model"]}
                got = {mid: _files_of(m, base) for mid, m in same.items()}
                got.update(_named_files(base))
                got.update(_embeddings_files(cfg))
        if met:
            raise _Unread(*met[0])
        # An id given both times whose model changed has no files in got.
        for mid in sorted(set(was) & (set(then) | set(got))):
            for part, file in was[mid].items():
                if file is not None and got.get(mid, {}).get(part) != file:
                    return mid, part, file
        return None

    def _shown(self, path: str) -> str:
        """``path`` from the discover folder it lies in, under that
        folder's name, or whole, with ``~`` for home: a discover folder
        itself, and a path outside them. A link is named, not the file it
        leads to."""
        from gmlx.load import discovery
        from gmlx.safe_path import tilde

        path = os.path.abspath(path)
        cfg = self._config()
        base = discovery.before_discovery(cfg) if cfg is not None else None
        for spec in getattr(base, "discover", None) or ():
            for root in [spec.dir] if spec.dir else list(base.model_dirs):
                root = os.path.abspath(os.path.expanduser(root))
                parts = discovery.parts_below(os.path.dirname(path), root)
                if parts is not None and path != root:
                    return os.path.join(os.path.basename(root),
                                        *[p for p in parts if p != os.curdir],
                                        os.path.basename(path))
        return tilde(path)

    def _refuse_takeover(self, push: _Push) -> None:
        """Refuse a push that would change the files of a model id
        (:meth:`_takeover`), naming the id and what it loads now, or whose
        scans fail, naming the folder or the error; the copy received
        stays in its part, and the same push sent again resumes it."""
        from gmlx.load import discovery
        from gmlx.safe_path import tilde

        first, me = push.files[0].name, self.listener.name
        cfg = self._config()
        scan = ("the discover scan" if cfg is None
                or getattr(discovery.before_discovery(cfg), "discover", None)
                else "the search for the files of a model")
        stays = (f"a push never makes a model id load another file, so the copy received "
                 f"stays in {first}{PART}")
        again = (f"fix or remove it and send {first} again, which resumes the copy kept in "
                 f"{first}{PART}")
        try:
            got = self._takeover(push)
        except _Unread as e:
            where, err = self._shown(e.path), e.error
            _log.warning("cluster: a push of %s is refused: %s cannot read %s: %s",
                         first, scan, where, err)
            raise PushError(Status.E_REFUSED, (
                f"{scan} on {me} with {first} in place cannot read {where} "
                f"({err.strerror or type(err).__name__}): {again}")) from None
        except Exception as e:  # noqa: BLE001 - refused, never taken unchecked
            _log.warning("cluster: a push of %s is refused: %s failed",
                         first, scan, exc_info=True)
            name = getattr(e, "filename", None)
            where = (f" in {self._shown(os.path.dirname(name))}"
                     if isinstance(name, str) and os.path.isabs(name) else "")
            raise PushError(Status.E_REFUSED, (
                f"{scan} on {me} with {first} in place failed{where} "
                f"({_bare(f'{type(e).__name__}: {e}')}): fix or remove what fails and send "
                f"{first} again, which resumes the copy kept in {first}{PART}")) from None
        if got is None:
            return
        mid, part, now = got
        _log.warning("cluster: a push of %s is refused: the %s of the model id %s, %s now, "
                     "would change", first, part, mid, now)
        if part == "model":
            raise PushError(Status.E_REFUSED, (
                f"{first} would take the model id {mid} on {me}, which loads "
                f"{tilde(now)} now, at the next reload or restart; {stays}"))
        whose = "the embeddings model" if mid == _EMBEDDINGS else f"the model id {mid}"
        raise PushError(Status.E_REFUSED, (
            f"{first} would change the {part} of {whose} on {me}, which is {tilde(now)} now, "
            f"at the next reload or restart; {stays}"))

    def _where(self, dir_fd: int, folder: str, identity: str, files: list, check: bool,
               read: _Count):
        """``(final, offsets, block, sums)``: whether each file holds its
        name already, the byte to send it from, the bytes each CRC-32 of
        the record covers, and the CRC-32s each resumed part keeps. Each
        part is read back against its record, counted into ``read``.
        Refuses a name that holds another file, and a GGUF some of whose
        files hold their names though no push of it placed them."""
        from .identity import shards_identity

        me = self.listener.name
        final = []
        for f in files:
            try:
                st = os.stat(f.name, dir_fd=dir_fd)
            except FileNotFoundError:
                try:
                    os.stat(f.name, dir_fd=dir_fd, follow_symlinks=False)
                except FileNotFoundError:
                    final.append(False)
                    continue
                raise PushError(Status.E_REFUSED, (
                    f"{f.name} on {me} is a link to a file that is not there; {_NEVER}: "
                    "remove the link there first")) from None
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
        kept = rec if rec is not None and _recorded(rec, identity, files) else None
        for i, f in enumerate(files):
            # A file placed by a push of this GGUF that stopped before
            # placing the rest; any other is not this push's to keep.
            if final[i] and not (kept and kept["files"][i].get("verified") == f.size):
                raise PushError(Status.E_REFUSED, (
                    f"{f.name} on {me} was there before this push, and the other files of "
                    f"its GGUF are not; {_NEVER}: remove or rename it there first"))
        block = kept["block"] if kept else CHUNK
        offsets: list = []
        sums: list = []
        for i, f in enumerate(files):
            if final[i]:
                offsets.append(f.size)
                sums.append(None)
                continue
            got = kept["files"][i] if kept else {}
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
            good, kept_crcs = self._read_back(dir_fd, f.name + PART, verified, block, crcs,
                                              read.add)
            offsets.append(good)
            sums.append(kept_crcs)
        return final, offsets, block, sums

    @staticmethod
    def _read_back(dir_fd: int, part: str, verified: int, block: int,
                   crcs: list, seen: Callable[[int], None]) -> tuple[int, list]:
        """``(length, crcs)``: the bytes of ``part`` before its first block
        whose CRC-32 is not the recorded one, and the CRC-32s of the blocks
        before it. ``seen(n)`` runs after each ``n`` bytes read."""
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
                    seen(len(data))
                if crc != want:
                    return at, crcs[:k]
                at += n
            return verified, list(crcs)
        finally:
            os.close(fd)

    def _tidy(self, dir_fd: int, folder: str, identity: str, files: list) -> None:
        """For a GGUF whose files hold their names: remove each part file a
        push of it left, and the record. A part is such a push's when the
        record of this GGUF lists its file, whatever it holds, and else
        when it is the file now named or holds the same GGUF in its place,
        which a push that stopped between the two leaves."""
        from .identity import shards_identity

        rec = self._record(folder, files[0].name)
        ours = _recorded(rec, identity, files)
        # Never unlink a part file if any target file is a symlink resolving
        # to that part file (e.g. model.gguf -> model.gguf.push.part).
        symlink_targets = []
        for g in files:
            try:
                lst = os.stat(g.name, dir_fd=dir_fd, follow_symlinks=False)
                if stat.S_ISLNK(lst.st_mode):
                    symlink_targets.append(os.stat(g.name, dir_fd=dir_fd))
            except OSError:
                continue
        for f in files:
            try:
                pst = os.stat(f.name + PART, dir_fd=dir_fd, follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(pst.st_mode):
                continue
            if any(_same_file(pst, tst) for tst in symlink_targets):
                continue
            same = ours or _same_file(pst, os.stat(f.name, dir_fd=dir_fd,
                                                   follow_symlinks=False))
            if not same and pst.st_size == f.size:
                paths = [os.path.join(folder, g.name + PART if g is f else g.name)
                         for g in files]
                try:
                    same = shards_identity(paths) == identity
                except Exception:  # noqa: BLE001 - what is no GGUF is another file
                    same = False
            if same:
                os.unlink(f.name + PART, dir_fd=dir_fd)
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
            self._pending_space.pop(s, None)
            self._pushes[s] = push
            self._last[s] = self._clock()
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
            try:
                _write_all(fd, json.dumps(push.record()).encode(), 0)
                _full_sync(fd)
            finally:
                os.close(fd)
            os.rename(tmp, name, src_dir_fd=push.dir_fd, dst_dir_fd=push.dir_fd)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp, dir_fd=push.dir_fd)
            raise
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
            # Sync every dirty shard before writing the record so no file's
            # recorded crcs outrun its synced (verified) length on disk.
            for j, fin in enumerate(push.final):
                if not fin and push.written[j] > push.synced[j]:
                    _full_sync(push.fds[j])
                    push.synced[j] = push.written[j]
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
        # Each CONTINUE counts one more, so the sender's stall clock sees a
        # check that outlasts its timeout move while the work runs.
        ticks = _Count()

        def moved() -> int:
            ticks.add(1)
            return total + ticks.n

        path = self._while_writing(s, req, moved, lambda: self._finish(s, push))
        return req.reply(meta={"path": path, "bytes": total})

    def _while_writing(self, s, req: Frame, nbytes: Callable[[], int],
                       fn: Callable[[], Any]) -> Any:
        """``fn()``, run on a thread of its own while this one sends a
        CONTINUE in state writing every CONTINUE_EVERY_S, with the byte
        count ``nbytes()`` gives then."""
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
            if req.has(Flag.NO_REPLY):
                done.wait()
            else:
                while not done.wait(CONTINUE_EVERY_S):
                    s.conn.send(protocol.continue_frame(req, protocol.STATE_WRITING, nbytes()),
                                deadline=None, stall_s=stall)
        except BaseException:
            done.wait()
            raise
        if "error" in box:
            raise box["error"]
        return box["out"]

    def _folder_lock(self, folder: str) -> threading.Lock:
        key = os.path.realpath(folder)
        with self._lock:
            lock = self._place_locks.get(key)
            if lock is None:
                lock = self._place_locks[key] = threading.Lock()
            return lock

    def _finish(self, s, push: _Push) -> str:
        """Check the identity of the received files, read through the
        files this receiver wrote, and give each part its name; returns
        the first file's name, which names no folder of this Mac. A copy
        whose identity is not the one sent is removed."""
        from .identity import shards_identity

        # Always release the link's push state and FDs when FILE_END finishes,
        # including on E_REFUSED (which is not in CLOSING).
        try:
            paths = [os.path.join(push.folder, f.name) if fin else _fd_path(fd)
                     for f, fin, fd in zip(push.files, push.final, push.fds)]
            try:
                got = shards_identity(paths)
            except Exception:  # noqa: BLE001 - what is no GGUF has no identity
                got = None
            first = push.files[0].name
            if got != push.identity:
                for name in [f.name + PART for f, fin in zip(push.files, push.final)
                             if not fin] + [first + RECORD]:
                    with contextlib.suppress(FileNotFoundError):
                        os.unlink(name, dir_fd=push.dir_fd)
                kept = [f.name for f, fin in zip(push.files, push.final) if fin]
                raise PushError(Status.E_REFUSED, (
                    f"the copy of {first} received does not have the identity sent, and was "
                    "removed" + (f"; {', '.join(kept)}, there before the push, is kept"
                                 if kept else "")))
            with self._folder_lock(push.folder):
                self._refuse_shadow(push.folder, push.files, during=True)
                self._refuse_takeover(push)
                # Last to first: the first file is the name a split model is found
                # under, so it appears only once the others hold theirs.
                for i in reversed(range(len(push.files))):
                    if not push.final[i]:
                        self._place(push, i)
            with contextlib.suppress(FileNotFoundError):
                os.unlink(first + RECORD, dir_fd=push.dir_fd)
            return first
        finally:
            self._drop(s)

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
                _place_by_rename(part, name, fd)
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
    kept from an earlier push) and ``path`` (where it is on the peer; its
    name alone when the peer held it already).
    With ``check`` nothing is written: ``have``, and else ``need``,
    ``others``, ``free`` and ``reserve``: the bytes this push needs, the
    bytes the other pushes to that disk have still to come, and the
    bytes the peer has free and keeps free. ``on_progress(sent, total)`` runs after each chunk.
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
        # "in" says whether the copy is in the push folder or in another of
        # the receiver's model folders, which it does not name.
        return {"have": True, "sent": 0, "resumed": 0, "path": str(got.get("path")),
                "in": "models" if got.get("in") == "models" else "push"}
    offsets = got.get("offsets")
    if (not isinstance(offsets, list) or len(offsets) != len(files)
            or not all(_count(o) and o <= f.size for o, f in zip(offsets, files))):
        raise ClusterProtocolError(f"{link.peer}: FILE_STAT answered no offsets",
                                   peer=link.peer)
    resumed = sum(offsets)
    if check:
        return {"have": False, "resumed": resumed, "need": got.get("need"),
                "others": got.get("others"), "free": got.get("free"),
                "reserve": got.get("reserve"), "folder": "its push folder"}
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
