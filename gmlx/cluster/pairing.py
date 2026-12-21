"""Pairing codes, keys and the peer store.

``gmlx cluster pair`` prints a 10-character code. The Mac that runs
``gmlx cluster pair CODE`` connects, and both sides derive the same pairing
key from the code with ``hashlib.scrypt``, salted with the waiting Mac's
node id. Each proves the key with an HMAC over both handshake nonces, so a
wrong code fails on both sides and the code never crosses the cable. The
key a pair keeps is derived from the pairing key and both nonces, so every
pairing gets a key of its own.

Each Mac keeps its node id in ``node.json`` and its peers in
``peers.json`` under ``$XDG_DATA_HOME/gmlx/cluster``, both mode 0600.

A nonce is 64 lowercase hex characters and a node id 32, the forms this
module issues. A handshake checks both on a peer's values before any
proof is made over them.
"""
from __future__ import annotations

import contextlib
import copy
import errno
import fcntl
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import stat
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from gmlx.process_start import process_start

# Crockford base32: no I, L, O or U, so a code read aloud is not misread.
CODE_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
CODE_LEN = 10
_CODE_FIX = {"O": "0", "I": "1", "L": "1"}
PAIR_WINDOW_S = 600.0
# Pairings that may wait on one Mac at once, handed over by `gmlx cluster
# pair` commands that could not bind the port.
PENDING_MAX = 4
# How long a pending document outlives its expiry before a listing sweeps
# it: the command that waits on it reads the outcome of a claimed one, and
# tells one a listing swept from one removed for another reason.
PENDING_GRACE_S = 60.0
# How long past its code's expiry a waiting command's hold of the port
# counts: the command stops listening at its next look, half a second on.
PORT_HOLD_GRACE_S = 10.0
# The largest file each kind can be. A pending document holds a key, three
# times, a node name and an error text cut to PENDING_ERROR_CHARS, which
# is at most 12 bytes a character as JSON writes it. peers.json holds about
# 350 bytes a peer, so this is room for some 3000; node.json holds an id
# and a time.
PENDING_DOC_MAX = 16 << 10
PENDING_ERROR_CHARS = 1000
PEERS_FILE_MAX = 1 << 20
NODE_FILE_MAX = 4 << 10

_SCRYPT = {"n": 1 << 14, "r": 8, "p": 1, "dklen": 32}
_DOMAIN = b"gmlx-cluster-v1"


_HEX64 = re.compile(r"[0-9a-f]{64}")
_NODE_ID = re.compile(r"[0-9a-f]{32}")


class PairingError(ValueError):
    """A code that does not parse, or a peer store that cannot be read."""


class _TransientPairingError(PairingError):
    """Transient I/O error reading the pairing store; never cached per stat."""


def is_nonce(value) -> bool:
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def is_node_id(value) -> bool:
    return isinstance(value, str) and _NODE_ID.fullmatch(value) is not None


def new_code() -> str:
    return "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LEN))


def normalize_code(text: str) -> str:
    """The code as typed, upper-cased, with spaces and dashes dropped and the
    letters that look like digits read as those digits."""
    s = "".join(_CODE_FIX.get(c, c) for c in str(text).upper() if c not in " -")
    if len(s) != CODE_LEN or any(c not in CODE_ALPHABET for c in s):
        raise PairingError(
            f"a pairing code is {CODE_LEN} letters and digits, as `gmlx cluster pair` "
            f"printed it on the other Mac (got {len(s)} characters)")
    return s


def pair_key(code: str, salt_node_id: str) -> bytes:
    """The key both sides derive from the code."""
    return hashlib.scrypt(normalize_code(code).encode(), salt=_DOMAIN + b"|pair|"
                          + salt_node_id.encode(), **_SCRYPT)


def peer_key(pairing_key: bytes, nonce_c: str, nonce_s: str) -> bytes:
    """The key a pair keeps after a pairing that both sides proved."""
    return hmac.new(pairing_key, b"|".join([_DOMAIN, b"peer-key", nonce_c.encode(),
                                            nonce_s.encode()]), hashlib.sha256).digest()


def proof(key: bytes, role: str, nonce_c: str, nonce_s: str, id_c: str, id_s: str) -> str:
    """HMAC-SHA256 over both nonces and both node ids. ``role`` is
    ``client`` or ``server``, so neither proof can be replayed as the other."""
    msg = b"|".join([_DOMAIN, role.encode(), nonce_c.encode(), nonce_s.encode(),
                     id_c.encode(), id_s.encode()])
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def verify(key: bytes, role: str, nonce_c: str, nonce_s: str, id_c: str, id_s: str,
           mac) -> bool:
    """Whether ``mac``, a peer's value, is the proof. Anything but 64 hex
    characters is not."""
    if not is_nonce(mac):          # a proof has the form of a nonce
        return False
    want = proof(key, role, nonce_c, nonce_s, id_c, id_s)
    return hmac.compare_digest(want.encode("ascii"), mac.encode("ascii"))


def new_nonce() -> str:
    return secrets.token_hex(32)


def default_home() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return Path(base) / "gmlx" / "cluster"


@dataclass
class PeerRecord:
    node_id: str
    name: str
    key: str = field(repr=False)  # hex; never in a repr
    host: str | None = None      # the address the pairing ran over
    port: int | None = None
    paired_at: float = 0.0
    # Replicas route whole requests to a peer's own server.
    http_url: str | None = None
    extra: dict = field(default_factory=dict)

    def store(self) -> "ClusterHome | None":
        """The store this record was read from, so a link made with it
        can see the pairing go (:class:`PairingWatch`); None for a record
        made in memory."""
        return getattr(self, "_home", None)

    def key_bytes(self) -> bytes:
        """The 32-byte key; ValueError for a stored value that is not 32-byte hex."""
        if not isinstance(self.key, str):
            raise ValueError("the stored key is not text")
        raw = bytes.fromhex(self.key)
        if len(raw) != 32:
            raise ValueError(f"the stored key is {len(raw)} bytes, expected 32")
        return raw

    def public(self) -> dict:
        """The record without its key."""
        d = asdict(self)
        d.pop("key")
        return d


def _write_private(path: Path, text: str) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _read_capped(path: Path, cap: int) -> bytes | None:
    """The bytes of a regular file of at most ``cap`` bytes, or None when
    there is no file. A symbolic link, a FIFO, a device or a larger file
    is refused with PairingError: none is followed, waited on or read
    whole."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise PairingError(f"{path} is a symbolic link; gmlx writes this file itself, so "
                               "replace the link with the file") from None
        raise _TransientPairingError(f"cannot read {path}: {e}") from None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise PairingError(f"{path} is not a regular file; remove it and pair again")
        chunks, n = [], 0
        while chunk := os.read(fd, cap + 1 - n):
            chunks.append(chunk)
            n += len(chunk)
            if n > cap:
                raise PairingError(f"{path} is larger than {cap} bytes; remove it and "
                                   "pair again")
    except OSError as e:
        raise _TransientPairingError(f"cannot read {path}: {e}") from None
    finally:
        os.close(fd)
    return b"".join(chunks)


_LOCK_DEPTH = threading.local()


class ClusterHome:
    """This Mac's node id, its peers and a pending pairing, in one folder."""

    def __init__(self, path: str | os.PathLike | None = None):
        self.path = Path(path) if path is not None else default_home()
        # (stat key, rows or the error) of the last peers.json read.
        self._peers_cache: tuple | None = None
        # (stat key of the pending folder, its documents) of the last listing.
        self._pending_cache: tuple | None = None

    @property
    def peers_path(self) -> Path:
        return self.path / "peers.json"

    @property
    def node_path(self) -> Path:
        return self.path / "node.json"

    @property
    def pending_dir(self) -> Path:
        return self.path / "pending"

    @staticmethod
    def pending_id(key: bytes) -> str:
        """The name of a key's pending document: a hash of the key, never
        the key."""
        return hashlib.sha256(_DOMAIN + b" pending " + key).hexdigest()[:32]

    def pending_file(self, key: bytes) -> Path:
        return self.pending_dir / f"{self.pending_id(key)}.json"

    def _ensure(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True, mode=0o700)
        with contextlib.suppress(OSError):
            os.chmod(self.path, 0o700)

    @contextlib.contextmanager
    def locked(self):
        """An exclusive lock over the folder's files, across processes.
        Reentrant within the same thread for the same folder."""
        self._ensure()
        depths = getattr(_LOCK_DEPTH, "depths", None)
        if depths is None:
            depths = _LOCK_DEPTH.depths = {}
        key = os.path.realpath(self.path)
        depth = depths.get(key, 0)
        if depth > 0:
            depths[key] = depth + 1
            try:
                yield
            finally:
                depths[key] = depth
            return
        fd = os.open(self.path / ".lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            depths[key] = 1
            try:
                yield
            finally:
                depths.pop(key, None)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _read_json(self, path: Path, default, cap: int):
        data = _read_capped(path, cap)
        if data is None:
            return default
        try:
            return json.loads(data.decode("utf-8"))
        except (ValueError, RecursionError) as e:   # bytes that are not UTF-8 included
            raise PairingError(f"{path} is not JSON ({e}); remove it and pair again") from None

    def node_id(self) -> str:
        """This Mac's node id, made on first use, and made again when the
        stored one is not of the issued form."""
        doc = self._read_json(self.node_path, None, NODE_FILE_MAX)
        if isinstance(doc, dict) and is_node_id(doc.get("node_id")):
            return doc["node_id"]
        try:
            with self.locked():
                doc = self._read_json(self.node_path, None, NODE_FILE_MAX)
                if isinstance(doc, dict) and is_node_id(doc.get("node_id")):
                    return doc["node_id"]
                node_id = secrets.token_hex(16)
                _write_private(self.node_path, json.dumps(
                    {"node_id": node_id, "created": time.time()}, indent=2) + "\n")
                return node_id
        except OSError as e:
            raise PairingError(f"cannot read or write {self.node_path}: {e}") from None

    def peers(self) -> list[PeerRecord]:
        """The paired Macs. ``peers.json`` is read again only when it
        changed (every write replaces the file), so a listener does not
        read it for each connection."""
        try:
            st = os.lstat(self.peers_path)
        except FileNotFoundError:
            self._peers_cache = None
            return []
        except OSError as e:
            raise PairingError(f"cannot read {self.peers_path}: {e}") from None
        stamp = (st.st_dev, st.st_ino, st.st_mode, st.st_ctime_ns, st.st_mtime_ns, st.st_size)
        # One read of the cache: connection threads share this object, and
        # another may drop it between a test and a use.
        cache = self._peers_cache
        if cache is None or cache[0] != stamp:
            try:
                rows = self._parse_peers(self._read_json(self.peers_path, {"peers": []},
                                                         PEERS_FILE_MAX))
            except _TransientPairingError:
                self._peers_cache = None
                raise
            except PairingError as e:
                rows = e
            cache = self._peers_cache = (stamp, rows)
        rows = cache[1]
        if isinstance(rows, PairingError):
            raise PairingError(str(rows))
        out = [PeerRecord(**copy.deepcopy(row)) for row in rows]
        for rec in out:
            object.__setattr__(rec, "_home", self)
        return out

    def peers_stamp(self) -> tuple | None:
        """The stat key of ``peers.json``, None when there is none. Every
        write replaces the file, so a new key means it may have changed."""
        try:
            st = os.lstat(self.peers_path)
        except FileNotFoundError:
            return None
        except OSError as e:
            raise PairingError(f"cannot read {self.peers_path}: {e}") from None
        return st.st_dev, st.st_ino, st.st_mode, st.st_ctime_ns, st.st_mtime_ns, st.st_size

    def _parse_peers(self, doc) -> list[dict]:
        rows = doc.get("peers") if isinstance(doc, dict) else None
        if not isinstance(rows, list):
            raise PairingError(f"{self.peers_path} has no peers list; remove it and pair again")
        for row in rows:
            if not isinstance(row, dict):
                raise PairingError(f"{self.peers_path}: a peer entry is not an object")
            try:
                rec = PeerRecord(**row)
            except TypeError as e:
                raise PairingError(f"{self.peers_path}: a peer entry does not parse ({e})") \
                    from None
            # Leave rec.key validation to PeerRecord.key_bytes() so a single
            # damaged key refuses only that peer instead of breaking the whole
            # store for other peers.
            if (not isinstance(rec.node_id, str)
                    or not isinstance(rec.name, str)
                    or (rec.host is not None and not isinstance(rec.host, str))
                    or (rec.port is not None
                        and (isinstance(rec.port, bool) or not isinstance(rec.port, int)))
                    or not _is_finite_num(rec.paired_at)
                    or (rec.http_url is not None and not isinstance(rec.http_url, str))
                    or not isinstance(rec.extra, dict)):
                raise PairingError(f"{self.peers_path}: a peer entry has invalid field types")
        return rows

    def has_peers(self) -> bool:
        try:
            return bool(self.peers())
        except PairingError:
            return False

    def find(self, name_or_id: str) -> PeerRecord | None:
        for p in self.peers():
            if name_or_id in (p.name, p.node_id):
                return p
        return None

    def find_id(self, node_id: str) -> PeerRecord | None:
        """The peer with this node id; a name never matches."""
        return next((p for p in self.peers() if p.node_id == node_id), None)

    def _save(self, peers: list[PeerRecord]) -> None:
        """Write peers.json; a store past PEERS_FILE_MAX, which no read
        would take, is refused and the file left as it was."""
        text = json.dumps({"peers": [asdict(p) for p in peers]}, indent=2) + "\n"
        if len(text.encode()) > PEERS_FILE_MAX:
            raise PairingError(
                f"{len(peers)} peers do not fit the {PEERS_FILE_MAX} bytes of "
                f"{self.peers_path}; remove the ones this Mac no longer uses with `gmlx "
                "cluster remove NAME`")
        self._ensure()
        _write_private(self.peers_path, text)

    @staticmethod
    def _put(peers: list[PeerRecord], rec: PeerRecord,
             own: str | None = None) -> list[PeerRecord]:
        peers = [p for p in peers if p.node_id != rec.node_id]
        taken = {p.name for p in peers} | ({own} if own else set())
        base, n = rec.name, 2
        while rec.name in taken:
            rec.name = f"{base}-{n}"
            n += 1
        return [*peers, rec]

    def add_peer(self, rec: PeerRecord, own: str | None = None) -> PeerRecord:
        """Store a peer. A record with the same node id is replaced. A name
        another peer holds, or ``own``, this Mac's node name, gets a
        numbered suffix. Captures the replaced record atomically under the
        same lock hold (available via :meth:`replace_peer`)."""
        with self.locked():
            peers = self.peers()
            old = next((p for p in peers if p.node_id == rec.node_id), None)
            self._save(self._put(peers, rec, own))
        object.__setattr__(rec, "_replaced", old)
        return rec

    def replace_peer(self, rec: PeerRecord, own: str | None = None
                     ) -> tuple[PeerRecord, PeerRecord | None]:
        """Store ``rec`` and return ``(stored, replaced)`` captured under the
        same store lock hold."""
        stored = self.add_peer(rec, own=own)
        return stored, getattr(stored, "_replaced", None)

    def revert_peer(self, rec: PeerRecord, old: PeerRecord | None) -> bool:
        """Take back the add_peer that stored ``rec``, in one write: ``old``,
        the record it replaced, returns, or with none ``rec`` goes by node
        id. False, and nothing written, when the store no longer holds
        ``rec`` with its key."""
        with self.locked():
            peers = self.peers()
            cur = next((p for p in peers if p.node_id == rec.node_id), None)
            if cur is None or cur.key != rec.key:
                return False
            rest = [p for p in peers if p is not cur]
            self._save(self._put(rest, old) if old is not None else rest)
        return True

    def remove_peer(self, name_or_id: str) -> PeerRecord | None:
        with self.locked():
            peers = self.peers()
            gone = next((p for p in peers if name_or_id in (p.name, p.node_id)), None)
            if gone is not None:
                self._save([p for p in peers if p is not gone])
        return gone

    def update_address(self, node_id: str, host: str, port: int | None, *,
                       expected_key: str | None = None,
                       preserve_non_loopback: bool = False) -> None:
        """Move the peer ``node_id`` to ``host``:``port``. A ``port`` of
        None keeps the port the store holds, read under its lock, so a
        port a concurrent link saved is never put back. With
        ``expected_key``, skips the update if the stored key changed (re-paired).
        With ``preserve_non_loopback``, keeps a stored non-loopback host when
        ``host`` is loopback (such as an SSH-forwarded connection)."""
        from . import discovery

        with self.locked():
            peers = self.peers()
            for p in peers:
                if p.node_id != node_id:
                    continue
                if expected_key is not None and p.key != expected_key:
                    return
                if (preserve_non_loopback and discovery.is_loopback_bind(host)
                        and bool(p.host) and not discovery.is_loopback_bind(p.host)):
                    host = p.host
                want = p.port if port is None else port
                if (p.host, p.port) != (host, want):
                    p.host, p.port = host, want
                    self._save(peers)
                return

    # The cluster port a waiting `gmlx cluster pair` listens on, one file a
    # port: the command's pid, when that process started and when its code
    # expires. A server that finds its port taken reads it, and waits for
    # the port only while it names a live command whose code has not
    # expired. The start time tells the command from a process that got its
    # pid once it ended.
    def port_hold_file(self, port: int) -> Path:
        return self.path / f"pair-port-{int(port)}.json"

    def hold_port(self, port: int, expires: float) -> None:
        """Say that this process waits for a pairing on ``port`` until
        ``expires``."""
        with self.locked():
            self._ensure()
            pid = os.getpid()
            _write_private(self.port_hold_file(port), json.dumps(
                {"pid": pid, "pid_start": process_start(pid), "port": int(port),
                 "expires": float(expires)}) + "\n")

    def release_port(self, port: int) -> None:
        """Take back this process's :meth:`hold_port`, once it no longer
        listens on ``port``."""
        path = self.port_hold_file(port)
        with contextlib.suppress(PairingError, OSError):
            with self.locked():
                doc = self._read_json(path, None, NODE_FILE_MAX)
                if isinstance(doc, dict) and doc.get("pid") == os.getpid():
                    path.unlink()

    def pairing_holds(self, port: int) -> float | None:
        """When the code of the `gmlx cluster pair` that listens on ``port``
        expires, while that command runs and for PORT_HOLD_GRACE_S past the
        expiry, as it stops; else None."""
        try:
            doc = self._read_json(self.port_hold_file(port), None, NODE_FILE_MAX)
        except PairingError:
            return None
        if not isinstance(doc, dict) or doc.get("port") != int(port):
            return None
        pid, expires = doc.get("pid"), doc.get("expires")
        if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0 \
                or not _is_finite_num(expires):
            return None
        if expires + PORT_HOLD_GRACE_S < time.time() or not _alive(pid):
            return None
        start = doc.get("pid_start")
        if isinstance(start, int) and not isinstance(start, bool):
            now = process_start(pid)
            if now is not None and now != start:
                return None             # another process got the pid
        return float(expires)

    # A pairing that `gmlx cluster pair` hands to a running listener, one
    # document per code in the pending folder, named by pending_id: the key
    # derived from the code (never the code), when it expires and the name
    # to keep. A listener whose joiner proves the key marks the document
    # `claimed` before it stores, then writes the outcome into it, `paired`
    # (the node id) or `error` (why the store failed). The command that
    # wrote it reads that and removes it. Every change is made under the
    # folder lock, and replaces the file. A pending.json of an earlier gmlx
    # is never read.
    @staticmethod
    def _taken(doc: dict) -> bool:
        return "claimed" in doc or _settled(doc)

    def _pending_docs(self) -> list[dict]:
        """Every pending document, the expired and damaged ones removed.
        Called under the lock."""
        try:
            names = sorted(os.listdir(self.pending_dir))
        except FileNotFoundError:
            return []
        except OSError as e:
            raise PairingError(f"cannot read {self.pending_dir}: {e}") from None
        now, docs = time.time(), []
        for n in names:
            if n.startswith(".") or not n.endswith(".json"):
                continue                 # a write in progress
            path = self.pending_dir / n
            try:
                doc = _pending_doc(self._read_json(path, None, PENDING_DOC_MAX))
            except PairingError:
                doc = None
            if doc is None or n != f"{self.pending_id(bytes.fromhex(doc['key']))}.json" \
                    or doc["expires"] + PENDING_GRACE_S < now:
                with contextlib.suppress(OSError):
                    path.unlink()
                continue
            docs.append(doc)
        return docs

    def write_pending(self, key: bytes, expires: float, name: str | None = None) -> None:
        """Hand a pairing to the listener of another process. Raises
        PairingError when PENDING_MAX already wait."""
        with self.locked():
            now = time.time()
            # An expired document no listener took waits for nothing; it
            # stays only for its grace.
            if sum(self._taken(d) or d["expires"] >= now
                   for d in self._pending_docs()) >= PENDING_MAX:
                raise PairingError(f"{PENDING_MAX} pairings already wait on this Mac; "
                                   "finish or stop one of them first")
            self.pending_dir.mkdir(mode=0o700, exist_ok=True)
            with contextlib.suppress(OSError):
                os.chmod(self.pending_dir, 0o700)
            _write_private(self.pending_file(key), json.dumps(
                {"key": key.hex(), "expires": float(expires), "name": name}) + "\n")

    def read_pending(self, key: bytes) -> dict | None:
        """The key's document as written, its claim and outcome included,
        or None."""
        doc = _pending_doc(self._read_json(self.pending_file(key), None, PENDING_DOC_MAX))
        return doc if doc is not None and doc["key"] == key.hex() else None

    def _pending_stamp(self) -> tuple | None:
        try:
            st = os.stat(self.pending_dir)
        except FileNotFoundError:
            return None
        except OSError as e:
            raise PairingError(f"cannot read {self.pending_dir}: {e}") from None
        return st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size

    def pending_keys(self) -> list[tuple[bytes, str | None]]:
        """``(key, name)`` of each pairing a joiner may prove: not expired.
        One a listener claimed, or with its outcome, is listed too, so the
        claim tells a late joiner that proves it another Mac took it. The
        folder is listed again, under the lock, only when it changed, so a
        joiner's HELLO costs one stat; a claim checks its document again
        under the lock."""
        stamp = self._pending_stamp()
        if stamp is None:
            self._pending_cache = None
            return []
        cache = self._pending_cache
        if cache is None or cache[0] != stamp:
            with self.locked():
                docs = self._pending_docs()
                stamp = self._pending_stamp()   # after the sweep; writers wait on the lock
            cache = self._pending_cache = (stamp, docs)
        now = time.time()
        out = []
        for doc in cache[1]:
            if doc["expires"] >= now:
                name = doc.get("name")
                out.append((bytes.fromhex(doc["key"]), name if isinstance(name, str) else None))
        return out

    def claim_pending(self, key: bytes) -> str | None:
        """Mark the key's document claimed, at the time it is claimed.
        None once it is; otherwise, with nothing written, why not:
        "failed" when a listener could not store its pairing, "taken" when
        a listener claimed it first, "expired", or "withdrawn" when its
        command took it back."""
        with self.locked():
            doc = self.read_pending(key)
            if doc is None:
                return "withdrawn"
            if doc.get("failed") is True:
                return "failed"
            if self._taken(doc):
                return "taken"
            if doc["expires"] < time.time():
                return "expired"
            _write_private(self.pending_file(key),
                           json.dumps({**doc, "claimed": time.time()}) + "\n")
        return None

    def release_pending(self, key: bytes) -> None:
        """Take back a claim whose pairing was not stored, so the code
        can be proved again."""
        with self.locked():
            doc = self.read_pending(key)
            if doc is not None and "claimed" in doc and not _settled(doc):
                doc.pop("claimed")
                _write_private(self.pending_file(key), json.dumps(doc) + "\n")

    def settle_pending(self, key: bytes, outcome: dict) -> bool:
        """Write ``outcome`` into the key's claimed document, an error text
        cut to PENDING_ERROR_CHARS; False, and nothing written, when there
        is none. When that write fails the document is removed, so the key
        is never taken twice, and the error is raised."""
        if isinstance(outcome.get("error"), str):
            outcome = {**outcome, "error": outcome["error"][:PENDING_ERROR_CHARS]}
        with self.locked():
            doc = self.read_pending(key)
            if doc is None or "claimed" not in doc or _settled(doc):
                return False
            try:
                _write_private(self.pending_file(key), json.dumps({**doc, **outcome}) + "\n")
            except OSError:
                with contextlib.suppress(FileNotFoundError):
                    self.pending_file(key).unlink()
                raise
        return True

    def withdraw_pending(self, key: bytes) -> dict | None:
        """Take back the key's document as its command stops: one no
        listener claimed, or one with its outcome, is removed; a claimed
        one still waiting for its outcome stays. Returns the document as
        it was, or None."""
        with self.locked():
            doc = self.read_pending(key)
            if doc is not None and ("claimed" not in doc or _settled(doc)):
                with contextlib.suppress(FileNotFoundError):
                    self.pending_file(key).unlink()
        return doc


class PairingWatch:
    """Whether the pairing a connection proved still stands: the peer is
    still in the store, with the key it proved. Each look is one stat of
    ``peers.json``, and the record is read again only when the file
    changed, so a link may look before every request."""

    _UNSEEN = object()

    def __init__(self, home: "ClusterHome", rec: PeerRecord):
        self.home = home
        self.node_id = rec.node_id
        self.name = rec.name
        self._key = rec.key
        self._stamp = self._UNSEEN

    def gone(self) -> str | None:
        """Why the pairing no longer stands, or None while it does."""
        try:
            stamp = self.home.peers_stamp()
            if stamp == self._stamp:
                return None
            cur = self.home.find_id(self.node_id)
        except PairingError:
            return "the pairing store cannot be read"
        if cur is None:
            return f"{self.name} was removed from the pairing store"
        if cur.key != self._key:
            return f"{self.name} was paired again with a new key"
        self._stamp = stamp
        return None


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _settled(doc: dict) -> bool:
    return "paired" in doc or "error" in doc


def _is_finite_num(v) -> bool:
    """Whether ``v`` is a finite int or float (excluding bool and huge ints
    that overflow float conversion)."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    try:
        return math.isfinite(v)
    except OverflowError:
        return False


def _pending_doc(doc) -> dict | None:
    """A pending document of the written form, ``expires`` and any
    ``claimed`` floats, or None."""
    if not isinstance(doc, dict) or not isinstance(doc.get("key"), str) \
            or not _HEX64.fullmatch(doc["key"]):
        return None
    times = {k: doc[k] for k in ("expires", "claimed") if k in doc}
    if "expires" not in times or any(not _is_finite_num(v) for v in times.values()):
        return None
    return {**doc, **{k: float(v) for k, v in times.items()}}
