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
import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Crockford base32: no I, L, O or U, so a code read aloud is not misread.
CODE_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
CODE_LEN = 10
_CODE_FIX = {"O": "0", "I": "1", "L": "1"}
PAIR_WINDOW_S = 600.0

_SCRYPT = {"n": 1 << 14, "r": 8, "p": 1, "dklen": 32}
_DOMAIN = b"gmlx-cluster-v1"


_HEX64 = re.compile(r"[0-9a-f]{64}")
_NODE_ID = re.compile(r"[0-9a-f]{32}")


class PairingError(ValueError):
    """A code that does not parse, or a peer store that cannot be read."""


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
            f"printed it on the other Mac (got {text!r})")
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
    key: str                     # hex
    host: str | None = None      # the address the pairing ran over
    port: int | None = None
    paired_at: float = 0.0
    # Replicas route whole requests to a peer's own server.
    http_url: str | None = None
    extra: dict = field(default_factory=dict)

    def key_bytes(self) -> bytes:
        return bytes.fromhex(self.key)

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


class ClusterHome:
    """This Mac's node id, its peers and a pending pairing, in one folder."""

    def __init__(self, path: str | os.PathLike | None = None):
        self.path = Path(path) if path is not None else default_home()
        # (stat key, rows or the error) of the last peers.json read.
        self._peers_cache: tuple | None = None

    @property
    def peers_path(self) -> Path:
        return self.path / "peers.json"

    @property
    def node_path(self) -> Path:
        return self.path / "node.json"

    @property
    def pending_path(self) -> Path:
        return self.path / "pending.json"

    def _ensure(self) -> None:
        self.path.mkdir(parents=True, exist_ok=True, mode=0o700)
        with contextlib.suppress(OSError):
            os.chmod(self.path, 0o700)

    @contextlib.contextmanager
    def locked(self):
        """An exclusive lock over the folder's files, across processes."""
        self._ensure()
        fd = os.open(self.path / ".lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _read_json(self, path: Path, default):
        try:
            text = path.read_text()
        except FileNotFoundError:
            return default
        except OSError as e:
            raise PairingError(f"cannot read {path}: {e}") from None
        try:
            return json.loads(text)
        except ValueError as e:
            raise PairingError(f"{path} is not JSON ({e}); remove it and pair again") from None

    def node_id(self) -> str:
        """This Mac's node id, made on first use, and made again when the
        stored one is not of the issued form."""
        doc = self._read_json(self.node_path, None)
        if isinstance(doc, dict) and is_node_id(doc.get("node_id")):
            return doc["node_id"]
        with self.locked():
            doc = self._read_json(self.node_path, None)
            if isinstance(doc, dict) and is_node_id(doc.get("node_id")):
                return doc["node_id"]
            node_id = secrets.token_hex(16)
            _write_private(self.node_path, json.dumps(
                {"node_id": node_id, "created": time.time()}, indent=2) + "\n")
            return node_id

    def peers(self) -> list[PeerRecord]:
        """The paired Macs. ``peers.json`` is read again only when it
        changed (every write replaces the file), so a listener does not
        read it for each connection."""
        try:
            st = os.stat(self.peers_path)
        except FileNotFoundError:
            self._peers_cache = None
            return []
        except OSError as e:
            raise PairingError(f"cannot read {self.peers_path}: {e}") from None
        stamp = (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)
        if self._peers_cache is None or self._peers_cache[0] != stamp:
            try:
                rows = self._parse_peers(self._read_json(self.peers_path, {"peers": []}))
            except PairingError as e:
                rows = e
            self._peers_cache = (stamp, rows)
        rows = self._peers_cache[1]
        if isinstance(rows, PairingError):
            raise PairingError(str(rows))
        return [PeerRecord(**copy.deepcopy(row)) for row in rows]

    def _parse_peers(self, doc) -> list[dict]:
        rows = doc.get("peers") if isinstance(doc, dict) else None
        if not isinstance(rows, list):
            raise PairingError(f"{self.peers_path} has no peers list; remove it and pair again")
        for row in rows:
            try:
                PeerRecord(**row)
            except TypeError as e:
                raise PairingError(f"{self.peers_path}: a peer entry does not parse ({e})") \
                    from None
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
        self._ensure()
        _write_private(self.peers_path, json.dumps(
            {"peers": [asdict(p) for p in peers]}, indent=2) + "\n")

    @staticmethod
    def _put(peers: list[PeerRecord], rec: PeerRecord) -> list[PeerRecord]:
        peers = [p for p in peers if p.node_id != rec.node_id]
        taken = {p.name for p in peers}
        base, n = rec.name, 2
        while rec.name in taken:
            rec.name = f"{base}-{n}"
            n += 1
        return [*peers, rec]

    def add_peer(self, rec: PeerRecord) -> PeerRecord:
        """Store a peer. A record with the same node id is replaced. A name
        another peer holds gets a numbered suffix."""
        with self.locked():
            self._save(self._put(self.peers(), rec))
        return rec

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

    def update_address(self, node_id: str, host: str, port: int) -> None:
        with self.locked():
            peers = self.peers()
            for p in peers:
                if p.node_id == node_id and (p.host, p.port) != (host, port):
                    p.host, p.port = host, port
                    self._save(peers)
                    return

    # A pairing that `gmlx cluster pair` hands to a running listener: the
    # key derived from the code (never the code), and when it expires. The
    # listener that takes it writes the outcome into the same document,
    # `paired` (the node id) or `error` (why the store failed), and the
    # command that wrote it reads that and removes it.
    def write_pending(self, key: bytes, expires: float, name: str | None = None) -> None:
        with self.locked():
            _write_private(self.pending_path, json.dumps(
                {"key": key.hex(), "expires": expires, "name": name}) + "\n")

    def read_pending(self) -> dict | None:
        """pending.json as written, its outcome included, or None."""
        doc = self._read_json(self.pending_path, None)
        return doc if isinstance(doc, dict) and isinstance(doc.get("key"), str) else None

    @staticmethod
    def _settled(doc: dict) -> bool:
        return "paired" in doc or "error" in doc

    def pending(self) -> dict | None:
        """The pairing waiting to be taken: not expired, no outcome yet."""
        doc = self.read_pending()
        if doc is None or self._settled(doc):
            return None
        if float(doc.get("expires") or 0) < time.time():
            return None
        return doc

    def settle_pending(self, key: bytes, outcome: dict) -> bool:
        """Write ``outcome`` into pending.json while it holds ``key`` with
        no outcome; False, and nothing written, otherwise. When that write
        fails the document is removed, so the key is never taken twice, and
        the error is raised."""
        with self.locked():
            doc = self.read_pending()
            if doc is None or doc["key"] != key.hex() or self._settled(doc):
                return False
            try:
                _write_private(self.pending_path, json.dumps({**doc, **outcome}) + "\n")
            except OSError:
                with contextlib.suppress(FileNotFoundError):
                    self.pending_path.unlink()
                raise
        return True

    def clear_pending(self, key: bytes) -> None:
        """Remove pending.json while it holds ``key``."""
        with self.locked():
            try:
                doc = self.read_pending()
            except PairingError:
                return
            if doc is not None and doc["key"] == key.hex():
                with contextlib.suppress(FileNotFoundError):
                    self.pending_path.unlink()
