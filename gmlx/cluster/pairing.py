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
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import hmac
import json
import os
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


class PairingError(ValueError):
    """A code that does not parse, or a peer store that cannot be read."""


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
    if not isinstance(mac, str):
        return False
    return hmac.compare_digest(proof(key, role, nonce_c, nonce_s, id_c, id_s), mac)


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
        """This Mac's node id, made on first use."""
        doc = self._read_json(self.node_path, None)
        if isinstance(doc, dict) and isinstance(doc.get("node_id"), str):
            return doc["node_id"]
        with self.locked():
            doc = self._read_json(self.node_path, None)
            if isinstance(doc, dict) and isinstance(doc.get("node_id"), str):
                return doc["node_id"]
            node_id = secrets.token_hex(16)
            _write_private(self.node_path, json.dumps(
                {"node_id": node_id, "created": time.time()}, indent=2) + "\n")
            return node_id

    def peers(self) -> list[PeerRecord]:
        doc = self._read_json(self.peers_path, {"peers": []})
        rows = doc.get("peers") if isinstance(doc, dict) else None
        if not isinstance(rows, list):
            raise PairingError(f"{self.peers_path} has no peers list; remove it and pair again")
        out = []
        for row in rows:
            try:
                out.append(PeerRecord(**row))
            except TypeError as e:
                raise PairingError(f"{self.peers_path}: a peer entry does not parse ({e})") \
                    from None
        return out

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

    def _save(self, peers: list[PeerRecord]) -> None:
        self._ensure()
        _write_private(self.peers_path, json.dumps(
            {"peers": [asdict(p) for p in peers]}, indent=2) + "\n")

    def add_peer(self, rec: PeerRecord) -> PeerRecord:
        """Store a peer. A record with the same node id is replaced. A name
        another peer holds gets a numbered suffix."""
        with self.locked():
            peers = [p for p in self.peers() if p.node_id != rec.node_id]
            taken = {p.name for p in peers}
            base, n = rec.name, 2
            while rec.name in taken:
                rec.name = f"{base}-{n}"
                n += 1
            peers.append(rec)
            self._save(peers)
        return rec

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
    # key derived from the code (never the code), and when it expires.
    def write_pending(self, key: bytes, expires: float, name: str | None = None) -> None:
        self._ensure()
        _write_private(self.pending_path, json.dumps(
            {"key": key.hex(), "expires": expires, "name": name}) + "\n")

    def pending(self) -> dict | None:
        doc = self._read_json(self.pending_path, None)
        if not isinstance(doc, dict) or not isinstance(doc.get("key"), str):
            return None
        if float(doc.get("expires") or 0) < time.time():
            return None
        return doc

    def clear_pending(self) -> None:
        with contextlib.suppress(FileNotFoundError):
            self.pending_path.unlink()
