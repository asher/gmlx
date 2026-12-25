"""Who a node is, and which GGUF a model is.

A node's HELLO names its protocol, its node id, its name and its port.
Each node sends its node fields only to a peer that has proved the
pairing key: its gmlx, mlx-kquant and mlx versions, a hash of its gmlx
source, its chip and its RAM. Two nodes with different versions never
link. Two with the same versions and different source link only under
``GMLX_CLUSTER_ALLOW_SKEW=1``: the source hash covers every
``.py`` file of the installed gmlx package, the tensor name remap and the
copied model code among them, and those decide which tensors a segment
holds and what its layers compute.

A GGUF's identity is a sha256 of each shard's header (its metadata and
tensor table, every byte before the data), its shard sizes and sixteen
64 KiB probes of its data, so two Macs can tell they hold the same file
without reading all of it. A follower builds its layers from its own
copy's metadata, so two copies whose metadata differ in any byte are two
files, even when their sizes, tensors and data are equal.
"""
from __future__ import annotations

import functools
import hashlib
import os
import re
import socket
import subprocess
import threading
from pathlib import Path

from .errors import Status
from .protocol import PROTO

SKEW_ENV = "GMLX_CLUSTER_ALLOW_SKEW"
PROBES = 16
PROBE_BYTES = 64 << 10
# The most GPU cores a Mac reports; a count above it is dropped.
GPU_CORES_MOST = 512


@functools.lru_cache(maxsize=1)
def source_hash() -> str:
    """sha256 over the path and sha256 of every ``.py`` file of the
    installed gmlx package. Computed once per process."""
    import gmlx

    root = Path(gmlx.__file__).resolve().parent
    return source_hash_of(root)


def source_hash_of(root: Path) -> str:
    h = hashlib.sha256()
    files = sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)
    for p in files:
        rel = p.relative_to(root).as_posix()
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        h.update(f"{rel}\0{digest}\n".encode())
    return h.hexdigest()


def _dist_version(dist: str) -> str:
    from importlib import metadata

    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "unknown"


@functools.lru_cache(maxsize=1)
def versions() -> dict:
    import gmlx

    return {"gmlx": gmlx.__version__, "kq": _dist_version("mlx-kquant"),
            "mlx": _dist_version("mlx")}


def _sysctl(name: str) -> str:
    try:
        out = subprocess.run(["/usr/sbin/sysctl", "-n", name], capture_output=True,
                             text=True, errors="replace", timeout=5)
    except (OSError, ValueError, subprocess.SubprocessError):
        return ""
    return out.stdout.strip() if out.returncode == 0 else ""


def clean_cores(value) -> int:
    """``value`` as a GPU core count: an int from 1 to ``GPU_CORES_MOST``,
    else 0 (not known)."""
    ok = isinstance(value, int) and not isinstance(value, bool)
    return value if ok and 1 <= value <= GPU_CORES_MOST else 0


def read_gpu_cores() -> int:
    """The GPU's core count from the IORegistry, or 0 when it does not
    say."""
    try:
        out = subprocess.run(["/usr/sbin/ioreg", "-rc", "AGXAccelerator", "-d", "1"],
                             capture_output=True, text=True, errors="replace", timeout=5)
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0
    m = re.search(r'"gpu-core-count"\s*=\s*(\d{1,4})\b', out.stdout or "")
    return clean_cores(int(m.group(1))) if out.returncode == 0 and m else 0


# The chip and GPU core count once a read gave them. A read that fails is
# not kept: after warm() it is tried again only by the next warm(), so the
# STAT and load paths never run sysctl or ioreg.
_HW_LOCK = threading.Lock()
_HW: dict = {}
_WARMED = threading.Event()
_HW_READS = {"chip": (lambda: _sysctl("machdep.cpu.brand_string"), ""),
             "gpu_cores": (lambda: read_gpu_cores(), 0)}


def _hw(key: str, *, read: bool):
    with _HW_LOCK:
        if key in _HW:
            return _HW[key]
    fn, failed = _HW_READS[key]
    if not read:
        return failed
    got = fn()
    if got != failed:
        with _HW_LOCK:
            got = _HW.setdefault(key, got)
    return got


def warm() -> None:
    """Read this Mac's chip and GPU core count now, at serve start."""
    for key in _HW_READS:
        _hw(key, read=True)
    _WARMED.set()


def chip() -> str:
    return _hw("chip", read=not _WARMED.is_set()) or "unknown"


def gpu_cores() -> int:
    """This Mac's GPU core count, 0 when it is not known."""
    return _hw("gpu_cores", read=not _WARMED.is_set())


def ram_bytes() -> int:
    try:
        return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError):
        return 0


_NAME_RUN = re.compile(r"[^a-z0-9]+")


def clean_name(text: str) -> str:
    """A node name as the CLI takes it: lowercase letters, digits and
    single dashes, at most 63 characters."""
    return _NAME_RUN.sub("-", str(text).lower()).strip("-")[:63].rstrip("-")


def default_name() -> str:
    """This Mac's computer name as a node name."""
    name = ""
    try:
        out = subprocess.run(["/usr/sbin/scutil", "--get", "ComputerName"],
                             capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            name = out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        name = ""
    return clean_name(name or socket.gethostname().split(".")[0]) or "mac"


def node_info(node_id: str, name: str) -> dict:
    """Everything this node tells a peer, without the nonce: the HELLO
    fields and the node fields."""
    return {"proto": PROTO, "node_id": node_id, "name": name, **versions(),
            "source": source_hash(), "chip": chip(), "ram": ram_bytes(),
            "reclaim": True}


# What HELLO carries before AUTH, and what crosses only after it.
HELLO_FIELDS = ("proto", "node_id", "name", "port")
NODE_FIELDS = ("gmlx", "kq", "mlx", "source", "chip", "ram", "reclaim")
_FIELD_CHARS = 200


def shown(text, limit: int = _FIELD_CHARS) -> str:
    """``text`` safe to log or print on one line: each character that is
    not printable (a newline, a carriage return, an escape) becomes its
    backslash escape, and the result is cut to ``limit`` characters."""
    s = str(text)[:limit]
    if not s.isprintable():
        s = "".join(c if c.isprintable() else c.encode("unicode_escape").decode("ascii")
                    for c in s)
    return s[:limit]


def peer_text(value) -> str:
    """A string field of a peer's frame as :func:`shown` makes it; any
    other value is empty."""
    return shown(value) if isinstance(value, str) else ""


def hello_fields(info: dict) -> dict:
    return {k: info[k] for k in HELLO_FIELDS if k in info}


def node_fields(info: dict) -> dict:
    return {k: info.get(k) for k in NODE_FIELDS}


def peer_node_fields(meta) -> dict | None:
    """A peer's node fields from the meta of the AUTH frame that carries
    them, as strings :func:`shown` makes, a RAM byte count, and boolean
    capabilities, or None when there are none."""
    node = meta.get("node") if isinstance(meta, dict) else None
    if not isinstance(node, dict):
        return None
    out: dict = {k: shown(node.get(k)) for k in NODE_FIELDS
                 if k not in ("ram", "reclaim")}
    ram = node.get("ram")
    out["ram"] = (ram if isinstance(ram, int) and not isinstance(ram, bool)
                  and 0 <= ram <= (1 << 64) - 1 else 0)
    out["reclaim"] = node.get("reclaim") is True
    return out


def same_node(name: str, other: str | None = None) -> str:
    """Why a link between two nodes of one node id is refused, as the
    side named ``name`` says it: of ``other``, the side that connected,
    when given, which reads on both screens, else of the other side."""
    who = other or "the other side"
    return (f"{who} has the node id of {name}: a Mac does not pair or link with "
            "itself, and two Macs whose cluster folders hold one copied node.json must not "
            "pair; on the copied Mac, remove node.json and peers.json from that folder and "
            "pair it again")


def port_of(value) -> int | None:
    """``value`` when it is a TCP port number, else None."""
    if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 65535:
        return value
    return None


_VERSION_FIELDS = (("proto", "cluster protocol"), ("gmlx", "gmlx"),
                   ("kq", "mlx-kquant"), ("mlx", "mlx"))


def allow_skew() -> bool:
    return os.environ.get(SKEW_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def proto_refusal(mine: dict, theirs: dict) -> tuple[Status, str] | None:
    """Why this node refuses a peer's HELLO before AUTH: another cluster
    protocol. None when it speaks this one."""
    proto = theirs.get("proto")
    if not isinstance(proto, int) or isinstance(proto, bool) or proto != mine.get("proto"):
        them = peer_text(theirs.get("name")) or "the peer"
        if isinstance(proto, int) and not isinstance(proto, bool):
            said = str(proto) if proto.bit_length() <= 64 else "out-of-range"
        else:
            said = peer_text(proto) or "unknown"
        return (Status.E_VERSION,
                f"cluster protocol {said} on {them}, "
                f"{mine.get('proto')} on {mine.get('name') or 'this Mac'}; install the same "
                "releases on every Mac in the cluster")
    return None


def version_refusal(mine: dict, theirs: dict, *, skew_ok: bool | None = None
                    ) -> tuple[Status, str] | None:
    """Why this node refuses a peer's node fields after AUTH, or None. The
    message names both sides."""
    me = mine.get("name") or "this Mac"
    them = peer_text(theirs.get("name")) or "the peer"
    for key, label in _VERSION_FIELDS:
        a, b = mine.get(key), theirs.get(key)
        if str(a) != str(b):
            return (Status.E_VERSION,
                    f"{label} {b} on {them}, {a} on {me}; install the same "
                    "releases on every Mac in the cluster")
    if skew_ok is None:
        skew_ok = allow_skew()
    if mine.get("source") != theirs.get("source") and not skew_ok:
        return (Status.E_SKEW,
                f"gmlx {mine.get('gmlx')} on {them} and on {me} has different "
                f"source files; install the same gmlx tree on both, or set "
                f"{SKEW_ENV}=1 on both to link anyway")
    return None


def gguf_identity(path: str) -> str:
    """sha256 of the headers, the shard sizes and sixteen 64 KiB data
    probes of a (possibly split) GGUF."""
    from gmlx.load.preflight import find_split_shards

    return shards_identity(find_split_shards(path))


def shards_identity(shards) -> str:
    """:func:`gguf_identity` of the GGUF whose shards are the files
    ``shards``, in order. Their names play no part, so a received file is
    checked before it takes its name."""
    from gmlx.load.headerscan import scan_gguf

    h = hashlib.sha256(b"gmlx-gguf-identity-v2\n")
    spans = []
    for shard in shards:
        scan = scan_gguf(shard, array_limit=0)
        h.update(f"shard {scan.size} {scan.n_tensors} {scan.data_offset}\n".encode())
        for t in scan.tensors:
            shape = ",".join(str(d) for d in t.shape)
            h.update(f"{t.name}\0{t.type_name}\0{shape}\0{t.offset}\0{t.nbytes}\n".encode())
        _hash_span(h, shard, 0, min(scan.data_offset, scan.size))
        if scan.size > scan.data_offset:
            spans.append((shard, scan.data_offset, scan.size))
    total = sum(end - start for _, start, end in spans)
    for i in range(PROBES if total else 0):
        at = (total - PROBE_BYTES) * i // max(PROBES - 1, 1) if total > PROBE_BYTES else 0
        h.update(_probe(spans, max(at, 0)))
    return h.hexdigest()


# The identities read by file_identity, by what each shard's stat says.
# Read and evicted under _KNOWN_LOCK: the listener's threads read them too.
_KNOWN: dict = {}
_KNOWN_MOST = 64
_KNOWN_LOCK = threading.Lock()


def file_identity(path: str) -> str | None:
    """``gguf_identity`` of ``path``, its shards found by name beside the
    path as given (a link's folder, not its target's), read again only
    when a shard's device, inode, size, modification or change time moved
    since the last read; None for a file that cannot be read."""
    from gmlx.load.preflight import find_split_shards

    try:
        shards = find_split_shards(str(path))
        key = tuple((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
                    for st in map(os.stat, shards))
    except (OSError, ValueError):
        return None
    with _KNOWN_LOCK:
        known = _KNOWN.get(key)
    if known is not None:
        return known
    try:
        got = gguf_identity(str(path))
    except Exception:  # noqa: BLE001 - a file that is no GGUF has none
        return None
    with _KNOWN_LOCK:
        _KNOWN.pop(key, None)
        while len(_KNOWN) >= _KNOWN_MOST:
            _KNOWN.pop(next(iter(_KNOWN)))
        _KNOWN[key] = got
    return got


def _hash_span(h, path: str, start: int, end: int, chunk: int = 1 << 20) -> None:
    """Feed bytes ``start`` to ``end`` of ``path`` into ``h``."""
    with open(path, "rb") as f:
        f.seek(start)
        left = end - start
        while left > 0:
            data = f.read(min(chunk, left))
            if not data:
                raise OSError(f"{path} ended {left} bytes before its data")
            h.update(data)
            left -= len(data)


def _probe(spans, at: int) -> bytes:
    """``PROBE_BYTES`` from logical data offset ``at`` across the shards'
    data sections."""
    out = bytearray()
    want = PROBE_BYTES
    for shard, start, end in spans:
        n = end - start
        if at >= n:
            at -= n
            continue
        with open(shard, "rb") as f:
            f.seek(start + at)
            out += f.read(min(want, n - at))
        want = PROBE_BYTES - len(out)
        at = 0
        if not want:
            break
    return bytes(out)
