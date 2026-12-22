"""macOS process identity for long-lived children (serve daemon, menu bar).

A venv interpreter resolves to the framework Python.app stub, so backgrounded
processes show up as "Python" in ps / Activity Monitor, and the menu bar's
notification-permission prompt is attributed to "Python" too. The fix is a
copy of the ~50 KB interpreter stub under a `gmlx` filename, and not a
symlink, since execve resolves symlinks before it sets the kernel's process
name. Framework
builds (Homebrew, python.org) link their runtime by absolute path so the copy
runs from anywhere; python-build-standalone builds (uv-managed pythons) link
`@executable_path/../lib/libpythonX.Y.dylib`, which :func:`_copy_stub`
satisfies with a sibling `lib` symlink next to the copy. The copy lives
outside the venv, so children must be spawned with PYTHONEXECUTABLE pointing
at the venv interpreter (framework builds honor it when computing
sys.executable / sys.prefix); `cli.umbrella_main` pops the variable at startup
so it never leaks to grandchildren (MCP tool servers, launchd agents, ...).

The menu bar additionally runs from a minimal app bundle: notification
attribution follows NSBundle.mainBundle of the running executable, so a bare
renamed stub still reports the interpreter's bundle. The bundle, with the
launchd agents' trampoline in it, is signed ad hoc in a staging copy whose
Info.plist, trampoline, seal, runtime-lib link and executable are moved into
place only once signed and verified; where codesign is missing or fails, the
last signed app stays untouched if it still runs, else ``None`` is returned
(never the bare stub). A stamp keeps automatic starts from signing again
until codesign or the stub changes, the retry interval elapses, a manual
start asks to retry, or the service is installed again.

TCC (microphone, notifications) keys its grants to the binary's code
signature, and an ad-hoc signature is a per-binary hash: rewriting the copy
on every launch would silently revoke the user's grants on every restart.
Hence the sidecar stamp in :func:`_copy_stub`, by which the copy is rewritten
only when the source stub itself changed (an interpreter upgrade, which has
to prompt again), and the bundle's signature stamp in :func:`menubar_bundle`,
which signs again only when the Info.plist or the executable changed,
or, with the cluster's keys, the trampoline. Only the service install
writes the trampoline (:func:`agent_trampoline`), so the menu bar raised
from another venv leaves it and the signature as they are.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import logging
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

_log = logging.getLogger(__name__)

PROC_NAME = "gmlx"
BUNDLE_ID = "org.gmlx.commands.menubar"
# The cluster's Bonjour service type, as gmlx.cluster.discovery.SERVICE
# has it; the cluster package is not imported for the menu bar's plist.
SERVICE = "_gmlx._tcp"
# The system's codesign, not the first one on PATH. A folder on PATH can
# lie in a share that a container client writes, and launch signs the
# menu bar bundle when it starts a server.
_CODESIGN = "/usr/bin/codesign"
# Seconds one codesign call may take; one that takes longer is a signing
# failure, so a codesign that does not return never holds the launch.
_CODESIGN_TIMEOUT = 60
# A failed signing is tried again this long after it, as after a change:
# a failure that passes (codesign killed or busy, a copy that did not run
# once) heals within a day, and one that stays costs one try a day.
_RETRY_S = 24 * 3600
# A staging bundle older than this was left by a launch killed while it
# signed (four codesign calls at most), and the next signing removes it.
_STAGE_STALE_S = 600
# The namespace of the bundle executable's own LC_UUID. The copied stub
# would otherwise share the interpreter's, and macOS's Local Network
# privacy tells programs apart by it (Apple TN3179). Fixed, so the UUID
# stays the same across copies and releases.
_UUID_NS = uuid.UUID("5d7a1f5e-3c2b-5e0a-9a41-6b0f6c7d8e21")
_LC_UUID = 0x1B
# Whether a bundle that did not verify after signing was logged.
_VERIFY_LOGGED = False
# Sentinel for callers of _menubar_bundle that do not supply trampoline bytes.
_UNSET = object()
# Last standalone trampoline signing error (when the app itself stayed signed).
_LAST_TRAMPOLINE_ERROR: str | None = None
# Last named_python() error when no runnable copy could be prepared.
_LAST_NAMED_PYTHON_ERROR: str | None = None

_INFO_PLIST = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleName</key><string>{PROC_NAME}</string>
  <key>CFBundleDisplayName</key><string>{PROC_NAME}</string>
  <key>CFBundleIdentifier</key><string>{BUNDLE_ID}</string>
  <key>CFBundleExecutable</key><string>{PROC_NAME}</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>LSUIElement</key><true/>
  <key>NSMicrophoneUsageDescription</key>
  <string>Voice chat listens for the wake word and your questions.</string>
</dict>
</plist>
"""
# The keys the cluster adds to the plist (:func:`_info_plist`). A bundle
# takes them once a peer is paired or cluster.enabled is set, and keeps
# them: each change of the plist signs the bundle again, and a new
# signature asks for the TCC grants again.
_CLUSTER_KEYS = f"""  <key>NSLocalNetworkUsageDescription</key>
  <string>gmlx connects to the Macs you pair with it to run a model across them.</string>
  <key>NSBonjourServices</key>
  <array><string>{SERVICE}</string></array>
"""
_CLUSTER_MARK = "<key>NSLocalNetworkUsageDescription</key>"


def _info_plist(cluster: bool) -> str:
    """The bundle's Info.plist, with the cluster's keys when ``cluster``."""
    if not cluster:
        return _INFO_PLIST
    return _INFO_PLIST.replace("</dict>\n</plist>", _CLUSTER_KEYS + "</dict>\n</plist>")


def _proc_dir() -> Path:
    return Path(os.path.expanduser("~/.cache/gmlx/proc"))


def _app_dir() -> Path:
    """Home of the gmlx.app bundle. Application Support, not the cache: the
    launchd LaunchAgent references the bundle by absolute path, and cache
    cleaners feel entitled to delete ~/.cache - a broken login item is a
    worse failure than a re-copied stub."""
    return Path(os.path.expanduser("~/Library/Application Support/gmlx"))


def homebrew_keg() -> Path | None:
    """The Homebrew keg this venv lives in, or None. The formula puts the
    venv at ``<cellar>/<formula>/<version>/libexec``, and Homebrew writes
    ``INSTALL_RECEIPT.json`` at the keg root."""
    try:
        keg = Path(sys.prefix).parent.resolve()
    except OSError:
        return None
    return keg if (keg / "INSTALL_RECEIPT.json").is_file() else None


def stable_executable() -> str:
    """The venv interpreter, by a path that stays valid across upgrades.

    In a Homebrew keg the interpreter path holds the formula version, and
    ``brew cleanup`` deletes that directory after an upgrade. Launchd
    plists, the agent trampoline and restarted servers record this path, so
    for a keg it is given through ``<prefix>/opt/<formula>``, which always
    points to the linked version. Other installs get the plain absolute
    path."""
    exe = os.path.abspath(sys.executable)
    keg = homebrew_keg()
    if keg is None:
        return exe
    opt = keg.parent.parent.parent / "opt" / keg.parent.name
    try:
        rel = Path(os.path.realpath(os.path.dirname(exe))).relative_to(keg)
        if opt.resolve().parent != keg.parent:
            return exe
    except (ValueError, OSError):
        return exe
    return str(opt / rel / os.path.basename(exe))


def _stub_path() -> str:
    """The executable actually loaded in this process. Not
    ``realpath(sys.executable)``: on Homebrew framework builds that lands on
    the thin bin/python3.x launcher, which immediately re-execs the
    Python.app binary - a copy of the launcher would re-exec too and the
    child would show up as "Python" again. ``_NSGetExecutablePath`` reports
    the post-re-exec binary, which runs standalone and keeps its exec name."""
    import ctypes
    buf = ctypes.create_string_buffer(4096)
    size = ctypes.c_uint32(len(buf))
    dyld = ctypes.CDLL(None)
    if dyld._NSGetExecutablePath(buf, ctypes.byref(size)) == 0:
        return os.path.realpath(buf.value.decode())
    return os.path.realpath(sys.executable)


def _link_runtime_lib(dest: Path, src: str) -> None:
    """python-build-standalone interpreters (uv-managed pythons) link
    libpython as ``@executable_path/../lib/libpythonX.Y.dylib``, so a bare
    copy of the binary aborts in dyld. Keep a ``lib`` symlink beside the
    copy's parent directory resolving that reference back to the source
    interpreter's own lib/. Framework builds link by absolute path and have
    no sibling lib/, so nothing is created (and a link left by a previous
    interpreter is removed). A symlink keeps the copy's bytes - and its
    TCC-keyed CDHash - untouched."""
    target = Path(src).parent.parent / "lib"
    link = dest.parent.parent / "lib"
    if os.path.realpath(link.parent) == os.path.realpath(target.parent):
        return                       # the copy is its own source
    if link.is_symlink():
        if target.is_dir() and os.readlink(link) == str(target):
            return
        link.unlink()
    elif link.exists():
        return                       # a real directory - not ours to manage
    if target.is_dir():
        link.symlink_to(target)


def _atomic_write(dest: Path, data, *, mode: int | None = None) -> None:
    """Write ``data`` (str or bytes) to ``dest`` via a unique temp file in the
    same directory + rename. The unique name (not a fixed ``.tmp``) avoids
    racing a concurrent writer, and the temp is removed if the write raises so
    no partial file is left behind."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent),
                                    prefix=dest.name + ".", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb" if isinstance(data, bytes) else "w") as f:
            f.write(data)
        if mode is not None:
            tmp.chmod(mode)
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _same_file(a, b) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _inode(path: Path) -> int | None:
    try:
        return os.stat(path).st_ino
    except OSError:
        return None


def _copy_stub(dest: Path, stamp: Path | None = None, mark: Path | None = None) -> bool:
    """Place a current copy of the interpreter stub at ``dest``. Skips the
    copy when one from this exact stub is already there, judged by a sidecar
    stamp of the source's identity - not by the copy's own size/mtime, which
    codesign rewrites in place: re-copying (and re-signing) on every launch
    would give the binary a fresh CDHash each time and silently revoke the
    TCC grants (microphone, notifications) keyed to it. Either way the
    runtime-lib symlink is (re)ensured - see :func:`_link_runtime_lib`.
    A process that runs ``dest`` itself copies nothing. ``mark``, when
    given and missing, is written empty before the copy, and removed again
    when the copy fails. Returns True when the file was (re)written."""
    src = _stub_path()
    if _same_file(src, dest):
        return False
    st = os.stat(src)
    stamp = stamp or dest.with_name(dest.name + ".src")
    want = f"{src} {st.st_size} {st.st_mtime}"
    try:
        if dest.exists() and stamp.read_text() == want:
            _link_runtime_lib(dest, src)
            return False
    except OSError:
        pass
    marked = mark is not None and not mark.exists()
    if marked:
        _atomic_write(mark, "")
    before = _inode(dest)
    try:
        _atomic_write(dest, Path(src).read_bytes(), mode=0o755)
    except BaseException:
        # Where ``dest`` is as it was, the mark this call wrote goes too.
        # The rename gives ``dest`` a new inode, so an interrupt after it
        # keeps the mark.
        if marked and _inode(dest) == before:
            with contextlib.suppress(OSError):
                mark.unlink()
        raise
    stamp.write_text(want)
    _link_runtime_lib(dest, src)
    return True


# The PATH that child_env gives in a child_path block, else None.
_CHILD_PATH: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "gmlx_child_path", default=None)


@contextlib.contextmanager
def child_path(path: str):
    """Give ``path`` as PATH to each child environment that
    :func:`child_env` makes in this block, in this thread only. The
    environment of this process stays as it is. Container launch uses it
    for the server and the menu bar that it starts."""
    token = _CHILD_PATH.set(path)
    try:
        yield
    finally:
        _CHILD_PATH.reset(token)


def child_env() -> dict:
    """Environment for a child exec'd through a renamed stub: the venv
    interpreter path, so getpath still lands in this venv, and a
    ``PYTHONPATH`` without its empty and relative entries. An empty entry,
    which ``export PYTHONPATH="$PYTHONPATH:/x"`` leaves when the variable was
    unset, means the current folder, and ``-P`` does not remove it. In a
    :func:`child_path` block, PATH is the one that the block gives."""
    env = dict(os.environ)
    path = _CHILD_PATH.get()
    if path is not None:
        env["PATH"] = path
    env["PYTHONEXECUTABLE"] = stable_executable()
    kept = [p for p in env.pop("PYTHONPATH", "").split(os.pathsep) if os.path.isabs(p)]
    if kept:
        env["PYTHONPATH"] = os.pathsep.join(kept)
    return env


def pythonpath_holds_cwd(value: str | None = None) -> bool:
    """Whether ``PYTHONPATH`` (``value``, else the environment's) has an empty
    or relative entry, which puts the current folder on every Python import
    path, this gmlx command's included."""
    value = os.environ.get("PYTHONPATH") if value is None else value
    return bool(value) and any(not os.path.isabs(p) for p in value.split(os.pathsep))


def launchd_reexec(refresh, argv_tail: list) -> bool:
    """Boot shim for launchd agents: their plists run the gmlx.app trampoline
    (or, for older installs, the venv interpreter), and the entry point calls
    this to re-exec the same pid through a freshly-refreshed app bundle so
    ps and TCC see "gmlx". Refreshing *before* the exec is the point - a
    plist that execs a copied stub directly crash-loops in dyld forever
    after an interpreter swap, since no gmlx code runs before the exec.

    Returns True when this process is already running inside the re-exec'd
    target (``GMLX_LAUNCHD_REEXEC`` was set). Returns False when ``refresh``
    gives no target, raises, or ``os.execve`` fails; the caller decides how
    to handle it without prompting as plain Python."""
    if os.environ.pop("GMLX_LAUNCHD_REEXEC", None) is not None:
        return True
    try:
        target = refresh()
    except Exception:
        return False
    if not target:
        return False
    env = child_env()
    env["GMLX_LAUNCHD_REEXEC"] = "1"
    try:
        os.execve(target, [*gmlx_argv(target), *argv_tail], env)
    except OSError:
        return False
    return True


def gmlx_argv(exe: str) -> list[str]:
    """``exe -P -m gmlx``. Without ``-P``, Python puts the current folder
    first on ``sys.path``, so a ``gmlx`` package in the folder a command
    runs from, such as one a container client wrote into a shared project,
    would run in place of the installed gmlx. ``-P`` rather than
    ``PYTHONSAFEPATH``, because the variable would reach the server's own
    children too."""
    return [exe, "-P", "-m", "gmlx"]


def with_safe_path(argv: list) -> list:
    """``argv`` with ``-P`` added when it runs ``-m gmlx`` without it, as the
    argv a runfile or the menu bar's autostart record from an older gmlx
    holds."""
    argv = [str(x) for x in argv]
    if argv[1:3] == ["-m", "gmlx"]:
        return [argv[0], "-P", *argv[1:]]
    return argv


def named_python_failure() -> str | None:
    """Why the last :func:`named_python` call failed to prepare a new copy,
    or None."""
    return _LAST_NAMED_PYTHON_ERROR


def _restore_runtime_lib(dest: Path, prev_link: str | None) -> None:
    link = dest.parent.parent / "lib"
    with contextlib.suppress(OSError):
        if link.is_symlink():
            if prev_link is not None and os.readlink(link) == prev_link:
                return
            link.unlink()
        elif link.exists():
            return
        if prev_link is not None:
            link.symlink_to(prev_link)


def _prepare_named_copy(dest: Path, src: str) -> tuple[bool, str | None]:
    """Stage a copy of ``src`` in ``dest.parent`` (so uv's ``../lib`` link
    resolves), verify it runs unsigned or else ad-hoc signed, and swap it
    into ``dest`` only once it passes ``-P -c 'import gmlx'``."""
    link = dest.parent.parent / "lib"
    prev_link = None
    if link.is_symlink():
        with contextlib.suppress(OSError):
            prev_link = os.readlink(link)
    tmp: Path | None = None
    swapped = False
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(dest.parent),
                                        prefix=dest.name + ".", suffix=".tmp")
        os.close(fd)
        tmp = Path(tmp_name)
        shutil.copyfile(src, tmp)
        tmp.chmod(0o755)
        _link_runtime_lib(dest, src)
        run_why = _runs_error(tmp, log=False)
        if run_why is not None:
            try:
                signed = subprocess.run(
                    [_CODESIGN, "-s", "-", "-f", "--identifier", PROC_NAME, str(tmp)],
                    capture_output=True, text=True, errors="replace",
                    timeout=_CODESIGN_TIMEOUT, check=False)
            except FileNotFoundError:
                return False, f"{_CODESIGN} is missing"
            except subprocess.TimeoutExpired:
                return False, f"{_CODESIGN} did not finish in {_CODESIGN_TIMEOUT} s"
            except Exception as e:  # noqa: BLE001 - report reason, never raise
                return False, str(e)
            if signed.returncode != 0:
                why = (" ".join((signed.stderr or signed.stdout or "").split())
                       or f"exit status {signed.returncode}")
                return False, f"codesign failed ({why})"
            run_why = _runs_error(tmp, log=False)
            if run_why is not None:
                return False, f"the signed copy does not run ({run_why})"
        os.replace(tmp, dest)
        swapped = True
        return True, None
    except OSError as e:
        return False, str(e)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        if not swapped:
            _restore_runtime_lib(dest, prev_link)


def named_python() -> str | None:
    """Path to a runnable `gmlx`-named interpreter copy, or None (non-macOS
    or failure). Always probes the existing copy with ``-P -c 'import gmlx'``
    even when its ``.src`` stamp matches. Leaves a working copy untouched
    (so uv and Homebrew copies stay unsigned). If it does not run, stages a
    replacement in ``proc/``, signs ad hoc only if the unsigned copy fails,
    probes it, and swaps it in only once it runs. Spawn with
    :func:`child_env` so the child resolves this venv."""
    global _LAST_NAMED_PYTHON_ERROR

    if sys.platform != "darwin":
        return None
    _LAST_NAMED_PYTHON_ERROR = None
    try:
        dest = _proc_dir() / PROC_NAME
        src = _stub_path()
        if _same_file(src, dest):
            return str(dest)
        st = os.stat(src)
        stamp = dest.with_name(dest.name + ".src")
        want = f"{src} {st.st_size} {st.st_mtime}"
        try:
            stamp_same = dest.is_file() and stamp.read_text() == want
        except OSError:
            stamp_same = False
        if stamp_same:
            _link_runtime_lib(dest, src)
            if _runs_error(dest, log=False) is None:
                return str(dest)
        ok, why = _prepare_named_copy(dest, src)
        if ok:
            _atomic_write(stamp, want)
            return str(dest)
        _LAST_NAMED_PYTHON_ERROR = why
        _log.warning("could not prepare %s: %s", dest, why)
        if not stamp_same and dest.is_file() and _runs_error(dest) is None:
            return str(dest)
        return None
    except OSError as e:
        _LAST_NAMED_PYTHON_ERROR = str(e)
        _log.warning("could not prepare %s: %s", PROC_NAME, e)
        return None


def _macho_uuids(data) -> list[tuple[int, int, int]]:
    """``(offset, cputype, cpusubtype)`` of the LC_UUID of each slice of the
    Mach-O image ``data``, thin or universal; empty for what is no
    Mach-O."""
    out = []
    magic = struct.unpack_from(">I", data, 0)[0] if len(data) >= 8 else 0
    if magic in (0xCAFEBABE, 0xCAFEBABF):
        n = struct.unpack_from(">I", data, 4)[0]
        wide = magic == 0xCAFEBABF
        size = 32 if wide else 20
        bases = [struct.unpack_from(">Q" if wide else ">I", data, 8 + k * size + 8)[0]
                 for k in range(min(n, 64)) if 8 + (k + 1) * size <= len(data)]
    else:
        bases = [0]
    for base in bases:
        if base + 32 > len(data):
            continue
        head = struct.unpack_from("<I", data, base)[0]
        if head not in (0xFEEDFACF, 0xFEEDFACE):
            continue
        cpu, sub, _kind, ncmds, _size = struct.unpack_from("<iiIII", data, base + 4)
        at = base + (32 if head == 0xFEEDFACF else 28)
        for _ in range(ncmds):
            if at + 8 > len(data):
                break
            cmd, cmdsize = struct.unpack_from("<II", data, at)
            if cmd == _LC_UUID and cmdsize >= 24 and at + 24 <= len(data):
                out.append((at + 8, cpu, sub))
                break
            if cmdsize < 8:
                break
            at += cmdsize
    return out


def own_uuid(cputype: int, cpusubtype: int) -> uuid.UUID:
    """The LC_UUID the bundle executable's slice of that CPU takes."""
    return uuid.uuid5(_UUID_NS, f"{BUNDLE_ID} {cputype} {cpusubtype}")


def _set_own_uuid(exe: Path) -> bool:
    """Give each slice of ``exe`` its own LC_UUID (:func:`own_uuid`).
    Returns True when the file was rewritten."""
    data = bytearray(exe.read_bytes())
    changed = False
    for at, cpu, sub in _macho_uuids(data):
        want = own_uuid(cpu, sub).bytes
        if bytes(data[at:at + 16]) != want:
            data[at:at + 16] = want
            changed = True
    if changed:
        _atomic_write(exe, bytes(data), mode=0o755)
    return changed


def _sign_bundle(exe: Path, scripts: list[Path]) -> str | None:
    """Sign each trampoline in ``scripts``, and then the bundle of ``exe``
    ad hoc under the bundle id, so the bundle's seal holds its trampoline
    as signed, and check that it verifies. Each call has
    :data:`_CODESIGN_TIMEOUT` seconds. Returns None once it verifies, else
    why not."""
    try:
        # codesign seals the bundle's MacOS/ siblings as nested code, which
        # must be signed first. A script's signature lives in its xattrs,
        # so this never touches the exe's TCC-keyed CDHash.
        for argv in [[_CODESIGN, "-s", "-", "-f", str(s)] for s in scripts] + [
                [_CODESIGN, "-s", "-", "-f", "--identifier", BUNDLE_ID, str(exe)]]:
            signed = subprocess.run(argv, capture_output=True, text=True,
                                    errors="replace", timeout=_CODESIGN_TIMEOUT,
                                    check=False)
            if signed.returncode != 0:
                why = (" ".join((signed.stderr or signed.stdout or "").split())
                       or f"exit status {signed.returncode}")
                return f"codesign failed ({why})"
        done = subprocess.run([_CODESIGN, "--verify", str(exe)], capture_output=True,
                              text=True, errors="replace",
                              timeout=_CODESIGN_TIMEOUT, check=False)
    except FileNotFoundError:
        return f"{_CODESIGN} is missing"
    except subprocess.TimeoutExpired:
        return f"{_CODESIGN} did not finish in {_CODESIGN_TIMEOUT} s"
    except Exception as e:  # noqa: BLE001 - signing is best effort, never a failure
        return str(e)
    if done.returncode == 0:
        return None
    why = " ".join((done.stderr or done.stdout or "").split()) or "no reason given"
    return f"it does not verify after signing ({why})"


def _gmlx_version() -> str:
    try:
        import gmlx

        return str(gmlx.__version__)
    except Exception:  # noqa: BLE001 - no version, no change seen
        return "unknown"


def _codesign_id() -> str:
    """Which codesign signs. A new one, as a macOS update brings, is tried
    on a bundle that the last one did not sign."""
    try:
        st = os.stat(_CODESIGN)
    except OSError:
        return f"{_CODESIGN} missing"
    return f"{_CODESIGN} {st.st_ino} {st.st_size} {st.st_mtime_ns}"


def _sign_in_stage(exe: Path, script: bytes | None, info: str | None = None,
                   own: bool = True) -> str | None:
    """Build the bundle of ``exe`` in a staging folder beside it, from the
    stub, the plist text ``info`` and the trampoline ``script`` when there
    is one; give its executable its own LC_UUID when ``own`` (the cluster's
    plist); sign only the staged copies; and move them into the live bundle
    only once ``codesign --verify`` and the staged ``gmlx`` import check
    pass. A failed sign or probe leaves the live bundle byte for byte as it
    was. Returns None once signed and swapped, else why not."""
    contents = exe.parent.parent
    base = contents.parent.parent
    base.mkdir(parents=True, exist_ok=True)
    unsigned = base / f"{PROC_NAME}.app.unsigned"
    now = time.time()
    for old in base.glob(f"{PROC_NAME}.app.stage.*"):
        with contextlib.suppress(OSError):
            if now - old.stat().st_mtime > _STAGE_STALE_S:
                shutil.rmtree(old, ignore_errors=True)
    stage = Path(tempfile.mkdtemp(dir=str(base), prefix=f"{PROC_NAME}.app.stage."))
    try:
        staged = stage / contents.parent.name / "Contents"
        bin_ = staged / "MacOS" / exe.name
        bin_.parent.mkdir(parents=True)
        (staged / "Info.plist").write_text(_INFO_PLIST if info is None else info)
        (staged / "Info.plist").chmod(0o644)
        src = _stub_path()
        shutil.copyfile(src, bin_)
        bin_.chmod(0o755)
        _link_runtime_lib(bin_, src)
        tramp = None
        if script is not None:
            tramp = bin_.parent / f"{PROC_NAME}-agent"
            tramp.write_bytes(script)
            tramp.chmod(0o755)
        if own:
            _set_own_uuid(bin_)
        why = _sign_bundle(bin_, [tramp] if tramp is not None else [])
        if why is not None:
            return why
        run_why = _runs_error(bin_)
        if run_why is not None:
            return f"the signed copy does not run ({run_why})"
        # Mark and clear the old signed stamp before mutating the live
        # bundle so a crash mid-swap forces a rebuild on every retry.
        _atomic_write(unsigned, "")
        (base / f"{PROC_NAME}.app.signed").unlink(missing_ok=True)
        exe.parent.mkdir(parents=True, exist_ok=True)
        if tramp is not None:
            os.replace(tramp, exe.parent / tramp.name)
        seal = staged / "_CodeSignature"
        if seal.is_dir():
            live_seal = contents / "_CodeSignature"
            live_seal.mkdir(exist_ok=True)
            keep = set()
            for f in seal.iterdir():
                keep.add(f.name)
                os.replace(f, live_seal / f.name)
            for f in live_seal.iterdir():
                if f.name not in keep:
                    with contextlib.suppress(OSError):
                        f.unlink()
        os.replace(staged / "Info.plist", contents / "Info.plist")
        _link_runtime_lib(exe, src)
        os.replace(bin_, exe)
        return None
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _sign_script_staged(script: Path, body: bytes) -> str | None:
    """Write ``body`` to a temp file beside the bundle, sign it ad hoc, and
    move it into ``script`` only once signing succeeds. Leaves any existing
    ``script`` untouched on failure."""
    base = _app_dir()
    base.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(base), prefix=f"{PROC_NAME}-agent.",
                                    suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(body)
        tmp.chmod(0o755)
        done = subprocess.run([_CODESIGN, "-s", "-", "-f", str(tmp)],
                              capture_output=True, text=True, errors="replace",
                              timeout=_CODESIGN_TIMEOUT, check=False)
        if done.returncode != 0:
            why = " ".join((done.stderr or done.stdout or "").split()) or "no reason given"
            return f"the trampoline could not be signed ({why})"
        script.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, script)
        return None
    except FileNotFoundError:
        return f"{_CODESIGN} is missing"
    except subprocess.TimeoutExpired:
        return f"{_CODESIGN} did not finish in {_CODESIGN_TIMEOUT} s"
    except Exception as e:  # noqa: BLE001 - signing reports why, never raises
        return str(e)
    finally:
        tmp.unlink(missing_ok=True)


def _verifies(exe: Path) -> bool:
    """Whether ``exe`` carries a gmlx code-signature identifier."""
    try:
        done = subprocess.run(
            [_CODESIGN, "-dv", str(exe)], capture_output=True, text=True,
            errors="replace", timeout=_CODESIGN_TIMEOUT, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    if done.returncode != 0:
        return False
    for line in (done.stderr + done.stdout).splitlines():
        if line.startswith("Identifier="):
            return line.split("=", 1)[1].startswith("org.gmlx.")
    return False


def _runs_error(exe: Path, *, log: bool = True) -> str | None:
    """Run ``exe -P -c 'import gmlx'`` under :func:`child_env`. Returns None
    when it exits 0, else a short reason (logged when ``log`` is true)."""
    try:
        done = subprocess.run([str(exe), "-P", "-c", "import gmlx"],
                              env=child_env(), stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                              text=True, errors="replace", timeout=60, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        if log:
            _log.warning("%s did not run: %s", exe, e)
        return str(e)
    if done.returncode == 0:
        return None
    rc = done.returncode
    status = f"signal {-rc}" if rc < 0 else f"exit status {rc}"
    err = " ".join((done.stderr or "").split())
    if len(err) > 200:
        err = err[:200] + "..."
    detail = f"{status}: {err}" if err else status
    if log:
        _log.warning("%s did not run (%s)", exe, detail)
    return detail


def _runs(exe: Path) -> bool:
    """Whether ``exe`` imports gmlx under :func:`child_env` and exits 0."""
    return _runs_error(exe) is None


def _sh_dq(value: str) -> str:
    """Escape ``value`` for placement inside POSIX sh double quotes."""
    return (value.replace("\\", "\\\\").replace('"', '\\"')
            .replace("$", "\\$").replace("`", "\\`"))


def _trampoline_body(exe: str) -> str:
    """The sh script of :func:`agent_trampoline` for the bundle binary
    ``exe``. Repairs a broken bundle via a child Python before falling back
    to cluster-off serving for headless ``serve`` or exiting 0 for the menu
    bar agent so launchd does not crash-loop."""
    py = stable_executable()
    return (
        '#!/bin/sh\n'
        f'BIN="{_sh_dq(exe)}"\n'
        f'PY="{_sh_dq(py)}"\n'
        'export PYTHONEXECUTABLE="$PY"\n'
        'if "$BIN" -P -c "import gmlx" 2>/dev/null; then\n'
        '    export GMLX_LAUNCHD_REEXEC=1\n'
        '    exec "$BIN" -P -m gmlx "$@"\n'
        'fi\n'
        'REASON=$("$PY" -P -c "import gmlx.serve.procname as p; '
        'ok = p.menubar_bundle(retry=True, repair=True) is not None; '
        'why = p.bundle_sign_failure() or \'signing failed\' if not ok else \'\'; '
        'print(\' \'.join(why.split())); '
        'raise SystemExit(0 if ok else 1)")\n'
        'if [ $? -eq 0 ] && "$BIN" -P -c "import gmlx" 2>/dev/null; then\n'
        '    export GMLX_LAUNCHD_REEXEC=1\n'
        '    exec "$BIN" -P -m gmlx "$@"\n'
        'fi\n'
        'REASON="${REASON:-gmlx.app could not be rebuilt or signed}"\n'
        'if [ "$1" = "serve" ]; then\n'
        '    echo "warning: gmlx.app could not run ($REASON); starting server with cluster off" >&2\n'
        '    export GMLX_CLUSTER=0\n'
        '    export GMLX_CLUSTER_OFF_REASON="gmlx.app could not run ($REASON)"\n'
        '    exec "$PY" -P -m gmlx "$@"\n'
        'fi\n'
        'echo "error: gmlx.app could not run ($REASON); menu bar agent exiting" >&2\n'
        'exit 0\n'
    )


def _bundle_exe() -> Path:
    return _app_dir() / f"{PROC_NAME}.app" / "Contents" / "MacOS" / PROC_NAME


def runs_bundle() -> bool:
    """Whether this process runs the gmlx.app bundle's executable, as the
    menu bar does. Its loaded executable is then no interpreter stub to
    build the bundle from."""
    return sys.platform == "darwin" and _same_file(_stub_path(), _bundle_exe())


def cluster_keys_in_bundle() -> bool:
    """Whether the gmlx.app bundle's Info.plist on disk has the cluster's
    keys."""
    try:
        # Bytes: a plist that is not UTF-8 has no keys, and raises nothing.
        return _CLUSTER_MARK.encode() in (_bundle_exe().parent.parent / "Info.plist"
                                          ).read_bytes()
    except OSError:
        return False


def bundle_sign_failure() -> str | None:
    """Why the gmlx.app bundle on disk is not signed, as the last
    :func:`menubar_bundle` or :func:`agent_trampoline` recorded it, or None
    when it is signed."""
    base = _app_dir()
    unsigned = base / f"{PROC_NAME}.app.unsigned"
    try:
        why = unsigned.read_text().split("\n", 2)
    except OSError:
        why = None
    if why is None and (base / f"{PROC_NAME}.app.signed").exists():
        return _LAST_TRAMPOLINE_ERROR
    if why is None and _LAST_TRAMPOLINE_ERROR is not None:
        return _LAST_TRAMPOLINE_ERROR
    return (why[2].strip() if why and len(why) == 3 else "") or "no reason recorded"


def menubar_bundle_exists() -> bool:
    """Whether the gmlx.app bundle is on disk."""
    return (_bundle_exe().parent.parent / "Info.plist").exists() or _bundle_exe().exists()


def _cluster_wanted(enabled: bool | None) -> bool:
    """Whether the cluster runs on this Mac by the setting ``enabled``
    (``cluster.enabled``, None when unset) and the pairing store, as
    ``gmlx.cluster.enabled`` decides it."""
    try:
        from types import SimpleNamespace

        from gmlx import cluster

        return cluster.enabled(SimpleNamespace(enabled=enabled))
    except Exception:  # noqa: BLE001 - a store that does not read pairs nothing
        return False


def menubar_bundle(cluster: bool | None = None, *, retry: bool = False,
                   repair: bool = False) -> str | None:
    """Executable path inside a minimal gmlx.app bundle (so notification
    prompts read "gmlx"), or None. Spawn with :func:`child_env`.

    The plist takes the cluster's keys, and the executable its own
    LC_UUID, once the cluster runs on this Mac (a peer paired, or
    ``cluster``, the cluster.enabled setting, true) and ``GMLX_CLUSTER``
    is not 0. A bundle that has them keeps them, whatever the pairing
    store says later. A bundle without them that an earlier gmlx signed
    keeps its signature.

    The bundle is signed again whenever its Info.plist or executable
    changed since its last signature, and with the cluster's keys its
    trampoline too, by a stamp beside the bundle. It seals the trampoline
    on disk as it is, and writes none (:func:`agent_trampoline` does,
    and signs a new one alone while the plist has no cluster keys). A
    new signature has a new CDHash, so the TCC grants keyed to it are
    asked for once more. In the bundle's own process, as the menu bar
    runs, this changes nothing and gives the bundle's executable.

    The bundle is built and signed in a staging copy, and swapped into
    place only once signed and verified (:func:`_sign_in_stage`). Where
    codesign is missing or fails, the last signed app stays untouched and
    is returned if it still runs; otherwise this returns None (never an
    unsigned copy). A stamp beside the bundle records the failure, and
    later automatic starts take its outcome without signing until
    codesign, gmlx, the stub, the plist or the trampoline changes, the
    caller passes ``retry=True`` (manual start or service install), or
    the stamp's age reaches ``_RETRY_S``. With ``repair=True``, a bundle
    whose stamps match is probed with ``_runs`` and rebuilt if it fails."""
    return _menubar_bundle(cluster, retry=retry, repair=repair)[0]


def _menubar_bundle(cluster: bool | None, *, trampoline=_UNSET,
                    require_signed: bool = False, retry: bool = False,
                    repair: bool = False) -> tuple[str | None, bool]:
    """:func:`menubar_bundle`, and whether it signed the trampoline."""
    global _VERIFY_LOGGED, _LAST_TRAMPOLINE_ERROR

    if sys.platform != "darwin":
        return None, False
    try:
        exe = _bundle_exe()
        if runs_bundle():
            return str(exe), False
        contents = exe.parent.parent
        base = contents.parent.parent
        plist = contents / "Info.plist"
        try:
            on_disk: str | None = plist.read_bytes().decode("utf-8", "replace")
        except OSError:
            on_disk = None
        lan = (on_disk is not None and _CLUSTER_MARK in on_disk) or _cluster_wanted(cluster)
        info = _info_plist(lan)
        # Stamps outside the bundle: codesign seals the bundle's
        # subcomponents and refuses to sign with a foreign file in
        # Contents/MacOS.
        src = base / f"{PROC_NAME}.app.src"
        signed = base / f"{PROC_NAME}.app.signed"
        unsigned = base / f"{PROC_NAME}.app.unsigned"
        src_path = _stub_path()
        st = os.stat(src_path)
        src_stamp = f"{src_path} {st.st_size} {st.st_mtime}"
        try:
            src_same = exe.is_file() and src.read_text() == src_stamp
        except OSError:
            src_same = False
        if trampoline is _UNSET:
            try:
                script = (exe.parent / f"{PROC_NAME}-agent").read_bytes()
            except FileNotFoundError:
                script = None
        else:
            script = trampoline
        # Without the cluster's keys, as before them, a new trampoline is
        # signed alone (agent_trampoline) and the bundle keeps its signature.
        tramp = (hashlib.sha256(script).hexdigest() if script is not None else "none"
                 ) if lan else "-"
        want = hashlib.sha256(info.encode()).hexdigest() + " " + src_stamp + " " + tramp
        try:
            unsigned_text = unsigned.read_text()
            unsigned_exists = True
        except OSError:
            unsigned_text = ""
            unsigned_exists = False
        had_unswapped = unsigned_exists and unsigned_text == ""
        if had_unswapped:
            signed.unlink(missing_ok=True)
        try:
            # An unsigned stamp beside a matching signed one is a swap cut
            # short: the live bundle may hold mixed files.
            same = (src_same and on_disk == info
                    and signed.read_text() == want and not unsigned_exists)
        except OSError:
            same = False
        if (not same and src_same and not lan and on_disk == info
                and not signed.exists() and not unsigned_exists
                and _verifies(exe)):
            # Signed by a gmlx that kept no stamp, under this plist and
            # this stub: a new signature would only ask for its grants again.
            _atomic_write(src, src_stamp)
            _atomic_write(signed, want)
            same = True
        if same:
            _link_runtime_lib(exe, src_path)
            if not repair or _runs(exe):
                _retire_cache_bundle()
                return str(exe), False
            same = False
        key = f"{want} {_codesign_id()} {_gmlx_version()}"
        last = unsigned_text.split("\n", 2) if unsigned_exists else []
        try:
            # A stamp dated ahead, from a clock set back, ages from now too.
            fresh = unsigned_exists and abs(time.time() - unsigned.stat().st_mtime) < _RETRY_S
        except OSError:
            fresh = False
        sealed = False
        use_cache = not retry and len(last) == 3 and last[0] == key and fresh
        if use_cache and repair and last[1] == "runs":
            if not (exe.is_file() and signed.exists() and _runs(exe)):
                use_cache = False
        if use_cache:
            why = last[2]
            last_runs = last[1] == "runs" and exe.is_file() and signed.exists()
            runs = not require_signed and last_runs
        else:
            why = _sign_in_stage(exe, script, info, own=lan)
            sealed = script is not None and why is None
            if why is None:
                _LAST_TRAMPOLINE_ERROR = None
                unsigned.unlink(missing_ok=True)
                _atomic_write(src, src_stamp)
                _atomic_write(signed, want)
                _retire_cache_bundle()
                return str(exe), sealed
            # Keep signed and the live bundle intact so a working signed app
            # can still run until signing recovers. Record whether the last
            # signed app runs regardless of require_signed so a failed service
            # install does not block automatic menu bar starts for _RETRY_S.
            last_runs = (not had_unswapped and exe.is_file()
                         and signed.exists() and _runs(exe))
            runs = not require_signed and last_runs
            _atomic_write(unsigned, f"{key}\n{'runs' if last_runs else 'fails'}\n{why}")
        if not _VERIFY_LOGGED:
            _VERIFY_LOGGED = True
            if last_runs:
                _log.warning("the %s.app bundle could not be signed: %s; "
                             "keeping the last signed app", PROC_NAME, why)
            else:
                _log.warning("the %s.app bundle is not signed: %s; "
                             "no usable %s.app is available", PROC_NAME, why, PROC_NAME)
        if not runs:
            return None, False
        _retire_cache_bundle()
        return str(exe), False
    except OSError:
        return None, False


def agent_trampoline(cluster: bool | None = None) -> str | None:
    """A signed sh trampoline inside gmlx.app that execs the bundle binary
    with the plist's arguments, which launchd agents name in their
    ProgramArguments; None on other systems or on a failure. The new script
    is staged and signed before replacing any live file: with the cluster's
    keys in the plist (or when the bundle itself needs signing),
    :func:`menubar_bundle` signs the bundle and script together; without
    them on an already signed bundle, only the new script is signed and
    swapped in so the app keeps its signature and TCC grants. Two
    attribution systems key on two different things, and the trampoline is
    what satisfies both:

    - Login Items (BTM) names an agent after the plist's executable. The
      venv python there reads as a "Python" login item; a script inside
      gmlx.app reads as gmlx.
    - TCC pins a process's identity at its first NON-PLATFORM exec. sh is a
      platform binary and passes through; whatever comes next is what the
      microphone/Accessibility prompts name forever (exec'ing the bundle
      binary afterwards is too late). So the script must exec the bundle
      binary directly, not the venv python: a python in the middle makes
      every prompt say "python3.12".

    The stale-copy hazard (interpreter swap -> dyld abort -> KeepAlive
    crash loop) is handled by probing the bundle binary first: on failure
    a child Python rebuilds the bundle and retries it. If it still does not
    run, headless ``serve`` starts with the cluster off and the menu bar
    agent logs the reason and exits 0. The happy path sets the reexec guard
    itself - it is already running the right binary.

    Only the service install calls this, so only it and its reinstall
    write the trampoline; the menu bar raised from another venv calls
    :func:`menubar_bundle` alone, which seals the trampoline as it is."""
    global _LAST_TRAMPOLINE_ERROR

    if sys.platform != "darwin":
        return None
    _LAST_TRAMPOLINE_ERROR = None
    try:
        exe = _bundle_exe()
        script = exe.parent / f"{PROC_NAME}-agent"
        body_text = _trampoline_body(str(exe))
        body = body_text.encode()
        try:
            same = script.read_bytes() == body
        except OSError:
            same = False
    except OSError:
        return None
    # A service install requires a signed bundle and retries immediately,
    # leaving any existing bundle and trampoline untouched on failure.
    exe_path, sealed = _menubar_bundle(cluster, trampoline=body,
                                       require_signed=True, retry=True,
                                       repair=True)
    if exe_path is None:
        return None
    if not same and not sealed:
        why = _sign_script_staged(script, body)
        if why is not None:
            _LAST_TRAMPOLINE_ERROR = why
            return None
    _LAST_TRAMPOLINE_ERROR = None
    return str(script) if script.is_file() else None


def _retire_cache_bundle() -> None:
    """Remove the pre-relocation bundle from the cache dir (best-effort) so
    stale launch paths die cleanly instead of running old copies; TCC keys
    on the bundle id + CDHash, so grants follow the relocated bundle."""
    old = _proc_dir() / f"{PROC_NAME}.app"
    if old.exists():
        shutil.rmtree(old, ignore_errors=True)
    try:
        (_proc_dir() / f"{PROC_NAME}.app.src").unlink()
    except OSError:
        pass
