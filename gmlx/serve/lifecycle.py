"""Background-server process layer for ``gmlx serve``.

Primitives only - no model code, no server imports - so this stays light and unit
testable. The CLI glue (argument parsing, the ``serve --background`` divert) lives in
``server.py``; the menu bar (``menubar.py``) calls these same primitives.

A managed server is tracked by a **runfile** under the cache dir, keyed by
``<host>-<port>`` so distinct binds never collide. The runfile records the pid (and
process-group), the exact relaunch ``argv``, the resolved config path, and how it's
managed (a detached child of ours, or a launchd agent). Stop/restart verify the live
pid's identity (cmdline) before signalling, so a recycled PID is never mistaken for the
server, and signal the whole process **group** so uvicorn workers don't orphan.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from gmlx.textfmt import plural_s
from . import procname

try:
    import fcntl
except ImportError:  # pragma: no cover - fcntl is POSIX-only
    fcntl = None

# The macOS programs that gmlx and its menu bar run, by full path. The menu
# bar keeps the PATH of the shell that started it, and a folder on that PATH
# can be one that a container client writes.
LAUNCHCTL = "/bin/launchctl"
PS = "/bin/ps"
SYSCTL = "/usr/sbin/sysctl"


# State dir + runfile / log paths (keyed by host+port)

def runtime_dir() -> Path:
    """Cache dir for runfiles + logs (matches the `chat` history convention)."""
    d = Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser() / "gmlx"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _key(host: str, port) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", f"{host}-{port}").strip("-")


def run_path(host: str, port) -> Path:
    return runtime_dir() / f"run-{_key(host, port)}.json"


def _run_lock(host: str, port) -> Path:
    return runtime_dir() / f"run-{_key(host, port)}.lock"


@contextlib.contextmanager
def _spawn_guard_lock(host: str, port, on_wait=None):
    """Serialize the check-then-spawn-then-write critical section in
    :func:`_spawn_detached` so two concurrent serves on the same bind can't both
    pass the refuse-guard and double-spawn (the loser dies on the port bind, but
    its parent may still overwrite the runfile with the dead pid). flock is
    advisory and kernel-released on holder death - no stale-lock hazard - and a
    no-op where ``fcntl`` is unavailable. ``on_wait`` fires once if the lock is
    contended (stop() can hold it through its kill wait, up to ~20s) so the
    caller can say why it stalled instead of blocking silently."""
    if fcntl is None:
        yield
        return
    with open(_run_lock(host, port), "w") as f:
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if on_wait is not None:
                on_wait()
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def log_path(host: str, port) -> Path:
    return runtime_dir() / f"server-{_key(host, port)}.log"


def _coerce_run(run):
    """A hand-edited runfile must degrade to stale, never crash ``os.kill``:
    pid becomes int-or-None, non-dict documents become None."""
    if not isinstance(run, dict):
        return None
    try:
        run["pid"] = int(run.get("pid"))
    except (TypeError, ValueError):
        run["pid"] = None
    return run


def read_run(host: str, port) -> dict | None:
    try:
        return _coerce_run(json.loads(run_path(host, port).read_text()))
    except (OSError, ValueError):
        return None


def write_run(host: str, port, data: dict) -> None:
    p = run_path(host, port)
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(p)


def _source_root() -> Path:
    import gmlx

    return Path(gmlx.__file__).parent


def source_stamp() -> dict | None:
    """Fingerprint of the gmlx source tree: ``*.py`` file count + newest
    mtime. Stamped into the runfile at server start; a later mismatch means
    the install changed under the running server (a pip upgrade, or a
    checkout switch under an editable install), so lazy imports may fail
    until a restart. Count catches deletions, mtime catches edits and
    additions (pip and git both rewrite mtimes). None when the package
    tree can't be walked (zipped/frozen installs)."""
    try:
        count, newest = 0, 0.0
        for p in _source_root().rglob("*.py"):
            try:
                mtime = p.stat().st_mtime
            except OSError:      # racing a checkout/upgrade mid-walk
                continue
            count += 1
            newest = max(newest, mtime)
        return {"files": count, "newest_mtime": round(newest, 3)}
    except OSError:
        return None


def source_changed(run: dict | None) -> bool | None:
    """True when the source tree no longer matches the stamp the server
    recorded at start, None when either side is unknown (a pre-stamp
    runfile, an unwalkable install)."""
    stamp = (run or {}).get("source_stamp")
    if not isinstance(stamp, dict):
        return None
    now = source_stamp()
    return None if now is None else now != stamp


def stamp_run(host: str, port, *, config_given: str | None = None,
              config_real: str | None = None, bare: bool = False,
              launchd: bool = False) -> None:
    """Refresh the runfile's source stamp from the running server itself.

    The launcher stamps at spawn/install time, but a launchd agent respawns
    the server at every login and crash without rewriting the runfile - the
    booting server calls this so the stamp always describes the code it
    actually loaded. No-op without a runfile of this server (see
    :func:`_owns_run`, which ``launchd`` feeds): an unmanaged foreground
    serve, or a second server on the bind of a running one, which calls
    this before its bind fails.

    ``config_given`` is the absolute ``--config`` of the server, and
    ``config_real`` is the file that it read at its start. When the runfile
    names the same ``--config``, it records that file as ``config_abspath``,
    and drops the file of a reload of an earlier start. A link can lead to
    another file than at the install, and the server keeps the key of the
    file it read until it starts again. With ``bare``, the server named no
    config and ``config_given`` is the default config that it read. A
    runfile whose argv also names no config records that path as the
    ``--config`` of the start. So does a runfile whose argv names
    ``config_given`` as its ``--config`` but that records no ``--config``."""
    run = read_run(host, port)
    if run is None or not _owns_run(run, launchd=launchd):
        return
    changed = False
    stamp = source_stamp()
    if stamp is not None and run.get("source_stamp") != stamp:
        run["source_stamp"] = stamp
        changed = True
    if (config_given and config_real and bare
            and serves_default_config(run.get("argv") or [])
            and not _names_config(run, config_given)):
        # The first default config can be another file than at an earlier
        # start of this runfile.
        run["config_given"] = config_given
        changed = True
    named = _config_given(run.get("argv") or [], None)
    if (config_given and config_real and run.get("config_given") is None
            and named and os.path.abspath(named) == os.path.abspath(config_given)):
        # An older gmlx recorded the --config of the start only in the argv,
        # and only an install writes the runfile of a login agent again.
        run["config_given"] = config_given
        changed = True
    if config_given and config_real and _names_config(run, config_given):
        if run.get("config_abspath") != config_real:
            run["config_abspath"] = config_real
            changed = True
        if run.pop("config_reloaded", None) is not None:
            changed = True
    if changed:
        write_run(host, port, run)


def _owns_run(run: dict, *, launchd: bool = False) -> bool:
    """Whether this process is the server that runfile ``run`` records: the
    child of a background start, or, with ``launchd``, a login agent that
    launchd started with ``--launchd``. Another server can start on the same
    bind, and its boot runs before its bind fails, so it must not change the
    record of the server that holds the bind."""
    return (run.get("pid") == os.getpid()
            or (launchd and run.get("managed_by") == "launchd"))


def _names_config(run: dict, config_given: str) -> bool:
    """Whether runfile ``run`` records a start with the absolute ``--config``
    ``config_given``."""
    given = run.get("config_given")
    return (isinstance(given, str) and os.path.isabs(given)
            and os.path.abspath(given) == os.path.abspath(config_given))


def note_config_reload(host: str, port, *, config_given: str, config_real: str,
                       launchd: bool = False) -> None:
    """Record in the runfile ``config_real``, the file that a reload of the
    server read through its ``--config`` ``config_given``. The server takes
    its models and profiles from that file now, but keeps the key of the
    file it read at its start. A link can lead to another file than at the
    start. No-op when the runfile records another server or another start
    (``launchd`` as for :func:`stamp_run`)."""
    run = read_run(host, port)
    if (run is None or not _owns_run(run, launchd=launchd)
            or not _names_config(run, config_given)):
        return
    if run.get("config_reloaded") != config_real:
        run["config_reloaded"] = config_real
        write_run(host, port, run)


def reloaded_config(run: dict | None) -> str | None:
    """The real path of the file that the last reload of the server of
    runfile ``run`` read, or None when no reload of this start recorded one.
    The server takes its models and profiles from that file."""
    found = (run or {}).get("config_reloaded")
    return found if isinstance(found, str) and os.path.isabs(found) else None


def _remove_run(host: str, port) -> None:
    """Drop the runfile. The spawn-guard lock file is deliberately left behind:
    unlinking it while a `serve` holds flock on that inode lets the next `serve`
    create a fresh lock file and enter the check->spawn->write window
    concurrently. It is an empty file, and flock is released on holder death."""
    try:
        run_path(host, port).unlink()
    except OSError:
        pass


def _remove_run_if_pid(host: str, port, pid: int | None) -> None:
    """Remove the runfile only while it still names ``pid``. A `serve` that won
    the spawn guard while we were killing the old process has already written
    its own runfile; deleting that would orphan a live server from
    status/stop/logs. Call under :func:`_spawn_guard_lock`."""
    run = read_run(host, port)
    if run is None or (pid is not None and run.get("pid") != pid):
        return
    _remove_run(host, port)


def list_runs() -> list:
    """All current runfiles (parsed dicts), skipping unreadable ones."""
    out = []
    for p in sorted(runtime_dir().glob("run-*.json")):
        try:
            run = _coerce_run(json.loads(p.read_text()))
        except (OSError, ValueError):
            continue
        if run is not None:
            out.append(run)
    return out


def _config_target() -> tuple | None:
    """(host, port) from the default-location config, when one loads cleanly.
    Best-effort by design: the lifecycle verbs must keep working against a
    corrupt or absent config, so any problem here just means no opinion."""
    try:
        from gmlx.config import default_config_paths, load_config
        for p in default_config_paths():
            if p.exists():
                cfg = load_config(p)
                return cfg.host or "127.0.0.1", int(cfg.port or 8080)
    except Exception:
        return None
    return None


def stale_reason(run: dict | None) -> str | None:
    """Why a runfile no longer describes a live managed server, or None
    while it does. launchd-managed runs are never judged here (their pid
    may be unusable; ``status_info`` probes health for them). The reasons
    are the two ways a runfile goes stale: the process exited without
    removing it (a crash, a SIGKILL, a harness that died), or its pid was
    recycled by an unrelated process."""
    if not run:
        return "unreadable runfile"
    if run.get("managed_by") == "launchd":
        return None
    if identity_ok(run):          # the one authority on "still our server"
        return None
    pid = run.get("pid")
    if not pid:
        return "no pid recorded"
    if not pid_alive(pid):
        return f"pid {pid} exited"
    cmd = _proc_cmdline(int(pid)).split()
    head = os.path.basename(cmd[0]) if cmd else "another process"
    return f"pid {pid} is now another process ({head})"


def _human_age(started_at) -> str:
    try:
        age = time.time() - float(started_at)
    except (TypeError, ValueError):
        return "unknown age"
    if age < 0:
        return "unknown age"
    if age < 86400:
        return f"started {_human_dur(age)} ago"
    return f"started {int(age // 86400)}d ago"


def classify_runs() -> tuple:
    """``(live, stale)``: every runfile sorted by whether its process is
    still our server. Stale entries carry ``stale_reason`` and ``age`` so a
    listing can say why and how old, not just "not running"."""
    live, stale = [], []
    for run in list_runs():
        reason = stale_reason(run)
        if reason is None:
            live.append(run)
        else:
            run["stale_reason"] = reason
            run["age"] = _human_age(run.get("started_at"))
            stale.append(run)
    return live, stale


def prune_stale_runs() -> list:
    """Remove every stale runfile and return the removed runs. Each removal
    re-checks under the spawn guard, so a ``serve`` that just rewrote the
    runfile for that bind is never deleted out from under it. The spawn
    guard lock files are left alone on purpose (see ``_remove_run``)."""
    removed = []
    for run in classify_runs()[1]:
        host, port = run.get("host") or "127.0.0.1", run.get("port")
        if port is None:
            continue
        with _spawn_guard_lock(host, port):
            current = read_run(host, port)
            if current is None or stale_reason(current) is None:
                continue
            _remove_run(host, port)
        removed.append(run)
    return removed


def auto_target(host: str | None, port: int | None) -> tuple:
    """Resolve (host, port) for stop/status/logs/restart/ps/launch. Explicit
    flags win; else the single live managed server (stale runfiles never
    steer a verb away from a running one); else the single runfile even
    if stale (so a bare ``stop`` clears it); else the default config's
    host/port; else 127.0.0.1:8080. Every consumer of a bare lifecycle verb
    shares this resolution so they all talk about the same server."""
    if host is None and port is None:
        runs = list_runs()
        if len(runs) > 1:
            live = classify_runs()[0]
            runs = live if len(live) == 1 else runs
        if len(runs) == 1:
            r = runs[0]
            return r.get("host") or "127.0.0.1", int(r.get("port") or 8080)
        cfg_target = _config_target()
        if cfg_target:
            return cfg_target
    return host or "127.0.0.1", int(port or 8080)


# Process identity (guards against a recycled PID - B1)

def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
    except (ProcessLookupError, TypeError, ValueError):
        return False
    except PermissionError:
        return True
    return True


def _proc_cmdline(pid: int) -> str:
    # The system's ps, not the first ps on PATH. A folder on PATH can lie in
    # a share that a container client writes, and launch runs this check.
    try:
        r = subprocess.run([PS, "-p", str(pid), "-o", "command="],
                           capture_output=True, text=True, timeout=5)
        return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def identity_ok(run: dict | None) -> bool:
    """True only if the runfile's pid is alive and looks like *our* server - the
    cmdline mentions gmlx and the bound port. A dead or mismatched pid (PID reuse,
    stale runfile) returns False so callers never signal an unrelated process."""
    if not run:
        return False
    pid = run.get("pid")
    if not pid_alive(pid):
        return False
    cmd = _proc_cmdline(int(pid))
    port = str(run.get("port") or "")
    looks_like_ours = "gmlx" in cmd
    return looks_like_ours and (port in cmd if port else True)


# Child invocation (absolute interpreter so launchd's minimal PATH still works - B4).
# On macOS the daemon runs through the `gmlx`-named stub copy (procname.py) so
# ps / Activity Monitor don't show it as "Python"; spawn sites pass
# procname.child_env() so the renamed stub still resolves this venv.

def child_argv(serve_args: list) -> list:
    exe = procname.named_python() or procname.stable_executable()
    return [*procname.gmlx_argv(exe), "serve", *serve_args]


def _agent_path() -> str:
    """A PATH for a launchd agent: the running interpreter's bin dir + system dirs."""
    venv_bin = os.path.dirname(procname.stable_executable())
    return ":".join([venv_bin, "/usr/local/bin", "/usr/bin", "/bin",
                     "/usr/sbin", "/sbin"])


# Log handling

def rotate_log(path) -> None:
    """Rename a non-empty existing log to ``<path>.1`` (keep one prior run)."""
    p = Path(path)
    try:
        if p.exists() and p.stat().st_size > 0:
            p.replace(Path(str(p) + ".1"))
    except OSError:
        pass


def rotate_log_if_large(path, max_bytes: int = 10 * 1024 * 1024) -> None:
    """Size-capped variant for append-mode logs (launchd agents, the menu
    bar): rotate to ``<path>.1`` only past ``max_bytes``, so the file never
    grows unbounded but a small log keeps its history across restarts."""
    p = Path(path)
    try:
        if p.exists() and p.stat().st_size > max_bytes:
            p.replace(Path(str(p) + ".1"))
    except OSError:
        pass


# The server logs this in the line for a configured speech service it
# turned off because its extra is missing. The detached launcher repeats
# those lines.
SERVICE_OFF_MARK = " is off: its optional "


def _services_off(path) -> list:
    """The lines of the log at ``path`` for speech services the server
    turned off because their extra is missing."""
    try:
        with open(path) as f:
            return [ln.strip() for ln in f
                    if ln.startswith("[server] server.") and SERVICE_OFF_MARK in ln]
    except OSError:
        return []


def _log_tail(path, n: int = 40) -> str:
    try:
        with open(path) as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return "(no log)"


def human_gb(n_bytes: int, decimals: int = 1) -> str:
    """Binary-GB size string (``16.8 GB``), degrading to MB/KB/B below each
    0.1 threshold. The one user-facing byte formatter (manage/menubar/launch),
    so GB never silently flips between 1e9 and 1024**3 across surfaces."""
    gb = n_bytes / 1024**3
    if gb >= 0.1:
        return f"{gb:.{decimals}f} GB"
    mb = n_bytes / 1024**2
    if mb >= 0.1:
        return f"{mb:.0f} MB"
    kb = n_bytes / 1024
    return f"{kb:.0f} KB" if kb >= 0.1 else f"{int(n_bytes)} B"


# Local-server HTTP-JSON helpers (shared by menubar/launch and the probes below)

def host_port(host, port) -> str:
    """``host:port`` as a URL writes it. An IPv6 host, such as ``::`` for a
    server on every address, goes in brackets."""
    host = str(host)
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    return f"{host}:{port}"


def server_root(base_url: str) -> str:
    """The server root for ``/health`` (strip a trailing ``/v1``)."""
    b = base_url.rstrip("/")
    return b[:-3].rstrip("/") if b.endswith("/v1") else b


def get_json(url: str, *, api_key: str | None = None, timeout: float = 5.0,
             headers: dict | None = None):
    """GET ``url`` and parse JSON (Bearer auth via ``api_key``, or raw ``headers``)."""
    hdrs = dict(headers or {})
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (local server)
        return json.loads(r.read())


def post_json(url: str, payload: dict | None = None, *,
              api_key: str | None = None, timeout: float = 5.0):
    """POST ``payload`` as JSON and parse the reply (``{}`` on an empty body)."""
    data = json.dumps(payload or {}).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (local server)
        body = r.read()
    return json.loads(body) if body else {}


# Readiness / health probes

def _health_ok(host: str, port, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health",
                                    timeout=timeout) as r:           # noqa: S310
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def _health_pid(host: str, port, timeout: float = 1.5) -> int | None:
    """The pid the /health body reports, or None (down, or a pre-pid server)."""
    try:
        body = get_json(f"http://{host}:{port}/health", timeout=timeout)
        return int(body["pid"]) if isinstance(body, dict) and body.get("pid") else None
    except (urllib.error.URLError, OSError, ValueError, TypeError):
        return None


def _ready(host: str, port, api_key: str | None = None,
           expect_pid: int | None = None) -> bool:
    """Up *and* serving: /health responds and /v1/models answers with the OpenAI
    list shape (a 401 also proves the app is up + auth-gating). Gating on
    /v1/models - not bare /health - avoids declaring a foreign or half-bound
    server ready (B3). The ``data`` list may legitimately be empty (a config
    with no models yet); requiring it non-empty made those boots stall the full
    start timeout and report "may still be loading" about a healthy server.

    ``expect_pid`` pins readiness to the process we spawned: a foreign server
    already holding the port answers the probes with its own pid, and without
    the pin our child dies on bind while serve reports its pid as up."""
    if not _health_ok(host, port):
        return False
    if expect_pid is not None and _health_pid(host, port) != int(expect_pid):
        return False
    try:
        payload = get_json(f"http://{host}:{port}/v1/models",
                           api_key=api_key, timeout=1.5)
        return isinstance(payload, dict) and isinstance(payload.get("data"), list)
    except urllib.error.HTTPError as e:
        return e.code == 401
    except (urllib.error.URLError, OSError, ValueError):
        return False


# Start / stop / restart / status / logs

def server_cwd(config_abspath: str | None, cwd: str | None = None) -> str:
    """The folder a server that gmlx starts runs in. With a config file it is
    the file's folder, so a relative path in the config resolves beside the
    file and never in the folder the command ran from, which a container
    client may be able to write. Without one it is ``cwd``, the folder the
    start command ran in, or else the home folder."""
    if config_abspath and os.path.isabs(config_abspath):
        folder = os.path.dirname(config_abspath)
        if os.path.isdir(folder):
            return folder
    if cwd and os.path.isabs(cwd) and os.path.isdir(cwd):
        return cwd
    return os.path.expanduser("~")


def _config_given(child: list, config_abspath: str | None) -> str | None:
    """The config path that the server of ``child`` reads, as its start names
    it: the absolute ``--config`` of the argv, else ``config_abspath``. It
    can be a link, and the server reads it through that path again when it
    loads its config again."""
    named = recorded_config(child)
    if named and os.path.isabs(os.path.expanduser(named)):
        return os.path.expanduser(named)
    return config_abspath


def reload_config_path(run: dict) -> str | None:
    """The config file that the server of runfile ``run`` reads when it loads
    its config again. A start through a link records the link as well, and
    the link can now lead to another file than the one the server started
    with. A runfile with no such record gives :func:`run_config_path`."""
    given = run.get("config_given")
    if isinstance(given, str) and os.path.isabs(given):
        return os.path.realpath(given)
    return run_config_path(run)


_UNSET = object()


def _spawn_detached(child: list, *, host: str, port: int,
                    config_abspath: str | None = None, log=None,
                    api_key: str | None = None, api_key_set: bool = False,
                    cwd: str | None = None, err=None, named_exe=_UNSET):
    """Spawn ``child`` as a detached background server and write its ``starting``
    runfile. Returns ``(proc, log_path)``, or ``None`` if an identity-OK server is
    already healthy at this bind (nothing spawned). The caller owns the readiness
    wait - :func:`launch_detached` blocks on it; ``launch`` polls with a spinner.
    The child runs in :func:`server_cwd`, which the runfile records. Messages go
    to ``err``, standard error by default."""
    err = sys.stderr if err is None else err
    host = host or "127.0.0.1"
    port = int(port or 8080)
    # Absolute, so a reader in another folder finds the same file.
    config_abspath = os.path.abspath(config_abspath) if config_abspath else None
    # The server reads the --config of its argv. A replayed start can pass
    # the real path of an earlier start, while its argv names a link that
    # now leads to another file.
    config_given = _config_given(child, config_abspath)
    cwd = server_cwd(config_given, cwd)
    # The runfile records the file itself, not a link to it: readers open it
    # without following a link, and check where it really is.
    config_abspath = os.path.realpath(config_given) if config_given else None
    # Hold the lock across the whole check->spawn->write window: a concurrent serve
    # blocks here, then re-reads the runfile we just wrote and refuses below.
    with _spawn_guard_lock(host, port, on_wait=lambda: print(
            f"waiting for a concurrent gmlx stop/serve on {host}:{port} "
            "to finish ...", file=err)):
        existing = read_run(host, port)
        # Refuse on identity alone (a live, ours, correct-port process), not on
        # health: a server still in its preload window legitimately holds this
        # bind. Replacing a hung-but-live server is `gmlx restart` / `stop`.
        if existing and existing.get("managed_by") != "launchd" \
                and identity_ok(existing):
            print(f"a server already holds http://{host}:{port} "
                  f"(pid {existing.get('pid')}) - `gmlx status`, or "
                  f"`gmlx restart` / `gmlx stop` to replace it",
                  file=err)
            return None

        # A restart or an autostart replays an argv an older gmlx recorded.
        child = procname.with_safe_path(list(child))
        env = procname.child_env()
        if sys.platform == "darwin" and child:
            exe = procname.named_python() if named_exe is _UNSET else named_exe
            if exe:
                child[0] = exe
            else:
                why = procname.named_python_failure() or "could not prepare gmlx launcher"
                child[0] = procname.stable_executable()
                env["GMLX_CLUSTER"] = "0"
                env["GMLX_CLUSTER_OFF_REASON"] = f"gmlx launcher could not run ({why})"
                print(f"warning: gmlx launcher could not run ({why}); "
                      "starting server with cluster off", file=err)
        lp = Path(os.path.expanduser(log)) if log else log_path(host, port)
        lp.parent.mkdir(parents=True, exist_ok=True)
        rotate_log(lp)
        logf = open(lp, "w")
        try:
            proc = subprocess.Popen(child, stdout=logf, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True,
                                    env=env, cwd=cwd)
        finally:
            logf.close()                      # the child holds its own dup of the fd

        run = {
            "pid": proc.pid, "pgid": proc.pid,  # start_new_session => group leader
            "host": host, "port": port, "url": f"http://{host}:{port}",
            "config_abspath": config_abspath, "config_given": config_given,
            "argv": list(child), "log": str(lp),
            "cwd": cwd,
            "started_at": time.time(), "managed_by": "detach",
            "api_key_set": bool(api_key_set or api_key), "status": "starting",
            "source_stamp": source_stamp(),
        }
        write_run(host, port, run)
    return proc, lp


def report_port_in_use(tail: str, host: str, port: int, tag: str = "error:",
                       err=None) -> bool:
    """When a dead child's log ``tail`` shows a bind failure, print a targeted
    headline plus next commands to ``err`` (standard error by default) and
    return True (callers then skip the raw tail)."""
    if "address already in use" not in tail.lower():
        return False
    err = sys.stderr if err is None else err
    print(f"{tag} port {port} on {host} is already in use - another process "
          f"is listening there", file=err)
    print(f"  if it's a gmlx server: gmlx status --port {port} / "
          f"gmlx stop --port {port}", file=err)
    print("  otherwise pick another port: gmlx serve --port <N>", file=err)
    return True


def _served_model_count(host, port, api_key=None) -> int | None:
    """How many ids ``/v1/models`` lists, or ``None`` when unreachable /
    auth-gated. Best-effort - callers treat ``None`` as unknown, never as 0."""
    try:
        payload = get_json(f"http://{host}:{port}/v1/models",
                           api_key=api_key, timeout=3)
        data = payload.get("data") if isinstance(payload, dict) else None
        return len(data) if isinstance(data, list) else None
    except Exception:                        # noqa: BLE001 - advisory probe
        return None


def _warn_missing_models(host, port, api_key, config_abspath, err=None) -> None:
    """After a ready background start, compare the config's ``models:`` ids with
    what ``/v1/models`` actually serves and warn when entries were skipped
    (file missing, model_dirs root gone). The child logs each skip to the log
    file only; without this, the parent's "server up" reads as all-good even
    when 0 of N models loaded. Best-effort: any failure stays silent."""
    if not config_abspath:
        return
    try:
        import yaml
        doc = yaml.safe_load(Path(config_abspath).read_text()) or {}
        configured = set((doc.get("models") or {}).keys())
        if not configured:
            return
        payload = get_json(f"http://{host}:{port}/v1/models",
                           api_key=api_key, timeout=3)
        data = payload.get("data") or []
        served = {m.get("id") for m in data if not m.get("alias_of")}
        n = len(configured & served)
        if n < len(configured):
            print(f"  note: {n} of {len(configured)} configured "
                  f"model{plural_s(len(configured))} "
                  f"available - see `gmlx logs` for what was skipped",
                  file=sys.stderr if err is None else err)
    except Exception:  # noqa: S110 - advisory note only
        pass


def launch_detached(child: list, *, host: str, port: int,
                    config_abspath: str | None = None, log=None,
                    start_timeout: float = 40.0, api_key: str | None = None,
                    api_key_set: bool = False, cwd: str | None = None,
                    err=None, named_exe=_UNSET) -> int:
    """Spawn ``child`` as a detached background server, wait for readiness, and record
    a runfile. Returns 0 on ready, non-zero on early child death. Errors and notes
    go to ``err``, standard error by default, so a caller on another thread can
    keep them without redirecting standard error for the whole process."""
    host = host or "127.0.0.1"
    port = int(port or 8080)
    err = sys.stderr if err is None else err
    spawned = _spawn_detached(child, host=host, port=port,
                              config_abspath=config_abspath, log=log,
                              api_key=api_key, api_key_set=api_key_set, cwd=cwd,
                              err=err, named_exe=named_exe)
    if spawned is None:
        return 1
    proc, lp = spawned
    run = read_run(host, port) or {}
    # The notes compare with the file that the server reads at its start, as
    # the runfile records it. A replayed start can pass the file of an
    # earlier start, while its --config is a link that leads to another file.
    started = run_config_path(run) if run else config_abspath

    deadline = time.monotonic() + start_timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:           # child died - surface the log tail (B3)
            tail = _log_tail(lp, 40).rstrip()
            _remove_run_if_pid(host, port, proc.pid)
            if report_port_in_use(tail, host, port, err=err):
                return 1
            print(f"error: server exited (code {proc.returncode}) before it was ready",
                  file=err)
            if tail and tail != "(no log)":
                print(tail, file=err)
            return 1
        if _ready(host, port, api_key, expect_pid=proc.pid):
            # The server records in its runfile the config file it read at
            # its start, which a start that names no config does not name.
            now = read_run(host, port)
            if now and now.get("pid") == proc.pid:
                run = now
                started = run_config_path(run) or started
            run["status"] = "running"
            write_run(host, port, run)
            print(f"server up at http://{host}:{port}  (pid {proc.pid})")
            for line in _services_off(lp):
                print(f"  note: {line.removeprefix('[server] ')}", file=err)
            # An empty /v1/models means every request will 404: say so here
            # instead of suggesting `gmlx launch` at a server with nothing
            # to serve. None (probe failed / auth-gated) keeps the default.
            served = _served_model_count(host, port, api_key)
            if served == 0:
                print("  serving 0 models - requests will 404")
                print(f"  {_zero_models_hint(started)}")
            else:
                print(f"  try:  gmlx launch <client>   or   "
                      f"curl http://{host}:{port}/v1/models")
            print(f"  logs: {lp}")
            tgt = "" if (host, port) == ("127.0.0.1", 8080) else f" --port {port}"
            print(f"  stop: gmlx stop{tgt}   status: gmlx status{tgt}")
            if served != 0:
                _warn_missing_models(host, port, api_key, started, err)
            return 0
        time.sleep(0.4)

    print(f"server starting (pid {proc.pid}) but not ready after "
          f"{start_timeout:.0f}s - it may still be loading; check: gmlx logs",
          file=err)
    return 0


def start_background(serve_args: list, *, host: str, port: int,
                     config_abspath: str | None = None, log=None,
                     start_timeout: float = 40.0,
                     api_key: str | None = None, cwd: str | None = None) -> int:
    """Build the child argv (with host/port baked in) and launch it detached. The
    child runs ``--foreground`` so it serves in place rather than re-detaching."""
    host = host or "127.0.0.1"
    port = int(port or 8080)
    child = [*procname.gmlx_argv(procname.stable_executable()), "serve",
             *serve_args, "--host", host, "--port", str(port), "--foreground"]
    return launch_detached(child, host=host, port=port,
                           config_abspath=config_abspath, log=log,
                           start_timeout=start_timeout, api_key=api_key, cwd=cwd)


def start_background_nowait(serve_args: list, *, host: str, port: int,
                            config_abspath: str | None = None, log=None,
                            api_key: str | None = None, cwd: str | None = None):
    """Like :func:`start_background`, but return ``(proc, log_path)`` (or ``None`` if a
    server already holds the bind) the instant the child is spawned - no readiness
    wait. The caller polls for readiness itself (``launch`` does, with a spinner)."""
    host = host or "127.0.0.1"
    port = int(port or 8080)
    child = [*procname.gmlx_argv(procname.stable_executable()), "serve",
             *serve_args, "--host", host, "--port", str(port), "--foreground"]
    return _spawn_detached(child, host=host, port=port,
                           config_abspath=config_abspath, log=log, api_key=api_key,
                           cwd=cwd)


# Menu-bar companion (macOS) - one machine-wide monitor, raised alongside a background
# server and tracked by a single pidfile so a second `serve` (on any port) or a manual
# `launch menubar` is a no-op. It tracks the primary server (auto_target), not whichever
# server happened to spawn it, so multiple servers never accumulate multiple menu bars.

def gui_session_available() -> bool:
    """Heuristic for 'a macOS Aqua session the menu bar can attach to': macOS, and not
    an SSH login (which has no GUI session). Best-effort - the worst case is a menu-bar
    child that exits at once, which self-heals its pidfile."""
    if sys.platform != "darwin":
        return False
    return not (os.environ.get("SSH_CONNECTION") or os.environ.get("SSH_TTY"))


def menubar_run_path() -> Path:
    """The single machine-wide menu-bar pidfile (not per server)."""
    return runtime_dir() / "menubar.json"


def menubar_log_path() -> Path:
    """The menu-bar process's stdout/stderr log (one machine-wide file)."""
    return runtime_dir() / "menubar.log"


def menubar_alive(*, ignore_pid: int | None = None) -> bool:
    """True if the one menu-bar process is recorded and still alive + ours.
    ``ignore_pid`` discounts one pid: the detached-start parent records the
    child's pid before the child finishes booting, so the child's own
    already-running check must not count itself as the running bar."""
    try:
        run = json.loads(menubar_run_path().read_text())
    except (OSError, ValueError):
        return False
    pid = run.get("pid") if isinstance(run, dict) else None
    if pid == ignore_pid or not pid_alive(pid):
        return False
    cmd = _proc_cmdline(int(pid))
    return "gmlx" in cmd and "menubar" in cmd


def write_menubar_run(pid: int, *, auto: bool = False) -> None:
    """Record the menu-bar pid. ``auto`` marks a bar raised as a side effect of
    serve/launch (vs an explicit `launch menubar`); an auto bar is taken down
    again when the last managed server is stopped."""
    menubar_run_path().write_text(
        json.dumps({"pid": pid, "started_at": time.time(), "auto": bool(auto)}))


def menubar_is_auto() -> bool:
    """True when the recorded menu bar was auto-raised by serve/launch."""
    try:
        run = json.loads(menubar_run_path().read_text())
    except (OSError, ValueError):
        return False
    return bool(isinstance(run, dict) and run.get("auto"))


def remove_menubar_run() -> None:
    try:
        menubar_run_path().unlink()
    except OSError:
        pass


def cluster_setting(config_abspath: str | None) -> bool | None:
    """``cluster.enabled`` of the config at ``config_abspath``, or None when
    it is unset, there is no config, or the config does not load."""
    if not config_abspath:
        return None
    try:
        from gmlx.config import load_config

        want = getattr(load_config(config_abspath).cluster, "enabled", None)
    except Exception:  # noqa: BLE001 - the bundle decides from the pairing store
        return None
    return want if isinstance(want, bool) else None


# What the menu bar's Restart says, once per menu bar, when the cluster
# runs on this Mac and the app it runs as has no Local Network keys.
MENUBAR_CANNOT_ADD = "and the menu bar cannot add them to the app it runs as"
APP_KEYS_MARK = "the gmlx app has no Local Network keys for the cluster"
_APP_KEYS_MISSING_SAID = False


def app_keys_missing(host: str, port: int, why: str = MENUBAR_CANNOT_ADD) -> str:
    """The line that says the gmlx app lacks the cluster's Local Network
    keys, ``why`` it matters here, and the gmlx restart of the server at
    ``host``:``port`` that adds them."""
    from gmlx.cluster.cli import _restart_command

    return (f"{APP_KEYS_MARK}, {why}. To add "
            f"them, run {_restart_command(host, int(port))} in a terminal")


def app_keys_may_be_missing() -> bool:
    """Whether :func:`refresh_menubar_bundle` can say or add anything about
    the gmlx app's Local Network keys: the app is on disk without them, and
    a process that runs as the app has not said so yet. A caller reads the
    config for ``cluster.enabled`` only then."""
    return (sys.platform == "darwin" and procname.menubar_bundle_exists()
            and not procname.cluster_keys_in_bundle()
            and not (_APP_KEYS_MISSING_SAID and procname.runs_bundle()))


def app_keys_noted(host: str, port: int) -> str | None:
    """The line the server at ``host``:``port`` logged at its start about
    the gmlx app's missing Local Network keys, for the menu bar that
    started it to post, once per process as :func:`say_app_keys_missing`
    says its line, or None. The server logs it only where it runs as the
    app and its cluster runs; its log starts fresh with each start."""
    global _APP_KEYS_MISSING_SAID

    if (_APP_KEYS_MISSING_SAID or sys.platform != "darwin"
            or not procname.menubar_bundle_exists() or procname.cluster_keys_in_bundle()):
        return None
    try:
        with open(log_path(host, port), errors="replace") as f:
            line = next((ln for ln in f if APP_KEYS_MARK in ln), None)
    except OSError:
        return None
    if line is None:
        return None
    _APP_KEYS_MISSING_SAID = True
    return line[line.index(APP_KEYS_MARK):].strip()


def say_app_keys_missing(cluster: bool | None = None, out=None, *, host: str,
                         port: int) -> str | None:
    """Print :func:`app_keys_missing` for the server at ``host``:``port``
    once per process where the gmlx.app bundle is on disk without the
    Local Network keys and the cluster runs on this Mac by ``cluster``
    (``cluster.enabled``) and the pairing store, and return it. It only
    reads: the bundle is never built or signed here."""
    global _APP_KEYS_MISSING_SAID

    if (_APP_KEYS_MISSING_SAID or sys.platform != "darwin"
            or not procname.menubar_bundle_exists() or procname.cluster_keys_in_bundle()
            or not procname._cluster_wanted(cluster)):
        return None
    _APP_KEYS_MISSING_SAID = True
    line = app_keys_missing(host, port)
    print(line, file=sys.stdout if out is None else out)
    return line


def unsay_app_keys_missing() -> None:
    """Let :func:`say_app_keys_missing` print again, for a caller that
    dropped the line it printed (the menu bar's failed Restart)."""
    global _APP_KEYS_MISSING_SAID
    _APP_KEYS_MISSING_SAID = False


def refresh_menubar_bundle(cluster: bool | None = None, out=None, *,
                           host: str | None = None, port: int | None = None) -> None:
    """Build the gmlx.app bundle again where it changed (see
    procname.menubar_bundle), for a server restart: a live menu bar skips
    it at a start. When this gives the bundle the cluster's keys, say when
    macOS asks for its permissions and how to restart a live menu bar, or
    that the sign failed. A Mac with no bundle gets none here:
    the menu bar builds it at its first start. The menu bar's own Restart
    leaves the bundle it runs as it is (procname.runs_bundle): the pair
    command and gmlx restart from a terminal build it. Where the cluster
    runs and the app lacks the keys, it says so once
    (:func:`say_app_keys_missing`), naming the restart of the server at
    ``host``:``port``."""
    if sys.platform != "darwin" or not procname.menubar_bundle_exists():
        return
    out = sys.stdout if out is None else out
    if procname.runs_bundle():
        if host is not None and port is not None:
            say_app_keys_missing(cluster, out=out, host=host, port=port)
        return
    had = procname.cluster_keys_in_bundle()
    exe = procname.menubar_bundle(cluster, retry=True)
    if had:
        return
    if not procname.cluster_keys_in_bundle():
        why = procname.bundle_sign_failure()
        if why is not None:
            kept = ("keeping the previous signed app" if exe is not None
                    else "no usable gmlx.app is available")
            print(f"the gmlx app could not be signed with the local network keys ({why}); "
                  f"{kept}", file=out)
        return
    print("the gmlx app can now use the local network. macOS asks to allow it, and once more "
          "for the microphone and notifications, the next time the gmlx menu bar starts",
          file=out)
    if not menubar_alive():
        return
    if menubar_agent_loaded():
        print("  restart the menu bar now with: launchctl kickstart -k "
              f"gui/{os.getuid()}/{MENUBAR_AGENT_LABEL}", file=out)
    else:
        print("  restart the menu bar now with: gmlx launch menubar --stop, then "
              "gmlx launch menubar", file=out)


def start_menubar(*, extra: list | None = None, auto: bool = False,
                  cluster: bool | None = None) -> int:
    """Spawn the single machine-wide menu-bar monitor detached, recording a pidfile so a
    later call - from a second `serve` on any port, or a manual `launch menubar` - is a
    no-op. By default it tracks the primary server (``auto_target``); ``extra`` may pin
    an explicit ``--url``/``--host``/``--port``. Idempotent and best-effort: returns 0
    whether it spawned or found one already running, and never raises into the serve
    path. With no usable signed gmlx.app bundle, refuses to start and prints the reason
    to stderr (a manual start retries signing immediately; automatic starts respect
    ``_RETRY_S``). The GUI loop child resolves the api-key from the server's own config."""
    if menubar_alive():
        return 0
    # The gmlx.app-bundled stub makes the notification-permission prompt (and
    # ps / Activity Monitor) read "gmlx" instead of "Python".
    exe = procname.menubar_bundle(cluster, retry=not auto, repair=True)
    if exe is None:
        why = procname.bundle_sign_failure() or "signing failed"
        print(f"error: could not start the menu bar: gmlx.app could not be signed ({why})",
              file=sys.stderr)
        return 1
    argv = [*procname.gmlx_argv(exe), "launch", "menubar",
            "--foreground", *(["--auto-raised"] if auto else []), *(extra or [])]
    # stdout/stderr to a log (crashed GUI threads used to vanish into DEVNULL);
    # "Open logs" in the bar surfaces it next to the server log.
    lp = menubar_log_path()
    rotate_log_if_large(lp, max_bytes=1_000_000)
    env = procname.child_env()
    env["PYTHONUNBUFFERED"] = "1"
    try:
        log_f = open(lp, "a")
    except OSError:
        log_f = subprocess.DEVNULL
    try:
        # The bar runs in the home folder, not in the folder of the command
        # that raised it, which can be a project that a container shares.
        proc = subprocess.Popen(argv, stdout=log_f, stderr=log_f,
                                stdin=subprocess.DEVNULL,
                                start_new_session=True, env=env,
                                cwd=os.path.expanduser("~"))
    except OSError as e:
        print(f"error: could not start the menu bar: {e}", file=sys.stderr)
        return 1
    finally:
        if log_f is not subprocess.DEVNULL:
            log_f.close()
    write_menubar_run(proc.pid, auto=auto)
    return 0


def stop_menubar() -> bool:
    """Terminate the machine-wide menu-bar monitor if it is ours and alive;
    always clears the pidfile. True when a live process was signalled."""
    alive = menubar_alive()
    if alive:
        try:
            run = json.loads(menubar_run_path().read_text())
            os.kill(int(run["pid"]), signal.SIGTERM)
        except (OSError, ValueError, KeyError, TypeError):
            alive = False
    remove_menubar_run()
    return alive


def _menubar_is_this_process() -> bool:
    """Whether the recorded menu bar is the process that calls this."""
    try:
        run = json.loads(menubar_run_path().read_text())
    except (OSError, ValueError):
        return False
    return isinstance(run, dict) and run.get("pid") == os.getpid()


def _maybe_stop_auto_menubar() -> None:
    """After a stop leaves no managed servers, take an auto-raised menu bar down
    with them; a manually launched bar stays up (its owner asked for it)."""
    if list_runs() or not menubar_is_auto() or not menubar_alive():
        return
    if stop_menubar():
        print("stopped the auto-raised menu bar (no servers left)")


def _wait_gone(pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not pid_alive(pid):
            return True
        time.sleep(0.2)
    return not pid_alive(pid)


def stop(host: str, port, *, timeout: float = 15.0,
         keep_menubar: bool = False, err=None) -> int:
    """Stop the managed server at ``host:port``. An auto-raised menu bar stops
    with the last server, unless ``keep_menubar`` is set: restart sets it,
    because the bar can be the process that runs the restart. Errors go to
    ``err``, standard error by default."""
    err = sys.stderr if err is None else err
    # Hold the spawn guard across read->kill->remove: a `serve` that started
    # during the kill window would otherwise have its fresh runfile deleted
    # below, leaving a live server invisible to status/stop/restart.
    with _spawn_guard_lock(host, port, on_wait=lambda: print(
            f"waiting for a concurrent gmlx stop/serve on {host}:{port} "
            "to finish ...", file=err)):
        rc = _stop_locked(host, port, timeout, err)
    if rc == 0 and not keep_menubar:
        _maybe_stop_auto_menubar()
    return rc


def _stop_locked(host: str, port, timeout: float, err) -> int:
    run = read_run(host, port)
    if run is None:
        print(f"no managed server at http://{host}:{port} - start one with "
              f"`gmlx serve`", file=err)
        return 1
    if run.get("managed_by") == "launchd":
        print("this server is managed by launchd - stop it with "
              "`gmlx service uninstall`", file=err)
        return 1
    if not identity_ok(run):
        _remove_run(host, port)
        print(f"server for {host}:{port} is not running (removed a stale runfile)")
        return 0
    pgid = int(run.get("pgid") or run["pid"])
    pid = int(run["pid"])
    try:
        os.killpg(pgid, signal.SIGTERM)       # whole group, never SIGHUP (B2)
    except (ProcessLookupError, PermissionError):
        pass
    if not _wait_gone(pid, timeout):
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        _wait_gone(pid, 5.0)
    _remove_run_if_pid(host, port, pid)
    print(f"stopped server {host}:{port}  (pid {pid})")
    return 0


_BARE_NO_CONFIG = ("this server was started without a config, and gmlx serve now "
                   "needs one, so it keeps running. Run gmlx init to create "
                   "~/.config/gmlx/gmlx.yaml, then run gmlx restart.")


def process_cwd(pid) -> str | None:
    """The working folder of process ``pid``, as lsof reports it, or None."""
    lsof = "/usr/sbin/lsof" if os.path.exists("/usr/sbin/lsof") else "lsof"
    try:
        out = subprocess.run([lsof, "-a", "-p", str(int(pid)), "-d", "cwd", "-Fn"],
                             capture_output=True, text=True, timeout=5).stdout
    except (OSError, TypeError, ValueError, subprocess.TimeoutExpired):
        return None
    for line in out.splitlines():
        if line.startswith("n/"):
            return line[1:]
    return None


def _names_nothing(args: list) -> bool:
    """Whether the words after ``serve`` name no config, model or model folder,
    so gmlx serve reads the first default config that exists."""
    if "--config" in args[:-1] or "--models-dir" in args:
        return False
    return not (args and not args[0].startswith("-"))


def serves_default_config(argv: list) -> bool:
    """Whether ``argv`` runs ``gmlx serve`` with no config, model or model
    folder, so the server reads the first default config that exists."""
    argv = [str(x) for x in argv]
    return "serve" in argv and _names_nothing(argv[argv.index("serve") + 1:])


def positional_prompt_cache(argv: list) -> bool | None:
    """Whether the server that ``argv`` starts on one positional GGUF runs
    the prompt cache, which is on for it unless ``--no-prompt-cache`` is
    given. None when ``argv`` starts another kind of server."""
    argv = [str(x) for x in argv]
    if "serve" not in argv:
        return None
    args = argv[argv.index("serve") + 1:]
    if _names_nothing(args) or "--config" in args[:-1] or "--models-dir" in args:
        return None
    return "--no-prompt-cache" not in args


def first_default_config() -> str | None:
    from gmlx.config import default_config_paths

    return next((str(p) for p in default_config_paths(note_local=False) if p.is_file()),
                None)


def starts_bare(argv: list) -> bool:
    """Whether ``argv`` runs ``gmlx serve`` with no config, model or model
    folder while no default config exists. Such a start exits 2, because a
    bare gmlx serve needs a config."""
    argv = [str(x) for x in argv]
    if "serve" not in argv:
        return False
    return _names_nothing(argv[argv.index("serve") + 1:]) and first_default_config() is None


def recorded_config(argv: list) -> str | None:
    """The ``--config`` value of a recorded ``gmlx serve`` argv, or None."""
    argv = [str(x) for x in argv]
    if "serve" not in argv:
        return None
    args = argv[argv.index("serve") + 1:]
    return next((args[j + 1] for j, w in enumerate(args[:-1]) if w == "--config"), None)


def login_config_problem(argv: list) -> str | None:
    """Why a login start of ``argv`` cannot read its ``--config``: launchd runs
    a login start in /, so a relative path fails there, as does a missing file.
    None when the start names no config or names a file that exists."""
    path = recorded_config(argv)
    if path is None:
        return None
    if not os.path.isabs(os.path.expanduser(path)):
        return f"--config {path}, a relative path that a login start cannot find"
    if not os.path.isfile(os.path.expanduser(path)):
        return f"--config {path}, a file that does not exist"
    return None


def _run_folder(run: dict) -> str | None:
    """The folder a recorded server runs in: the runfile's ``cwd``, else the
    live process's own folder."""
    return run.get("cwd") or (process_cwd(run.get("pid")) if identity_ok(run) else None)


def run_config_path(run: dict) -> str | None:
    """The config path a runfile records, made absolute. An older gmlx recorded
    ``gmlx.yaml`` relative to the folder the server runs in, so a relative path
    joins that folder, and stays relative when gmlx cannot find it."""
    path = run.get("config_abspath")
    if not isinstance(path, str) or not path:
        return None
    path = os.path.expanduser(path)
    if os.path.isabs(path):
        return path
    folder = _run_folder(run)
    return os.path.join(folder, path) if folder else path


def _shown(path: str) -> str:
    """``path`` as a message names it, with the home folder written as
    ``~``. A notification shows only the start of a message, so a short
    path leaves room for the step after it."""
    home = os.path.expanduser("~").rstrip("/")
    if home and (path == home or path.startswith(home + "/")):
        return "~" + path[len(home):]
    return path


def _older_config_missing(run: dict, rel: str, folder: str | None) -> str:
    """Why restart keeps a server that an older gmlx started with a relative
    config gmlx cannot find, and how to start it with that file."""
    host, port = run.get("host"), run.get("port")
    where = f"--port {port}" + ("" if host in (None, "127.0.0.1") else f" --host {host}")
    path = shlex.quote(os.path.join(folder, rel)) if folder else f"<folder>/{rel}"
    serve = f"gmlx serve --config {path} {where}"
    unknown = "" if folder else f", where <folder> is the folder that holds {rel}"
    if not identity_ok(run):
        return (f"error: this server is not running, and an older gmlx recorded its "
                f"config as {rel} without its folder. Start it with {serve}{unknown}.")
    if not folder:
        return (f"error: this server started with --config {rel} from a folder gmlx "
                f"cannot find, so it keeps running. Run gmlx stop, then run "
                f"{serve}{unknown}.")
    from gmlx.config import default_config_paths

    gone = (f"error: {path}, the config this server started with, is gone, so the "
            "server keeps running.")
    back = f"the file back, run gmlx stop, then run {serve}."
    moved = ("If you moved the file to ~/.config/gmlx/gmlx.yaml, run gmlx stop, "
             f"then run gmlx serve {where}.")
    # A notification shows only the start of this, so the likely case leads.
    if default_config_paths(note_local=False)[0].is_file():
        return f"{gone} {moved} Otherwise, put {back}"
    return f"{gone} Put {back} {moved}"


def _adapter_path(parse, value: str) -> str:
    import argparse

    try:
        return parse(value)[0]
    except argparse.ArgumentTypeError:
        return value


def _missing_start_file(args: list) -> str | None:
    """Which file named by the words after ``serve`` is gone, as a phrase, or
    None. gmlx serve refuses a missing model, --mmproj, --draft-gguf or
    --adapter file, so restart checks them before it stops the server."""
    from gmlx.commands.adapter_flag import parse_adapter
    from gmlx.commands.cvec_flag import parse_control_vector

    named = [("model", args[0])] if args and not args[0].startswith("-") else []
    named += [(f"{w} file", args[j + 1]) for j, w in enumerate(args[:-1])
              if w in ("--mmproj", "--draft-gguf")]
    # An --adapter or --control-vector value may end in :STRENGTH.
    named += [("--adapter file", _adapter_path(parse_adapter, args[j + 1]))
              for j, w in enumerate(args[:-1]) if w == "--adapter"]
    named += [("--control-vector file",
               _adapter_path(parse_control_vector, args[j + 1]))
              for j, w in enumerate(args[:-1]) if w == "--control-vector"]
    for what, value in named:
        if not os.path.exists(os.path.expanduser(value)):
            return f"{value}, the {what} this server started with, is gone"
    return None


def restart_plan(run: dict, err=None) -> tuple[list, str | None] | None:
    """Check, before restart stops the server, that its recorded start can work
    again. Returns the argv and config path to start with, the config made
    absolute, or None after printing to ``err`` why the server keeps running.

    An older gmlx recorded ``--config gmlx.yaml`` relative to the folder the
    server runs in, so that folder comes from the process itself. A start that
    names no config, model or model folder gets the default config by its full
    path, so the check covers it and the runfile records it."""
    from gmlx.config import ConfigError, load_config

    err = sys.stderr if err is None else err
    argv = [str(x) for x in run.get("argv") or []]
    config_abspath = run.get("config_abspath")
    if "serve" not in argv:
        return argv, config_abspath
    start = argv.index("serve") + 1
    args = argv[start:]
    gone = _missing_start_file(args)
    if gone is not None:
        print(f"error: {gone}, so the server keeps running. Put the file back, then "
              "run gmlx restart.", file=err)
        return None
    at = next((j + 1 for j, w in enumerate(args[:-1]) if w == "--config"), None)
    if at is None:
        if not _names_nothing(args):
            return argv, config_abspath
        default = first_default_config()
        if default is None:
            print(_BARE_NO_CONFIG, file=err)
            return None
        argv[start:start] = ["--config", default]
        args, at = argv[start:], 1
    path = os.path.expanduser(args[at])
    if not os.path.isabs(path):
        folder = _run_folder(run)
        if not folder or not os.path.isfile(os.path.join(folder, path)):
            print(_older_config_missing(run, args[at], folder), file=err)
            return None
        path = os.path.join(folder, path)
    if not os.path.isfile(path):
        # A notification shows only the start of this, so the step comes
        # early.
        what = "is not a file" if os.path.lexists(path) else "is gone"
        print(f"error: {_shown(path)}, the config this server started with, {what}, so the "
              "server keeps running. Put the config file back, then run gmlx restart.",
              file=err)
        return None
    try:
        load_config(path)
    except ConfigError as e:
        # A notification shows only the start of this, so the step leads.
        print(f"error: {_shown(path)} does not load, so the server keeps running. Fix the "
              "file, then run gmlx restart.", file=err)
        print(str(e), file=err)
        return None
    argv[start + at] = path
    return argv, path


def restart(host: str, port, *, timeout: float = 15.0,
            start_timeout: float = 40.0, err=None, on_start=None) -> int:
    """Stop the managed server at ``host:port`` and start it again from its
    runfile. Errors go to ``err``, standard error by default, so the menu bar
    keeps each restart's reason without redirecting standard error. After the
    stop, ``on_start(record)`` gets the start that follows, in the form of a
    login start record, so the menu bar can offer it again if it fails."""
    err = sys.stderr if err is None else err
    run = read_run(host, port)
    if run is None:
        print(f"gmlx manages no server at http://{host}:{port}, so there is nothing to "
              "restart. Start one with gmlx serve.", file=err)
        return 1
    if run.get("managed_by") == "launchd":
        label = run.get("label", _label(host, port))
        refresh_menubar_bundle(cluster_setting(run.get("config_abspath")), out=err,
                               host=host, port=port)
        print("launchd manages this server, so gmlx restart does not restart it. Restart "
              f"it with: launchctl kickstart -k gui/{os.getuid()}/{label}", file=err)
        return 1
    argv = run.get("argv")
    if not argv:
        print(f"the runfile of the server at {host}:{port} does not record the command "
              "that started it, so gmlx cannot start it again. Run gmlx stop, then start "
              "the server with gmlx serve.", file=err)
        return 1
    plan = restart_plan(run, err)
    if plan is None:
        return 1
    argv, config_abspath = plan
    refresh_menubar_bundle(cluster_setting(config_abspath), out=err, host=host, port=port)
    # The menu bar stays up across the stop: it can be the process that runs
    # this restart, and it shows the result.
    stop(host, port, timeout=timeout, keep_menubar=True, err=err)
    if on_start is not None:
        on_start({"argv": list(argv), "host": host, "port": int(port),
                  "config_abspath": config_abspath,
                  "api_key_set": bool(run.get("api_key_set")), "cwd": run.get("cwd")})
    rc = launch_detached(list(argv), host=host, port=port,
                         config_abspath=config_abspath,
                         start_timeout=start_timeout,
                         api_key_set=bool(run.get("api_key_set")),
                         cwd=run.get("cwd"), err=err)
    if rc != 0 and not _menubar_is_this_process():
        _maybe_stop_auto_menubar()
    return rc


def reload_config(config_abspath: str) -> list:
    """SIGHUP every running server started from ``config_abspath`` so it re-reads the
    (just-edited) config and re-registers its model set - no restart, residency kept.

    Matching on the recorded config path is the safety gate: only servers launched with
    ``--config`` carry a ``config_abspath`` *and* install the SIGHUP reload handler, so
    we never signal a single-model server (no handler) that would die on the default
    SIGHUP disposition. ``identity_ok`` further guards against a recycled pid. Returns
    ``[(host, port, pid), ...]`` for each server signalled (best-effort)."""
    if not hasattr(signal, "SIGHUP"):
        return []
    target = os.path.realpath(os.path.expanduser(config_abspath))
    signalled = []
    for run in list_runs():
        if not run.get("config_abspath"):
            continue
        # The server reads its config again through the path its start named.
        found = reload_config_path(run)
        if not found or os.path.realpath(found) != target:
            continue
        if not identity_ok(run):
            continue
        pid = int(run["pid"])
        try:
            os.kill(pid, signal.SIGHUP)
        except (ProcessLookupError, PermissionError):
            continue
        signalled.append((run.get("host"), run.get("port"), pid))
    return signalled


# The line the server logs once a SIGHUP reload is done or failed.
RELOAD_DONE_MARK = "[server] SIGHUP config reload"


def log_offsets() -> dict:
    """``{(host, port): (log path, size)}`` of each runfile's log, taken
    before a reload, so :func:`services_off_after` reads only what the
    reload wrote."""
    out = {}
    for run in list_runs():
        lp = run.get("log")
        try:
            out[(run.get("host"), run.get("port"))] = (lp, os.path.getsize(lp))
        except (OSError, TypeError):
            continue
    return out


def services_off_after(path, offset: int, timeout: float = 3.0) -> list:
    """The speech services a SIGHUP reload turned off for a missing extra,
    as the lines it wrote to the log at ``path`` after ``offset``. Waits up
    to ``timeout`` seconds for the reload to log that it is done."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            with open(path) as f:
                f.seek(offset)
                lines = f.read().splitlines()
        except OSError:
            return []
        if any(ln.startswith(RELOAD_DONE_MARK) for ln in lines) or \
                time.monotonic() >= deadline:
            return [ln.strip() for ln in lines
                    if ln.startswith("[server] server.") and SERVICE_OFF_MARK in ln]
        time.sleep(0.1)


def reload_over_http(config_abspath: str) -> tuple | None:
    """POST /v1/reload to the server at the address of the config at
    ``config_abspath``, for a server that keeps no runfile, such as one
    started with ``--foreground``. Returns ``(host:port, None, off)`` when
    it reloaded, where ``off`` maps each service the reload left off for a
    missing extra to the command that adds it, ``(host:port, reason, {})``
    when it answered but did not reload, and None when no server answers
    there or the config does not load."""
    try:
        from gmlx.config import load_config
        cfg = load_config(config_abspath)
    except Exception:  # noqa: BLE001 - best-effort, as the SIGHUP reload
        return None
    host = cfg.host or "127.0.0.1"
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    port = int(cfg.port or 8080)
    # A server with a runfile there runs from another config.
    if any(int(r.get("port") or 0) == port and identity_ok(r)
           for r in list_runs()):
        return None
    if not _health_ok(host, port):
        return None
    where = host_port(host, port)
    try:
        got = post_json(f"http://{where}/v1/reload", api_key=cfg.api_key,
                        timeout=120)
    except urllib.error.HTTPError as e:
        try:
            why = json.loads(e.read()).get("message") or f"HTTP {e.code}"
        except Exception:  # noqa: BLE001 - not our JSON body
            why = f"HTTP {e.code}"
        return where, why, {}
    except (urllib.error.URLError, OSError, ValueError) as e:
        return where, str(getattr(e, "reason", None) or e), {}
    off = got.get("services_off") if isinstance(got, dict) else None
    return where, None, (off if isinstance(off, dict) else {})


def _configured_count(config_abspath: str | None) -> int:
    """The number of ``models:`` entries in the config, or 0 when it cannot be read."""
    if not config_abspath or not os.path.isabs(config_abspath):
        return 0
    try:
        import yaml
        doc = yaml.safe_load(Path(config_abspath).read_text()) or {}
        return len(doc.get("models") or {})
    except Exception:  # noqa: BLE001 - advisory count only
        return 0


def _zero_models_hint(config_abspath: str | None) -> str:
    """What to do about a server with no models. When the config lists models,
    the log says why each was skipped. Otherwise `gmlx pull` registers a file in
    the config and reloads the server, and a server with no config scans its
    --models-dir folders again at restart. A config that is gone gets no pull
    step, since gmlx pull cannot register a model in it."""
    n = _configured_count(config_abspath)
    if n:
        return (f"0 of {n} configured model{plural_s(n)} loaded - see `gmlx logs` "
                "for what was skipped")
    if config_abspath and not (os.path.isabs(config_abspath)
                               and os.path.isfile(config_abspath)):
        return (f"the config it started with, {config_abspath}, is gone, so run "
                "gmlx restart for the steps")
    if config_abspath:
        return f"add a model: gmlx pull{pull_config_flag(config_abspath)}"
    return "add a GGUF to a --models-dir folder, then run gmlx restart"


def pull_config_flag(config_abspath: str | None) -> str:
    """The ``--config`` words that make gmlx pull register a model in
    ``config_abspath``, or "" when gmlx pull finds that config by itself as
    the first file of the default search."""
    from gmlx.config import default_config_paths

    if not isinstance(config_abspath, str) or not config_abspath:
        return ""
    first = next((p for p in default_config_paths(note_local=False) if p.exists()), None)
    if first is not None and os.path.realpath(first) == os.path.realpath(config_abspath):
        return ""
    return f" --config {shlex.quote(config_abspath)}"


def _human_dur(s) -> str:
    s = int(s)
    if s < 60:
        return f"{s}s"
    if s < 3600:
        return f"{s // 60}m{s % 60:02d}s"
    return f"{s // 3600}h{(s % 3600) // 60:02d}m"


def status_info(host: str, port) -> dict | None:
    """The status dict for one managed server, or None without a runfile."""
    run = read_run(host, port)
    if run is None:
        return None
    managed = run.get("managed_by", "detach")
    alive = identity_ok(run) if managed != "launchd" else pid_alive(run.get("pid"))
    healthy = _health_ok(run.get("host", host), run.get("port", port))
    # An HTTP responder alone does not prove our server is up: a foreign process
    # can hold the port while the runfile's pid is long dead. For detach-managed
    # runs, liveness is the process identity; launchd runs may lack a usable pid,
    # so the probe still counts there.
    running = bool(alive or healthy) if managed == "launchd" else alive
    return {
        "running": running, "healthy": healthy,
        "pid": run.get("pid"), "host": run.get("host", host),
        "port": run.get("port", port), "url": run.get("url"),
        "managed_by": managed, "log": run.get("log"),
        "uptime_s": int(time.time() - run.get("started_at", time.time())),
        "api_key_set": bool(run.get("api_key_set")),
        "stale_source": bool(source_changed(run)),
    }


def status(host: str, port, *, as_json: bool = False) -> int:
    """Process-layer status - needs no API key (uses the runfile + auth-exempt
    /health). Resident-model detail lives in `ps` (which handles the key)."""
    info = status_info(host, port)
    if info is None:
        # No readable runfile - but the port may still be answering (a garbage
        # runfile must not claim "nothing running" while a server serves).
        answering = _health_ok(host, port)
        if as_json:
            print(json.dumps({"running": False, "host": host, "port": port,
                              "answering": answering}))
        else:
            msg = f"no managed server at http://{host}:{port}"
            if answering:
                msg += (f"; note: a process IS answering on "
                        f"http://{host}:{port} (unreadable or missing runfile)")
            else:
                msg += " - start one with `gmlx serve`"
            print(msg)
        return 3
    managed, healthy = info["managed_by"], info["healthy"]
    if as_json:
        print(json.dumps(info, indent=2))
        return 0 if info["running"] else 3
    if not info["running"]:
        run = read_run(host, port) or {}
        reason = stale_reason(run) or "not answering"
        msg = (f"server {host}:{port}: not running (stale runfile: {reason}, "
               f"{_human_age(run.get('started_at'))}; `gmlx stop --stale` clears)")
        if healthy:
            msg += (f"; note: a different process is answering on "
                    f"http://{info['host']}:{info['port']}")
        print(msg)
        return 3
    where = f"up {_human_dur(info['uptime_s'])}" if managed == "detach" else "via launchd"
    health = "healthy" if healthy else "starting/unhealthy"
    pid = f"pid {info['pid']}" if info["pid"] else "launchd-managed"
    url = info["url"] or f"http://{info['host']}:{info['port']}"
    # "up (healthy)" over an empty model list reads as all-good while every
    # request 404s; count the served ids (skipped on a key-protected server -
    # the unauthenticated probe would just fail).
    n_models = (None if info["api_key_set"] or not healthy
                else _served_model_count(info["host"], info["port"]))
    tail = f", {n_models} model{plural_s(n_models)}" if n_models is not None else ""
    print(f"{url}: up ({health}{tail}) - {pid}, {where}")
    if info.get("stale_source"):
        print("  source changed on disk since this server started - requests "
              "may fail with import errors; `gmlx restart` loads the new code")
    if n_models == 0:
        run = read_run(host, port) or {}
        print("  0 models served: requests will 404 - "
              f"{_zero_models_hint(reload_config_path(run))}")
    if info["log"]:
        print(f"  logs: {info['log']}  (gmlx logs)")
    if info["api_key_set"]:
        print("  auth: api-key - `gmlx ps --api-key KEY` for resident models")
    return 0


def tail_log(host: str, port, *, n: int = 40, follow: bool = False,
             clear: bool = False) -> int:
    run = read_run(host, port)
    lp = Path(run["log"]) if run and run.get("log") else log_path(host, port)
    if clear:
        try:
            with open(lp, "r+") as f:                  # truncate, never unlink (B/log)
                f.truncate(0)
        except OSError:
            try:
                open(lp, "w").close()
            except OSError:
                pass
        print(f"cleared {lp}")
        return 0
    if not lp.exists():
        print(f"no log at {lp}", file=sys.stderr)
        return 1
    with open(lp) as f:
        lines = f.readlines()
    sys.stdout.write("".join(lines[-n:]))
    if follow:
        _follow(lp)
    return 0


def _follow(path) -> None:
    try:
        with open(path) as f:
            f.seek(0, os.SEEK_END)
            while True:
                line = f.readline()
                if line:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                else:
                    time.sleep(0.3)
    except KeyboardInterrupt:
        pass


# launchd LaunchAgent (macOS only)

def _require_macos(what: str) -> int:
    if sys.platform != "darwin":
        print(f"error: {what} uses launchd, which is macOS-only", file=sys.stderr)
        return 2
    return 0


def _label(host: str, port) -> str:
    return f"com.gmlx.serve.server.{_key(host, port)}"


def _plist_path(host: str, port) -> Path:
    return (Path("~/Library/LaunchAgents").expanduser()
            / f"{_label(host, port)}.plist")


MENUBAR_AGENT_LABEL = "com.gmlx.commands.menubar"


def _menubar_agent_plist_path() -> Path:
    return (Path("~/Library/LaunchAgents").expanduser()
            / f"{MENUBAR_AGENT_LABEL}.plist")


def boot_time() -> str:
    """kern.boottime seconds as a string, '' when unavailable. The login
    stamp for run-once-per-boot autostart (see menubar._autostart_server_once):
    a menu bar respawned by KeepAlive mid-session must not re-run autostart
    and resurrect a server the user deliberately stopped."""
    try:
        r = subprocess.run([SYSCTL, "-n", "kern.boottime"],
                           capture_output=True, text=True, timeout=5)
        m = re.search(r"sec\s*=\s*(\d+)", r.stdout or "")
        return m.group(1) if m else ""
    except Exception:
        return ""


def autostart_stamp_path() -> Path:
    return runtime_dir() / "menubar-autostart.stamp"


def agent_loaded(label: str) -> bool:
    """True when a LaunchAgent ``label`` is loaded in the gui domain."""
    if sys.platform != "darwin":
        return False
    r = subprocess.run(
        [LAUNCHCTL, "print", f"gui/{os.getuid()}/{label}"],
        capture_output=True)
    return r.returncode == 0


def menubar_agent_loaded() -> bool:
    """True when the com.gmlx.commands.menubar LaunchAgent is loaded - killing
    that bar's pid just makes KeepAlive respawn it; it is quit from its own
    menu (clean exit) or removed with `service uninstall`."""
    return agent_loaded(MENUBAR_AGENT_LABEL)


def _agent_entry(cluster: bool | None = None) -> list | None:
    """The plist ProgramArguments prefix: the signed gmlx.app trampoline
    (Login Items then attribute the agent to gmlx, not "Python"), or None
    when gmlx.app cannot be signed."""
    tramp = procname.agent_trampoline(cluster)
    if tramp:
        return [tramp]
    return None


def _load_agent(label: str, pp: Path) -> str | None:
    """bootout (idempotent) + bootstrap, retried: bootout unwinds its old
    instance asynchronously, and a bootstrap that lands mid-unwind fails.
    The legacy `load -w` fallback is verified with `launchctl print` rather
    than trusted - on current macOS it can return 0 without loading.
    Returns an error message, or None on success."""
    domain = f"gui/{os.getuid()}"
    subprocess.run([LAUNCHCTL, "bootout", f"{domain}/{label}"],
                   capture_output=True)             # drop any old instance
    err = ""
    for attempt in range(5):
        if attempt:
            time.sleep(0.5)
        r = subprocess.run([LAUNCHCTL, "bootstrap", domain, str(pp)],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return None
        err = (r.stderr or "").strip()
    subprocess.run([LAUNCHCTL, "load", "-w", str(pp)], capture_output=True)
    if subprocess.run([LAUNCHCTL, "print", f"{domain}/{label}"],
                      capture_output=True).returncode == 0:
        return None
    return err or "unknown launchctl error"


def render_plist(label: str, program_args: list, log, *, env: dict | None = None,
                 keepalive: bool = True, run_at_load: bool = True,
                 cwd: str | None = None) -> bytes:
    import plistlib
    pl = {
        "Label": label,
        "ProgramArguments": list(program_args),
        **({"WorkingDirectory": cwd} if cwd else {}),
        "RunAtLoad": run_at_load,
        # restart on a crash, but not on a clean stop, and back off between respawns
        "KeepAlive": {"SuccessfulExit": False} if keepalive else False,
        "ThrottleInterval": 10,
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
        "EnvironmentVariables": dict(env or {}),
    }
    return plistlib.dumps(pl)


def service_install(serve_args: list, *, host: str, port: int,
                    config_abspath: str | None = None, log=None,
                    keepalive: bool = True, api_key_set: bool = False,
                    cwd: str | None = None) -> int:
    """The --headless mode: a per-port LaunchAgent that runs `serve` itself
    (no menu bar, works for SSH-only boxes). The plist runs the signed
    gmlx.app trampoline, which rebuilds gmlx.app if needed and re-execs it
    (older installs without the trampoline call procname.launchd_reexec)."""
    rc = _require_macos("service install")
    if rc:
        return rc
    host = host or "127.0.0.1"
    port = int(port or 8080)
    # A detach (`serve --background`) server on this host:port would fight the
    # launchd agent for the bind (crash-looping the agent) and lose its
    # runfile. Make the takeover explicit.
    existing = read_run(host, port)
    if existing and existing.get("managed_by") != "launchd" \
            and identity_ok(existing):
        print(f"a background server already holds http://{host}:{port} "
              f"(pid {existing.get('pid')}) - `gmlx stop` it first, then "
              f"re-run service install", file=sys.stderr)
        return 2
    entry = _agent_entry(cluster_setting(config_abspath))
    if entry is None:
        why = procname.bundle_sign_failure() or "signing failed"
        print(f"error: could not install the service: gmlx.app could not be signed ({why})",
              file=sys.stderr)
        return 1
    lp = Path(os.path.expanduser(log)) if log else log_path(host, port)
    lp.parent.mkdir(parents=True, exist_ok=True)
    # launchd appends to StandardOutPath across every respawn and login;
    # cap it here (the one point gmlx owns before launchd opens the file).
    rotate_log_if_large(lp)
    child = [*entry, "serve",
             *serve_args, "--host", host, "--port", str(port),
             "--foreground", "--launchd"]        # launchd detaches; serve in place
    label = _label(host, port)
    # The agent reads the --config of its argv, as _spawn_detached records it.
    config_given = _config_given(child, config_abspath)
    cwd = server_cwd(config_given, cwd)
    config_real = os.path.realpath(config_given) if config_given else None
    plist = render_plist(label, child, lp, env={"PATH": _agent_path()},
                         keepalive=keepalive, cwd=cwd)
    pp = _plist_path(host, port)
    pp.parent.mkdir(parents=True, exist_ok=True)
    pp.write_bytes(plist)

    err = _load_agent(label, pp)
    if err:
        print(f"error: launchctl could not load the agent: {err}",
              file=sys.stderr)
        return 1

    write_run(host, port, {
        "pid": None, "pgid": None, "host": host, "port": port,
        "url": f"http://{host}:{port}",
        "config_abspath": config_real, "config_given": config_given,
        "argv": list(child), "log": str(lp), "started_at": time.time(),
        "managed_by": "launchd", "label": label, "plist": str(pp),
        "api_key_set": bool(api_key_set), "cwd": cwd,
        "source_stamp": source_stamp(),
    })
    tgt = "" if (host, port) == ("127.0.0.1", 8080) else f" --port {port}"
    print(f"installed launchd agent {label}")
    print(f"  plist: {pp}")
    print(f"  logs:  {lp}")
    print("  starts now and at login (restarts on crash); "
          f"remove with: gmlx service uninstall{tgt}")
    return 0


def service_install_menubar(serve_args: list, *, host: str, port: int,
                            config_abspath: str | None = None, log=None,
                            autostart: bool = True, start_timeout: float = 40.0,
                            api_key: str | None = None,
                            cwd: str | None = None) -> int:
    """The default install mode: one LaunchAgent for the menu bar (launchd
    parentage makes TCC prompts attribute to gmlx), which optionally starts
    the recorded server at login when it isn't already up. The server itself
    stays an ordinary detach child - crash recovery is the bar's down
    notification and one-click Start, not a supervisor."""
    rc = _require_macos("service install")
    if rc:
        return rc
    host = host or "127.0.0.1"
    port = int(port or 8080)
    # A headless server agent on the same bind would race the menu bar's
    # autostart for the port at every login.
    if _plist_path(host, port).exists():
        print(f"a headless launchd server agent ({_label(host, port)}) "
              f"already exists for http://{host}:{port} - remove it first "
              f"(gmlx service uninstall{'' if port == 8080 else f' --port {port}'}) "
              "or re-run with --headless to update it", file=sys.stderr)
        return 2
    # Bring the server up now (detached) unless something already holds the
    # bind; its runfile argv becomes the durable autostart record.
    existing = read_run(host, port)
    alive = bool(existing and identity_ok(existing))
    rel = recorded_config(existing.get("argv") or []) if alive and existing else None
    if rel and not os.path.isabs(os.path.expanduser(rel)):
        # An older gmlx recorded the config relative to the server's folder,
        # and a login start runs in /.
        print(f"error: the server at http://{host}:{port} started with --config {rel}, "
              "a relative path that a login start cannot find. Stop it with gmlx stop"
              f"{'' if port == 8080 else f' --port {port}'}, then run gmlx service "
              "install again.", file=sys.stderr)
        return 2
    entry = _agent_entry(cluster_setting(
        (existing.get("config_abspath") if alive and existing else None) or config_abspath))
    if entry is None:
        why = procname.bundle_sign_failure() or "signing failed"
        print(f"error: could not install the service: gmlx.app could not be signed ({why})",
              file=sys.stderr)
        return 1
    if not alive:
        rc = start_background(serve_args, host=host, port=port,
                              config_abspath=config_abspath, log=log,
                              start_timeout=start_timeout, api_key=api_key,
                              cwd=cwd)
        if rc != 0:
            return rc
    run = read_run(host, port) or {}
    import gmlx.commands.menubar as _mb
    settings = _mb.load_menubar_settings()
    settings["autostart"] = ({
        "argv": [str(x) for x in (run.get("argv") or [])],
        "host": host, "port": port,
        "config_abspath": run.get("config_abspath") or config_abspath,
        "api_key_set": bool(run.get("api_key_set")),
        "cwd": run.get("cwd"),
    } if autostart and run.get("argv") else None)
    _mb.save_menubar_settings(settings)

    if not menubar_agent_loaded():
        stop_menubar()                # the agent instance replaces a detached
                                      # bar; an agent bar is recycled by the
                                      # bootout in _load_agent instead
    lp = menubar_log_path()
    lp.parent.mkdir(parents=True, exist_ok=True)
    rotate_log_if_large(lp, max_bytes=1_000_000)
    plist = render_plist(
        MENUBAR_AGENT_LABEL,
        [*entry, "launch", "menubar", "--foreground", "--launchd"],
        lp, env={"PATH": _agent_path()})
    pp = _menubar_agent_plist_path()
    pp.parent.mkdir(parents=True, exist_ok=True)
    pp.write_bytes(plist)
    err = _load_agent(MENUBAR_AGENT_LABEL, pp)
    if err:
        print(f"error: launchctl could not load the agent: {err}",
              file=sys.stderr)
        return 1
    print(f"installed launchd agent {MENUBAR_AGENT_LABEL} (menu bar at login)")
    print(f"  plist: {pp}")
    print(f"  logs:  {lp}")
    # Report the record actually persisted: with no runfile argv to replay
    # (nothing to autostart), claiming "on" would be a lie.
    if settings["autostart"]:
        print(f"  server autostart: on - at login the menu bar starts "
              f"http://{host}:{port} when it isn't already up")
    else:
        print("  server autostart: off - start the server from the menu bar")
    print("  remove with: gmlx service uninstall")
    return 0


def _remove_agent(label: str, pp: Path) -> bool:
    """bootout + delete the plist; True when a plist was removed."""
    domain = f"gui/{os.getuid()}"
    r = subprocess.run([LAUNCHCTL, "bootout", f"{domain}/{label}"],
                       capture_output=True, text=True)
    if r.returncode != 0 and pp.exists():
        subprocess.run([LAUNCHCTL, "unload", "-w", str(pp)], capture_output=True)
    if pp.exists():
        try:
            pp.unlink()
            return True
        except OSError:
            pass
    return False


def service_uninstall(host: str, port) -> int:
    rc = _require_macos("service uninstall")
    if rc:
        return rc
    host = host or "127.0.0.1"
    port = int(port or 8080)

    # The menu-bar agent (default install mode) + its autostart record.
    mb_removed = _remove_agent(MENUBAR_AGENT_LABEL, _menubar_agent_plist_path())
    if mb_removed:
        try:
            import gmlx.commands.menubar as _mb
            settings = _mb.load_menubar_settings()
            settings["autostart"] = None
            _mb.save_menubar_settings(settings)
        except Exception as exc:
            print(f"  note: could not clear the menu-bar autostart record "
                  f"({exc})", file=sys.stderr)
        print(f"uninstalled launchd agent {MENUBAR_AGENT_LABEL} "
              "(menu bar login item; a running server is left up - "
              "`gmlx stop` for that)")

    # The per-port --headless server agent.
    label = _label(host, port)
    removed = _remove_agent(label, _plist_path(host, port))
    # Only clear a runfile this agent owns. A `serve --background` (detach)
    # server on the same host:port is not launchd-managed; deleting its
    # runfile would orphan the still-running process from stop/status/logs.
    run = read_run(host, port) or {}
    if removed or run.get("managed_by") == "launchd":
        _remove_run(host, port)
    if removed:
        print(f"uninstalled launchd agent {label} (plist removed)")
    elif mb_removed:
        pass
    elif run.get("managed_by") == "detach":
        print(f"no launchd agent for {host}:{port}; a background server is "
              f"running there (pid {run.get('pid')}) - use `gmlx stop` for it")
    else:
        print(f"no launchd agent for {host}:{port} (nothing to remove)")
    return 0


def service_status(host: str, port) -> int:
    rc = _require_macos("service status")
    if rc:
        return rc
    host = host or "127.0.0.1"
    port = int(port or 8080)
    domain = f"gui/{os.getuid()}"

    # The menu-bar agent (default install mode) first.
    r_mb = subprocess.run([LAUNCHCTL, "print",
                           f"{domain}/{MENUBAR_AGENT_LABEL}"],
                          capture_output=True, text=True)
    mb_loaded = r_mb.returncode == 0
    if mb_loaded or _menubar_agent_plist_path().exists():
        auto = None
        try:
            import gmlx.commands.menubar as _mb
            auto = _mb.load_menubar_settings().get("autostart")
        except Exception:  # noqa: S110 - autostart record unreadable -> reported off
            pass
        state = "loaded" if mb_loaded else "installed but not loaded"
        extra = (f"; server autostart on ({auto.get('host')}:{auto.get('port')})"
                 if auto else "; server autostart off")
        print(f"launchd agent {MENUBAR_AGENT_LABEL}: {state}{extra}")

    label = _label(host, port)
    r = subprocess.run([LAUNCHCTL, "print", f"{domain}/{label}"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(f"launchd agent {label}: not loaded")
        others = sorted(p.stem for p in
                        Path("~/Library/LaunchAgents").expanduser()
                        .glob("com.gmlx.serve.server.*.plist") if p.stem != label)
        if others:
            print(f"  installed agent(s): {', '.join(others)} - target one "
                  f"with --host/--port")
        return 0 if mb_loaded else 3
    # launchctl print repeats keys across subsections - report each once.
    summary, seen = [], set()
    for ln in (s.strip() for s in r.stdout.splitlines()):
        key = next((k for k in ("state =", "pid =", "last exit")
                    if ln.startswith(k)), None)
        if key and key not in seen:
            seen.add(key)
            summary.append(ln)
    print(f"launchd agent {label}:")
    for ln in summary or ["(loaded)"]:
        print(f"  {ln}")
    return 0
