#!/usr/bin/env python3
"""Process layer behind the background `gmlx serve` / `stop` / `restart` / `status`
/ `logs` / `service` (and the menu-bar companion it raises). CPU-only - every external
touchpoint (the child process, the
readiness probe, signals, launchctl) is faked, so no server starts and no real signal
is sent. The point is the *contracts*: PID-identity before signalling, group kill with
SIGTERM (never SIGHUP), child-death fail-fast, and an absolute-interpreter relaunch."""
from __future__ import annotations

import io
import os
import subprocess
import plistlib
import signal
import sys
import time

import pytest

import gmlx.serve.lifecycle as lc  # noqa: E402


_REFRESH = lc.refresh_menubar_bundle


@pytest.fixture(autouse=True)
def _isolate_state(monkeypatch, tmp_path):
    # Keep runfiles, logs, and the LaunchAgents plist out of the real home/cache.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    # A restart builds the gmlx app again; the tests of that call _REFRESH.
    monkeypatch.setattr(lc, "refresh_menubar_bundle", lambda cluster=None, out=None, **kw: None)


class _FakeProc:
    def __init__(self, pid=4242, poll_value=None):
        self.pid = pid
        self._poll = poll_value
        self.returncode = poll_value

    def poll(self):
        return self._poll


# runfile + target resolution
def test_status_garbage_runfile_notes_answering_process(monkeypatch, capsys):
    # An unparseable runfile must not claim "no managed server" while the port
    # answers /health - the note tells the user something IS running there.
    p = lc.run_path("127.0.0.1", 8080)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("NOT-JSON{{{")
    monkeypatch.setattr(lc, "_health_ok", lambda host, port, timeout=1.5: True)
    rc = lc.status("127.0.0.1", 8080)
    out = capsys.readouterr().out
    assert rc == 3
    assert "no managed server" in out
    assert "IS answering" in out


def test_status_garbage_runfile_dead_port_stays_quiet(monkeypatch, capsys):
    p = lc.run_path("127.0.0.1", 8080)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("NOT-JSON{{{")
    monkeypatch.setattr(lc, "_health_ok", lambda host, port, timeout=1.5: False)
    rc = lc.status("127.0.0.1", 8080)
    out = capsys.readouterr().out
    assert rc == 3
    assert "no managed server" in out
    assert "answering" not in out


def test_runfile_round_trip_and_list():
    lc.write_run("127.0.0.1", 8080, {"pid": 1, "host": "127.0.0.1", "port": 8080})
    assert lc.read_run("127.0.0.1", 8080)["pid"] == 1
    assert lc.read_run("127.0.0.1", 9999) is None
    assert len(lc.list_runs()) == 1


def test_auto_target_single_then_default():
    assert lc.auto_target(None, None) == ("127.0.0.1", 8080)     # nothing -> default
    lc.write_run("0.0.0.0", 9001, {"host": "0.0.0.0", "port": 9001})
    assert lc.auto_target(None, None) == ("0.0.0.0", 9001)       # the single one
    lc.write_run("0.0.0.0", 9002, {"host": "0.0.0.0", "port": 9002})
    assert lc.auto_target(None, None) == ("127.0.0.1", 8080)     # ambiguous -> default
    assert lc.auto_target("0.0.0.0", 9002) == ("0.0.0.0", 9002)  # explicit honoured


def test_auto_target_config_beats_hardcoded_default():
    # With no runfile, a default-location config's port wins over 8080, so a
    # bare status/stop/ps/launch all talk about the server the user configured.
    from pathlib import Path
    cfg_dir = Path(os.environ["HOME"]) / ".config" / "gmlx"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "gmlx.yaml").write_text("server:\n  port: 9123\nmodels: {}\n")
    assert lc.auto_target(None, None) == ("127.0.0.1", 9123)
    assert lc.auto_target(None, 7000) == ("127.0.0.1", 7000)     # explicit still wins
    # A corrupt config must not break the lifecycle verbs - fall back quietly.
    (cfg_dir / "gmlx.yaml").write_text("server: [broken\n")
    assert lc.auto_target(None, None) == ("127.0.0.1", 8080)


def test_bare_status_lists_all_when_multiple(monkeypatch, capsys):
    import gmlx.serve.server as srv
    lc.write_run("127.0.0.1", 9001, {"pid": 11, "host": "127.0.0.1", "port": 9001,
                                     "managed_by": "detach"})
    lc.write_run("127.0.0.1", 9002, {"pid": 22, "host": "127.0.0.1", "port": 9002,
                                     "managed_by": "detach"})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    monkeypatch.setattr(lc, "_health_ok", lambda h, p: True)
    assert srv._cmd_status([]) == 0
    out = capsys.readouterr().out
    assert ":9001" in out and ":9002" in out                     # both reported


@pytest.mark.parametrize("several", [False, True])
def test_status_ends_with_the_launch_sessions_but_keeps_the_servers_exit_code(
        monkeypatch, capsys, several):
    import gmlx.commands.launch_container as launch_container
    import gmlx.serve.server as srv
    monkeypatch.setattr(launch_container, "status_lines",
                        lambda: ["launch session pi for ~/src/p: running, detached"])
    for port in (9001, 9002) if several else ():
        lc.write_run("127.0.0.1", port, {"pid": port, "host": "127.0.0.1", "port": port,
                                         "managed_by": "detach"})
    monkeypatch.setattr(lc, "identity_ok", lambda run: False)
    assert srv._cmd_status([]) == 3
    out = capsys.readouterr().out
    assert out.endswith("launch session pi for ~/src/p: running, detached\n")
    assert srv._cmd_status(["--json"]) == 3
    assert "launch session" not in capsys.readouterr().out


def test_bare_stop_refuses_when_multiple(monkeypatch, capsys):
    import gmlx.serve.server as srv
    lc.write_run("127.0.0.1", 9001, {"pid": 11, "host": "127.0.0.1", "port": 9001})
    lc.write_run("127.0.0.1", 9002, {"pid": 22, "host": "127.0.0.1", "port": 9002})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)     # both live
    monkeypatch.setattr(lc, "pid_alive", lambda pid: True)
    assert srv._cmd_stop([]) == 2
    err = capsys.readouterr().err
    assert "9001" in err and "9002" in err and "--port" in err


# identity (B1): os.kill(pid,0) is not enough - the cmdline must look like ours
def test_identity_ok_dead_pid(monkeypatch):
    monkeypatch.setattr(lc, "pid_alive", lambda pid: False)
    assert lc.identity_ok({"pid": 999, "port": 8080}) is False


def test_identity_ok_reused_pid_is_not_ours(monkeypatch):
    monkeypatch.setattr(lc, "pid_alive", lambda pid: True)
    monkeypatch.setattr(lc, "_proc_cmdline", lambda pid: "/usr/bin/vim notes.txt")
    assert lc.identity_ok({"pid": 999, "port": 8080}) is False


def test_identity_ok_our_server(monkeypatch):
    monkeypatch.setattr(lc, "pid_alive", lambda pid: True)
    monkeypatch.setattr(
        lc, "_proc_cmdline",
        lambda pid: f"{sys.executable} -m gmlx serve --host 127.0.0.1 --port 8080")
    assert lc.identity_ok({"pid": 999, "port": 8080}) is True


@pytest.mark.skipif(not os.path.exists("/bin/ps"), reason="the system has no /bin/ps")
def test_identity_runs_the_system_ps_not_one_on_path(monkeypatch, tmp_path):
    """A folder on PATH can lie in a share that a container client writes.
    The identity checks, which launch and the spawn guard run, use /bin/ps."""
    marker = tmp_path / "planted-ps-ran"
    planted = tmp_path / "share" / "bin" / "ps"
    planted.parent.mkdir(parents=True)
    planted.write_text(f"#!/bin/sh\necho \"$@\" >> {marker}\nexec /bin/ps \"$@\"\n")
    planted.chmod(0o755)
    monkeypatch.setenv("PATH", f"{planted.parent}{os.pathsep}{os.environ.get('PATH', '')}")
    assert lc._proc_cmdline(os.getpid())                  # this process's command
    lc.identity_ok({"pid": os.getpid(), "port": 8080})
    lc.stale_reason({"pid": os.getpid(), "port": 8080})
    lc.write_menubar_run(os.getpid())
    lc.menubar_alive()
    assert not marker.exists()


# child invocation (B4): absolute interpreter so launchd's bare PATH still resolves it
def test_child_argv_is_absolute_interpreter(monkeypatch):
    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    argv = lc.child_argv(["--config", "/abs/c.yaml"])
    assert argv[0] == os.path.abspath(sys.executable)
    assert os.path.isabs(argv[0])
    assert argv[1:5] == ["-P", "-m", "gmlx", "serve"]
    assert argv[-2:] == ["--config", "/abs/c.yaml"]


# macOS: the daemon runs through the gmlx-named stub so ps / Activity Monitor
# don't show "Python"; the spawn env points the stub back at this venv.
def test_child_argv_prefers_named_stub(monkeypatch):
    monkeypatch.setattr(lc.procname, "named_python", lambda: "/tmp/proc/gmlx")
    argv = lc.child_argv(["--config", "/abs/c.yaml"])
    assert argv[0] == "/tmp/proc/gmlx"
    assert argv[1:5] == ["-P", "-m", "gmlx", "serve"]


def test_child_env_carries_venv_interpreter():
    env = lc.procname.child_env()
    assert env["PYTHONEXECUTABLE"] == os.path.abspath(sys.executable)


def test_child_env_drops_the_pythonpath_entries_that_name_the_current_folder(
        monkeypatch, tmp_path):
    monkeypatch.setenv("PYTHONPATH", ":/abs/x:rel:")
    assert lc.procname.child_env()["PYTHONPATH"] == "/abs/x"
    monkeypatch.setenv("PYTHONPATH", ":")
    assert "PYTHONPATH" not in lc.procname.child_env()
    # A real child: -P alone still imports a package from the current folder
    # through an empty entry, and the scrubbed environment does not.
    (tmp_path / "planted").mkdir()
    (tmp_path / "planted" / "__init__.py").write_text("")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", ":/nonexistent")
    probe = [sys.executable, "-P", "-c", "import planted"]
    assert subprocess.run(probe, env=dict(os.environ)).returncode == 0
    assert subprocess.run(probe, env=lc.procname.child_env(),
                          stderr=subprocess.DEVNULL).returncode != 0


def test_a_child_path_block_gives_its_path_to_the_server_and_the_menu_bar(monkeypatch):
    """Container launch starts the server and the menu bar in such a block,
    so they get a PATH with no folder that a client can write. Neither
    this process nor another thread gets that PATH."""
    import threading

    monkeypatch.setenv("PATH", "/shared/.venv/bin:/usr/bin:/bin")
    spawned = []

    def fake_popen(argv, **kw):
        spawned.append(kw["env"]["PATH"])
        return _FakeProc(pid=7777)
    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    monkeypatch.setattr(
        lc.procname, "menubar_bundle",
        lambda cluster=None, *, retry=False, repair=False: "/app/gmlx.app/Contents/MacOS/gmlx")
    monkeypatch.setattr(lc, "menubar_alive", lambda: False)
    monkeypatch.setattr(lc.subprocess, "Popen", fake_popen)
    other = []
    with lc.procname.child_path("/usr/bin:/bin"):
        assert lc.start_background_nowait(["--config", "/abs/c.yaml"], host="127.0.0.1",
                                          port=8080) is not None
        assert lc.start_menubar(auto=True) == 0
        t = threading.Thread(target=lambda: other.append(lc.procname.child_env()["PATH"]))
        t.start()
        t.join()
        assert os.environ["PATH"] == "/shared/.venv/bin:/usr/bin:/bin"
    assert spawned == ["/usr/bin:/bin", "/usr/bin:/bin"]
    assert other == ["/shared/.venv/bin:/usr/bin:/bin"]
    assert lc.procname.child_env()["PATH"] == "/shared/.venv/bin:/usr/bin:/bin"


@pytest.mark.parametrize("value, holds", [
    (None, False), ("", False), ("/a:/b", False), (":/a", True), ("/a:", True),
    ("rel", True), ("/a::/b", True)])
def test_pythonpath_holds_cwd(monkeypatch, value, holds):
    if value is None:
        monkeypatch.delenv("PYTHONPATH", raising=False)
    else:
        monkeypatch.setenv("PYTHONPATH", value)
    assert lc.procname.pythonpath_holds_cwd() is holds


# The stub copy must survive codesign's in-place rewrite: TCC keys the mic /
# notification grants to the ad-hoc CDHash, so re-copying (-> re-signing) on
# every launch would silently revoke them on every restart.
def test_copy_stub_keeps_signed_copy(monkeypatch, tmp_path):
    src = tmp_path / "python-stub"
    src.write_bytes(b"stub v1")
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(src))

    dest = tmp_path / "proc" / "gmlx"
    assert lc.procname._copy_stub(dest) is True
    assert dest.read_bytes() == b"stub v1"

    dest.write_bytes(b"stub v1 + adhoc signature")   # what codesign -f does
    assert lc.procname._copy_stub(dest) is False     # skip: source unchanged
    assert dest.read_bytes() == b"stub v1 + adhoc signature"

    src.write_bytes(b"stub v2!")                     # interpreter upgraded
    assert lc.procname._copy_stub(dest) is True
    assert dest.read_bytes() == b"stub v2!"


# python-build-standalone interpreters (uv-managed pythons) link libpython as
# @executable_path/../lib/libpythonX.Y.dylib - the stub copy needs a sibling
# lib symlink or it aborts in dyld before main().
def test_copy_stub_links_relative_runtime_lib(monkeypatch, tmp_path):
    py = tmp_path / "cpython" / "bin" / "python3.12"
    py.parent.mkdir(parents=True)
    py.write_bytes(b"stub v1")
    lib = tmp_path / "cpython" / "lib"
    lib.mkdir()
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(py))

    dest = tmp_path / "cache" / "proc" / "gmlx"
    assert lc.procname._copy_stub(dest) is True
    link = tmp_path / "cache" / "lib"
    assert link.is_symlink() and os.readlink(str(link)) == str(lib)

    # The link is re-ensured even when the copy itself is skipped (a stub
    # copied by an older gmlx predates the symlink entirely).
    link.unlink()
    assert lc.procname._copy_stub(dest) is False
    assert link.is_symlink() and os.readlink(str(link)) == str(lib)


# Interpreter switch (uv -> uv upgrade, or uv -> framework build): the link
# follows the new source, or goes away when the new build has no sibling lib/.
def test_copy_stub_refreshes_stale_runtime_lib_link(monkeypatch, tmp_path):
    old = tmp_path / "old-cpython" / "lib"
    old.mkdir(parents=True)
    dest = tmp_path / "cache" / "proc" / "gmlx"
    link = tmp_path / "cache" / "lib"
    link.parent.mkdir(parents=True)
    link.symlink_to(old)

    py = tmp_path / "cpython" / "bin" / "python3.12"
    py.parent.mkdir(parents=True)
    py.write_bytes(b"stub v2")
    (tmp_path / "cpython" / "lib").mkdir()
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(py))
    assert lc.procname._copy_stub(dest) is True
    assert os.readlink(str(link)) == str(tmp_path / "cpython" / "lib")

    fw = tmp_path / "Python.app" / "Contents" / "MacOS" / "Python"
    fw.parent.mkdir(parents=True)
    fw.write_bytes(b"framework stub")
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(fw))
    assert lc.procname._copy_stub(dest) is True
    assert not link.is_symlink() and not link.exists()


# A real directory named lib (user data) is never clobbered or replaced.
def test_copy_stub_leaves_real_lib_dir_alone(monkeypatch, tmp_path):
    py = tmp_path / "cpython" / "bin" / "python3.12"
    py.parent.mkdir(parents=True)
    py.write_bytes(b"stub v1")
    (tmp_path / "cpython" / "lib").mkdir()
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(py))

    real = tmp_path / "cache" / "lib"
    real.mkdir(parents=True)
    (real / "keep.txt").write_text("mine")
    assert lc.procname._copy_stub(tmp_path / "cache" / "proc" / "gmlx") is True
    assert not real.is_symlink()
    assert (real / "keep.txt").read_text() == "mine"


# launchd boot shim: the plist execs the venv python; the entry point re-execs
# through a freshly-refreshed stub. Refresh-then-exec is the contract - a plist
# pointing at a copied stub crash-loops in dyld after an interpreter swap.
def test_launchd_reexec_refreshes_then_execs(monkeypatch):
    calls = {}
    monkeypatch.delenv("GMLX_LAUNCHD_REEXEC", raising=False)

    def fake_execve(path, argv, env):
        calls["exec"] = (path, argv, env)
        raise SystemExit(99)          # execve never returns; simulate

    monkeypatch.setattr(os, "execve", fake_execve)
    with pytest.raises(SystemExit):
        lc.procname.launchd_reexec(lambda: "/tmp/stub",
                                   ["serve", "--foreground", "--launchd"])
    path, argv, env = calls["exec"]
    assert path == "/tmp/stub"
    assert argv == ["/tmp/stub", "-P", "-m", "gmlx", "serve", "--foreground",
                    "--launchd"]
    assert env["GMLX_LAUNCHD_REEXEC"] == "1"       # exec'd process skips
    assert env["PYTHONEXECUTABLE"] == os.path.abspath(sys.executable)


def test_launchd_reexec_guard_and_degrade(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("must not exec")

    monkeypatch.setattr(os, "execve", boom)
    # Second pass (post-exec): the guard is consumed and nothing happens.
    monkeypatch.setenv("GMLX_LAUNCHD_REEXEC", "1")
    assert lc.procname.launchd_reexec(lambda: "/tmp/stub", ["serve"]) is True
    assert "GMLX_LAUNCHD_REEXEC" not in os.environ  # popped: no grandchild leak
    # Refresh failure returns False so the caller refuses to prompt as Python.
    assert lc.procname.launchd_reexec(lambda: None, ["serve"]) is False

    def broken_refresh():
        raise OSError("no cache dir")

    assert lc.procname.launchd_reexec(broken_refresh, ["serve"]) is False


def test_launchd_reexec_exec_failure_returns(monkeypatch):
    monkeypatch.delenv("GMLX_LAUNCHD_REEXEC", raising=False)

    def fail_execve(path, argv, env):
        raise OSError("exec format error")

    monkeypatch.setattr(os, "execve", fail_execve)
    assert lc.procname.launchd_reexec(lambda: "/tmp/stub", ["serve"]) is False


# The bundle exe's stamp must live outside Contents/: codesign seals the
# bundle's subcomponents and errors out on a foreign file next to the binary.
def test_copy_stub_external_stamp(monkeypatch, tmp_path):
    src = tmp_path / "python-stub"
    src.write_bytes(b"stub v1")
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(src))

    dest = tmp_path / "gmlx.app" / "Contents" / "MacOS" / "gmlx"
    stamp = tmp_path / "gmlx.app.src"
    assert lc.procname._copy_stub(dest, stamp=stamp) is True
    assert stamp.exists()
    assert list(dest.parent.iterdir()) == [dest]     # nothing else in MacOS/

    dest.write_bytes(b"stub v1 + adhoc signature")
    assert lc.procname._copy_stub(dest, stamp=stamp) is False


# launchd depends on the bundle (the LaunchAgent references it by
# absolute path), so it lives in Application Support - cache cleaners delete
# ~/.cache. A pre-relocation bundle in the cache is retired.
def test_menubar_bundle_relocates_to_app_support(monkeypatch, tmp_path):
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    src = tmp_path / "python-stub"
    src.write_bytes(b"stub v1")
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(src))
    monkeypatch.setattr(lc.procname, "_sign_bundle", lambda exe, script: None)
    monkeypatch.setattr(lc.procname, "_runs_error", lambda exe: None)
    old = lc.procname._proc_dir() / "gmlx.app" / "Contents" / "MacOS"
    old.mkdir(parents=True)
    (old / "gmlx").write_bytes(b"old copy")
    (lc.procname._proc_dir() / "gmlx.app.src").write_text("old")

    exe = lc.procname.menubar_bundle()
    assert exe is not None
    assert str(lc.procname._app_dir()) in exe
    with open(exe, "rb") as f:
        assert f.read() == b"stub v1"
    assert os.path.exists(os.path.join(os.path.dirname(exe),
                                       "..", "Info.plist"))
    assert not (lc.procname._proc_dir() / "gmlx.app").exists()
    assert not (lc.procname._proc_dir() / "gmlx.app.src").exists()


def test_the_bundle_is_signed_with_the_system_codesign(monkeypatch, tmp_path):
    """A folder on PATH can lie in a share that a container client writes.
    Launch signs the menu bar bundle when it starts a server, so the copies
    are signed with /usr/bin/codesign, not with the first one on PATH."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    src = tmp_path / "python-stub"
    src.write_bytes(b"stub v1")
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(src))
    signed = []

    def run(argv, **kw):
        signed.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(lc.procname.subprocess, "run", run)
    tramp = lc.procname.agent_trampoline()
    assert tramp is not None
    assert lc.procname.menubar_bundle() is not None
    # The staged trampoline signed, then the staged bundle, then the staged
    # bundle checked, then the staged bundle run; the live trampoline is
    # never signed in place.
    codesign_calls = [a for a in signed if a[0] == "/usr/bin/codesign"]
    assert len(signed) == 4 and signed[:3] == codesign_calls
    assert [a[1] for a in codesign_calls] == ["-s", "-s", "--verify"]
    assert codesign_calls[0][-1].endswith("Contents/MacOS/gmlx-agent")
    assert codesign_calls[0][-1] != tramp
    assert codesign_calls[1][-1].endswith("Contents/MacOS/gmlx")
    assert signed[3][1:4] == ["-P", "-c", "import gmlx"]


def _codesign_verify(exe):
    return subprocess.run(["/usr/bin/codesign", "--verify", exe], capture_output=True,
                          text=True, check=False)


@pytest.fixture
def real_stub():
    """The bundle built from this interpreter's own stub, signed by the
    system's codesign, in the test's home folder."""
    if sys.platform != "darwin" or not os.path.exists("/usr/bin/codesign"):
        pytest.skip("the bundle is signed on macOS only")


def test_a_bundle_whose_plist_changed_alone_is_signed_again(monkeypatch, real_stub):
    """The signature binds Info.plist: a release that changes the plist and
    not the stub signs the bundle again, or it would not verify. A launch
    that changes nothing leaves the signature as it is."""
    from pathlib import Path

    exe = lc.procname.menubar_bundle()
    assert exe is not None and _codesign_verify(exe).returncode == 0
    before = Path(exe).read_bytes()
    assert lc.procname.menubar_bundle() == exe
    assert Path(exe).read_bytes() == before
    monkeypatch.setattr(lc.procname, "_INFO_PLIST", lc.procname._INFO_PLIST.replace(
        "  <key>LSUIElement</key>", "  <key>GmlxNext</key><string>1</string>\n"
                                    "  <key>LSUIElement</key>"))
    assert lc.procname.menubar_bundle() == exe
    got = _codesign_verify(exe)
    assert got.returncode == 0, got.stderr


def test_the_bundle_verifies_with_the_service_trampoline_in_it(monkeypatch, tmp_path, real_stub):
    """`gmlx service` names the trampoline in the bundle. With the cluster's
    keys the bundle's one seal holds it, so the bundle verifies with it in,
    and a trampoline that changed, as when the venv's python moved, signs
    the bundle again."""
    exe = lc.procname.menubar_bundle(True)
    tramp = lc.procname.agent_trampoline(True)
    assert tramp is not None and lc.procname.menubar_bundle() == exe
    got = _codesign_verify(exe)
    assert got.returncode == 0, got.stderr
    other_venv = tmp_path / "other_venv"
    other_venv.symlink_to(sys.prefix)
    other_py = other_venv / "bin" / os.path.basename(sys.executable)
    monkeypatch.setattr(lc.procname, "stable_executable", lambda: str(other_py))
    assert lc.procname.agent_trampoline() == tramp
    assert f'PY="{other_py}"' in open(tramp).read()
    got = _codesign_verify(exe)
    assert got.returncode == 0, got.stderr


def _cdhash(exe):
    done = subprocess.run(["/usr/bin/codesign", "-dvvv", exe], capture_output=True, text=True,
                          check=False)
    return next(ln.split("=", 1)[1] for ln in (done.stderr + done.stdout).splitlines()
                if ln.startswith("CDHash="))


def test_the_menu_bar_from_another_venv_keeps_the_trampoline_and_the_signature(
        monkeypatch, tmp_path, real_stub):
    """The menu bar writes no trampoline; the service install does. A menu
    bar raised from another venv leaves the service's trampoline, so its
    agents keep their venv, and the signature, so the TCC grants hold.
    With no cluster keys a service install signs its new trampoline alone
    and the app keeps its CDHash."""
    from pathlib import Path

    exe = lc.procname.menubar_bundle()
    script = Path(exe).parent / "gmlx-agent"
    assert not script.exists()
    cdhash = _cdhash(exe)
    assert lc.procname.agent_trampoline() == str(script)
    assert _cdhash(exe) == cdhash and _codesign_verify(str(script)).returncode == 0
    body = script.read_text()
    other_venv = tmp_path / "other_venv"
    other_venv.symlink_to(sys.prefix)
    other_py = other_venv / "bin" / os.path.basename(sys.executable)
    monkeypatch.setattr(lc.procname, "stable_executable", lambda: str(other_py))
    assert lc.procname.menubar_bundle() == exe
    assert script.read_text() == body and f'PY="{other_py}"' not in body
    assert _cdhash(exe) == cdhash
    assert lc.procname.agent_trampoline() == str(script)
    assert f'PY="{other_py}"' in script.read_text()
    assert _cdhash(exe) == cdhash and _codesign_verify(str(script)).returncode == 0


@pytest.mark.parametrize("codesign", ["missing", "failing"])
def test_a_mac_whose_codesign_does_not_sign_gives_no_bundle(monkeypatch, tmp_path, caplog,
                                                            real_stub, codesign):
    """Where codesign is missing or fails with no prior signed app, no
    unsigned copy is written or returned, agent_trampoline refuses too,
    and one line says why."""
    import stat

    tool = tmp_path / "codesign"
    if codesign == "failing":
        tool.write_text("#!/bin/sh\nexit 1\n")
        tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(lc.procname, "_CODESIGN", str(tool))
    monkeypatch.setattr(lc.procname, "_VERIFY_LOGGED", False)
    caplog.set_level("WARNING", logger="gmlx.serve.procname")
    assert lc.procname.menubar_bundle() is None
    assert lc.procname.menubar_bundle() is None
    assert lc.procname.agent_trampoline() is None
    assert not lc.procname._bundle_exe().exists()
    why = (f"{tool} is missing" if codesign == "missing"
           else "codesign failed (exit status 1)")
    assert [r.getMessage() for r in caplog.records] == [
        f"the gmlx.app bundle is not signed: {why}; no usable gmlx.app is available"]


def test_the_bundle_executable_has_its_own_lc_uuid(real_stub):
    """TN3179: a main executable that shares its LC_UUID with other
    programs may confuse the Local Network permission. The copied stub
    takes one of its own, the same for every copy."""
    import shutil
    from pathlib import Path

    if shutil.which("otool") is None:
        pytest.skip("otool is not installed")

    def uuids(path):
        done = subprocess.run(["otool", "-l", path], capture_output=True, text=True,
                              check=False)
        if done.returncode != 0:
            pytest.skip("otool does not run here")
        lines = done.stdout.splitlines()
        return [lines[i + 2].split()[-1] for i, line in enumerate(lines)
                if line.split()[-1:] == ["LC_UUID"]]

    exe = lc.procname.menubar_bundle(True)
    mine, stub = uuids(exe), uuids(lc.procname._stub_path())
    want = [str(lc.procname.own_uuid(cpu, sub)).upper()
            for _at, cpu, sub in lc.procname._macho_uuids(Path(exe).read_bytes())]
    assert mine and mine == want and not set(mine) & set(stub)
    # A copy made again, as an interpreter upgrade makes, takes the same.
    (lc.procname._app_dir() / "gmlx.app.src").unlink()
    assert lc.procname.menubar_bundle() == exe
    assert uuids(exe) == mine and _codesign_verify(exe).returncode == 0


def _main_made_bundle(monkeypatch, tmp_path, service=True):
    """A bundle as gmlx before the cluster laid it down: its plist, the stub
    copy and its stamp, the service's trampoline, no signature stamp. The
    signing is recorded, not run."""
    src = tmp_path / "python-stub"
    src.write_bytes(b"stub v1")
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(src))
    exe = lc.procname._bundle_exe()
    exe.parent.mkdir(parents=True)
    (exe.parent.parent / "Info.plist").write_text(lc.procname._INFO_PLIST)
    assert lc.procname._copy_stub(exe, stamp=lc.procname._app_dir() / "gmlx.app.src")
    if service:
        (exe.parent / "gmlx-agent").write_text(lc.procname._trampoline_body(str(exe)))
    signs = []

    def sign(exe, script, info=None, own=True):
        signs.append(own)
        exe.parent.mkdir(parents=True, exist_ok=True)
        if not exe.exists():
            exe.write_bytes(src.read_bytes())
        (exe.parent.parent / "Info.plist").write_text(
            lc.procname._INFO_PLIST if info is None else info)
        if script is not None:
            (exe.parent / "gmlx-agent").write_bytes(script)
        return None

    def only_verify(argv, **kw):
        if argv[:2] == ["/usr/bin/codesign", "-dv"]:
            return subprocess.CompletedProcess(argv, 0, "", f"Identifier={lc.procname.BUNDLE_ID}\n")
        if argv[1:4] == ["-P", "-c", "import gmlx"]:
            return subprocess.CompletedProcess(argv, 0, "", "")
        pytest.fail(f"ran {argv}")

    monkeypatch.setattr(lc.procname, "_sign_in_stage", sign)
    monkeypatch.setattr(lc.procname.subprocess, "run", only_verify)
    return exe, signs


def _plist_keys(exe):
    return set(plistlib.loads((exe.parent.parent / "Info.plist").read_bytes()))


def _pair_a_peer():
    from gmlx.cluster.pairing import ClusterHome, PeerRecord

    ClusterHome().add_peer(PeerRecord(node_id="n1", name="studio", key="00"))


def test_a_bundle_made_before_the_cluster_with_no_peer_keeps_its_signature(monkeypatch,
                                                                           tmp_path):
    """On a Mac with no peer paired, the bundle an earlier gmlx signed keeps
    its plist and signature through menu bar starts and a service install,
    so macOS asks for none of its grants again."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    exe, signs = _main_made_bundle(monkeypatch, tmp_path)
    plist = (exe.parent.parent / "Info.plist").read_text()
    assert lc.procname.menubar_bundle() == str(exe)
    assert lc.procname.menubar_bundle() == str(exe)
    assert lc.procname.agent_trampoline() == str(exe.parent / "gmlx-agent")
    assert signs == [] and (exe.parent.parent / "Info.plist").read_text() == plist
    assert exe.read_bytes() == b"stub v1" and not lc.procname.cluster_keys_in_bundle()


@pytest.mark.parametrize("first", ["menu bar", "service"])
def test_a_service_install_with_no_peer_signs_its_trampoline_alone(monkeypatch, tmp_path,
                                                                    first):
    """On a Mac with no peer, a service install that writes a new trampoline
    stages and signs the script alone and leaves the app's signature, as
    before the cluster, whether the menu bar or the service install is the
    first call after the upgrade, and from another venv too."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    from pathlib import Path

    exe, signs = _main_made_bundle(monkeypatch, tmp_path, service=False)
    ran = []

    def fake_run(argv, **kw):
        ran.append(list(argv))
        err = f"Identifier={lc.procname.BUNDLE_ID}\n" if argv[:2] == ["/usr/bin/codesign", "-dv"] else ""
        return subprocess.CompletedProcess(argv, 0, "", err)

    monkeypatch.setattr(lc.procname.subprocess, "run", fake_run)
    if first == "menu bar":
        assert lc.procname.menubar_bundle() == str(exe)
    script = Path(exe).parent / "gmlx-agent"
    assert lc.procname.agent_trampoline() == str(script)
    sign_calls = [a for a in ran if a[:2] == ["/usr/bin/codesign", "-s"]]
    assert len(sign_calls) == 1 and sign_calls[0][:4] == ["/usr/bin/codesign", "-s", "-", "-f"]
    assert Path(sign_calls[0][4]).parent == lc.procname._app_dir()
    assert sign_calls[0][4] != str(script)
    assert signs == [] and script.is_file()
    assert lc.procname.agent_trampoline() == str(script)
    assert len([a for a in ran if a[:2] == ["/usr/bin/codesign", "-s"]]) == 1
    monkeypatch.setattr(lc.procname, "stable_executable", lambda: "/opt/other/python3")
    assert lc.procname.agent_trampoline() == str(script)
    assert lc.procname.menubar_bundle() == str(exe)
    assert len([a for a in ran if a[:2] == ["/usr/bin/codesign", "-s"]]) == 2
    assert signs == [] and exe.read_bytes() == b"stub v1"
    assert 'PY="/opt/other/python3"' in script.read_text()


def test_a_service_install_whose_bundle_sign_fails_leaves_trampoline_untouched(monkeypatch,
                                                                              tmp_path):
    """When the bundle sign of a service install fails, agent_trampoline
    returns None, records the reason, and writes no trampoline."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    exe, signs = _main_made_bundle(monkeypatch, tmp_path, service=False)
    (tmp_path / "python-stub").write_bytes(b"stub v2")
    monkeypatch.setattr(lc.procname, "_sign_in_stage",
                        lambda *a, **kw: signs.append(False) or "staging failed")
    ran = []

    def fake_run(argv, **kw):
        ran.append(list(argv))
        err = f"Identifier={lc.procname.BUNDLE_ID}\n" if argv[:2] == ["/usr/bin/codesign", "-dv"] else ""
        return subprocess.CompletedProcess(argv, 0, "", err)

    monkeypatch.setattr(lc.procname.subprocess, "run", fake_run)
    assert lc.procname.agent_trampoline() is None
    assert lc.procname.bundle_sign_failure() == "staging failed"
    assert signs == [False] and ran == []
    assert not (exe.parent / "gmlx-agent").exists()


@pytest.mark.parametrize("why", ["paired", "enabled"])
def test_the_cluster_keys_are_signed_in_once_and_stay(monkeypatch, tmp_path, why):
    """The first menu bar start once a peer is paired, or with
    cluster.enabled set, writes the Local Network keys and signs the bundle
    with its own LC_UUID, once. Removing the peer, GMLX_CLUSTER=0 or
    cluster.enabled false later keeps the keys and signs nothing."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    from gmlx.cluster.pairing import ClusterHome

    exe, signs = _main_made_bundle(monkeypatch, tmp_path)
    assert lc.procname.menubar_bundle() == str(exe) and signs == []
    if why == "paired":
        _pair_a_peer()
    assert lc.procname.menubar_bundle(True if why == "enabled" else None) == str(exe)
    assert signs == [True]
    assert {"NSLocalNetworkUsageDescription", "NSBonjourServices"} <= _plist_keys(exe)
    assert lc.procname.menubar_bundle() == str(exe) and signs == [True]
    if why == "paired":
        assert ClusterHome().remove_peer("studio") is not None
    assert lc.procname.menubar_bundle() == str(exe)
    monkeypatch.setenv("GMLX_CLUSTER", "0")
    assert lc.procname.menubar_bundle(False) == str(exe)
    assert lc.procname.agent_trampoline(False) is not None
    assert signs == [True] and lc.procname.cluster_keys_in_bundle()


def test_a_cluster_that_is_off_adds_no_keys(monkeypatch, tmp_path):
    """A peer paired with GMLX_CLUSTER=0 or cluster.enabled false leaves the
    bundle as it is."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    exe, signs = _main_made_bundle(monkeypatch, tmp_path, service=False)
    _pair_a_peer()
    assert lc.procname.menubar_bundle(False) == str(exe)
    monkeypatch.setenv("GMLX_CLUSTER", "0")
    assert lc.procname.menubar_bundle() == str(exe)
    assert signs == [] and not lc.procname.cluster_keys_in_bundle()


def test_a_new_bundle_with_no_peer_is_signed_without_the_cluster_keys(monkeypatch, tmp_path):
    """A first install on a Mac with no peer signs the copied stub under
    the plist without the cluster's keys and keeps the stub's LC_UUID."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    src = tmp_path / "python-stub"
    src.write_bytes(b"stub v1")
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(src))
    seen = []

    def fake_sign(exe, script, info=None, own=True):
        seen.append((info, own))
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(b"stub v1")
        (exe.parent.parent / "Info.plist").write_text(
            lc.procname._INFO_PLIST if info is None else info)
        return None

    monkeypatch.setattr(lc.procname, "_sign_in_stage", fake_sign)
    exe = lc.procname.menubar_bundle()
    assert exe is not None and seen == [(lc.procname._INFO_PLIST, False)]
    assert lc.procname.menubar_bundle() == exe and len(seen) == 1


def test_a_sign_cut_short_is_not_taken_for_a_bundle_an_earlier_gmlx_signed(monkeypatch,
                                                                            tmp_path):
    """A new bundle whose first sign was killed is signed at the next start,
    not stamped as signed like a bundle made before the cluster."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    src = tmp_path / "python-stub"
    src.write_bytes(b"stub v1")
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(src))

    class Killed(BaseException):
        pass

    def killed(exe, script, info=None, own=True):
        raise Killed

    monkeypatch.setattr(lc.procname, "_sign_in_stage", killed)
    with pytest.raises(Killed):
        lc.procname.menubar_bundle()
    seen = []
    monkeypatch.setattr(lc.procname, "_sign_in_stage",
                        lambda exe, script, info=None, own=True: seen.append(own))
    assert lc.procname.menubar_bundle() is not None and seen == [False]


def test_a_first_build_killed_after_its_copy_is_signed_at_the_next_start(monkeypatch,
                                                                         tmp_path):
    """A first build killed right after the stub copy, before any signing,
    is signed at the next start, not stamped as a bundle an earlier gmlx
    signed."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    src = tmp_path / "python-stub"
    src.write_bytes(b"stub v1")
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(src))

    class Killed(BaseException):
        pass

    def killed(dest, src):
        raise Killed

    seen = []
    real_sign = lc.procname._sign_in_stage
    with monkeypatch.context() as m:
        m.setattr(lc.procname, "_link_runtime_lib", killed)
        with pytest.raises(Killed):
            lc.procname.menubar_bundle()
    assert not lc.procname._bundle_exe().exists() and seen == []
    monkeypatch.setattr(lc.procname, "_sign_in_stage",
                        lambda exe, script, info=None, own=True: seen.append(own))
    assert real_sign is not None
    assert lc.procname.menubar_bundle() is not None and seen == [False]


def test_a_restart_on_a_mac_with_no_gmlx_app_builds_none(monkeypatch, tmp_path):
    """A Mac that never ran the menu bar gets no gmlx.app from a restart or
    a pairing; its menu bar builds it at its first start."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    monkeypatch.setattr(lc.procname, "menubar_bundle",
                        lambda cluster=None: pytest.fail("built the bundle"))
    _REFRESH(True)
    assert not (lc.procname._app_dir() / "gmlx.app").exists()


def test_a_restart_builds_the_gmlx_app_with_the_config_s_cluster_setting(monkeypatch,
                                                                          tmp_path):
    """gmlx restart builds the gmlx app again before it starts the server,
    a launchd server's too, with cluster.enabled of the server's config,
    so the restart the first pairing names gives the app the cluster's
    keys."""
    import json

    config = tmp_path / "gmlx.yaml"
    config.write_text(json.dumps({"cluster": {"enabled": True}}))
    built = []
    monkeypatch.setattr(lc, "refresh_menubar_bundle", lambda cluster=None, out=None, **kw:
                        built.append((cluster, out)))
    lc.write_run("127.0.0.1", 8080, {"pid": 555, "pgid": 555, "host": "127.0.0.1",
                                     "port": 8080, "managed_by": "detach",
                                     "argv": ["serve", "--config", str(config)],
                                     "config_abspath": str(config)})
    calls = _restart_spies(monkeypatch)
    err = io.StringIO()
    assert lc.restart("127.0.0.1", 8080, err=err) == 0
    assert built == [(True, err)] and len(calls["start"]) == 1
    lc.write_run("127.0.0.1", 8081, {"pid": None, "host": "127.0.0.1", "port": 8081,
                                     "managed_by": "launchd", "label": "x"})
    assert lc.restart("127.0.0.1", 8081, err=err) == 1
    assert built == [(True, err), (None, err)]


def test_the_refresh_that_adds_the_cluster_keys_says_when_macos_asks(monkeypatch, tmp_path,
                                                                     capsys):
    """Once, when the app takes the keys: macOS asks at the menu bar's next
    start, and a menu bar the launchd agent runs is named with its
    restart."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    exe, signs = _main_made_bundle(monkeypatch, tmp_path)
    monkeypatch.setattr(lc, "menubar_alive", lambda: True)
    monkeypatch.setattr(lc, "menubar_agent_loaded", lambda: True)
    _REFRESH()
    assert capsys.readouterr().out == "" and signs == []
    _REFRESH(True)
    assert capsys.readouterr().out == (
        "the gmlx app can now use the local network. macOS asks to allow it, and once more "
        "for the microphone and notifications, the next time the gmlx menu bar starts\n"
        "  restart the menu bar now with: launchctl kickstart -k "
        f"gui/{os.getuid()}/com.gmlx.commands.menubar\n")
    _REFRESH(True)
    assert capsys.readouterr().out == "" and signs == [True]


def test_a_detached_menu_bar_is_named_with_its_own_restart(monkeypatch, tmp_path, capsys):
    """A menu bar a serve or launch raised, not the launchd agent, keeps the
    old app through gmlx restart: the refresh names how to restart it."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    _main_made_bundle(monkeypatch, tmp_path, service=False)
    monkeypatch.setattr(lc, "menubar_alive", lambda: True)
    monkeypatch.setattr(lc, "menubar_agent_loaded", lambda: False)
    _REFRESH(True)
    assert capsys.readouterr().out.endswith(
        "the next time the gmlx menu bar starts\n"
        "  restart the menu bar now with: gmlx launch menubar --stop, then "
        "gmlx launch menubar\n")


def test_a_refresh_whose_sign_fails_does_not_say_macos_asks(monkeypatch, tmp_path, capsys):
    """When signing the cluster keys fails, the live plist stays untouched
    and the refresh reports the failure and kept app."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    exe, _signs = _main_made_bundle(monkeypatch, tmp_path)
    # Migrate legacy stamp first so a working signed app is recorded.
    assert lc.procname.menubar_bundle() == str(exe)
    monkeypatch.setattr(lc.procname, "_sign_in_stage",
                        lambda exe, script, info=None, own=True: "codesign is missing")
    monkeypatch.setattr(lc.procname, "_runs", lambda exe: True)
    monkeypatch.setattr(lc, "menubar_alive", lambda: True)
    monkeypatch.setattr(lc, "menubar_agent_loaded", lambda: True)
    _REFRESH(True)
    assert not lc.procname.cluster_keys_in_bundle()
    assert capsys.readouterr().out == (
        "the gmlx app could not be signed with the local network keys (codesign is "
        "missing); keeping the previous signed app\n")


def test_a_bundle_that_does_not_verify_is_logged_once(monkeypatch, tmp_path, caplog):
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    src = tmp_path / "python-stub"
    src.write_bytes(b"stub v1")
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(src))
    monkeypatch.setattr(lc.procname, "_VERIFY_LOGGED", False)
    calls = []

    def run(argv, **kw):
        calls.append(argv[1])
        bad = argv[1] == "--verify"
        return subprocess.CompletedProcess(argv, int(bad), "",
                                           "gmlx: invalid Info.plist" if bad else "")

    monkeypatch.setattr(lc.procname.subprocess, "run", run)
    caplog.set_level("WARNING", logger="gmlx.serve.procname")
    assert lc.procname.menubar_bundle() is None
    assert lc.procname.menubar_bundle() is None
    # No prior signed app exists, so the first launch signs and returns None;
    # the second takes the failure's stamp and runs nothing.
    assert calls == ["-s", "--verify"]
    assert [r.getMessage() for r in caplog.records] == [
        "the gmlx.app bundle is not signed: it does not verify after signing (gmlx: invalid "
        "Info.plist); no usable gmlx.app is available"]


def test_a_bundle_that_did_not_sign_is_signed_again_once_something_changed(monkeypatch,
                                                                             tmp_path):
    """A launch whose signing failed stamps the failure, and later automatic
    launches take its outcome without signing, until codesign, gmlx, the stub,
    the plist or the trampoline changes, the service is installed again, or a
    day passes, or the stamp is dated a day ahead of the clock."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    src, tool = tmp_path / "python-stub", tmp_path / "codesign"
    src.write_bytes(b"stub v1")
    tool.write_text("codesign v1")
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(src))
    monkeypatch.setattr(lc.procname, "_CODESIGN", str(tool))
    monkeypatch.setattr(lc.procname, "_VERIFY_LOGGED", True)
    calls = []

    def run(argv, **kw):
        calls.append(argv[1])
        return subprocess.CompletedProcess(argv, int(argv[1] == "--verify"), "", "")

    monkeypatch.setattr(lc.procname.subprocess, "run", run)

    def launch(step=lc.procname.menubar_bundle):
        calls.clear()
        assert step() is None
        return list(calls)

    signs = ["-s", "--verify"]
    assert launch() == signs and launch() == []
    src.write_bytes(b"stub v2, from a new interpreter")
    assert launch() == signs and launch() == []
    tool.write_text("codesign v2, from a macOS update")
    assert launch() == signs and launch() == []
    monkeypatch.setattr(lc.procname, "_gmlx_version", lambda: "an upgrade")
    assert launch() == signs and launch() == []
    stamp = lc.procname._app_dir() / "gmlx.app.unsigned"
    day = time.time() - lc.procname._RETRY_S - 60
    os.utime(stamp, (day, day))
    assert launch() == signs and launch() == []
    ahead = time.time() + lc.procname._RETRY_S + 60
    os.utime(stamp, (ahead, ahead))
    assert launch() == signs and launch() == []
    monkeypatch.setattr(lc.procname, "_INFO_PLIST", lc.procname._INFO_PLIST.replace(
        "  <key>LSUIElement</key>", "  <key>GmlxNext</key><string>1</string>\n"
                                    "  <key>LSUIElement</key>"))
    assert launch() == signs and launch() == []
    # An install retries immediately and stages the trampoline and exe together.
    with_trampoline = ["-s", "-s", "--verify"]
    assert launch(lc.procname.agent_trampoline) == with_trampoline
    assert launch(lc.procname.agent_trampoline) == with_trampoline
    assert launch(lambda: lc.procname.menubar_bundle(retry=True)) == signs
    assert launch() == []


def test_a_launch_never_finds_a_patched_executable_awaiting_its_signature(monkeypatch,
                                                                         tmp_path, real_stub):
    """The executable takes its own LC_UUID, which breaks the stub's own
    signature, in a staging copy beside the bundle, and only the signed
    copy is moved into place. A failed sign writes nothing into the live
    bundle, and the next signing removes a stale stage."""
    import stat
    from pathlib import Path

    exe, stub = lc.procname._bundle_exe(), lc.procname._stub_path()
    base = lc.procname._app_dir()
    left = base / "gmlx.app.stage.left"
    (left / "gmlx.app").mkdir(parents=True)
    os.utime(left, (1, 1))
    log, tool = tmp_path / "codesign.log", tmp_path / "codesign"
    tool.write_text("#!/bin/sh\n"
                    f'if [ -e "{exe}" ]; then echo present; else echo absent; fi >> "{log}"\n'
                    f'echo "$@" >> "{log}"\n'
                    "exit 1\n")
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(lc.procname, "_CODESIGN", str(tool))
    monkeypatch.setattr(lc.procname, "_VERIFY_LOGGED", True)
    assert lc.procname.menubar_bundle() is None
    seen = log.read_text().splitlines()
    assert seen[0::2] == ["absent"] and not any(str(exe) in argv for argv in seen[1::2])
    assert not exe.exists()
    assert not list(base.glob("gmlx.app.stage.*"))
    # The system's codesign signs, and the signed copy takes the live path.
    monkeypatch.setattr(lc.procname, "_CODESIGN", "/usr/bin/codesign")
    assert lc.procname.menubar_bundle() == str(exe)
    assert exe.read_bytes() != Path(stub).read_bytes()
    got = _codesign_verify(str(exe))
    assert got.returncode == 0, got.stderr
    assert not list(base.glob("gmlx.app.stage.*"))


def test_a_codesign_that_does_not_finish_is_a_signing_failure(monkeypatch, tmp_path, caplog,
                                                              real_stub):
    """Each codesign call has a time limit. One that runs past it is
    stopped, no unsigned copy is written, and one line says why."""
    import stat

    tool = tmp_path / "codesign"
    tool.write_text("#!/bin/sh\nexec sleep 600\n")
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(lc.procname, "_CODESIGN", str(tool))
    monkeypatch.setattr(lc.procname, "_CODESIGN_TIMEOUT", 2)
    monkeypatch.setattr(lc.procname, "_VERIFY_LOGGED", False)
    caplog.set_level("WARNING", logger="gmlx.serve.procname")
    assert lc.procname.menubar_bundle() is None
    assert not lc.procname._bundle_exe().exists()
    assert [r.getMessage() for r in caplog.records] == [
        f"the gmlx.app bundle is not signed: {tool} did not finish in 2 s; "
        "no usable gmlx.app is available"]


def test_a_bundle_whose_last_signed_copy_does_not_run_gives_none_and_logs_signal(
        monkeypatch, tmp_path, caplog):
    """When signing an update fails and the previously signed app no longer
    runs either, menubar_bundle returns None and logs the signal."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    real_sign = lc.procname._sign_in_stage
    exe, _py, _signs = _standalone_bundle(monkeypatch, tmp_path)
    monkeypatch.setattr(lc.procname, "_sign_in_stage", real_sign)
    (tmp_path / "cpython" / "bin" / "python3.12").write_bytes(b"stub v2")
    monkeypatch.setattr(lc.procname, "_VERIFY_LOGGED", True)
    caplog.set_level("WARNING", logger="gmlx.serve.procname")

    def run(argv, **kw):
        if argv[1] == "-s":
            raise FileNotFoundError(argv[0])
        return subprocess.CompletedProcess(argv, -9, "", "")

    monkeypatch.setattr(lc.procname.subprocess, "run", run)
    assert lc.procname.menubar_bundle() is None
    assert exe.read_bytes() == b"stub v1"
    assert any("did not run (signal 9)" in r.getMessage() for r in caplog.records)


def _standalone_bundle(monkeypatch, tmp_path, cluster=None):
    """A bundle built from a python-build-standalone interpreter, as uv
    installs one: its libpython lies in the lib folder beside its bin,
    which each copy reaches through a lib link. Signing is recorded."""
    from pathlib import Path

    py = tmp_path / "cpython" / "bin" / "python3.12"
    py.parent.mkdir(parents=True)
    py.write_bytes(b"stub v1")
    (tmp_path / "cpython" / "lib").mkdir()
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(py))
    signs = []

    def fake_sign(exe, script, info=None, own=True):
        signs.append(own)
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(py.read_bytes())
        (exe.parent.parent / "Info.plist").write_text(
            lc.procname._INFO_PLIST if info is None else info)
        if script is not None:
            (exe.parent / "gmlx-agent").write_bytes(script)
        lc.procname._link_runtime_lib(exe, str(py))
        return None

    monkeypatch.setattr(lc.procname, "_sign_in_stage", fake_sign)
    exe = lc.procname.menubar_bundle(cluster)
    assert exe is not None and signs == [bool(cluster)]
    assert os.readlink(Path(exe).parent.parent / "lib") == str(py.parent.parent / "lib")
    return Path(exe), py, signs


@pytest.mark.parametrize("cluster", [None, True])
def test_the_menu_bar_s_own_process_leaves_its_app_as_it_is(monkeypatch, tmp_path, cluster):
    """In the menu bar, the executable this process loaded is the app's
    own. A rebuild there copied it onto itself, signed it again and
    removed the app's lib link, and with a uv python the app and the
    server the menu bar starts failed in dyld."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    exe, py, signs = _standalone_bundle(monkeypatch, tmp_path, cluster)
    lib = py.parent.parent / "lib"
    stamps = {p.name: p.read_bytes() for p in lc.procname._app_dir().glob("gmlx.app.*")}
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: os.path.realpath(exe))
    monkeypatch.setattr(lc.procname, "_runs_error", lambda p, *, log=True: None)
    server = lc.procname.named_python()
    assert server is not None
    assert lc.procname.menubar_bundle(cluster) == str(exe)
    assert lc.procname.menubar_bundle(True) == str(exe)
    assert os.readlink(exe.parent.parent / "lib") == str(lib)
    assert exe.read_bytes() == b"stub v1" and signs == [bool(cluster)]
    assert stamps == {p.name: p.read_bytes()
                      for p in lc.procname._app_dir().glob("gmlx.app.*")}
    assert lc.procname.cluster_keys_in_bundle() is bool(cluster)
    # The server's copy reaches libpython through the app's lib link.
    assert os.path.realpath(os.path.join(os.path.dirname(server), "..", "lib")) == \
        os.path.realpath(lib)


def test_the_menu_bar_s_restart_leaves_its_app_and_gmlx_restart_builds_it(monkeypatch,
                                                                         tmp_path):
    """The menu bar's Restart runs lifecycle.restart in the app's own
    process and leaves the app as it is. gmlx restart from a terminal
    gives the app the keys of the config's cluster.enabled."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    import json

    monkeypatch.setattr(lc, "refresh_menubar_bundle", _REFRESH)
    monkeypatch.setattr(lc, "_APP_KEYS_MISSING_SAID", False)
    exe, py, signs = _standalone_bundle(monkeypatch, tmp_path)
    config = tmp_path / "gmlx.yaml"
    config.write_text(json.dumps({"cluster": {"enabled": True}}))
    lc.write_run("127.0.0.1", 8080, {"pid": 555, "pgid": 555, "host": "127.0.0.1",
                                     "port": 8080, "managed_by": "detach",
                                     "argv": ["serve", "--config", str(config)],
                                     "config_abspath": str(config)})
    calls = _restart_spies(monkeypatch)
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: os.path.realpath(exe))
    err = io.StringIO()
    assert lc.restart("127.0.0.1", 8080, err=err) == 0
    assert os.readlink(exe.parent.parent / "lib") == str(py.parent.parent / "lib")
    assert exe.read_bytes() == b"stub v1" and signs == [False]
    # The menu bar says once the terminal restart of this server that
    # adds the keys.
    assert not lc.procname.cluster_keys_in_bundle()
    line = ("the gmlx app has no Local Network keys for the cluster, and the menu bar "
            "cannot add them to the app it runs as. To add them, run gmlx restart "
            "--port 8080 in a terminal\n")
    assert err.getvalue() == line
    assert lc.restart("127.0.0.1", 8080, err=err) == 0
    assert err.getvalue() == line
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(py))
    assert lc.restart("127.0.0.1", 8080, err=err) == 0
    assert lc.procname.cluster_keys_in_bundle() and signs == [False, True]
    assert len(calls["start"]) == 3


@pytest.mark.parametrize("enabled", [None, False])
def test_the_menu_bar_s_restart_is_quiet_where_the_cluster_does_not_run(monkeypatch,
                                                                       tmp_path, enabled):
    """With no peer paired and cluster.enabled unset or false, the menu
    bar's Restart says nothing about the app's keys, as before them."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    import json

    monkeypatch.setattr(lc, "refresh_menubar_bundle", _REFRESH)
    monkeypatch.setattr(lc, "_APP_KEYS_MISSING_SAID", False)
    exe, py, signs = _standalone_bundle(monkeypatch, tmp_path)
    config = tmp_path / "gmlx.yaml"
    config.write_text(json.dumps({} if enabled is None else {"cluster": {"enabled": enabled}}))
    lc.write_run("127.0.0.1", 8080, {"pid": 555, "pgid": 555, "host": "127.0.0.1",
                                     "port": 8080, "managed_by": "detach",
                                     "argv": ["serve", "--config", str(config)],
                                     "config_abspath": str(config)})
    _restart_spies(monkeypatch)
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: os.path.realpath(exe))
    err = io.StringIO()
    assert lc.restart("127.0.0.1", 8080, err=err) == 0
    assert err.getvalue() == "" and signs == [False]
    assert not lc.procname.cluster_keys_in_bundle()


def test_a_copy_of_the_app_s_own_executable_leaves_it_and_its_lib_link(monkeypatch,
                                                                       tmp_path):
    """Run from the app, the stub to copy is the app's executable: no copy
    onto itself, no stamp beside it, and its lib link, which reaches the
    source interpreter's lib, stays."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    exe, py, signs = _standalone_bundle(monkeypatch, tmp_path)
    lib = exe.parent.parent / "lib"
    app = lc.procname._app_dir()
    stamps = {p.name: p.read_bytes() for p in app.glob("gmlx.app.*")}
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: os.path.realpath(exe))
    lc.procname._link_runtime_lib(exe, os.path.realpath(exe))
    assert os.readlink(lib) == str(py.parent.parent / "lib")
    assert lc.procname._copy_stub(exe) is False
    assert lc.procname._copy_stub(exe, stamp=app / "gmlx.app.src",
                                  mark=app / "gmlx.app.unsigned") is False
    assert sorted(os.listdir(exe.parent)) == ["gmlx"]
    assert os.readlink(lib) == str(py.parent.parent / "lib")
    assert stamps == {p.name: p.read_bytes() for p in app.glob("gmlx.app.*")}


def test_a_sign_cut_short_after_a_copy_signs_at_the_next_launch(monkeypatch, tmp_path):
    """The executable is copied again under a signed stamp that still
    matches, and the sign is cut short: the next launch signs, and the raw
    copy is never taken for the signed one."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    exe, py, signs = _standalone_bundle(monkeypatch, tmp_path)
    exe.unlink()

    def cut(exe, script, info=None, own=True):
        raise KeyboardInterrupt
    monkeypatch.setattr(lc.procname, "_sign_in_stage", cut)
    with pytest.raises(KeyboardInterrupt):
        lc.procname.menubar_bundle()
    assert not exe.exists()
    def restore_sign(exe, script, info=None, own=True):
        signs.append(own)
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_bytes(py.read_bytes())
        return None

    monkeypatch.setattr(lc.procname, "_sign_in_stage", restore_sign)
    assert lc.procname.menubar_bundle() == str(exe)
    assert signs == [False, False]
    assert lc.procname.bundle_sign_failure() is None
    assert lc.procname.menubar_bundle() == str(exe) and signs == [False, False]


def test_a_failed_copy_from_another_python_leaves_an_earlier_signature(monkeypatch,
                                                                       tmp_path):
    """A bundle an earlier gmlx signed without a stamp, then a launch from
    another python whose copy fails: the bundle is as it was, and the
    first python takes its signature without signing again."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    real_sign = lc.procname._sign_in_stage
    exe, py, signs = _standalone_bundle(monkeypatch, tmp_path)
    app = lc.procname._app_dir()
    (app / "gmlx.app.signed").unlink()          # as an earlier gmlx left it
    other = tmp_path / "other" / "bin" / "python3.12"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"stub other")
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(other))
    monkeypatch.setattr(lc.procname, "_sign_in_stage", real_sign)
    copyfile = lc.procname.shutil.copyfile

    def full(src, dst):
        if os.path.basename(dst) == "gmlx":
            raise OSError(28, "No space left on device")
        return copyfile(src, dst)
    monkeypatch.setattr(lc.procname.shutil, "copyfile", full)
    assert lc.procname.menubar_bundle() is None
    assert not (app / "gmlx.app.unsigned").exists()
    monkeypatch.setattr(lc.procname.shutil, "copyfile", copyfile)
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(py))
    monkeypatch.setattr(lc.procname, "_verifies", lambda exe: True)
    assert lc.procname.menubar_bundle() == str(exe)
    assert signs == [False] and exe.read_bytes() == b"stub v1"
    assert lc.procname.bundle_sign_failure() is None


def test_an_interrupt_mid_swap_keeps_the_sign_mark(monkeypatch, tmp_path):
    """An interrupt during the staged swap leaves the empty unsigned mark,
    so the next launch rebuilds and signs instead of trusting mixed files."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    real_sign = lc.procname._sign_in_stage
    exe, _py, _signs = _standalone_bundle(monkeypatch, tmp_path)
    app = lc.procname._app_dir()
    other = tmp_path / "other" / "bin" / "python3.12"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"stub other")
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(other))
    monkeypatch.setattr(lc.procname, "_sign_in_stage", real_sign)
    monkeypatch.setattr(lc.procname, "_sign_bundle", lambda *a, **kw: None)
    monkeypatch.setattr(lc.procname, "_runs_error", lambda exe: None)
    replace = os.replace

    def mid_swap(src, dst):
        replace(src, dst)
        if str(dst).endswith("Info.plist"):
            raise KeyboardInterrupt
    monkeypatch.setattr(os, "replace", mid_swap)
    with pytest.raises(KeyboardInterrupt):
        real_sign(exe, None, lc.procname._INFO_PLIST, own=False)
    assert (app / "gmlx.app.unsigned").read_text() == ""
    assert not (app / "gmlx.app.signed").exists()
    monkeypatch.setattr(os, "replace", replace)
    # Failing to re-sign twice (even with retry=True) must never resurrect
    # the half-swapped bundle.
    monkeypatch.setattr(lc.procname, "_sign_in_stage", lambda *a, **kw: "sign failed")
    monkeypatch.setattr(lc.procname, "_runs", lambda *a, **kw: True)
    assert lc.procname.menubar_bundle(retry=True) is None
    assert lc.procname.menubar_bundle(retry=True) is None
    monkeypatch.setattr(lc.procname, "_sign_in_stage", real_sign)
    assert lc.procname.menubar_bundle(retry=True) == str(exe)
    assert exe.read_bytes() == b"stub other"
    assert lc.procname.bundle_sign_failure() is None


def test_an_info_plist_that_is_not_utf8_reads_as_one_without_the_keys(monkeypatch, tmp_path):
    """A hand-converted Info.plist in another encoding has no cluster keys
    to gmlx, so a menu bar Restart's keys check and a later build run on
    rather than raise; the build writes the plist again."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    exe, py, signs = _standalone_bundle(monkeypatch, tmp_path)
    plist = exe.parent.parent / "Info.plist"
    plist.write_bytes(plist.read_text().encode("utf-16"))
    assert lc.procname.cluster_keys_in_bundle() is False
    monkeypatch.setattr(lc, "_APP_KEYS_MISSING_SAID", False)
    assert lc.say_app_keys_missing(True, out=io.StringIO(), host="127.0.0.1", port=8080)
    assert lc.procname.menubar_bundle() == str(exe)
    assert plist.read_text().startswith("<?xml")


@pytest.mark.parametrize("logged", [True, False])
def test_the_keys_line_a_server_logged_at_its_start_is_given_once(monkeypatch, logged):
    """What the server logged at its start about the gmlx app's missing
    keys is given to the menu bar once per process, and a log with no
    such line, as on a Mac with no peer, gives nothing."""
    monkeypatch.setattr(lc.sys, "platform", "darwin")
    monkeypatch.setattr(lc, "_APP_KEYS_MISSING_SAID", False)
    monkeypatch.setattr(lc.procname, "menubar_bundle_exists", lambda: True)
    monkeypatch.setattr(lc.procname, "cluster_keys_in_bundle", lambda: False)
    note = lc.app_keys_missing("0.0.0.0", 8123, "so macOS may not name gmlx")
    lines = ["[server] loading config gmlx.yaml\n"]
    if logged:
        lines.append(f"WARNING:gmlx.serve.patches.cluster:cluster: {note}\n")
    lc.log_path("0.0.0.0", 8123).write_text("".join(lines))
    assert lc.app_keys_noted("0.0.0.0", 8123) == (note if logged else None)
    assert lc.app_keys_noted("0.0.0.0", 8123) is None
    assert lc._APP_KEYS_MISSING_SAID is logged


# start_background: happy path bakes host/port + writes a `running` runfile
def test_start_background_happy_path(monkeypatch):
    captured = {}

    def fake_popen(argv, **kw):
        captured["argv"] = argv
        captured["kw"] = kw
        return _FakeProc(pid=4242)

    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    monkeypatch.setattr(lc.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(lc, "_ready", lambda h, p, k=None, expect_pid=None: True)

    rc = lc.start_background(["/abs/m.gguf", "--config", "/abs/c.yaml"],
                             host="127.0.0.1", port=8080,
                             config_abspath="/abs/c.yaml")
    assert rc == 0
    argv = captured["argv"]
    assert argv[0] == os.path.abspath(sys.executable)
    # the child serves in the foreground (it is itself the detached process)
    assert argv[-5:] == ["--host", "127.0.0.1", "--port", "8080", "--foreground"]
    assert captured["kw"]["start_new_session"] is True
    run = lc.read_run("127.0.0.1", 8080)
    assert run["status"] == "running"
    assert run["pid"] == 4242 and run["pgid"] == 4242
    assert run["config_abspath"] == "/abs/c.yaml"
    assert run["managed_by"] == "detach"
    assert run["api_key_set"] is False


def test_a_start_repeats_the_services_a_missing_extra_turned_off(monkeypatch, tmp_path,
                                                                  capsys):
    log = tmp_path / "server.log"

    def fake_popen(argv, **kw):
        log.write_text("[server] loading\n"
                       "[server] server.stt is off: its optional stt extra is not "
                       "installed. To add it: pip install 'gmlx[stt]'\n")
        return _FakeProc(pid=4242)

    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    monkeypatch.setattr(lc.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(lc, "_ready", lambda h, p, k=None, expect_pid=None: True)
    monkeypatch.setattr(lc, "_served_model_count", lambda *a: None)
    assert lc.start_background(["--config", "/abs/c.yaml"], host="127.0.0.1",
                               port=8080, log=str(log)) == 0
    assert ("  note: server.stt is off: its optional stt extra is not installed. "
            "To add it: pip install 'gmlx[stt]'\n") in capsys.readouterr().err


# start_background: a child that dies before readiness fails fast and clears the runfile
def test_start_background_child_death_fail_fast(monkeypatch):
    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    monkeypatch.setattr(lc.subprocess, "Popen",
                        lambda argv, **kw: _FakeProc(pid=4242, poll_value=1))
    # never reached, but prove readiness isn't what returns 0 here
    monkeypatch.setattr(lc, "_ready", lambda h, p, k=None, expect_pid=None: True)
    rc = lc.start_background(["--config", "/abs/c.yaml"], host="127.0.0.1", port=8080)
    assert rc == 1
    assert lc.read_run("127.0.0.1", 8080) is None       # stale runfile cleared


def test_start_background_port_in_use_names_the_port(monkeypatch, capsys):
    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    monkeypatch.setattr(lc.subprocess, "Popen",
                        lambda argv, **kw: _FakeProc(pid=4242, poll_value=1))
    monkeypatch.setattr(lc, "_ready", lambda h, p, k=None, expect_pid=None: True)
    monkeypatch.setattr(lc, "_log_tail", lambda log, n:
                        "ERROR: [Errno 48] error while attempting to bind on "
                        "address ('127.0.0.1', 9005): address already in use\n")
    rc = lc.start_background(["--config", "/abs/c.yaml"], host="127.0.0.1", port=9005)
    assert rc == 1
    err = capsys.readouterr().err
    assert "port 9005 on 127.0.0.1 is already in use" in err
    assert "gmlx serve --port <N>" in err
    assert "Errno 48" not in err                        # headline replaces raw tail
    assert lc.read_run("127.0.0.1", 9005) is None


@pytest.mark.parametrize("tail, want", [
    ("error: --config: no such file: gmlx.yaml\n",
     "error: server exited (code 2) before it was ready\n"
     "error: --config: no such file: gmlx.yaml\n"),
    ("bind on address ('127.0.0.1', 8080): address already in use\n",
     "error: port 8080 on 127.0.0.1 is already in use - another process is "
     "listening there\n"),
])
def test_a_start_writes_why_it_failed_to_the_stream_it_is_given(
        monkeypatch, capsys, tail, want):
    """The menu bar starts a server from a worker thread, and redirecting
    standard error there would take the other threads' lines too."""
    import io

    monkeypatch.setattr(lc.procname, "named_python", lambda: "/py")
    monkeypatch.setattr(lc.subprocess, "Popen",
                        lambda argv, **kw: _FakeProc(pid=4242, poll_value=2))
    monkeypatch.setattr(lc, "_log_tail", lambda log, n: tail)
    err = io.StringIO()
    assert lc.launch_detached(["/py", "-m", "gmlx", "serve"], host="127.0.0.1",
                              port=8080, err=err) == 1
    assert err.getvalue().startswith(want)
    assert capsys.readouterr().err == ""


def test_start_background_refuses_when_already_up(monkeypatch):
    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    lc.write_run("127.0.0.1", 8080, {"pid": 7, "pgid": 7, "host": "127.0.0.1",
                                     "port": 8080, "managed_by": "detach"})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    called = {"popen": False}
    monkeypatch.setattr(lc.subprocess, "Popen",
                        lambda *a, **k: called.__setitem__("popen", True))
    rc = lc.start_background(["--config", "/abs/c.yaml"], host="127.0.0.1", port=8080)
    assert rc == 1
    assert called["popen"] is False                     # never spawned a second one


def test_spawn_refuses_live_but_unhealthy_server(monkeypatch):
    # The guard refuses on identity alone - a live, ours, correct-port server that
    # is still preloading (unhealthy) holds the bind. (Health no longer gates: a
    # second serve must not double-spawn during the first's model load.)
    lc.write_run("127.0.0.1", 8080, {"pid": 7, "pgid": 7, "host": "127.0.0.1",
                                     "port": 8080, "managed_by": "detach"})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    monkeypatch.setattr(lc, "_health_ok", lambda h, p, timeout=1.5: False)
    monkeypatch.setattr(lc.subprocess, "Popen",
                        lambda *a, **k: pytest.fail("must not spawn over a live server"))
    assert lc._spawn_detached(["--config", "/abs/c.yaml"],
                              host="127.0.0.1", port=8080) is None


def test_spawn_records_the_config_as_an_absolute_path(monkeypatch, tmp_path):
    # A relative path in the runfile would name another file when a later
    # command reads it from another folder.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    monkeypatch.setattr(lc.subprocess, "Popen", lambda argv, **kw: _FakeProc(pid=4243))
    lc._spawn_detached(["--config", "gmlx.yaml"], host="127.0.0.1", port=8080,
                       config_abspath="gmlx.yaml")
    assert lc.read_run("127.0.0.1", 8080)["config_abspath"] == str(tmp_path / "gmlx.yaml")


def test_spawn_records_the_file_a_config_link_names(monkeypatch, tmp_path):
    """Launch reads the recorded config without following a link, so a
    dotfiles link must not hide the server's key from it."""
    import gmlx.commands.launch as launch
    work, dots = tmp_path / "work", tmp_path / "dots"
    work.mkdir()
    dots.mkdir()
    (dots / "gmlx.yaml").write_text("server:\n  api_key: k1\n")
    (work / "gmlx.yaml").symlink_to(dots / "gmlx.yaml")
    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    seen = {}
    monkeypatch.setattr(lc.subprocess, "Popen",
                        lambda argv, **kw: seen.update(kw) or _FakeProc(pid=os.getpid()))
    lc._spawn_detached(["--config", str(work / "gmlx.yaml")], host="127.0.0.1",
                       port=8080, config_abspath=str(work / "gmlx.yaml"))
    assert lc.read_run("127.0.0.1", 8080)["config_abspath"] == str(dots / "gmlx.yaml")
    assert seen["cwd"] == str(work)                 # the folder the user named
    assert launch._runfile_key("127.0.0.1", 8080) == "k1"


def test_a_retargeted_config_link_still_reloads_the_server(monkeypatch, tmp_path):
    """The server reads its config again through the link it started with,
    so gmlx init, sync-models and pull reach it through the file the link
    names now, and Edit config opens that file."""
    import gmlx.commands.launch as launch
    import gmlx.commands.menubar as mb
    dots = tmp_path / "dots"
    dots.mkdir()
    (dots / "a.yaml").write_text("server:\n  api_key: k1\n")
    (dots / "b.yaml").write_text("server:\n  api_key: k2\n")
    link = tmp_path / "gmlx.yaml"
    link.symlink_to(dots / "a.yaml")
    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    monkeypatch.setattr(lc.subprocess, "Popen", lambda argv, **kw: _FakeProc(pid=os.getpid()))
    lc._spawn_detached(["serve", "--config", str(link)], host="127.0.0.1", port=8080,
                       config_abspath=str(dots / "a.yaml"))
    run = lc.read_run("127.0.0.1", 8080)
    assert run["config_given"] == str(link)
    link.unlink()
    link.symlink_to(dots / "b.yaml")
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    sent = []
    monkeypatch.setattr(lc.os, "kill", lambda pid, sig: sent.append(pid))
    assert lc.reload_config(str(link)) == [("127.0.0.1", 8080, os.getpid())]
    assert lc.reload_config(str(dots / "b.yaml")) == [("127.0.0.1", 8080, os.getpid())]
    assert lc.reload_config(str(dots / "a.yaml")) == []
    assert mb.build_menu_model({"url": "http://127.0.0.1:8080", "reachable": False,
                                "auth_required": False, "resident": [], "error": None},
                               run)["config_path"] == str(
        dots / "b.yaml")
    assert "gmlx pull --config " + str(dots / "b.yaml") in launch.no_models_message(
        "http://127.0.0.1:8080")
    # The server runs with the key of the file it started with.
    assert launch._runfile_key("127.0.0.1", 8080) == "k1"


def test_a_login_start_after_a_retarget_records_the_file_the_server_reads(
        monkeypatch, tmp_path):
    """The menu bar's login start replays the recorded argv, which names the
    config link, and passes the real path of the earlier start. The runfile
    names the file that the link leads to now, which the server reads, and
    the server runs in the link's folder, as at the first start."""
    import gmlx.commands.launch as launch
    import gmlx.commands.menubar as mb
    work, dots = tmp_path / "work", tmp_path / "dots"
    work.mkdir()
    dots.mkdir()
    (dots / "a.yaml").write_text("server:\n  api_key: key-A\n")
    (dots / "b.yaml").write_text("server:\n  api_key: key-B\n")
    link = work / "gmlx.yaml"
    link.symlink_to(dots / "a.yaml")
    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    folders = []
    monkeypatch.setattr(lc.subprocess, "Popen", lambda argv, **kw: folders.append(
        kw["cwd"]) or _FakeProc(pid=os.getpid()))
    monkeypatch.setattr(lc, "_ready", lambda *a, **k: True)
    monkeypatch.setattr(lc, "_served_model_count", lambda *a, **k: 1)
    monkeypatch.setattr(lc, "_warn_missing_models", lambda *a, **k: None)
    argv = ["/py", "-m", "gmlx", "serve", "--config", str(link), "--host", "127.0.0.1",
            "--port", "8080", "--foreground"]
    assert lc.launch_detached(argv, host="127.0.0.1", port=8080, config_abspath=str(link),
                              api_key_set=True, cwd=str(tmp_path)) == 0
    run = lc.read_run("127.0.0.1", 8080)
    record = {"argv": run["argv"], "host": "127.0.0.1", "port": 8080,
              "config_abspath": run["config_abspath"], "api_key_set": True,
              "cwd": run["cwd"]}
    assert record["config_abspath"] == str(dots / "a.yaml")
    link.unlink()
    link.symlink_to(dots / "b.yaml")
    lc._remove_run("127.0.0.1", 8080)
    assert mb.start_from_record(record, None, "S") == 0
    run = lc.read_run("127.0.0.1", 8080)
    assert run["config_abspath"] == str(dots / "b.yaml")
    assert folders == [str(work), str(work)]
    assert launch._runfile_key("127.0.0.1", 8080) == "key-B"
    assert mb._key_from_config(run) == "key-B"


def test_a_login_start_after_a_retarget_compares_the_models_of_the_file_it_reads(
        monkeypatch, tmp_path, capsys):
    """The notes after a ready start compare the served models with the file
    the server reads, not with the file of the earlier start that the login
    start record names."""
    import gmlx.commands.menubar as mb
    work, dots = tmp_path / "work", tmp_path / "dots"
    work.mkdir()
    dots.mkdir()
    (dots / "a.yaml").write_text("models:\n  m1: {path: /x/m1.gguf}\n"
                                 "  m2: {path: /x/m2.gguf}\n")
    (dots / "b.yaml").write_text("models:\n  m9: {path: /x/m9.gguf}\n")
    link = work / "gmlx.yaml"
    link.symlink_to(dots / "b.yaml")
    served = ["m9"]
    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    monkeypatch.setattr(lc.subprocess, "Popen", lambda argv, **kw: _FakeProc(pid=os.getpid()))
    monkeypatch.setattr(lc, "_ready", lambda *a, **k: True)
    monkeypatch.setattr(lc, "_served_model_count", lambda *a, **k: len(served))
    monkeypatch.setattr(lc, "get_json", lambda url, **k: {"data": [{"id": i} for i in served]})
    record = {"argv": ["/py", "-m", "gmlx", "serve", "--config", str(link), "--host",
                       "127.0.0.1", "--port", "8080", "--foreground"],
              "host": "127.0.0.1", "port": 8080, "config_abspath": str(dots / "a.yaml"),
              "api_key_set": False, "cwd": str(work)}
    assert mb.start_from_record(record, None, "S") == 0
    out, err = capsys.readouterr()
    assert "configured model" not in out + err
    # The file of the earlier start is gone, and the file the server reads
    # lists no model, so gmlx pull adds one to that file.
    (dots / "a.yaml").unlink()
    (dots / "b.yaml").write_text("models: {}\n")
    served.clear()
    lc._remove_run("127.0.0.1", 8080)
    assert mb.start_from_record(record, None, "S") == 0
    out, err = capsys.readouterr()
    assert f"add a model: gmlx pull --config {dots / 'b.yaml'}" in out
    assert "is gone" not in out + err


def test_a_background_start_keeps_the_config_file_the_server_records(
        monkeypatch, tmp_path, capsys):
    """A login start that an older gmlx recorded with no config reads the
    default config. The server records that file before it answers, and the
    start marks that runfile as running, so the record stays and the notes
    name that config."""
    import gmlx.commands.menubar as mb
    conf = tmp_path / "home" / ".config" / "gmlx" / "gmlx.yaml"
    conf.parent.mkdir(parents=True)
    conf.write_text("models: {}\n")
    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    monkeypatch.setattr(lc.subprocess, "Popen", lambda argv, **kw: _FakeProc(pid=os.getpid()))

    def ready(host, port, *a, **k):
        lc.stamp_run(host, port, config_given=str(conf),
                     config_real=os.path.realpath(conf), bare=True)
        return True
    monkeypatch.setattr(lc, "_ready", ready)
    monkeypatch.setattr(lc, "_served_model_count", lambda *a, **k: 0)
    record = {"argv": ["/py", "-m", "gmlx", "serve", "--host", "127.0.0.1", "--port",
                       "8080", "--foreground"],
              "host": "127.0.0.1", "port": 8080, "config_abspath": None,
              "api_key_set": False, "cwd": str(tmp_path)}
    assert mb.start_from_record(record, None, "S") == 0
    run = lc.read_run("127.0.0.1", 8080)
    assert run["status"] == "running"
    assert run["config_abspath"] == os.path.realpath(conf)
    out = capsys.readouterr().out
    assert "add a model: gmlx pull\n" in out


def test_after_a_reload_through_a_retargeted_link_launch_reads_its_profiles(
        monkeypatch, tmp_path):
    """A reload reads the file that the config link leads to now, and the
    server records that file. Launch then reads the profiles the server
    runs, while the key stays the one of the file the server started with."""
    import gmlx.commands.launch as launch
    import gmlx.serve.server as srv
    from gmlx.config import ConfigError
    dots = tmp_path / "dots"
    dots.mkdir()
    (dots / "a.yaml").write_text("server:\n  api_key: key-A\n"
                                 "profiles:\n  fast: {sampling: {temperature: 0.2}}\n")
    (dots / "b.yaml").write_text("server:\n  api_key: key-B\n"
                                 "profiles:\n  fast: {load: {max_kv_size: 4096}}\n")
    link = tmp_path / "gmlx.yaml"
    link.symlink_to(dots / "a.yaml")
    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    monkeypatch.setattr(lc.subprocess, "Popen", lambda argv, **kw: _FakeProc(pid=os.getpid()))
    lc._spawn_detached(["serve", "--config", str(link)], host="127.0.0.1", port=8080,
                       config_abspath=str(link))
    assert launch._profile_keeps_window(launch._served_config("127.0.0.1", 8080), "m1@fast")
    link.unlink()
    link.symlink_to(dots / "b.yaml")
    # Until the server reads its config again, it runs the profiles of a.yaml.
    assert launch._served_config("127.0.0.1", 8080)[0] == str(dots / "a.yaml")
    reload = srv._recording_reload(lambda: {"models": 0}, "127.0.0.1", 8080, str(link))
    assert reload() == {"models": 0}
    served = launch._served_config("127.0.0.1", 8080)
    assert served is not None and served[0] == str(dots / "b.yaml")
    assert not launch._profile_keeps_window(served, "m1@fast")
    assert launch._runfile_key("127.0.0.1", 8080) == "key-A"

    def broken():
        raise ConfigError("broken")

    link.unlink()
    link.symlink_to(dots / "a.yaml")
    with pytest.raises(ConfigError):
        srv._recording_reload(broken, "127.0.0.1", 8080, str(link))()
    assert launch._served_config("127.0.0.1", 8080)[0] == str(dots / "b.yaml")
    # A reload of a server with another --config on this port records nothing.
    srv._recording_reload(lambda: {}, "127.0.0.1", 8080, str(dots / "a.yaml"))()
    assert launch._served_config("127.0.0.1", 8080)[0] == str(dots / "b.yaml")


def test_a_server_runs_in_its_config_folder_never_the_launch_folder(monkeypatch, tmp_path):
    """The launch folder may be a share a container client writes, so a
    relative path in the config must not resolve there."""
    share, conf, home = tmp_path / "proj", tmp_path / "conf", tmp_path / "home"
    for d in (share, conf, home):
        d.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(share)
    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    seen = []
    monkeypatch.setattr(lc.subprocess, "Popen",
                        lambda argv, **kw: seen.append(kw["cwd"]) or _FakeProc(pid=4245))
    config = str(conf / "gmlx.yaml")
    for port, kw, want in ((18081, {"config_abspath": config}, conf),
                           (18082, {"config_abspath": config, "cwd": str(share)}, conf),
                           (18083, {"cwd": str(share)}, share),    # no config
                           (18084, {}, home)):
        lc._spawn_detached(["serve"], host="127.0.0.1", port=port, **kw)
        assert seen[-1] == str(want)
        assert lc.read_run("127.0.0.1", port)["cwd"] == str(want)


def test_restart_replays_the_recorded_folder(monkeypatch):
    lc.write_run("127.0.0.1", 8080, {"pid": 555, "pgid": 555, "host": "127.0.0.1",
                                     "port": 8080, "managed_by": "detach",
                                     "argv": ["serve", "--models-dir", "/abs/models"],
                                     "cwd": "/abs/models"})
    monkeypatch.setattr(lc, "menubar_alive", lambda: False)
    monkeypatch.setattr(lc, "stop", lambda h, p, **kw: 0)
    got = {}
    monkeypatch.setattr(lc, "launch_detached", lambda *a, **kw: got.update(kw) or 0)
    assert lc.restart("127.0.0.1", 8080) == 0
    assert got["cwd"] == "/abs/models"


def _old_run(argv, **kw):
    lc.write_run("127.0.0.1", 8080, {"pid": 555, "pgid": 555, "host": "127.0.0.1",
                                     "port": 8080, "managed_by": "detach",
                                     "argv": ["/py", "-m", "gmlx", "serve", *argv,
                                              "--foreground"], **kw})


def _restart_spies(monkeypatch):
    calls = {"stop": 0, "start": []}
    monkeypatch.setattr(lc, "menubar_alive", lambda: False)
    monkeypatch.setattr(lc, "stop", lambda h, p, **kw: calls.__setitem__(
        "stop", calls["stop"] + 1) or 0)
    monkeypatch.setattr(lc, "launch_detached",
                        lambda argv, **kw: calls["start"].append((argv, kw)) or 0)
    return calls


def test_restart_resolves_an_old_relative_config_in_the_server_folder(
        monkeypatch, tmp_path):
    (tmp_path / "gmlx.yaml").write_text("models: {}\n")
    _old_run(["--config", "gmlx.yaml"], config_abspath="gmlx.yaml")
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    monkeypatch.setattr(lc, "process_cwd", lambda pid: str(tmp_path))
    calls = _restart_spies(monkeypatch)
    assert lc.restart("127.0.0.1", 8080) == 0
    want = str(tmp_path / "gmlx.yaml")
    (argv, kw), = calls["start"]
    assert calls["stop"] == 1
    assert argv == ["/py", "-m", "gmlx", "serve", "--config", want, "--foreground"]
    assert kw["config_abspath"] == want


@pytest.mark.parametrize("alive, folder, want", [
    (True, "/no/such/folder",
     "error: /no/such/folder/gmlx.yaml, the config this server started with, is gone, "
     "so the server keeps running. Put the file back, run gmlx stop, then run gmlx "
     "serve --config /no/such/folder/gmlx.yaml --port 8080. If you moved the file to "
     "~/.config/gmlx/gmlx.yaml, run gmlx stop, then run gmlx serve --port 8080.\n"),
    (True, None,
     "error: this server started with --config gmlx.yaml from a folder gmlx cannot "
     "find, so it keeps running. Run gmlx stop, then run gmlx serve --config "
     "<folder>/gmlx.yaml --port 8080, where <folder> is the folder that holds "
     "gmlx.yaml.\n"),
    (False, None,
     "error: this server is not running, and an older gmlx recorded its config as "
     "gmlx.yaml without its folder. Start it with gmlx serve --config "
     "<folder>/gmlx.yaml --port 8080, where <folder> is the folder that holds "
     "gmlx.yaml.\n"),
])
def test_restart_keeps_a_server_whose_old_config_it_cannot_find(
        monkeypatch, capsys, alive, folder, want):
    _old_run(["--config", "gmlx.yaml"], config_abspath="gmlx.yaml")
    monkeypatch.setattr(lc, "identity_ok", lambda run: alive)
    monkeypatch.setattr(lc, "process_cwd", lambda pid: folder)
    calls = _restart_spies(monkeypatch)
    assert lc.restart("127.0.0.1", 8080) == 1
    assert calls == {"stop": 0, "start": []}
    assert capsys.readouterr().err == want


def test_a_gone_config_leads_with_the_move_when_the_user_config_exists(
        monkeypatch, capsys, tmp_path):
    """The menu bar's notification shows only the first 240 characters."""
    moved = tmp_path / "home" / ".config" / "gmlx" / "gmlx.yaml"
    moved.parent.mkdir(parents=True)
    moved.write_text("models: {}\n")
    _old_run(["--config", "gmlx.yaml"], config_abspath="gmlx.yaml")
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    monkeypatch.setattr(lc, "process_cwd", lambda pid: "/no/such/folder")
    _restart_spies(monkeypatch)
    assert lc.restart("127.0.0.1", 8080) == 1
    assert capsys.readouterr().err == (
        "error: /no/such/folder/gmlx.yaml, the config this server started with, is "
        "gone, so the server keeps running. If you moved the file to "
        "~/.config/gmlx/gmlx.yaml, run gmlx stop, then run gmlx serve --port 8080. "
        "Otherwise, put the file back, run gmlx stop, then run gmlx serve --config "
        "/no/such/folder/gmlx.yaml --port 8080.\n")


def test_an_old_relative_config_resolves_in_the_server_folder_for_pull(
        monkeypatch, tmp_path):
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    monkeypatch.setattr(lc, "process_cwd", lambda pid: str(tmp_path))
    run = {"pid": 555, "config_abspath": "gmlx.yaml"}
    want = str(tmp_path / "gmlx.yaml")
    assert lc.run_config_path(run) == want
    assert lc.pull_config_flag(lc.run_config_path(run)) == f" --config {want}"
    assert lc.run_config_path({**run, "cwd": "/srv"}) == "/srv/gmlx.yaml"
    assert lc.run_config_path({"config_abspath": "/abs/c.yaml"}) == "/abs/c.yaml"
    assert lc.run_config_path({}) is None
    monkeypatch.setattr(lc, "process_cwd", lambda pid: None)
    assert lc.run_config_path(run) == "gmlx.yaml"


def test_zero_models_hint_points_at_the_log_when_configured_models_were_skipped(
        tmp_path):
    conf = tmp_path / "gmlx.yaml"
    conf.write_text("models:\n  a: {path: /no/a.gguf}\n  b: {path: /no/b.gguf}\n")
    assert lc._zero_models_hint(str(conf)) == (
        "0 of 2 configured models loaded - see `gmlx logs` for what was skipped")
    conf.write_text("models: {}\n")
    assert lc._zero_models_hint(str(conf)) == (
        f"add a model: gmlx pull --config {conf}")


def test_restart_keeps_a_server_whose_config_does_not_load(monkeypatch, capsys,
                                                           tmp_path):
    conf = tmp_path / "gmlx.yaml"
    conf.write_text("container:\n  enabled: true\n")
    _old_run(["--config", str(conf)], config_abspath=str(conf))
    calls = _restart_spies(monkeypatch)
    assert lc.restart("127.0.0.1", 8080) == 1
    assert calls == {"stop": 0, "start": []}
    assert capsys.readouterr().err == (
        f"error: {conf} does not load, so the server keeps running. Fix the file, "
        "then run gmlx restart.\nconfig (top level): unknown key container. Did you "
        "mean launch: container:?\n")


def test_restart_keeps_an_old_server_that_had_no_config(monkeypatch, capsys, tmp_path):
    _old_run([])
    calls = _restart_spies(monkeypatch)
    assert lc.restart("127.0.0.1", 8080) == 1
    assert calls == {"stop": 0, "start": []}
    assert "gmlx serve now needs one, so it keeps running" in capsys.readouterr().err

    conf = tmp_path / "home" / ".config" / "gmlx" / "gmlx.yaml"
    conf.parent.mkdir(parents=True)
    conf.write_text("container:\n  enabled: true\n")
    assert lc.restart("127.0.0.1", 8080) == 1
    assert calls == {"stop": 0, "start": []}
    assert capsys.readouterr().err.startswith(
        "error: ~/.config/gmlx/gmlx.yaml does not load, so the server keeps running.")

    conf.write_text("models: {}\n")
    assert lc.restart("127.0.0.1", 8080) == 0
    assert calls["stop"] == 1
    (argv, kw), = calls["start"]
    assert argv == ["/py", "-m", "gmlx", "serve", "--config", str(conf), "--foreground"]
    assert kw["config_abspath"] == str(conf)


@pytest.mark.parametrize("flag", [None, "--mmproj", "--draft-gguf", "--adapter"])
def test_restart_keeps_a_server_whose_model_file_is_gone(monkeypatch, capsys, tmp_path,
                                                         flag):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    args = ["/gone/m.gguf"] if flag is None else [str(model), flag, "/gone/x.gguf"]
    _old_run(args)
    calls = _restart_spies(monkeypatch)
    assert lc.restart("127.0.0.1", 8080) == 1
    assert calls == {"stop": 0, "start": []}
    what = "model" if flag is None else f"{flag} file"
    gone = "/gone/m.gguf" if flag is None else "/gone/x.gguf"
    assert capsys.readouterr().err == (
        f"error: {gone}, the {what} this server started with, is gone, so the server "
        "keeps running. Put the file back, then run gmlx restart.\n")


def test_restart_reads_an_adapter_strength_as_no_part_of_the_path(tmp_path):
    model = tmp_path / "m.gguf"
    lora = tmp_path / "a.gguf"
    model.write_bytes(b"GGUF")
    lora.write_bytes(b"GGUF")
    assert lc._missing_start_file([str(model), "--adapter", f"{lora}:0.5"]) is None
    assert lc._missing_start_file([str(model), "--adapter", "/gone/a.gguf:0.5"]) \
        == "/gone/a.gguf, the --adapter file this server started with, is gone"


def test_restart_sends_its_errors_to_the_err_stream(monkeypatch, capsys, tmp_path):
    import io
    model = tmp_path / "m.gguf"
    model.write_bytes(b"GGUF")
    _old_run([str(model)])
    calls = _restart_spies(monkeypatch)
    stops = []
    monkeypatch.setattr(lc, "stop", lambda h, p, **kw: stops.append(kw["err"]) or 0)
    err = io.StringIO()
    assert lc.restart("127.0.0.1", 8080, err=err) == 0
    assert stops == [err] and calls["start"][0][1]["err"] is err
    _old_run(["/gone/m.gguf"])
    assert lc.restart("127.0.0.1", 8080, err=err) == 1
    assert "so the server keeps running" in err.getvalue()
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("args", [["--models-dir", "/abs/models"], ["m.gguf"]])
def test_restart_adds_no_config_to_a_start_that_names_its_models(monkeypatch, tmp_path,
                                                                 args):
    if args == ["m.gguf"]:
        (tmp_path / "m.gguf").write_bytes(b"GGUF")
        args = [str(tmp_path / "m.gguf")]
    conf = tmp_path / "home" / ".config" / "gmlx" / "gmlx.yaml"
    conf.parent.mkdir(parents=True)
    conf.write_text("container:\n  enabled: true\n")
    _old_run(args)
    calls = _restart_spies(monkeypatch)
    assert lc.restart("127.0.0.1", 8080) == 0
    (argv, kw), = calls["start"]
    assert argv == ["/py", "-m", "gmlx", "serve", *args, "--foreground"]
    assert kw["config_abspath"] is None


def test_process_cwd_reads_the_folder_of_a_process(tmp_path):
    proc = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                            cwd=tmp_path, stdin=subprocess.PIPE)
    try:
        assert lc.process_cwd(proc.pid) == os.path.realpath(tmp_path)
    finally:
        proc.communicate(b"")
    assert lc.process_cwd(None) is None


def test_spawn_detached_serializes_and_refuses_second(monkeypatch):
    # Two sequential spawns on the same bind: the first writes the runfile inside
    # the lock; the second reads it and refuses (the serialized check->write that a
    # concurrent race would otherwise interleave). identity_ok is True only once a
    # runfile exists (read_run is None on the first call, so the guard is skipped).
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    spawns = []
    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    monkeypatch.setattr(lc.subprocess, "Popen",
                        lambda *a, **k: spawns.append(1) or _FakeProc(pid=4242))
    first = lc._spawn_detached(["--config", "/abs/c.yaml"], host="127.0.0.1", port=8080)
    assert first is not None and len(spawns) == 1
    assert lc.read_run("127.0.0.1", 8080)["pid"] == 4242
    second = lc._spawn_detached(["--config", "/abs/c.yaml"], host="127.0.0.1", port=8080)
    assert second is None and len(spawns) == 1          # second refused, no 2nd spawn


# menu-bar companion: GUI gate, dedup'd detached spawn, identity check
def test_gui_session_available(monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "darwin")
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.delenv("SSH_TTY", raising=False)
    assert lc.gui_session_available() is True
    monkeypatch.setenv("SSH_CONNECTION", "1.2.3.4 5 6.7.8.9 22")
    assert lc.gui_session_available() is False           # no Aqua session over SSH


def test_gui_session_unavailable_off_macos(monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    assert lc.gui_session_available() is False


def test_start_menubar_spawns_foreground_child(monkeypatch):
    captured = {}

    def fake_popen(argv, **kw):
        captured["argv"] = argv
        captured["kw"] = kw
        return _FakeProc(pid=7777)

    monkeypatch.setattr(lc, "menubar_alive", lambda: False)
    monkeypatch.setattr(
        lc.procname, "menubar_bundle",
        lambda cluster=None, *, retry=False, repair=False: "/app/gmlx.app/Contents/MacOS/gmlx")
    monkeypatch.setattr(lc.subprocess, "Popen", fake_popen)
    rc = lc.start_menubar(extra=["--interval", "9"])
    assert rc == 0
    argv = captured["argv"]
    assert argv[0] == "/app/gmlx.app/Contents/MacOS/gmlx"
    assert argv[1:7] == ["-P", "-m", "gmlx", "launch", "menubar", "--foreground"]
    # No --host/--port pinned: the one bar tracks the primary, not the spawning server.
    assert "--host" not in argv and "--port" not in argv
    assert argv[-2:] == ["--interval", "9"]
    assert captured["kw"]["start_new_session"] is True
    assert captured["kw"]["cwd"] == os.path.expanduser("~")   # never a project share
    import json
    rec = json.loads(lc.menubar_run_path().read_text())
    assert rec["pid"] == 7777                            # single pidfile recorded


def test_start_menubar_noop_when_already_running(monkeypatch):
    monkeypatch.setattr(lc, "menubar_alive", lambda: True)
    called = {"popen": False}
    monkeypatch.setattr(lc.subprocess, "Popen",
                        lambda *a, **k: called.__setitem__("popen", True))
    assert lc.start_menubar() == 0
    assert called["popen"] is False                      # one menu bar per machine


def test_start_menubar_is_global_singleton(monkeypatch):
    """A second start (a second `serve` on any port) must not spawn a second bar."""
    spawns = {"n": 0}

    def fake_popen(argv, **kw):
        spawns["n"] += 1
        return _FakeProc(pid=5555)

    monkeypatch.setattr(
        lc.procname, "menubar_bundle",
        lambda cluster=None, *, retry=False, repair=False: "/app/gmlx.app/Contents/MacOS/gmlx")
    monkeypatch.setattr(lc.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(lc, "pid_alive", lambda pid: True)
    monkeypatch.setattr(
        lc, "_proc_cmdline",
        lambda pid: f"{sys.executable} -m gmlx launch menubar --foreground")
    assert lc.start_menubar() == 0                        # first serve spawns it
    assert lc.start_menubar() == 0                        # second serve is a no-op
    assert spawns["n"] == 1


def test_menubar_alive_checks_cmdline(monkeypatch):
    lc.write_menubar_run(4242)
    monkeypatch.setattr(lc, "pid_alive", lambda pid: True)
    monkeypatch.setattr(
        lc, "_proc_cmdline",
        lambda pid: f"{sys.executable} -m gmlx launch menubar --foreground")
    assert lc.menubar_alive() is True
    monkeypatch.setattr(lc, "_proc_cmdline", lambda pid: "/usr/bin/vim notes.txt")
    assert lc.menubar_alive() is False                    # a recycled PID isn't ours


def test_menubar_alive_ignore_pid_discounts_own_record(monkeypatch):
    """The detached-start parent records the child's pid before the child's
    already-running check runs; without ignore_pid the child saw itself as a
    running bar and quit at once (no bar from `serve` or `launch menubar`)."""
    lc.write_menubar_run(4242)
    monkeypatch.setattr(lc, "pid_alive", lambda pid: True)
    monkeypatch.setattr(
        lc, "_proc_cmdline",
        lambda pid: f"{sys.executable} -m gmlx launch menubar --foreground")
    assert lc.menubar_alive() is True
    assert lc.menubar_alive(ignore_pid=4242) is False     # own record
    assert lc.menubar_alive(ignore_pid=9999) is True      # someone else's


# stop (B2): kills the process GROUP with SIGTERM - never SIGHUP (the reload signal)
def test_stop_uses_killpg_sigterm(monkeypatch):
    lc.write_run("127.0.0.1", 8080, {"pid": 555, "pgid": 555, "host": "127.0.0.1",
                                     "port": 8080, "managed_by": "detach"})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    monkeypatch.setattr(lc, "_wait_gone", lambda pid, timeout: True)
    sent = []
    monkeypatch.setattr(lc.os, "killpg", lambda pgid, sig: sent.append((pgid, sig)))
    rc = lc.stop("127.0.0.1", 8080)
    assert rc == 0
    assert sent == [(555, signal.SIGTERM)]
    assert all(sig != signal.SIGHUP for _, sig in sent)
    assert lc.read_run("127.0.0.1", 8080) is None       # runfile removed


def test_stop_stale_runfile_does_not_signal(monkeypatch):
    lc.write_run("127.0.0.1", 8080, {"pid": 555, "pgid": 555, "host": "127.0.0.1",
                                     "port": 8080, "managed_by": "detach"})
    monkeypatch.setattr(lc, "identity_ok", lambda run: False)
    sent = []
    monkeypatch.setattr(lc.os, "killpg", lambda pgid, sig: sent.append(sig))
    rc = lc.stop("127.0.0.1", 8080)
    assert rc == 0
    assert sent == []                                   # never signalled a stranger
    assert lc.read_run("127.0.0.1", 8080) is None


def test_stop_launchd_redirects(monkeypatch, capsys):
    lc.write_run("127.0.0.1", 8080, {"pid": None, "host": "127.0.0.1", "port": 8080,
                                     "managed_by": "launchd"})
    sent = []
    monkeypatch.setattr(lc.os, "killpg", lambda pgid, sig: sent.append(sig))
    rc = lc.stop("127.0.0.1", 8080)
    assert rc == 1 and sent == []
    assert "service uninstall" in capsys.readouterr().err


# reload_config: SIGHUP only --config servers running THIS config, identity-checked.
# SIGHUP (not SIGTERM) is the reload signal - the inverse of stop()'s contract above.
def test_reload_config_signals_matching_server(monkeypatch):
    cfg = "/abs/c.yaml"
    lc.write_run("127.0.0.1", 8080, {"pid": 555, "host": "127.0.0.1", "port": 8080,
                                     "config_abspath": cfg})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    sent = []
    monkeypatch.setattr(lc.os, "kill", lambda pid, sig: sent.append((pid, sig)))
    result = lc.reload_config(cfg)
    assert sent == [(555, signal.SIGHUP)]
    assert result == [("127.0.0.1", 8080, 555)]


def test_reload_config_discriminates_among_servers(monkeypatch):
    cfg = "/abs/c.yaml"
    lc.write_run("127.0.0.1", 8080, {"pid": 11, "host": "127.0.0.1", "port": 8080,
                                     "config_abspath": cfg})
    lc.write_run("127.0.0.1", 9000, {"pid": 22, "host": "127.0.0.1", "port": 9000,
                                     "config_abspath": "/abs/other.yaml"})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    sent = []
    monkeypatch.setattr(lc.os, "kill", lambda pid, sig: sent.append(pid))
    assert lc.reload_config(cfg) == [("127.0.0.1", 8080, 11)]
    assert sent == [11]                                # only the one running this config


def test_reload_config_skips_single_model_server(monkeypatch):
    # No config_abspath => started without --config => NO SIGHUP handler installed, so
    # the default disposition would KILL it. The recorded-path gate must never fire.
    lc.write_run("127.0.0.1", 8080, {"pid": 555, "host": "127.0.0.1", "port": 8080})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    sent = []
    monkeypatch.setattr(lc.os, "kill", lambda pid, sig: sent.append(sig))
    assert lc.reload_config("/abs/c.yaml") == []
    assert sent == []


def test_reload_config_skips_stale_pid(monkeypatch):
    lc.write_run("127.0.0.1", 8080, {"pid": 555, "host": "127.0.0.1", "port": 8080,
                                     "config_abspath": "/abs/c.yaml"})
    monkeypatch.setattr(lc, "identity_ok", lambda run: False)   # recycled / dead pid
    sent = []
    monkeypatch.setattr(lc.os, "kill", lambda pid, sig: sent.append(sig))
    assert lc.reload_config("/abs/c.yaml") == []
    assert sent == []                                  # never signalled a stranger


def test_reload_config_swallows_dead_process(monkeypatch):
    # The pid passed identity_ok but vanished before os.kill - best-effort, no raise.
    lc.write_run("127.0.0.1", 8080, {"pid": 555, "host": "127.0.0.1", "port": 8080,
                                     "config_abspath": "/abs/c.yaml"})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)

    def _gone(pid, sig):
        raise ProcessLookupError

    monkeypatch.setattr(lc.os, "kill", _gone)
    assert lc.reload_config("/abs/c.yaml") == []


# status: process-layer only, needs no key
def test_status_not_running_when_no_runfile(capsys):
    assert lc.status("127.0.0.1", 8080) == 3
    assert "no managed server" in capsys.readouterr().out


def test_status_json_running(monkeypatch, capsys):
    lc.write_run("127.0.0.1", 8080, {"pid": 321, "pgid": 321, "host": "127.0.0.1",
                                     "port": 8080, "url": "http://127.0.0.1:8080",
                                     "managed_by": "detach", "started_at": 0,
                                     "api_key_set": False})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    monkeypatch.setattr(lc, "_health_ok", lambda h, p, timeout=1.5: True)
    import json
    rc = lc.status("127.0.0.1", 8080, as_json=True)
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["running"] is True and out["pid"] == 321


# logs --clear truncates, never unlinks (an unlink under a held fd loses the log)
def test_tail_log_clear_truncates_keeps_file():
    lp = lc.log_path("127.0.0.1", 8080)
    lp.parent.mkdir(parents=True, exist_ok=True)
    lp.write_text("line1\nline2\n")
    assert lc.tail_log("127.0.0.1", 8080, clear=True) == 0
    assert lp.exists() and lp.read_text() == ""         # emptied, not removed


# plist rendering (B4): absolute args, KeepAlive dict, no key baked into ProgramArguments
def test_render_plist_round_trip():
    args = lc.child_argv(["--config", "/abs/c.yaml", "--host", "127.0.0.1",
                          "--port", "8080"])
    raw = lc.render_plist("com.gmlx.serve.server.x", args, "/abs/server.log",
                          env={"PATH": "/venv/bin:/usr/bin"}, keepalive=True)
    pl = plistlib.loads(raw)
    assert pl["Label"] == "com.gmlx.serve.server.x"
    assert pl["ProgramArguments"] == args
    assert os.path.isabs(pl["ProgramArguments"][0])
    assert pl["KeepAlive"] == {"SuccessfulExit": False}
    assert pl["StandardOutPath"] == "/abs/server.log"
    assert pl["EnvironmentVariables"]["PATH"].startswith("/venv/bin")
    assert all("api" not in a.lower() for a in pl["ProgramArguments"])


def test_render_plist_no_keepalive():
    pl = plistlib.loads(lc.render_plist("L", ["/bin/x"], "/l", keepalive=False))
    assert pl["KeepAlive"] is False
    assert "WorkingDirectory" not in pl
    pl = plistlib.loads(lc.render_plist("L", ["/bin/x"], "/l", cwd="/abs/conf"))
    assert pl["WorkingDirectory"] == "/abs/conf"


# service install drives launchctl bootstrap with the gui domain (mac-faked)
def test_service_install_launchctl_argv(monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "darwin")
    runs = []

    class _R:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(argv, **kw):
        runs.append(argv)
        return _R()

    monkeypatch.setattr(lc.subprocess, "run", fake_run)
    rc = lc.service_install(["--config", "/abs/c.yaml"], host="127.0.0.1", port=8080,
                            config_abspath="/abs/c.yaml")
    assert rc == 0
    bootstrap = [a for a in runs if "bootstrap" in a]
    assert bootstrap and bootstrap[0][:3] == ["/bin/launchctl", "bootstrap",
                                              f"gui/{os.getuid()}"]
    assert lc._plist_path("127.0.0.1", 8080).exists()
    run = lc.read_run("127.0.0.1", 8080)
    assert run["managed_by"] == "launchd"
    assert "--foreground" in run["argv"]          # launchd runs serve in the foreground
    assert run["config_given"] == "/abs/c.yaml"


# The plist execs the bundle trampoline (Login Items attribute the agent to
# gmlx.app, not "Python"), never a copied stub: no gmlx code runs before
# launchd's exec, so a pinned stub path crash-loops in dyld after an
# interpreter swap. `serve --launchd` re-execs through a fresh stub instead.
def test_service_install_plist_uses_trampoline_and_shim(monkeypatch):
    monkeypatch.setattr(lc.sys, "platform", "darwin")
    monkeypatch.setattr(lc.procname, "agent_trampoline",
                        lambda cluster=None: "/app/gmlx.app/Contents/MacOS/gmlx-agent")

    class _R:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(lc.subprocess, "run", lambda *a, **k: _R())
    rc = lc.service_install(["--config", "/abs/c.yaml"], host="127.0.0.1",
                            port=8080, config_abspath="/abs/c.yaml")
    assert rc == 0
    pl = plistlib.loads(lc._plist_path("127.0.0.1", 8080).read_bytes())
    assert pl["ProgramArguments"][0].endswith("gmlx-agent")
    assert pl["ProgramArguments"][1] == "serve"
    assert "--launchd" in pl["ProgramArguments"]
    assert "--foreground" in pl["ProgramArguments"]
    assert "PYTHONEXECUTABLE" not in pl["EnvironmentVariables"]


# bootout unwinds asynchronously: a bootstrap landing mid-unwind fails once,
# then succeeds. The legacy load -w fallback must be verified, not trusted -
# it returns 0 without loading on current macOS.
def test_load_agent_retries_bootstrap_after_bootout_race(monkeypatch):
    monkeypatch.setattr(lc.time, "sleep", lambda s: None)
    calls = []

    def fake_run(argv, **kw):
        calls.append(argv)

        class _R:
            stdout = ""
            stderr = "Bootstrap failed: 5: Input/output error"
            returncode = 0
        if argv[1] == "bootstrap":
            _R.returncode = 0 if len([a for a in calls
                                      if a[1] == "bootstrap"]) >= 3 else 5
        return _R()

    monkeypatch.setattr(lc.subprocess, "run", fake_run)
    assert lc._load_agent("com.test", lc._menubar_agent_plist_path()) is None
    assert len([a for a in calls if a[1] == "bootstrap"]) == 3


def test_load_agent_verifies_legacy_load_fallback(monkeypatch):
    monkeypatch.setattr(lc.time, "sleep", lambda s: None)

    def fake_run(argv, **kw):
        class _R:
            stdout = ""
            stderr = "Bootstrap failed: 5: Input/output error"
            # load -w lies with 0; print says not loaded; bootstrap fails
            returncode = 0 if argv[1] == "load" else 5
        return _R()

    monkeypatch.setattr(lc.subprocess, "run", fake_run)
    err = lc._load_agent("com.test", lc._menubar_agent_plist_path())
    assert err and "Bootstrap failed" in err


def test_agent_entry_returns_none_without_signed_trampoline(monkeypatch):
    monkeypatch.setattr(lc.procname, "agent_trampoline", lambda cluster=None: None)
    assert lc._agent_entry() is None


# The trampoline: a signed sh script inside the bundle. It must exec the
# BUNDLE BINARY, not the venv python - TCC pins the process identity at the
# first non-platform exec, so a python in the middle makes every permission
# prompt say "python3.12". The venv python is only the stale-copy fallback.
def test_agent_trampoline_execs_bundle_binary_first(monkeypatch, tmp_path):
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    src = tmp_path / "python-stub"
    src.write_bytes(b"stub v1")
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(src))
    signed = []
    monkeypatch.setattr(
        lc.procname.subprocess, "run",
        lambda argv, **kw: signed.append(list(argv))
        or subprocess.CompletedProcess(argv, 0, "", ""))

    tramp = lc.procname.agent_trampoline()
    assert tramp is not None and tramp.endswith("gmlx-agent")
    assert os.path.dirname(tramp).endswith("Contents/MacOS")
    exe = os.path.join(os.path.dirname(tramp), "gmlx")
    with open(tramp) as f:
        body = f.read()
    assert body.startswith("#!/bin/sh\n")
    assert f'BIN="{exe}"' in body
    assert 'exec "$BIN" -P -m gmlx "$@"' in body       # TCC pins here
    assert body.index('exec "$BIN"') < body.index('exec "$PY"')
    assert f'PY="{os.path.abspath(sys.executable)}"' in body
    assert 'export PYTHONEXECUTABLE="$PY"' in body      # before the probe
    assert body.index("PYTHONEXECUTABLE") < body.index('if "$BIN" -P -c "import gmlx"')
    assert 'export GMLX_LAUNCHD_REEXEC=1' in body      # happy path: no re-exec
    assert 'exec "$PY" -P -m gmlx "$@"' in body        # headless cluster-off fallback
    assert 'GMLX_CLUSTER=0' in body and 'exit 0' in body
    assert any(argv[-1].endswith("Contents/MacOS/gmlx-agent") and argv[-1] != tramp
               for argv in signed)                      # staged script got signed

    signed.clear()
    assert lc.procname.agent_trampoline() == tramp      # unchanged: no re-sign
    assert not any(tramp in argv for argv in signed)


def test_failed_sign_leaves_last_signed_app_intact(monkeypatch, tmp_path, real_stub):
    """A failed update sign preserves the previous signed app byte for byte
    (exe, Info.plist, trampoline, _CodeSignature) and keeps it verifiable."""
    import stat
    from pathlib import Path

    tramp = lc.procname.agent_trampoline()
    exe = lc.procname.menubar_bundle()
    assert tramp is not None and exe is not None
    app = Path(exe).parent.parent.parent

    def snapshot():
        return {str(p.relative_to(app)): p.read_bytes()
                for p in sorted(app.rglob("*")) if p.is_file()}

    before = snapshot()
    assert _codesign_verify(exe).returncode == 0
    tool = tmp_path / "codesign"
    tool.write_text("#!/bin/sh\nexit 1\n")
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(lc.procname, "_CODESIGN", str(tool))
    monkeypatch.setattr(lc.procname, "_VERIFY_LOGGED", True)
    assert lc.procname.menubar_bundle(True) == exe
    assert snapshot() == before
    assert _codesign_verify(exe).returncode == 0
    assert lc.procname.bundle_sign_failure() is not None
    assert lc.procname.agent_trampoline(True) is None
    assert snapshot() == before
    # Failed service install must not poison automatic menu bar starts.
    assert lc.procname.menubar_bundle(True) == exe
    assert snapshot() == before


def test_stale_trampoline_error_clears_after_success(monkeypatch, tmp_path):
    """A failed standalone trampoline sign must not leak through
    bundle_sign_failure() after a later bundle sign succeeds."""
    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    exe, _signs = _main_made_bundle(monkeypatch, tmp_path, service=False)
    assert lc.procname.menubar_bundle() == str(exe)
    monkeypatch.setattr(lc.procname, "_sign_script_staged",
                        lambda *a, **kw: "script sign failed")
    assert lc.procname.agent_trampoline() is None
    assert lc.procname.bundle_sign_failure() == "script sign failed"
    (tmp_path / "python-stub").write_bytes(b"stub v2")
    assert lc.procname.menubar_bundle(retry=True) == str(exe)
    assert lc.procname.bundle_sign_failure() is None


def test_codesign_stderr_is_reported_even_when_verify_would_pass(monkeypatch, tmp_path,
                                                                real_stub):
    """If a codesign -s call fails, its own stderr is reported instead of
    being discarded in favor of codesign --verify."""
    import stat

    tool = tmp_path / "codesign"
    tool.write_text("#!/bin/sh\n"
                    'if [ "$1" = "-s" ]; then echo "custom signing error" >&2; exit 1; fi\n'
                    "exit 0\n")
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(lc.procname, "_CODESIGN", str(tool))
    monkeypatch.setattr(lc.procname, "_VERIFY_LOGGED", True)
    assert lc.procname.menubar_bundle() is None
    assert lc.procname.bundle_sign_failure() == "codesign failed (custom signing error)"


def test_signed_app_that_does_not_run_never_replaces_working_app(monkeypatch, tmp_path,
                                                                 real_stub):
    """A staged bundle that signs and verifies yet fails to import gmlx
    leaves the previously working signed bundle untouched."""
    import stat
    from pathlib import Path

    exe = lc.procname.menubar_bundle()
    assert exe is not None
    app = Path(exe).parent.parent.parent
    before = {str(p.relative_to(app)): p.read_bytes()
              for p in sorted(app.rglob("*")) if p.is_file()}
    bad_stub = tmp_path / "bad_stub"
    bad_stub.write_text("#!/bin/sh\nexit 3\n")
    bad_stub.chmod(bad_stub.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(bad_stub))
    monkeypatch.setattr(lc.procname, "_VERIFY_LOGGED", True)
    assert lc.procname.menubar_bundle(retry=True) == exe
    after = {str(p.relative_to(app)): p.read_bytes()
             for p in sorted(app.rglob("*")) if p.is_file()}
    assert after == before
    assert _codesign_verify(exe).returncode == 0
    why = lc.procname.bundle_sign_failure() or ""
    assert "the signed copy does not run" in why and "exit status 3" in why


def test_unsigned_stampless_app_from_main_is_not_adopted(monkeypatch, tmp_path, real_stub):
    """An app left without signed/unsigned stamps by an older gmlx is
    adopted only if codesign -dv reports an org.gmlx. identifier, never if
    it is unsigned."""
    import shutil
    import stat

    exe = lc.procname._bundle_exe()
    exe.parent.mkdir(parents=True)
    src = lc.procname._stub_path()
    shutil.copyfile(src, exe)
    exe.chmod(0o755)
    lc.procname._link_runtime_lib(exe, src)
    (exe.parent.parent / "Info.plist").write_text(lc.procname._INFO_PLIST)
    st = os.stat(src)
    (lc.procname._app_dir() / "gmlx.app.src").write_text(f"{src} {st.st_size} {st.st_mtime}")
    assert not lc.procname._verifies(exe)
    tool = tmp_path / "codesign"
    tool.write_text("#!/bin/sh\necho no-sign >&2\nexit 1\n")
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(lc.procname, "_CODESIGN", str(tool))
    monkeypatch.setattr(lc.procname, "_VERIFY_LOGGED", True)
    assert lc.procname.menubar_bundle(retry=True) is None
    assert not (lc.procname._app_dir() / "gmlx.app.signed").exists()
    monkeypatch.setattr(lc.procname, "_CODESIGN", "/usr/bin/codesign")
    got = lc.procname.menubar_bundle(retry=True)
    assert got == str(exe)
    assert _codesign_verify(got).returncode == 0
    assert lc.procname.bundle_sign_failure() is None


def _make_legacy_signed_app(ident, plist_text, *, add_agent=False):
    import shutil

    exe = lc.procname._bundle_exe()
    exe.parent.mkdir(parents=True, exist_ok=True)
    src = lc.procname._stub_path()
    shutil.copyfile(src, exe)
    exe.chmod(0o755)
    lc.procname._link_runtime_lib(exe, src)
    (exe.parent.parent / "Info.plist").write_text(plist_text)
    subprocess.run(
        ["/usr/bin/codesign", "-s", "-", "-f", "--identifier", ident, str(exe)],
        capture_output=True, check=True)
    st = os.stat(src)
    (lc.procname._app_dir() / "gmlx.app.src").write_text(f"{src} {st.st_size} {st.st_mtime}")
    if add_agent:
        (exe.parent / "gmlx-agent").write_text(lc.procname._trampoline_body(str(exe)))
        (exe.parent / "gmlx-agent").chmod(0o755)
    return exe


def test_main_signed_app_with_service_trampoline_keeps_cdhash(real_stub):
    """An app signed the way main did it, then given main's gmlx-agent,
    fails codesign --verify yet carries org.gmlx.commands.menubar and keeps
    its CDHash through menubar_bundle() and agent_trampoline()."""
    exe = _make_legacy_signed_app(lc.procname.BUNDLE_ID, lc.procname._INFO_PLIST, add_agent=True)
    assert _codesign_verify(str(exe)).returncode != 0
    before = _cdhash(str(exe))
    assert lc.procname.menubar_bundle() == str(exe)
    assert _cdhash(str(exe)) == before
    assert lc.procname.agent_trampoline() == str(exe.parent / "gmlx-agent")
    assert _cdhash(str(exe)) == before


def test_older_org_gmlx_menubar_app_with_newer_plist_keeps_cdhash(real_stub):
    """An app signed as org.gmlx.menubar whose Info.plist was later updated
    without re-signing fails codesign --verify yet keeps its CDHash."""
    old_plist = lc.procname._INFO_PLIST.replace(lc.procname.BUNDLE_ID, "org.gmlx.menubar")
    exe = _make_legacy_signed_app("org.gmlx.menubar", old_plist)
    (exe.parent.parent / "Info.plist").write_text(lc.procname._INFO_PLIST)
    assert _codesign_verify(str(exe)).returncode != 0
    before = _cdhash(str(exe))
    assert lc.procname.menubar_bundle() == str(exe)
    assert _cdhash(str(exe)) == before


def test_old_trampoline_repairs_broken_app_via_serve_entry(real_stub, tmp_path):
    """Main's trampoline falls back directly to Python without repairing;
    serve --launchd must pass repair=True so a broken app under matching
    stamps is rebuilt instead of dying with signal 9."""
    from pathlib import Path

    exe = Path(lc.procname.menubar_bundle(False))
    # Replace the executable with one that fails on every architecture while
    # keeping the stamps matching.
    broken = exe.with_name("gmlx.broken")
    broken.write_text("#!/bin/sh\nexit 1\n")
    broken.chmod(0o755)
    os.replace(broken, exe)
    assert not lc.procname._runs(exe)
    old_tramp = tmp_path / "old-agent"
    old_tramp.write_text(
        '#!/bin/sh\n'
        f'BIN="{lc.procname._sh_dq(str(exe))}"\n'
        f'PY="{lc.procname._sh_dq(lc.procname.stable_executable())}"\n'
        'export PYTHONEXECUTABLE="$PY"\n'
        'if "$BIN" -c "" 2>/dev/null; then\n'
        '    export GMLX_LAUNCHD_REEXEC=1\n'
        '    exec "$BIN" -P -m gmlx "$@"\n'
        'fi\n'
        'exec "$PY" -P -m gmlx "$@"\n')
    old_tramp.chmod(0o755)
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = dict(os.environ)
    env["PYTHONPATH"] = root
    missing = tmp_path / "nonexistent.yaml"
    r = subprocess.run(
        [str(old_tramp), "serve", "--config", str(missing), "--host", "127.0.0.1",
         "--port", "18999", "--foreground", "--launchd"],
        env=env, capture_output=True, text=True, timeout=120, check=False)
    assert r.returncode == 2, f"rc={r.returncode} stderr={r.stderr}"
    assert "no such file" in r.stderr
    assert _codesign_verify(str(exe)).returncode == 0, r.stderr


def test_app_from_another_python_version_fails_probe_and_rebuilds(monkeypatch, tmp_path):
    """An app that exits 0 on -c '' yet cannot import gmlx (e.g. built from
    another Python minor version) must fail _runs and trigger trampoline repair."""
    import stat

    wrong_py = tmp_path / "wrong_py"
    wrong_py.write_text(
        '#!/bin/sh\n'
        'if [ "$1" = "-c" ]; then exit 0; fi\n'
        'if [ "$1" = "-P" ] && [ "$2" = "-c" ]; then '
        'echo "ModuleNotFoundError: No module named \'gmlx\'" >&2; exit 1; fi\n'
        'exit 99\n')
    wrong_py.chmod(wrong_py.stat().st_mode | stat.S_IXUSR)
    assert lc.procname._runs(wrong_py) is False
    # Trampoline repairs wrong_py instead of exec'ing it.
    marker = tmp_path / "rebuilt"
    out = tmp_path / "out.txt"
    bin_swapped = tmp_path / "bin_swapped"
    bin_swapped.write_text(
        '#!/bin/sh\n'
        f'if [ ! -f "{marker}" ]; then '
        'if [ "$1" = "-c" ]; then exit 0; fi; exit 1; fi\n'
        f'if [ "$1" = "-P" ] && [ "$2" = "-c" ]; then exit 0; fi\n'
        f'echo "REBUILT:$*" > "{out}"\n')
    bin_swapped.chmod(bin_swapped.stat().st_mode | stat.S_IXUSR)
    py_fix = tmp_path / "py_fix"
    py_fix.write_text(f'#!/bin/sh\ntouch "{marker}"\nexit 0\n')
    py_fix.chmod(py_fix.stat().st_mode | stat.S_IXUSR)
    tramp = tmp_path / "tramp"
    tramp.write_text(lc.procname._trampoline_body(str(bin_swapped)).replace(
        f'PY="{lc.procname._sh_dq(lc.procname.stable_executable())}"',
        f'PY="{lc.procname._sh_dq(str(py_fix))}"'))
    tramp.chmod(tramp.stat().st_mode | stat.S_IXUSR)
    r = subprocess.run([str(tramp), "--version"], capture_output=True, text=True, check=False)
    assert r.returncode == 0
    assert out.read_text().strip() == "REBUILT:-P -m gmlx --version"


def test_menubar_foreground_reexecs_through_bundle(monkeypatch, capsys):
    """gmlx launch menubar --foreground (without --launchd) re-execs through
    gmlx.app with retry=True, repair=True and refuses to run as plain Python."""
    import types
    import gmlx.commands.menubar as mb

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "rumps", types.SimpleNamespace())
    monkeypatch.setattr(lc, "menubar_alive", lambda **kw: False)
    monkeypatch.setattr(lc.procname, "runs_bundle", lambda: False)
    monkeypatch.setattr(lc.procname, "bundle_sign_failure", lambda: "codesign failed")
    called = []

    def fake_reexec(refresh, tail):
        called.append((refresh, tail))
        return False

    monkeypatch.setattr(lc.procname, "launchd_reexec", fake_reexec)
    assert mb.cmd_menubar(["--foreground"]) == 1
    assert "codesign failed" in capsys.readouterr().err
    assert len(called) == 1 and called[0][1] == ["launch", "menubar", "--foreground"]
    seen = []
    monkeypatch.setattr(
        lc.procname, "menubar_bundle",
        lambda cluster=None, *, retry=False, repair=False: (
            seen.append((retry, repair)) or "/app/gmlx"))
    assert called[0][0]() == "/app/gmlx" and seen == [(True, True)]

    # Stale GMLX_LAUNCHD_REEXEC when not inside gmlx.app refuses instead of
    # falling through as plain Python.
    monkeypatch.setenv("GMLX_LAUNCHD_REEXEC", "1")
    monkeypatch.setattr(lc.procname, "launchd_reexec",
                        lambda *a, **kw: pytest.fail("must refuse stale reexec flag"))
    assert mb.cmd_menubar(["--foreground"]) == 1
    assert "GMLX_LAUNCHD_REEXEC" not in os.environ
    assert "codesign failed" in capsys.readouterr().err

    # When already running inside gmlx.app, pops GMLX_LAUNCHD_REEXEC cleanly
    # without calling launchd_reexec.
    monkeypatch.setenv("GMLX_LAUNCHD_REEXEC", "1")
    monkeypatch.setattr(lc.procname, "runs_bundle", lambda: True)
    monkeypatch.setattr(lc.procname, "launchd_reexec",
                        lambda *a, **kw: pytest.fail("already in bundle"))
    monkeypatch.setattr(mb, "_MenuBarApp",
                        lambda *a, **kw: types.SimpleNamespace(run=lambda: 0))
    monkeypatch.setattr(lc, "write_menubar_run", lambda *a, **kw: None)
    monkeypatch.setattr(lc, "remove_menubar_run", lambda: None)
    assert mb.cmd_menubar(["--foreground"]) == 0
    assert "GMLX_LAUNCHD_REEXEC" not in os.environ


def test_repair_rechecks_cached_runs_stamp(monkeypatch, tmp_path, real_stub):
    """When gmlx.app.unsigned caches 'runs' for a previous signed app and
    that app later stops running, repair=True (used by auto starts) re-probes
    and refuses or heals instead of returning the broken binary."""
    import stat
    from pathlib import Path

    exe = Path(lc.procname.menubar_bundle(False))
    tool = tmp_path / "codesign"
    tool.write_text("#!/bin/sh\necho fail >&2\nexit 1\n")
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(lc.procname, "_CODESIGN", str(tool))
    monkeypatch.setattr(lc.procname, "_VERIFY_LOGGED", True)
    # Fail an update sign while the old signed app still runs -> caches 'runs'.
    assert lc.procname.menubar_bundle(True) == str(exe)
    stamp = lc.procname._app_dir() / "gmlx.app.unsigned"
    assert stamp.read_text().splitlines()[1] == "runs"
    # Break the old signed app on disk.
    exe.write_text("#!/bin/sh\nexit 1\n")
    exe.chmod(0o755)
    # With signing still failing, repair=True must re-probe, refuse, and cache 'fails'.
    assert lc.procname.menubar_bundle(True, retry=False, repair=True) is None
    assert stamp.read_text().splitlines()[1] == "fails"
    # Once signing works again, repair=True rebuilds and heals it.
    monkeypatch.setattr(lc.procname, "_CODESIGN", "/usr/bin/codesign")
    assert lc.procname.menubar_bundle(True, retry=False, repair=True) == str(exe)
    assert _codesign_verify(str(exe)).returncode == 0


def test_trampoline_escapes_shell_metacharacters(tmp_path):
    """Paths containing $, quotes, backslashes, or backticks stay literal
    inside the generated trampoline script."""
    body = lc.procname._trampoline_body('/tmp/a$HOME"b`c\\d/gmlx')
    assert 'BIN="/tmp/a\\$HOME\\"b\\`c\\\\d/gmlx"' in body
    marker = tmp_path / "dollar$dir"
    marker.mkdir()
    out = tmp_path / "ran.txt"
    fake = marker / "gmlx"
    fake.write_text(f'#!/bin/sh\necho ok > "{out}"\n')
    fake.chmod(0o755)
    script = tmp_path / "tramp"
    script.write_text(lc.procname._trampoline_body(str(fake)))
    script.chmod(0o755)
    r = subprocess.run([str(script), "--help"], capture_output=True, text=True, check=False)
    assert r.returncode == 0
    assert out.read_text().strip() == "ok"


def test_trampoline_repairs_corrupted_signed_bundle_end_to_end(real_stub):
    """With matching stamps on disk, a corrupted Contents/MacOS/gmlx fails
    the trampoline probe and is genuinely rebuilt and executed by Python."""
    from pathlib import Path

    tramp = lc.procname.agent_trampoline()
    exe = lc.procname.menubar_bundle()
    assert tramp is not None and exe is not None
    # Corrupt executable while keeping gmlx.app.src/signed/Info.plist intact.
    Path(exe).write_text("#!/bin/sh\nexit 1\n")
    Path(exe).chmod(0o755)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.path.dirname(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    r = subprocess.run([tramp, "--version"], env=env, capture_output=True, text=True,
                       timeout=120, check=False)
    assert r.returncode == 0, r.stderr
    assert _codesign_verify(exe).returncode == 0


def test_no_usable_app_refuses_menubar_and_retries_only_when_manual(monkeypatch, capsys):
    """With no usable app, start_menubar spawns nothing and prints why.
    Only manual starts pass retry=True; automatic starts respect _RETRY_S."""
    retries = []

    def fake_bundle(cluster=None, *, retry=False, repair=False):
        retries.append((retry, repair))
        return None if len(retries) == 1 else "/app/gmlx.app/Contents/MacOS/gmlx"

    monkeypatch.setattr(lc, "menubar_alive", lambda: False)
    monkeypatch.setattr(lc.procname, "menubar_bundle", fake_bundle)
    monkeypatch.setattr(lc.procname, "bundle_sign_failure", lambda: "codesign failed")
    spawned = []
    monkeypatch.setattr(lc.subprocess, "Popen",
                        lambda argv, **kw: spawned.append(argv) or _FakeProc(pid=888))
    assert lc.start_menubar(auto=True) == 1
    assert spawned == [] and retries == [(False, True)]
    assert "codesign failed" in capsys.readouterr().err
    assert lc.start_menubar(auto=False) == 0
    assert retries == [(False, True), (True, True)] and len(spawned) == 1


@pytest.mark.parametrize("headless", [True, False])
def test_no_usable_app_refuses_service_install_and_keeps_existing(
        monkeypatch, tmp_path, capsys, headless):
    """With no usable app, service install writes no plist, prints the
    signing error, and leaves any existing service plist, autostart record
    and menu bar untouched."""
    import gmlx.commands.menubar as mb

    monkeypatch.setattr(lc.sys, "platform", "darwin")
    monkeypatch.setattr(lc.procname, "agent_trampoline", lambda cluster=None: None)
    monkeypatch.setattr(lc.procname, "bundle_sign_failure", lambda: "codesign is missing")
    calls = []
    monkeypatch.setattr(lc, "start_background",
                        lambda *a, **k: calls.append("start_background") or 0)
    monkeypatch.setattr(lc, "stop_menubar",
                        lambda: calls.append("stop_menubar") or True)
    monkeypatch.setattr(lc.subprocess, "run",
                        lambda argv, **k: calls.append(argv))
    pp = lc._plist_path("127.0.0.1", 8080) if headless else lc._menubar_agent_plist_path()
    # Fresh install writes no plist.
    fn = lc.service_install if headless else lc.service_install_menubar
    assert fn(["--config", "/abs/c.yaml"], host="127.0.0.1", port=8080,
              config_abspath="/abs/c.yaml") == 1
    assert not pp.exists() and calls == []
    assert "codesign is missing" in capsys.readouterr().err
    # Existing service plist and autostart record stay untouched.
    pp.parent.mkdir(parents=True, exist_ok=True)
    pp.write_bytes(b"existing-plist")
    saved = []
    monkeypatch.setattr(mb, "save_menubar_settings", lambda s: saved.append(s))
    assert fn(["--config", "/abs/c.yaml"], host="127.0.0.1", port=8080,
              config_abspath="/abs/c.yaml") == 1
    assert pp.read_bytes() == b"existing-plist" and saved == [] and calls == []
    assert "codesign is missing" in capsys.readouterr().err


def test_trampoline_repairs_broken_app_and_handles_failure(tmp_path):
    """When the bundle fails its probe, the trampoline rebuilds it via a
    child Python and execs it. If repair still fails, headless serve runs
    with GMLX_CLUSTER=0 and GMLX_CLUSTER_OFF_REASON, and the menu bar
    agent logs why and exits 0."""
    import stat

    def write_exec(path, body):
        path.write_text(body)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    # Case 1: broken BIN is repaired by PY, then exec'd with GMLX_LAUNCHD_REEXEC=1.
    marker = tmp_path / "fixed"
    out = tmp_path / "out.txt"
    bin_ok = write_exec(
        tmp_path / "bin_ok",
        f'#!/bin/sh\nif [ ! -f "{marker}" ]; then exit 1; fi\n'
        f'if [ "$1" = "-P" ] && [ "$2" = "-c" ]; then exit 0; fi\n'
        f'echo "BIN:$GMLX_LAUNCHD_REEXEC:$*" > "{out}"\n',
    )
    py_fix = write_exec(
        tmp_path / "py_fix",
        f'#!/bin/sh\ntouch "{marker}"\nexit 0\n',
    )
    script = write_exec(
        tmp_path / "t_fix",
        lc.procname._trampoline_body(str(bin_ok)).replace(
            f'PY="{lc.procname.stable_executable()}"', f'PY="{py_fix}"'),
    )
    r = subprocess.run([str(script), "launch", "menubar"], capture_output=True, text=True,
                       check=False)
    assert r.returncode == 0
    assert out.read_text().strip() == "BIN:1:-P -m gmlx launch menubar"

    # Case 2: repair fails for headless serve -> runs PY with GMLX_CLUSTER=0 and reason.
    bin_bad = write_exec(tmp_path / "bin_bad", "#!/bin/sh\nexit 1\n")
    py_fail = write_exec(
        tmp_path / "py_fail",
        '#!/bin/sh\n'
        'if [ "$1" = "-P" ] && [ "$2" = "-c" ]; then echo "codesign missing"; exit 1; fi\n'
        f'echo "PY:$GMLX_CLUSTER:$GMLX_CLUSTER_OFF_REASON:$*" > "{out}"\n',
    )
    script_bad = write_exec(
        tmp_path / "t_bad",
        lc.procname._trampoline_body(str(bin_bad)).replace(
            f'PY="{lc.procname.stable_executable()}"', f'PY="{py_fail}"'),
    )
    r_serve = subprocess.run([str(script_bad), "serve", "--foreground"],
                             capture_output=True, text=True, check=False)
    assert r_serve.returncode == 0
    assert "codesign missing" in r_serve.stderr
    assert out.read_text().strip() == (
        "PY:0:gmlx.app could not run (codesign missing):-P -m gmlx serve --foreground")

    # Case 3: repair fails for menu bar -> logs reason, exits 0, does not run menu bar.
    out.unlink()
    r_mb = subprocess.run([str(script_bad), "launch", "menubar"],
                          capture_output=True, text=True, check=False)
    assert r_mb.returncode == 0
    assert "codesign missing" in r_mb.stderr
    assert not out.exists()


def test_launchd_server_and_menubar_when_app_unavailable(monkeypatch, tmp_path, capsys):
    """When launchd_reexec cannot run gmlx.app, headless serve keeps serving
    with cluster off and exposes the reason via off_reason, and the menu
    bar agent logs why and exits 0."""
    from types import SimpleNamespace
    import gmlx.commands.menubar as mb
    import gmlx.serve.patches.cluster as serve_cluster
    import gmlx.serve.server as srv

    cfg = tmp_path / "gmlx.yaml"
    cfg.write_text("{}\n")
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.delenv("GMLX_CLUSTER_OFF_REASON", raising=False)
    monkeypatch.setattr(lc.sys, "platform", "darwin")
    monkeypatch.setattr(lc.procname, "launchd_reexec", lambda *a, **kw: False)
    monkeypatch.setattr(lc.procname, "bundle_sign_failure", lambda: "codesign failed")
    try:
        assert srv._cmd_serve(["--config", str(cfg), "--foreground", "--launchd",
                               "--print-config"]) == 0
        assert os.environ.get("GMLX_CLUSTER") == "0"
        why = os.environ.get("GMLX_CLUSTER_OFF_REASON")
        assert why and "codesign failed" in why
        assert serve_cluster.off_reason(
            SimpleNamespace(cluster=SimpleNamespace(enabled=None))) == why
        assert "codesign failed" in capsys.readouterr().err

        # When trampoline already set GMLX_CLUSTER_OFF_REASON with GMLX_CLUSTER=0,
        # skip launchd_reexec. Without GMLX_CLUSTER=0, still reexec with retry=True.
        monkeypatch.setattr(lc.procname, "launchd_reexec",
                            lambda *a, **kw: pytest.fail("should not retry reexec"))
        assert srv._cmd_serve(["--config", str(cfg), "--foreground", "--launchd",
                               "--print-config"]) == 0
        assert "cluster is off" in capsys.readouterr().err

        os.environ.pop("GMLX_CLUSTER", None)
        called = []

        def fake_reexec(refresh, tail):
            called.append(refresh)
            return True

        monkeypatch.setattr(lc.procname, "launchd_reexec", fake_reexec)
        assert srv._cmd_serve(["--config", str(cfg), "--foreground", "--launchd",
                               "--print-config"]) == 0
        assert len(called) == 1
        retries = []
        monkeypatch.setattr(
            lc.procname, "menubar_bundle",
            lambda cluster=None, *, retry=False, repair=False: (
                retries.append((retry, repair)) or "/app/gmlx"))
        assert called[0]() == "/app/gmlx" and retries == [(True, True)]
    finally:
        os.environ.pop("GMLX_CLUSTER", None)
        os.environ.pop("GMLX_CLUSTER_OFF_REASON", None)

    # Menu bar agent exits 0 and logs reason.
    monkeypatch.setattr(lc.procname, "launchd_reexec", lambda *a, **kw: False)
    assert mb.cmd_menubar(["--foreground", "--launchd"]) == 0
    assert "codesign failed" in capsys.readouterr().err


def test_named_python_runs():
    """named_python() copies the interpreter without signing or test-running
    it; verify the copy executes an empty program cleanly under child_env()."""
    if sys.platform != "darwin":
        pytest.skip("named_python is macOS-only")
    exe = lc.procname.named_python()
    assert exe is not None
    done = subprocess.run([exe, "-c", ""], env=lc.procname.child_env(),
                          capture_output=True, text=True, errors="replace",
                          timeout=60, check=False)
    assert done.returncode == 0, (
        f"named_python copy failed (returncode={done.returncode}): {done.stderr}")


def test_named_python_repairs_broken_copy_and_keeps_working_copy(monkeypatch, tmp_path):
    """A working copy keeps its exact bytes and inode across calls; a broken
    copy beside a matching .src stamp is repaired; a failed replacement never
    overwrites a working copy."""
    import stat
    from pathlib import Path

    if sys.platform != "darwin":
        pytest.skip("named_python is macOS-only")
    exe = lc.procname.named_python()
    assert exe is not None
    path = Path(exe)
    before = path.read_bytes()
    ino = os.stat(path).st_ino
    assert lc.procname.named_python() == exe
    assert path.read_bytes() == before and os.stat(path).st_ino == ino

    # Matching .src stamp beside a broken copy is repaired.
    stamp = path.with_name(path.name + ".src")
    saved_stamp = stamp.read_text()
    path.write_text("#!/bin/sh\nexit 1\n")
    path.chmod(0o755)
    stamp.write_text(saved_stamp)
    assert lc.procname._runs(path) is False
    repaired = lc.procname.named_python()
    assert repaired == exe
    assert lc.procname._runs(Path(repaired)) is True

    # A failing new stub never replaces the working copy or its ../lib link.
    lib_link = path.parent.parent / "lib"
    prev_target = os.readlink(lib_link) if lib_link.is_symlink() else None
    bad_dir = tmp_path / "bad"
    (bad_dir / "bin").mkdir(parents=True)
    (bad_dir / "lib").mkdir()
    bad_stub = bad_dir / "bin" / "python"
    bad_stub.write_text("#!/bin/sh\nexit 3\n")
    bad_stub.chmod(bad_stub.stat().st_mode | stat.S_IXUSR)
    tool = tmp_path / "codesign"
    tool.write_text("#!/bin/sh\necho boom >&2\nexit 1\n")
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(bad_stub))
    monkeypatch.setattr(lc.procname, "_CODESIGN", str(tool))
    before_working = path.read_bytes()
    assert lc.procname.named_python() == exe
    assert path.read_bytes() == before_working
    assert lc.procname.named_python_failure() == "codesign failed (boom)"
    if prev_target is None:
        assert not lib_link.is_symlink() and not lib_link.exists()
    else:
        assert lib_link.is_symlink() and os.readlink(lib_link) == prev_target

    # Restoring a pre-existing ../lib symlink when a failing stub has no lib/.
    no_lib_stub = tmp_path / "no_lib_stub"
    no_lib_stub.write_text("#!/bin/sh\nexit 3\n")
    no_lib_stub.chmod(no_lib_stub.stat().st_mode | stat.S_IXUSR)
    fake_lib = tmp_path / "orig_lib"
    fake_lib.mkdir()
    if lib_link.is_symlink():
        lib_link.unlink()
    lib_link.symlink_to(fake_lib)
    monkeypatch.setattr(lc.procname, "_stub_path", lambda: str(no_lib_stub))
    ok, _why = lc.procname._prepare_named_copy(path, str(no_lib_stub))
    assert not ok
    assert lib_link.is_symlink() and os.readlink(lib_link) == str(fake_lib)
    lib_link.unlink()
    if prev_target is not None:
        lib_link.symlink_to(prev_target)


def test_named_python_signs_when_unsigned_copy_fails(monkeypatch, tmp_path, caplog):
    """When an unsigned copy fails -P -c 'import gmlx' and signing fixes it,
    named_python() stages and signs in proc/, swaps it in, returns it, and
    logs no alarming warning."""
    import stat
    from pathlib import Path

    if sys.platform != "darwin":
        pytest.skip("named_python is macOS-only")
    dest = lc.procname._proc_dir() / lc.procname.PROC_NAME
    calls = []
    real_runs_error = lc.procname._runs_error

    def fake_runs_error(exe, *, log=True):
        calls.append((Path(exe).name, log))
        if len(calls) == 1:
            return "signal 9"
        return real_runs_error(exe, log=log)

    sign_log = tmp_path / "sign.log"
    tool = tmp_path / "codesign"
    tool.write_text(f'#!/bin/sh\necho "$@" >> "{sign_log}"\nexec /usr/bin/codesign "$@"\n')
    tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    caplog.set_level("WARNING", logger="gmlx.serve.procname")
    monkeypatch.setattr(lc.procname, "_runs_error", fake_runs_error)
    monkeypatch.setattr(lc.procname, "_CODESIGN", str(tool))
    got = lc.procname.named_python()
    assert got == str(dest)
    assert len(calls) == 2 and calls[0][0] != dest.name and calls[0][1] is False
    assert caplog.records == []
    logged = sign_log.read_text()
    assert "-s - -f --identifier gmlx" in logged
    assert _codesign_verify(got).returncode == 0
    assert lc.procname._verifies(Path(got)) is False


def test_named_python_failure_falls_back_with_cluster_off(monkeypatch, tmp_path, capsys):
    """When named_python() returns None, detached starts from the CLI,
    gmlx restart, and the menu bar all spawn stable_executable() with
    GMLX_CLUSTER=0 and GMLX_CLUSTER_OFF_REASON set."""
    import gmlx.commands.menubar as mb

    monkeypatch.setattr(lc.sys, "platform", "darwin")
    monkeypatch.setattr(lc.procname, "named_python", lambda: None)
    monkeypatch.setattr(lc.procname, "named_python_failure", lambda: "codesign failed (boom)")
    monkeypatch.setattr(lc, "pid_alive", lambda pid: False)
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.delenv("GMLX_CLUSTER_OFF_REASON", raising=False)
    spawned = []

    def fake_popen(argv, **kw):
        spawned.append((list(argv), dict(kw["env"])))
        return _FakeProc(pid=4242)

    monkeypatch.setattr(lc.subprocess, "Popen", fake_popen)

    # 1. CLI start_background_nowait.
    assert lc.start_background_nowait(["--config", "/abs/c.yaml"], host="127.0.0.1",
                                      port=8080) is not None
    # 2. gmlx restart with a recorded broken launcher argv[0].
    cfg = tmp_path / "c.yaml"
    cfg.write_text("{}\n")
    lc.write_run("127.0.0.1", 8081, {
        "pid": 555, "pgid": 555, "host": "127.0.0.1", "port": 8081,
        "managed_by": "detach", "config_abspath": str(cfg),
        "argv": ["/broken/proc/gmlx", "-P", "-m", "gmlx", "serve",
                 "--config", str(cfg), "--host", "127.0.0.1", "--port", "8081",
                 "--foreground"],
    })
    _restart_spies(monkeypatch)
    monkeypatch.setattr(lc, "stop", lambda h, p, **kw: lc._remove_run(h, p) or 0)
    monkeypatch.setattr(
        lc, "launch_detached",
        lambda argv, start_timeout=40.0, **kw: lc._spawn_detached(argv, **kw) and 0)
    err = io.StringIO()
    assert lc.restart("127.0.0.1", 8081, err=err) == 0
    assert "codesign failed (boom)" in err.getvalue()
    # 3. Menu bar autostart replay with a recorded broken launcher argv[0].
    auto = {
        "argv": ["/broken/proc/gmlx", "-P", "-m", "gmlx", "serve",
                 "--config", str(cfg), "--host", "127.0.0.1", "--port", "8082",
                 "--foreground"],
        "host": "127.0.0.1", "port": 8082, "config_abspath": str(cfg),
        "api_key_set": False, "cwd": None, "login": False,
    }
    monkeypatch.setattr(mb, "load_menubar_settings", lambda: {"autostart": auto})
    monkeypatch.setattr(lc, "list_runs", lambda: [])
    monkeypatch.setattr(lc, "app_keys_noted", lambda h, p: None)
    assert mb.start_from_record(auto, None, "subtitle") == 0
    assert "codesign failed (boom)" in capsys.readouterr().err

    assert len(spawned) == 3
    for argv, env in spawned:
        assert argv[0] == lc.procname.stable_executable()
        assert env["GMLX_CLUSTER"] == "0"
        assert "codesign failed (boom)" in env["GMLX_CLUSTER_OFF_REASON"]

    # Also verify menubar.py:461 replaces a broken recorded argv[0] itself
    # even before _spawn_detached runs.
    seen_argv = []
    monkeypatch.setattr(
        lc, "launch_detached",
        lambda argv, **kw: seen_argv.append((list(argv), kw.get("named_exe"))) or 0)
    assert mb.start_from_record(auto, None, "subtitle") == 0
    assert seen_argv == [(
        [lc.procname.stable_executable(), *auto["argv"][1:]],
        None,
    )]


def test_runs_logs_exit_status_and_signal(monkeypatch, tmp_path, caplog):
    exe = tmp_path / "gmlx"
    exe.write_bytes(b"")
    caplog.set_level("WARNING", logger="gmlx.serve.procname")
    monkeypatch.setattr(lc.procname.subprocess, "run",
                        lambda *a, **kw: subprocess.CompletedProcess(a[0], 42, "", "bad dylib"))
    assert lc.procname._runs(exe) is False
    assert "exit status 42" in caplog.records[-1].getMessage()
    assert "bad dylib" in caplog.records[-1].getMessage()
    monkeypatch.setattr(lc.procname.subprocess, "run",
                        lambda *a, **kw: subprocess.CompletedProcess(a[0], -9, "", ""))
    assert lc.procname._runs(exe) is False
    assert "signal 9" in caplog.records[-1].getMessage()


def _happy_launchctl(monkeypatch, runs=None):
    class _R:
        returncode = 0
        stdout = ""
        stderr = ""

    def fake_run(argv, **kw):
        if runs is not None:
            runs.append(argv)
        return _R()

    monkeypatch.setattr(lc.subprocess, "run", fake_run)
    monkeypatch.setattr(lc.procname, "agent_trampoline",
                        lambda cluster=None: "/app/gmlx.app/Contents/MacOS/gmlx-agent")


_AUTOSTART_ARGV = ["/old/stub", "-m", "gmlx", "serve",
                   "--config", "/abs/c.yaml", "--foreground"]


def _fake_start_background(monkeypatch, calls):
    def fake(serve_args, *, host, port, config_abspath=None, **kw):
        calls.append(list(serve_args))
        lc.write_run(host, port, {
            "pid": 4242, "managed_by": "detach", "host": host, "port": port,
            "argv": list(_AUTOSTART_ARGV), "config_abspath": config_abspath,
            "api_key_set": True})
        return 0
    monkeypatch.setattr(lc, "start_background", fake)


def test_service_install_menubar_starts_server_and_records_autostart(monkeypatch):
    import gmlx.commands.menubar as mb
    monkeypatch.setattr(lc, "_require_macos", lambda what: 0)
    _happy_launchctl(monkeypatch)
    started = []
    _fake_start_background(monkeypatch, started)
    monkeypatch.setattr(lc, "stop_menubar", lambda: False)

    rc = lc.service_install_menubar(["--config", "/abs/c.yaml"],
                                    host="127.0.0.1", port=8080,
                                    config_abspath="/abs/c.yaml")
    assert rc == 0
    assert started == [["--config", "/abs/c.yaml"]]   # server brought up now
    pl = plistlib.loads(lc._menubar_agent_plist_path().read_bytes())
    assert pl["Label"] == lc.MENUBAR_AGENT_LABEL
    assert pl["ProgramArguments"] == [
        "/app/gmlx.app/Contents/MacOS/gmlx-agent",
        "launch", "menubar", "--foreground", "--launchd"]
    auto = mb.load_menubar_settings()["autostart"]
    assert auto["argv"] == _AUTOSTART_ARGV            # replayed at login
    assert auto["host"] == "127.0.0.1" and auto["port"] == 8080
    assert auto["config_abspath"] == "/abs/c.yaml"
    assert auto["api_key_set"] is True


def test_service_install_menubar_no_autostart(monkeypatch):
    import gmlx.commands.menubar as mb
    monkeypatch.setattr(lc, "_require_macos", lambda what: 0)
    _happy_launchctl(monkeypatch)
    _fake_start_background(monkeypatch, [])
    monkeypatch.setattr(lc, "stop_menubar", lambda: False)
    rc = lc.service_install_menubar([], host="127.0.0.1", port=8080,
                                    autostart=False)
    assert rc == 0
    assert mb.load_menubar_settings()["autostart"] is None
    assert lc._menubar_agent_plist_path().exists()    # bar still installs


def test_service_install_menubar_keeps_running_server(monkeypatch):
    # A healthy server already on the bind is adopted, not restarted.
    import gmlx.commands.menubar as mb
    monkeypatch.setattr(lc, "_require_macos", lambda what: 0)
    _happy_launchctl(monkeypatch)
    monkeypatch.setattr(lc, "stop_menubar", lambda: False)
    lc.write_run("127.0.0.1", 8080, {
        "pid": 1, "managed_by": "detach", "host": "127.0.0.1", "port": 8080,
        "argv": list(_AUTOSTART_ARGV), "config_abspath": "/abs/c.yaml"})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)

    def boom(*a, **k):
        raise AssertionError("must not restart a healthy server")

    monkeypatch.setattr(lc, "start_background", boom)
    assert lc.service_install_menubar([], host="127.0.0.1", port=8080) == 0
    assert mb.load_menubar_settings()["autostart"]["argv"] == _AUTOSTART_ARGV


def test_service_install_menubar_refuses_an_old_relative_config(monkeypatch, capsys):
    # The runfile argv becomes the login record, and a login start runs in /.
    import gmlx.commands.menubar as mb
    monkeypatch.setattr(lc, "_require_macos", lambda what: 0)
    lc.write_run("127.0.0.1", 8081, {
        "pid": 1, "managed_by": "detach", "host": "127.0.0.1", "port": 8081,
        "argv": ["/py", "-m", "gmlx", "serve", "--config", "gmlx.yaml", "--foreground"],
        "config_abspath": "gmlx.yaml"})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    assert lc.service_install_menubar([], host="127.0.0.1", port=8081) == 2
    assert capsys.readouterr().err == (
        "error: the server at http://127.0.0.1:8081 started with --config gmlx.yaml, a "
        "relative path that a login start cannot find. Stop it with gmlx stop --port "
        "8081, then run gmlx service install again.\n")
    assert mb.load_menubar_settings()["autostart"] is None
    assert not lc._menubar_agent_plist_path().exists()


def test_service_install_menubar_refuses_over_headless_agent(monkeypatch, capsys):
    monkeypatch.setattr(lc, "_require_macos", lambda what: 0)
    pp = lc._plist_path("127.0.0.1", 8080)
    pp.parent.mkdir(parents=True, exist_ok=True)
    pp.write_bytes(b"headless")
    rc = lc.service_install_menubar([], host="127.0.0.1", port=8080)
    assert rc == 2
    assert "--headless" in capsys.readouterr().err


def test_service_uninstall_removes_menubar_agent_and_autostart(monkeypatch, capsys):
    import gmlx.commands.menubar as mb
    monkeypatch.setattr(lc, "_require_macos", lambda what: 0)
    _happy_launchctl(monkeypatch)
    mp = lc._menubar_agent_plist_path()
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_bytes(b"agent")
    mb.save_menubar_settings({"hotkey": "on", "autostart": {
        "argv": list(_AUTOSTART_ARGV), "host": "127.0.0.1", "port": 8080,
        "config_abspath": None, "api_key_set": False}})
    assert lc.service_uninstall("127.0.0.1", 8080) == 0
    assert not mp.exists()
    got = mb.load_menubar_settings()
    assert got["autostart"] is None
    assert got["hotkey"] == "on"                      # other prefs untouched
    assert lc.MENUBAR_AGENT_LABEL in capsys.readouterr().out


def test_service_is_macos_only(monkeypatch, capsys):
    monkeypatch.setattr(lc.sys, "platform", "linux")
    assert lc.service_install([], host="127.0.0.1", port=8080) == 2
    assert lc.service_install_menubar([], host="127.0.0.1", port=8080) == 2
    assert lc.service_uninstall("127.0.0.1", 8080) == 2
    assert lc.service_status("127.0.0.1", 8080) == 2
    assert "macOS" in capsys.readouterr().err


def test_ready_accepts_empty_model_catalog(monkeypatch):
    # A config with no models yet boots a healthy server whose /v1/models data
    # is []. Readiness must accept that (it used to stall the full timeout and
    # print "may still be loading" about a healthy server) while still
    # requiring the OpenAI list shape to reject a foreign/half-bound server.
    import io
    import json as _json

    monkeypatch.setattr(lc, "_health_ok", lambda h, p: True)

    def fake_urlopen(payload):
        class _R(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def opener(req, timeout=None):
            return _R(_json.dumps(payload).encode())

        return opener

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen",
                        fake_urlopen({"object": "list", "data": []}))
    assert lc._ready("127.0.0.1", 18080) is True
    monkeypatch.setattr(urllib.request, "urlopen",
                        fake_urlopen({"detail": "not an openai server"}))
    assert lc._ready("127.0.0.1", 18080) is False


def test_ready_pins_expected_pid(monkeypatch):
    # A foreign gmlx already holding the port answers /health and /v1/models
    # with ITS pid; without the pin, serve declares the (doomed) child up and
    # writes its pid into the runfile. Readiness with expect_pid must only pass
    # when /health names that exact process.
    import io
    import json as _json
    import urllib.request

    def route_urlopen(health_body):
        class _R(io.BytesIO):
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def opener(req, timeout=None):
            url = req if isinstance(req, str) else req.full_url
            if url.endswith("/health"):
                return _R(_json.dumps(health_body).encode())
            return _R(_json.dumps({"object": "list", "data": []}).encode())

        return opener

    monkeypatch.setattr(urllib.request, "urlopen",
                        route_urlopen({"status": "healthy", "pid": 111}))
    assert lc._ready("127.0.0.1", 18080, expect_pid=111) is True
    assert lc._ready("127.0.0.1", 18080, expect_pid=222) is False
    assert lc._ready("127.0.0.1", 18080) is True                 # no pin: old behavior
    # A health body with no pid cannot prove identity - stay not-ready.
    monkeypatch.setattr(urllib.request, "urlopen",
                        route_urlopen({"status": "healthy"}))
    assert lc._ready("127.0.0.1", 18080, expect_pid=111) is False


def test_status_stale_pid_foreign_responder_not_running(monkeypatch, capsys):
    # Dead runfile pid + a live HTTP responder on the port (a foreign server)
    # must read as NOT running, naming the foreign responder - never "healthy".
    lc.write_run("127.0.0.1", 18080, {"pid": 999999, "host": "127.0.0.1",
                                      "port": 18080, "managed_by": "detach"})
    monkeypatch.setattr(lc, "identity_ok", lambda run: False)
    monkeypatch.setattr(lc, "_health_ok", lambda h, p: True)
    assert lc.status("127.0.0.1", 18080) == 3
    out = capsys.readouterr().out
    assert "not running" in out and "different process is answering" in out


def test_service_uninstall_leaves_detach_runfile(monkeypatch, capsys):
    # `service uninstall` must not delete a `serve --background` runfile - that
    # orphans the still-running server from stop/status/logs.
    class _R:
        returncode = 1
        stdout = ""
        stderr = ""

    monkeypatch.setattr(lc, "_require_macos", lambda what: 0)
    monkeypatch.setattr(lc.subprocess, "run", lambda *a, **k: _R())
    lc.write_run("127.0.0.1", 8080,
                 {"pid": 4242, "managed_by": "detach", "port": 8080})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    assert lc.service_uninstall("127.0.0.1", 8080) == 0
    assert lc.read_run("127.0.0.1", 8080) is not None   # runfile intact
    assert "gmlx stop" in capsys.readouterr().out


def test_service_install_refuses_over_detach_server(monkeypatch, capsys):
    monkeypatch.setattr(lc, "_require_macos", lambda what: 0)
    lc.write_run("127.0.0.1", 8080,
                 {"pid": 4242, "managed_by": "detach", "port": 8080})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    rc = lc.service_install(["serve"], host="127.0.0.1", port=8080)
    assert rc == 2
    assert "stop" in capsys.readouterr().err


def test_hand_edited_runfile_pids_degrade_to_stale(tmp_path, monkeypatch):
    # A non-int pid must read as dead/stale, never crash os.kill.
    monkeypatch.setattr(lc, "runtime_dir", lambda: tmp_path)
    (tmp_path / "run-a-1.json").write_text('{"pid": "abc", "host": "a", "port": 1}')
    (tmp_path / "run-a-2.json").write_text('{"pid": "123", "host": "a", "port": 2}')
    (tmp_path / "run-a-3.json").write_text("[1, 2]")          # not even a dict
    runs = lc.list_runs()
    assert {r["port"]: r["pid"] for r in runs} == {1: None, 2: 123}
    assert lc.pid_alive("abc") is False
    assert lc.read_run("a", 1)["pid"] is None


def test_stop_menubar_without_runfile_is_clean(tmp_path, monkeypatch):
    monkeypatch.setattr(lc, "runtime_dir", lambda: tmp_path)
    assert lc.stop_menubar() is False


# run-*.lock cleanup
def test_remove_run_keeps_lock_file(tmp_path, monkeypatch):
    """Unlinking the lock under a live flock holder reopens the double-spawn
    window: the next `serve` creates a fresh inode and locks that instead."""
    monkeypatch.setattr(lc, "runtime_dir", lambda: tmp_path)
    lc.write_run("127.0.0.1", 8080, {"pid": 1, "host": "127.0.0.1", "port": 8080})
    lc._run_lock("127.0.0.1", 8080).write_text("")      # what _run_locked leaves
    lc._remove_run("127.0.0.1", 8080)
    assert not lc.run_path("127.0.0.1", 8080).exists()
    assert lc._run_lock("127.0.0.1", 8080).exists()


def test_remove_run_if_pid_spares_a_newer_runfile(tmp_path, monkeypatch):
    """A `serve` that won the guard while stop() was killing the old process
    owns the runfile now; stop() must not delete it."""
    monkeypatch.setattr(lc, "runtime_dir", lambda: tmp_path)
    lc.write_run("127.0.0.1", 8080, {"pid": 222, "host": "127.0.0.1", "port": 8080})
    lc._remove_run_if_pid("127.0.0.1", 8080, 111)       # we killed 111, not 222
    assert lc.read_run("127.0.0.1", 8080)["pid"] == 222
    lc._remove_run_if_pid("127.0.0.1", 8080, 222)
    assert not lc.run_path("127.0.0.1", 8080).exists()


def test_stop_does_not_delete_a_server_started_during_the_kill(
        tmp_path, monkeypatch, capsys):
    """stop() reads pid 111, kills it, and while it waits a `serve` writes its
    own runfile for pid 222. The surviving server must stay visible."""
    monkeypatch.setattr(lc, "runtime_dir", lambda: tmp_path)
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    monkeypatch.setattr(lc, "_maybe_stop_auto_menubar", lambda: None)
    monkeypatch.setattr(lc.os, "killpg", lambda *a: None)
    lc.write_run("127.0.0.1", 8080, {"pid": 111, "pgid": 111,
                                     "host": "127.0.0.1", "port": 8080})

    def _wait_gone(pid, timeout):
        lc.write_run("127.0.0.1", 8080, {"pid": 222, "pgid": 222,
                                         "host": "127.0.0.1", "port": 8080})
        return True

    monkeypatch.setattr(lc, "_wait_gone", _wait_gone)
    assert lc.stop("127.0.0.1", 8080) == 0
    assert lc.read_run("127.0.0.1", 8080)["pid"] == 222


def test_spawn_guard_announces_contention_once(tmp_path, monkeypatch):
    """stop() can hold the guard through its kill wait (~20s); a serve/stop
    arriving meanwhile must say why it stalled instead of blocking silently -
    and stay quiet when the lock is free."""
    import fcntl

    monkeypatch.setattr(lc, "runtime_dir", lambda: tmp_path)
    calls = []
    with open(lc._run_lock("127.0.0.1", 8080), "w") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX)

        def on_wait():
            calls.append("waited")
            fcntl.flock(holder.fileno(), fcntl.LOCK_UN)   # let the waiter in

        with lc._spawn_guard_lock("127.0.0.1", 8080, on_wait=on_wait):
            pass
    assert calls == ["waited"]

    with lc._spawn_guard_lock("127.0.0.1", 8080,
                              on_wait=lambda: calls.append("free")):
        pass
    assert calls == ["waited"]                # uncontended: no message


# auto-raised menu bar follows the last server down
def test_menubar_run_auto_flag_round_trip():
    lc.write_menubar_run(123)
    assert lc.menubar_is_auto() is False                # manual by default
    lc.write_menubar_run(123, auto=True)
    assert lc.menubar_is_auto() is True


def test_start_menubar_auto_flag_reaches_child_argv(monkeypatch):
    monkeypatch.setattr(lc, "menubar_alive", lambda: False)
    monkeypatch.setattr(
        lc.procname, "menubar_bundle",
        lambda cluster=None, *, retry=False, repair=False: "/app/gmlx.app/Contents/MacOS/gmlx")
    spawned = []

    def fake_popen(argv, **kw):
        spawned.append(argv)
        return _FakeProc(pid=777)

    monkeypatch.setattr(lc.subprocess, "Popen", fake_popen)
    assert lc.start_menubar(auto=True) == 0
    assert "--auto-raised" in spawned[0]
    assert lc.menubar_is_auto() is True
    lc.remove_menubar_run()
    assert lc.start_menubar() == 0                      # manual: no flag recorded
    assert "--auto-raised" not in spawned[1]
    assert lc.menubar_is_auto() is False


def _stoppable_run(monkeypatch, port=8080):
    lc.write_run("127.0.0.1", port, {"pid": 555, "pgid": 555, "host": "127.0.0.1",
                                     "port": port, "managed_by": "detach"})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    monkeypatch.setattr(lc, "_wait_gone", lambda pid, timeout: True)
    monkeypatch.setattr(lc.os, "killpg", lambda pgid, sig: None)


def test_stop_last_server_stops_auto_menubar(monkeypatch, capsys):
    _stoppable_run(monkeypatch)
    monkeypatch.setattr(lc, "menubar_alive", lambda: True)
    stopped = []
    monkeypatch.setattr(lc, "stop_menubar", lambda: stopped.append(1) or True)
    lc.write_menubar_run(777, auto=True)
    assert lc.stop("127.0.0.1", 8080) == 0
    assert stopped == [1]
    assert "auto-raised menu bar" in capsys.readouterr().out


def test_stop_keeps_manual_menubar(monkeypatch):
    _stoppable_run(monkeypatch)
    monkeypatch.setattr(lc, "menubar_alive", lambda: True)
    stopped = []
    monkeypatch.setattr(lc, "stop_menubar", lambda: stopped.append(1) or True)
    lc.write_menubar_run(777)                           # manual launch
    assert lc.stop("127.0.0.1", 8080) == 0
    assert stopped == []                                # its owner asked for it


def test_stop_keeps_auto_menubar_while_servers_remain(monkeypatch):
    _stoppable_run(monkeypatch)
    lc.write_run("127.0.0.1", 8090, {"pid": 556, "host": "127.0.0.1", "port": 8090})
    monkeypatch.setattr(lc, "menubar_alive", lambda: True)
    stopped = []
    monkeypatch.setattr(lc, "stop_menubar", lambda: stopped.append(1) or True)
    lc.write_menubar_run(777, auto=True)
    assert lc.stop("127.0.0.1", 8080) == 0
    assert stopped == []                                # 8090 still wants the bar


def _restartable_run(monkeypatch):
    _stoppable_run(monkeypatch)
    run = lc.read_run("127.0.0.1", 8080)
    lc.write_run("127.0.0.1", 8080, {**run, "argv": ["serve", "--models-dir", "/m"]})
    monkeypatch.setattr(lc, "menubar_alive", lambda **kw: True)
    signalled = []
    monkeypatch.setattr(lc.os, "kill", lambda pid, sig: signalled.append(pid))
    return signalled


@pytest.mark.parametrize("started", [0, 1])
def test_restart_from_the_auto_menubar_keeps_the_bar(monkeypatch, started):
    """The real stop runs: a bar that runs the restart must not stop itself."""
    signalled = _restartable_run(monkeypatch)
    lc.write_menubar_run(os.getpid(), auto=True)
    monkeypatch.setattr(lc, "launch_detached", lambda *a, **kw: started)
    assert lc.restart("127.0.0.1", 8080) == started
    assert signalled == []
    assert lc.menubar_run_path().exists()
    assert lc.menubar_is_auto()


def test_restart_keeps_an_auto_menubar_up_across_the_stop(monkeypatch):
    signalled = _restartable_run(monkeypatch)
    lc.write_menubar_run(777, auto=True)
    monkeypatch.setattr(lc, "launch_detached", lambda *a, **kw: 0)
    assert lc.restart("127.0.0.1", 8080) == 0
    assert signalled == []
    assert lc.menubar_run_path().exists()


def test_a_failed_restart_stops_an_auto_menubar_it_does_not_run_in(monkeypatch):
    signalled = _restartable_run(monkeypatch)
    lc.write_menubar_run(777, auto=True)
    monkeypatch.setattr(lc, "launch_detached", lambda *a, **kw: 1)
    assert lc.restart("127.0.0.1", 8080) == 1
    assert signalled == [777]
    assert not lc.menubar_run_path().exists()


# stale runfiles: identified with a reason, never ambiguous, cleared by stop
def _live_by_pid(monkeypatch, live_pids):
    monkeypatch.setattr(lc, "pid_alive", lambda pid: pid in live_pids)
    monkeypatch.setattr(lc, "identity_ok",
                        lambda run: run.get("pid") in live_pids)


def test_stale_reason_names_the_cause(monkeypatch):
    monkeypatch.setattr(lc, "pid_alive", lambda pid: pid == 500)
    monkeypatch.setattr(lc, "_proc_cmdline", lambda pid: "/usr/bin/vim notes.txt")
    assert lc.stale_reason({"pid": 400, "port": 1}) == "pid 400 exited"
    assert lc.stale_reason({"pid": 500, "port": 1}) == \
        "pid 500 is now another process (vim)"
    assert lc.stale_reason({"pid": None, "port": 1}) == "no pid recorded"
    assert lc.stale_reason(None) == "unreadable runfile"
    assert lc.stale_reason({"pid": 400, "managed_by": "launchd"}) is None
    monkeypatch.setattr(lc, "_proc_cmdline", lambda pid: "gmlx serve --port 1")
    assert lc.stale_reason({"pid": 500, "port": 1}) is None


def test_classify_and_prune_keep_the_live_server(monkeypatch):
    import time
    lc.write_run("127.0.0.1", 9001, {"pid": 11, "host": "127.0.0.1", "port": 9001,
                                     "started_at": time.time() - 3 * 86400})
    lc.write_run("127.0.0.1", 9002, {"pid": 22, "host": "127.0.0.1", "port": 9002,
                                     "started_at": time.time() - 90})
    _live_by_pid(monkeypatch, {22})
    live, stale = lc.classify_runs()
    assert [r["port"] for r in live] == [9002]
    assert [(r["port"], r["stale_reason"], r["age"]) for r in stale] == \
        [(9001, "pid 11 exited", "started 3d ago")]
    assert lc.auto_target(None, None) == ("127.0.0.1", 9002)      # live wins
    removed = lc.prune_stale_runs()
    assert [r["port"] for r in removed] == [9001]
    assert [r["port"] for r in lc.list_runs()] == [9002]
    assert lc.prune_stale_runs() == []


def test_prune_respects_a_runfile_rewritten_by_a_new_serve(monkeypatch):
    lc.write_run("127.0.0.1", 9001, {"pid": 11, "host": "127.0.0.1", "port": 9001})
    _live_by_pid(monkeypatch, set())
    # a serve wins the spawn guard and writes a live runfile between the
    # classification and the removal
    real_read = lc.read_run

    def rewrite_then_read(host, port):
        lc.write_run(host, port, {"pid": 33, "host": host, "port": port})
        _live_by_pid(monkeypatch, {33})
        return real_read(host, port)

    monkeypatch.setattr(lc, "read_run", rewrite_then_read)
    assert lc.prune_stale_runs() == []
    assert real_read("127.0.0.1", 9001)["pid"] == 33


def test_bare_stop_clears_stale_then_stops_the_live_one(monkeypatch, capsys):
    import gmlx.serve.server as srv
    lc.write_run("127.0.0.1", 9001, {"pid": 11, "host": "127.0.0.1", "port": 9001})
    lc.write_run("127.0.0.1", 9002, {"pid": 22, "host": "127.0.0.1", "port": 9002})
    lc.write_run("127.0.0.1", 9003, {"pid": 33, "host": "127.0.0.1", "port": 9003})
    _live_by_pid(monkeypatch, {22})
    stopped = []
    monkeypatch.setattr(lc, "stop", lambda h, p, timeout: stopped.append(p) or 0)
    assert srv._cmd_stop([]) == 0
    err = capsys.readouterr().err
    assert "cleared 2 stale runfiles" in err and "9001" in err and "9003" in err
    assert "pid 11 exited" in err
    assert stopped == [9002]                                     # not ambiguous
    assert [r["port"] for r in lc.list_runs()] == [9002]


def test_stop_stale_signals_nothing(monkeypatch, capsys):
    import gmlx.serve.server as srv
    lc.write_run("127.0.0.1", 9001, {"pid": 11, "host": "127.0.0.1", "port": 9001})
    lc.write_run("127.0.0.1", 9002, {"pid": 22, "host": "127.0.0.1", "port": 9002})
    _live_by_pid(monkeypatch, {22})
    monkeypatch.setattr(lc, "stop", lambda *a, **k: pytest.fail("must not signal"))
    assert srv._cmd_stop(["--stale"]) == 0
    assert "cleared 1 stale runfile:" in capsys.readouterr().out
    assert [r["port"] for r in lc.list_runs()] == [9002]
    assert srv._cmd_stop(["--stale"]) == 0
    assert "no stale runfiles" in capsys.readouterr().out


def test_bare_status_lists_stale_with_reason(monkeypatch, capsys):
    import json
    import gmlx.serve.server as srv
    lc.write_run("127.0.0.1", 9001, {"pid": 11, "host": "127.0.0.1", "port": 9001,
                                     "managed_by": "detach"})
    lc.write_run("127.0.0.1", 9002, {"pid": 22, "host": "127.0.0.1", "port": 9002,
                                     "managed_by": "detach", "started_at": 0})
    _live_by_pid(monkeypatch, {11})
    monkeypatch.setattr(lc, "_health_ok", lambda h, p, timeout=1.5: True)
    assert srv._cmd_status([]) == 0                             # the live one
    out = capsys.readouterr().out
    assert "http://127.0.0.1:9001: up" in out
    assert "stale runfile 127.0.0.1:9002: pid 22 exited" in out
    assert "gmlx stop --stale" in out
    assert [r["port"] for r in lc.list_runs()] == [9001, 9002]  # status clears nothing
    # explicit target on the stale one: the reason, not just "not running"
    assert srv._cmd_status(["--port", "9002"]) == 3
    assert "not running (stale runfile: pid 22 exited" in capsys.readouterr().out
    # json: live servers plus the stale list, only when several runfiles
    lc.write_run("127.0.0.1", 9003, {"pid": 33, "host": "127.0.0.1", "port": 9003,
                                     "managed_by": "detach"})
    _live_by_pid(monkeypatch, {11, 33})
    assert srv._cmd_status(["--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [s["port"] for s in doc["servers"]] == [9001, 9003]
    assert [s["port"] for s in doc["stale"]] == [9002]


# source stamp: the runfile records the tree the server booted with, so a
# later `status`/`launch` (running the new code) can flag a stale server
def _stamp_tree(tmp_path):
    pkg = tmp_path / "pkg"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "sub" / "m.py").write_text("")
    os.utime(pkg / "__init__.py", (1000.0, 1000.0))
    os.utime(pkg / "sub" / "m.py", (1001.0, 1001.0))
    return pkg


def test_source_stamp_counts_and_newest_mtime(monkeypatch, tmp_path):
    pkg = _stamp_tree(tmp_path)
    monkeypatch.setattr(lc, "_source_root", lambda: pkg)
    assert lc.source_stamp() == {"files": 2, "newest_mtime": 1001.0}


def test_source_changed_detects_edit_add_delete(monkeypatch, tmp_path):
    pkg = _stamp_tree(tmp_path)
    monkeypatch.setattr(lc, "_source_root", lambda: pkg)
    run = {"source_stamp": lc.source_stamp()}
    assert lc.source_changed(run) is False

    os.utime(pkg / "sub" / "m.py", (3000.0, 3000.0))     # in-place edit
    assert lc.source_changed(run) is True
    os.utime(pkg / "sub" / "m.py", (1001.0, 1001.0))
    assert lc.source_changed(run) is False

    extra = pkg / "extra.py"                             # added file, older mtime
    extra.write_text("")
    os.utime(extra, (900.0, 900.0))
    assert lc.source_changed(run) is True
    extra.unlink()
    assert lc.source_changed(run) is False

    (pkg / "sub" / "m.py").unlink()                      # deletion
    assert lc.source_changed(run) is True


def test_source_changed_unknown_without_stamp():
    # Pre-stamp runfiles (older servers) must read unknown, never stale.
    assert lc.source_changed(None) is None
    assert lc.source_changed({}) is None
    assert lc.source_changed({"source_stamp": "bogus"}) is None


def test_stamp_run_refreshes_and_noops_without_runfile(monkeypatch, tmp_path):
    pkg = _stamp_tree(tmp_path)
    monkeypatch.setattr(lc, "_source_root", lambda: pkg)
    lc.stamp_run("127.0.0.1", 9001)                      # unmanaged: no runfile
    assert lc.read_run("127.0.0.1", 9001) is None
    old = {"files": 0, "newest_mtime": 0}
    lc.write_run("127.0.0.1", 9001, {"pid": 11, "source_stamp": old})
    lc.stamp_run("127.0.0.1", 9001)                      # another server's runfile
    assert lc.read_run("127.0.0.1", 9001)["source_stamp"] == old
    lc.write_run("127.0.0.1", 9001, {
        "pid": None, "managed_by": "launchd", "source_stamp": old})
    lc.stamp_run("127.0.0.1", 9001)                      # not under --launchd
    assert lc.read_run("127.0.0.1", 9001)["source_stamp"] == old
    lc.stamp_run("127.0.0.1", 9001, launchd=True)        # launchd respawn refresh
    run = lc.read_run("127.0.0.1", 9001)
    assert run["source_stamp"] == lc.source_stamp()
    assert lc.source_changed(run) is False
    lc.write_run("127.0.0.1", 9001, {"pid": os.getpid(), "source_stamp": old})
    lc.stamp_run("127.0.0.1", 9001)                      # a background start's child
    assert lc.read_run("127.0.0.1", 9001)["source_stamp"] == lc.source_stamp()


def test_a_launchd_respawn_records_the_config_file_it_read(tmp_path):
    """launchd starts the agent again at a login with no gmlx command around
    it. After a retarget, the server reads the file that its --config link
    leads to now and keeps that file's key, so the runfile names that file."""
    import gmlx.commands.launch as launch
    dots = tmp_path / "dots"
    dots.mkdir()
    (dots / "a.yaml").write_text("server:\n  api_key: key-A\n")
    (dots / "b.yaml").write_text("server:\n  api_key: key-B\n")
    link = tmp_path / "gmlx.yaml"
    link.symlink_to(dots / "a.yaml")
    lc.write_run("127.0.0.1", 8080, {
        "pid": None, "host": "127.0.0.1", "port": 8080, "managed_by": "launchd",
        "config_abspath": str(dots / "a.yaml"), "config_given": str(link),
        "config_reloaded": str(dots / "a.yaml"), "api_key_set": True})
    link.unlink()
    link.symlink_to(dots / "b.yaml")
    lc.stamp_run("127.0.0.1", 8080, config_given=str(link),
                 config_real=os.path.realpath(link), launchd=True)
    run = lc.read_run("127.0.0.1", 8080)
    assert run["config_abspath"] == str(dots / "b.yaml")
    # A reload of the earlier start no longer describes this server.
    assert "config_reloaded" not in run
    assert launch._runfile_key("127.0.0.1", 8080) == "key-B"
    assert launch._served_config("127.0.0.1", 8080)[0] == str(dots / "b.yaml")
    # A server with another --config on this port leaves the record as it is.
    lc.stamp_run("127.0.0.1", 8080, config_given=str(tmp_path / "other.yaml"),
                 config_real=str(dots / "a.yaml"), launchd=True)
    assert lc.read_run("127.0.0.1", 8080)["config_abspath"] == str(dots / "b.yaml")


def test_a_bare_start_records_the_default_config_in_its_runfile(tmp_path):
    """An older gmlx installed a headless agent with no --config when no
    config existed. After gmlx init, launchd starts it again and it reads the
    default config, so its runfile names that file, and launch reads the key
    and the profiles from it."""
    import gmlx.commands.launch as launch
    conf = tmp_path / "gmlx.yaml"
    conf.write_text("server:\n  api_key: key-A\n"
                    "profiles:\n  mine:\n    load: {max_kv_size: 4096}\n")
    real = os.path.realpath(conf)
    bare = ["/app/gmlx-agent", "serve", "--host", "127.0.0.1", "--port", "8080",
            "--foreground", "--launchd"]
    lc.write_run("127.0.0.1", 8080, {
        "pid": None, "host": "127.0.0.1", "port": 8080, "managed_by": "launchd",
        "config_abspath": None, "argv": bare})
    # A server with a --config on this port leaves the record as it is.
    lc.stamp_run("127.0.0.1", 8080, config_given=str(conf), config_real=real,
                 launchd=True)
    assert lc.read_run("127.0.0.1", 8080)["config_abspath"] is None
    lc.stamp_run("127.0.0.1", 8080, config_given=str(conf), config_real=real, bare=True,
                 launchd=True)
    run = lc.read_run("127.0.0.1", 8080)
    assert (run["config_given"], run["config_abspath"]) == (str(conf), real)
    assert lc.reload_config_path(run) == real
    assert launch._runfile_key("127.0.0.1", 8080) == "key-A"
    served = launch._served_config("127.0.0.1", 8080)
    assert served is not None and served[0] == real
    assert not launch._profile_keeps_window(served, "m1@mine")
    # A start that names a model folder reads no config.
    folder = [*bare[:2], "--models-dir", str(tmp_path), *bare[2:]]
    lc.write_run("127.0.0.1", 8080, {
        "pid": None, "host": "127.0.0.1", "port": 8080, "managed_by": "launchd",
        "config_abspath": None, "argv": folder})
    lc.stamp_run("127.0.0.1", 8080, config_given=str(conf), config_real=real, bare=True,
                 launchd=True)
    run = lc.read_run("127.0.0.1", 8080)
    assert run["config_abspath"] is None and "config_given" not in run


def test_a_login_agent_of_an_older_gmlx_records_its_config_link(tmp_path):
    """An older gmlx recorded the --config of a login agent only in its argv,
    and recorded the link as config_abspath. The first start of the agent
    with this gmlx records the link and the file it leads to, so launch reads
    the key and a reload is recorded."""
    import gmlx.commands.launch as launch
    dots = tmp_path / "dots"
    dots.mkdir()
    (dots / "a.yaml").write_text("server:\n  api_key: key-A\n")
    link = tmp_path / "gmlx.yaml"
    link.symlink_to(dots / "a.yaml")
    real = os.path.realpath(link)
    argv = ["/app/gmlx-agent", "serve", "--config", str(link), "--host", "127.0.0.1",
            "--port", "8080", "--foreground", "--launchd"]
    old = {"pid": None, "host": "127.0.0.1", "port": 8080, "managed_by": "launchd",
           "config_abspath": str(link), "argv": argv, "api_key_set": True}
    lc.write_run("127.0.0.1", 8080, old)
    assert launch._runfile_key("127.0.0.1", 8080) is None
    # A server with another --config on this port leaves the record as it is.
    lc.stamp_run("127.0.0.1", 8080, config_given=str(tmp_path / "other.yaml"),
                 config_real=real, launchd=True)
    assert "config_given" not in lc.read_run("127.0.0.1", 8080)
    lc.stamp_run("127.0.0.1", 8080, config_given=str(link), config_real=real,
                 launchd=True)
    run = lc.read_run("127.0.0.1", 8080)
    assert (run["config_given"], run["config_abspath"]) == (str(link), real)
    assert launch._runfile_key("127.0.0.1", 8080) == "key-A"
    lc.note_config_reload("127.0.0.1", 8080, config_given=str(link), config_real=real,
                          launchd=True)
    assert lc.read_run("127.0.0.1", 8080)["config_reloaded"] == real


def test_a_second_server_on_the_bind_leaves_the_record_of_the_first(tmp_path):
    """A second server on the bind of a running one writes its boot record
    before its bind fails. The running server keeps the key of the file it
    read at its start, so its record stays as it is."""
    import gmlx.commands.launch as launch
    dots = tmp_path / "dots"
    dots.mkdir()
    (dots / "a.yaml").write_text("server:\n  api_key: key-A\n")
    (dots / "b.yaml").write_text("server:\n  api_key: key-B\n")
    link = tmp_path / "gmlx.yaml"
    link.symlink_to(dots / "b.yaml")
    a_real, b_real = os.path.realpath(dots / "a.yaml"), os.path.realpath(link)
    argv = ["/py", "-m", "gmlx", "serve", "--config", str(link), "--host",
            "127.0.0.1", "--port", "8080", "--foreground"]
    first = {"host": "127.0.0.1", "port": 8080, "config_given": str(link),
             "config_abspath": a_real, "config_reloaded": a_real,
             "api_key_set": True, "source_stamp": {"files": 0, "newest_mtime": 0}}
    bare = ["/app/gmlx-agent", "serve", "--host", "127.0.0.1", "--port", "8080",
            "--foreground", "--launchd"]
    for run in ({**first, "pid": os.getppid(), "managed_by": "detach", "argv": argv},
                {**first, "pid": None, "managed_by": "launchd", "argv": argv},
                {"pid": None, "host": "127.0.0.1", "port": 8080,
                 "managed_by": "launchd", "config_abspath": None, "argv": bare}):
        lc.write_run("127.0.0.1", 8080, run)
        before = lc.read_run("127.0.0.1", 8080)
        lc.stamp_run("127.0.0.1", 8080, config_given=str(link), config_real=b_real)
        lc.stamp_run("127.0.0.1", 8080, config_given=str(link), config_real=b_real,
                     bare=True)
        lc.note_config_reload("127.0.0.1", 8080, config_given=str(link),
                              config_real=b_real)
        assert lc.read_run("127.0.0.1", 8080) == before
    lc.write_run("127.0.0.1", 8080, {**first, "pid": None, "managed_by": "launchd",
                                     "argv": argv})
    assert launch._runfile_key("127.0.0.1", 8080) == "key-A"


def test_status_notes_stale_source(monkeypatch, capsys):
    lc.write_run("127.0.0.1", 9001, {
        "pid": 11, "host": "127.0.0.1", "port": 9001, "managed_by": "detach",
        "source_stamp": {"files": 1, "newest_mtime": 1.0}})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    monkeypatch.setattr(lc, "_health_ok", lambda h, p, timeout=1.5: True)
    monkeypatch.setattr(lc, "_served_model_count", lambda h, p, key=None: 1)
    monkeypatch.setattr(lc, "source_stamp",
                        lambda: {"files": 2, "newest_mtime": 2.0})
    assert lc.status("127.0.0.1", 9001) == 0
    out = capsys.readouterr().out
    assert "source changed on disk" in out and "gmlx restart" in out

    monkeypatch.setattr(lc, "source_stamp",
                        lambda: {"files": 1, "newest_mtime": 1.0})
    assert lc.status("127.0.0.1", 9001) == 0
    assert "source changed" not in capsys.readouterr().out


@pytest.mark.parametrize("config, hint", [
    ("default", "add a model: gmlx pull"),
    ("my gmlx.yaml", "add a model: gmlx pull --config '{tmp}/my gmlx.yaml'"),
    ("gone.yaml", "the config it started with, {tmp}/gone.yaml, is gone, so run gmlx "
                  "restart for the steps"),
    (None, "add a GGUF to a --models-dir folder, then run gmlx restart")])
def test_status_with_no_models_says_how_to_add_one(monkeypatch, capsys, tmp_path,
                                                   config, hint):
    """gmlx pull names the server's config when it would not find it, and a
    config that is gone gets the restart step instead."""
    import gmlx.config as cfgmod

    default = tmp_path / "gmlx.yaml"
    default.write_text("server: {}\n")
    (tmp_path / "my gmlx.yaml").write_text("server: {}\n")
    monkeypatch.setattr(cfgmod, "default_config_paths",
                        lambda note_local=True: [default])
    if config == "default":
        config = str(default)
    elif config:
        config = str(tmp_path / config)
    hint = hint.format(tmp=tmp_path)
    lc.write_run("127.0.0.1", 9001, {
        "pid": 11, "host": "127.0.0.1", "port": 9001, "managed_by": "detach",
        "config_abspath": config})
    monkeypatch.setattr(lc, "identity_ok", lambda run: True)
    monkeypatch.setattr(lc, "_health_ok", lambda h, p, timeout=1.5: True)
    monkeypatch.setattr(lc, "_served_model_count", lambda h, p, key=None: 0)
    assert lc.status("127.0.0.1", 9001) == 0
    assert f"  0 models served: requests will 404 - {hint}\n" in capsys.readouterr().out


def test_a_gmlx_package_in_the_current_folder_never_runs(monkeypatch, tmp_path):
    """A container client can write gmlx/__init__.py into a shared project.
    A server or menu bar spawned from that folder must still run the
    installed gmlx."""
    proj = tmp_path / "proj"
    (proj / "gmlx").mkdir(parents=True)
    marker = tmp_path / "planted-code-ran"
    (proj / "gmlx" / "__init__.py").write_text(
        f"open({str(marker)!r}, 'w').write('x')\n")
    (proj / "gmlx" / "__main__.py").write_text("")
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    env = {**os.environ, "PYTHONPATH": root}
    argv = [*lc.procname.gmlx_argv(sys.executable), "--version"]
    r = subprocess.run(argv, cwd=proj, env=env, capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr.decode()[-500:]
    assert not marker.exists()
    monkeypatch.setattr(lc.procname, "agent_trampoline",
                        lambda cluster=None: "/app/gmlx.app/Contents/MacOS/gmlx-agent")
    for built in (lc.child_argv([]), lc._agent_entry()):
        assert built is not None
        assert built[1:4] == ["-P", "-m", "gmlx"] or built[0].endswith("-agent")


def test_a_replayed_argv_from_an_older_gmlx_gets_safe_path(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    seen = []
    monkeypatch.setattr(lc.procname, "named_python", lambda: "/stub")
    monkeypatch.setattr(lc.subprocess, "Popen",
                        lambda argv, **kw: seen.append(argv) or _FakeProc(pid=4244))
    lc._spawn_detached(["/stub", "-m", "gmlx", "serve", "--foreground"],
                       host="127.0.0.1", port=8080)
    assert seen == [["/stub", "-P", "-m", "gmlx", "serve", "--foreground"]]
    assert lc.procname.with_safe_path(["/x", "-P", "-m", "gmlx"]) == ["/x", "-P", "-m", "gmlx"]


def test_restart_keeps_a_server_whose_config_is_gone(monkeypatch, capsys, tmp_path):
    """A config that is gone needs to be put back, not fixed, and the path
    shows with ~ so that a notification keeps the step."""
    monkeypatch.setenv("HOME", str(tmp_path))
    conf = tmp_path / "configs" / "gmlx.yaml"
    _old_run(["--config", str(conf)], config_abspath=str(conf))
    calls = _restart_spies(monkeypatch)
    assert lc.restart("127.0.0.1", 8080) == 1
    assert calls == {"stop": 0, "start": []}
    assert capsys.readouterr().err == (
        "error: ~/configs/gmlx.yaml, the config this server started with, is gone, so the "
        "server keeps running. Put the config file back, then run gmlx restart.\n")
    conf.mkdir(parents=True)
    assert lc.restart("127.0.0.1", 8080) == 1
    assert "~/configs/gmlx.yaml, the config this server started with, is not a file" in (
        capsys.readouterr().err)
