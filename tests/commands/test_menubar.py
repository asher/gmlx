#!/usr/bin/env python3
"""The macOS menu-bar monitor's testable core: the `poll` snapshot (incl. the
401->key-required distinction), the pure `build_menu_model` row description, and the
rumps import guard. No rumps and no live server - urllib is faked, so this runs on any
platform. The rumps `App` wiring itself is GUI-only and not unit-exercised."""
from __future__ import annotations

import os
import types
import urllib.error

import pytest

import gmlx.commands.menubar as mb  # noqa: E402


class _Resp:
    def __init__(self, payload):
        self._b = payload

    def read(self):
        return self._b

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fake_urlopen(routes):
    """routes: {path-suffix: payload-bytes | HTTPError | URLError}. Matches on the
    request URL ending with the suffix."""
    def _open(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else req
        for suffix, val in routes.items():
            if url.endswith(suffix):
                if isinstance(val, Exception):
                    raise val
                return _Resp(val)
        raise urllib.error.URLError("no route")
    return _open


# poll
def test_poll_up_with_resident(monkeypatch):
    metrics = b'{"server": {"resident_models": [{"ids": ["qwen3"], ' \
              b'"footprint_bytes": 4100000000}]}}'
    monkeypatch.setattr(mb.urllib.request, "urlopen",
                        _fake_urlopen({"/health": b"{}", "/v1/metrics": metrics}))
    snap = mb.poll("http://127.0.0.1:8080")
    assert snap["reachable"] is True
    assert snap["auth_required"] is False
    assert snap["resident"][0]["ids"] == ["qwen3"]


def test_poll_down(monkeypatch):
    monkeypatch.setattr(mb.urllib.request, "urlopen",
                        _fake_urlopen({"/health": urllib.error.URLError("refused")}))
    snap = mb.poll("http://127.0.0.1:8080")
    assert snap["reachable"] is False and snap["resident"] == []


def test_poll_401_is_up_key_required(monkeypatch):
    err = urllib.error.HTTPError("http://x/v1/metrics", 401, "unauth", {}, None)
    monkeypatch.setattr(mb.urllib.request, "urlopen",
                        _fake_urlopen({"/health": b"{}", "/v1/metrics": err}))
    snap = mb.poll("http://127.0.0.1:8080")
    assert snap["reachable"] is True          # /health answered -> up
    assert snap["auth_required"] is True       # 401 on metrics -> key required, not down


# build_menu_model
def _snap(**kw):
    base = dict(url="http://127.0.0.1:8080", reachable=True, auth_required=False,
                resident=[], error=None)
    base.update(kw)
    return base


def test_menu_down_offers_no_controls():
    m = mb.build_menu_model(_snap(reachable=False), None)
    assert m["state"] == "down" and m["title"].endswith("○")
    assert m["can_stop"] is False and m["can_reload"] is False
    assert m["can_start"] is False               # no runfile => nothing to relaunch from
    assert m["models_header"] is None            # header already says down - no models line


def test_menu_down_with_runfile_offers_start():
    # a crashed detached server leaves its runfile (with the relaunch argv) behind
    run = {"pid": 5, "port": 8080, "managed_by": "detach", "argv": ["x"],
           "log": "/tmp/s.log"}
    m = mb.build_menu_model(_snap(reachable=False), run)
    assert m["state"] == "down"
    assert m["can_start"] is True                # offer to (re)start it from the runfile
    assert m["can_restart"] is False             # "Start", not "Restart", while it's down
    assert m["can_stop"] is False                # nothing to stop
    assert m["models_header"] is None            # still no "Loaded models - server down"


def test_a_down_server_with_a_login_record_offers_start_from_it():
    """A failed login start leaves no runfile, so the record is all that
    Start and Open logs have."""
    rec = {"argv": ["/py", "-m", "gmlx", "serve"], "host": "127.0.0.1",
           "port": 8080, "log": "/logs/127.0.0.1-8080.log"}
    m = mb.build_menu_model(_snap(reachable=False), None, autostart=rec)
    assert m["can_start"] is True and m["can_restart"] is False
    assert m["log"] == "/logs/127.0.0.1-8080.log"
    # An up server, or one a runfile names, does not start from the record.
    up = mb.build_menu_model(_snap(), None, autostart=rec)
    assert up["can_start"] is False and up["log"] is None
    run = {"pid": 1, "port": 8080, "managed_by": "detach", "log": "/r.log"}
    m = mb.build_menu_model(_snap(reachable=False), run, autostart=rec)
    assert m["can_start"] is False and m["log"] == "/r.log"


def test_menu_up_lists_models_and_controls():
    snap = _snap(resident=[{"ids": ["qwen3"], "footprint_bytes": 4_100_000_000,
                            "pinned": True},
                           {"ids": ["gemma"], "footprint_bytes": 2_000_000_000}])
    run = {"pid": 99, "port": 8080, "managed_by": "detach", "argv": ["x"],
           "log": "/tmp/s.log"}
    m = mb.build_menu_model(snap, run)
    assert m["state"] == "up" and "pid 99" in m["header"]
    assert [x["id"] for x in m["models"]] == ["qwen3", "gemma"]
    # 4_100_000_000 bytes = 3.8 GiB - sizes render binary-GB everywhere now.
    assert "pinned" in m["models"][0]["label"] and "3.8 GB" in m["models"][0]["label"]
    assert m["can_reload"] and m["can_stop"] and m["can_restart"]
    assert m["log"] == "/tmp/s.log"


def test_menu_empty_resident_note():
    m = mb.build_menu_model(_snap(resident=[]),
                            {"pid": 1, "port": 8080, "managed_by": "detach"})
    assert m["models"] == [] and "No models resident" in m["models_header"]


def test_menu_key_required_state():
    m = mb.build_menu_model(_snap(auth_required=True),
                            {"pid": 1, "port": 8080, "managed_by": "detach"})
    assert m["state"] == "key-required" and m["title"].endswith("◐")
    assert m["can_reload"] is False
    assert "api-key" in m["models_header"]


def test_menu_launchd_restart_not_stop():
    run = {"pid": None, "port": 9000, "managed_by": "launchd",
           "label": "com.gmlx.serve.server.x", "log": "/tmp/l.log"}
    m = mb.build_menu_model(_snap(url="http://127.0.0.1:9000"), run)
    assert m["can_stop"] is False           # launchd: stop is `service uninstall`
    assert m["can_restart"] is True         # but a kickstart restart is offered
    assert m["restart_kind"] == "launchd"


# api-key resolution: explicit wins; else the managed server's own config
def test_resolve_api_key_explicit_wins():
    assert mb.resolve_api_key("cli-key", {"api_key_set": True}) == "cli-key"


def test_resolve_api_key_skips_config_when_not_set():
    # api_key_set False => never even opens the config.
    assert mb.resolve_api_key(None, {"api_key_set": False,
                                     "config_abspath": "/nope.yaml"}) is None
    assert mb.resolve_api_key(None, None) is None


def test_resolve_api_key_reads_managed_config(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("server:\n  api_key: from-config\nmodels:\n  m:\n    path: /m.gguf\n")
    got = mb.resolve_api_key(None, {"api_key_set": True,
                                    "config_abspath": str(cfg)})
    assert got == "from-config"


# the rumps import guard (foreground GUI path): absent rumps => macOS-only msg, exit 2
def test_cmd_menubar_without_rumps(monkeypatch, capsys):
    import builtins
    real_import = builtins.__import__

    def _no_rumps(name, *a, **k):
        if name == "rumps":
            raise ImportError("no rumps")
        return real_import(name, *a, **k)

    import gmlx.serve.lifecycle as lc
    monkeypatch.setattr(lc, "auto_target", lambda h, p: ("127.0.0.1", 8080))
    monkeypatch.setattr(lc, "write_menubar_run", lambda *a, **k: None)
    monkeypatch.setattr(builtins, "__import__", _no_rumps)
    rc = mb.cmd_menubar(["--foreground"])
    assert rc == 2
    assert "macOS" in capsys.readouterr().err


def test_cmd_menubar_foreground_guard_discounts_own_pid(monkeypatch, capsys):
    """The already-running refusal must pass ignore_pid=os.getpid(): the
    detached parent records the child's pid before the child boots, and
    without the exemption every spawned bar refused its own record and died
    (`serve` and `launch menubar` printed success but no bar appeared)."""
    pytest.importorskip("rumps")
    import gmlx.serve.lifecycle as lc
    seen = {}

    def fake_alive(*, ignore_pid=None):
        seen["ignore_pid"] = ignore_pid
        return True                                   # someone else's bar

    monkeypatch.setattr(lc, "menubar_alive", fake_alive)
    rc = mb.cmd_menubar(["--foreground"])
    assert rc == 1
    assert seen["ignore_pid"] == os.getpid()
    assert "already running" in capsys.readouterr().err


# default (no --foreground) detaches via the lifecycle helper - no rumps import here
def test_cmd_menubar_background_delegates(monkeypatch, capsys):
    seen = {}
    import gmlx.serve.lifecycle as lc
    monkeypatch.setattr(lc, "gui_session_available", lambda: True)
    monkeypatch.setattr(lc, "start_menubar",
                        lambda extra=None: seen.update(extra=extra) or 0)
    rc = mb.cmd_menubar(["--interval", "9"])
    assert rc == 0
    # No explicit target -> the one bar tracks the primary; no --host/--port pinned.
    assert "--host" not in seen["extra"] and "--port" not in seen["extra"]
    assert seen["extra"][0] == "--interval" and float(seen["extra"][1]) == 9.0
    assert "monitoring the primary server" in capsys.readouterr().out


def test_cmd_menubar_background_explicit_url_pins(monkeypatch, capsys):
    """An explicit --url pins the bar to that server (passed through, and printed)."""
    seen = {}
    import gmlx.serve.lifecycle as lc
    monkeypatch.setattr(lc, "gui_session_available", lambda: True)
    monkeypatch.setattr(lc, "start_menubar",
                        lambda extra=None: seen.update(extra=extra) or 0)
    rc = mb.cmd_menubar(["--url", "http://127.0.0.1:9000"])
    assert rc == 0
    assert "--url" in seen["extra"] and "http://127.0.0.1:9000" in seen["extra"]
    assert "http://127.0.0.1:9000" in capsys.readouterr().out


def test_cmd_menubar_background_needs_gui(monkeypatch, capsys):
    import gmlx.serve.lifecycle as lc
    monkeypatch.setattr(lc, "gui_session_available", lambda: False)
    monkeypatch.setattr(lc, "auto_target", lambda h, p: ("127.0.0.1", 8080))
    rc = mb.cmd_menubar([])
    assert rc == 2
    assert "GUI session" in capsys.readouterr().err


# poll wires the Bearer header when a key is presented
def test_poll_sends_bearer(monkeypatch):
    seen = {}

    def _open(req, timeout=None):
        seen[req.full_url] = dict(req.header_items())
        return _Resp(b'{"server": {"resident_models": []}}')

    monkeypatch.setattr(mb.urllib.request, "urlopen", _open)
    mb.poll("http://127.0.0.1:8080", api_key="sekret")
    metrics_hdrs = next(h for u, h in seen.items() if u.endswith("/v1/metrics"))
    assert metrics_hdrs.get("Authorization") == "Bearer sekret"
    # /health is never authed
    health_hdrs = next(h for u, h in seen.items() if u.endswith("/health"))
    assert "Authorization" not in health_hdrs


# talk readiness (voice-chat item gating)
def test_poll_reads_talk_markers(monkeypatch):
    models = b'{"data": [{"id": "qwen3", "default": true}, ' \
             b'{"id": "whisper-turbo", "stt": true}, ' \
             b'{"id": "kokoro", "tts": true}]}'
    monkeypatch.setattr(mb.urllib.request, "urlopen", _fake_urlopen(
        {"/health": b"{}", "/v1/metrics": b"{}", "/v1/models": models}))
    snap = mb.poll("http://127.0.0.1:8080")
    assert snap["talk_ready"] is True
    assert snap["default_model"] == "qwen3"


def test_poll_talk_needs_both_services(monkeypatch):
    models = b'{"data": [{"id": "whisper-turbo", "stt": true}]}'  # stt only
    monkeypatch.setattr(mb.urllib.request, "urlopen", _fake_urlopen(
        {"/health": b"{}", "/v1/metrics": b"{}", "/v1/models": models}))
    assert mb.poll("http://127.0.0.1:8080")["talk_ready"] is False


def test_menu_can_talk_gating():
    m = mb.build_menu_model(_snap(talk_ready=True), None)
    assert m["can_talk"] is True
    assert mb.build_menu_model(_snap(), None)["can_talk"] is False
    assert mb.build_menu_model(
        _snap(talk_ready=True, auth_required=True), None)["can_talk"] is False
    assert mb.build_menu_model(
        _snap(talk_ready=True, reachable=False), None)["can_talk"] is False


def test_talk_label_names_the_model():
    # server default in the snapshot; talk.model override beats it; no model
    # known anywhere -> the generic label
    m = mb.build_menu_model(_snap(talk_ready=True, default_model="qwen3"), None)
    assert m["talk_label"] == "Talk to qwen3…"
    m = mb.build_menu_model(_snap(talk_ready=True, default_model="qwen3"),
                            None, talk_model="gemma-4")
    assert m["talk_label"] == "Talk to gemma-4…"
    assert mb.build_menu_model(_snap(talk_ready=True),
                               None)["talk_label"] == "Talk to model…"


def test_talk_model_from_config_reads_yaml(tmp_path):
    cfg = tmp_path / "gmlx.yaml"
    cfg.write_text("server: {port: 8080}\ntalk: {model: my-voice-model}\n")
    run = {"config_abspath": str(cfg)}
    assert mb.talk_model_from_config(run) == "my-voice-model"
    assert mb.talk_model_from_config(None) is None
    assert mb.talk_model_from_config({"config_abspath":
                                      str(tmp_path / "nope.yaml")}) is None


def test_talk_command_file_is_executable_stub(tmp_path):
    path = mb.talk_command_file("gmlx talk --base-url http://h:1/v1",
                                str(tmp_path))
    assert path.endswith(".command")
    assert os.access(path, os.X_OK)
    body = open(path).read()
    assert body.startswith("#!/bin/zsh\n")
    assert "exec gmlx talk --base-url http://h:1/v1" in body


def _fake_run(script):
    """subprocess.run stand-in: returncode looked up by argv head (`pgrep` or
    `open -a iTerm` or `open`, by the program's name), default 0. Records
    every argv."""
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        words = [os.path.basename(argv[0]), *argv[1:]]
        head = " ".join(words[:3]) if words[:2] == ["open", "-a"] else words[0]
        return types.SimpleNamespace(returncode=script.get(head, 0))

    return run, calls


def test_open_talk_terminal_prefers_running_iterm(tmp_path):
    run, calls = _fake_run({"pgrep": 0})           # iTerm2 running
    mb.open_talk_terminal("gmlx talk", run=run, directory=str(tmp_path))
    assert calls[0][0] == "/usr/bin/pgrep"
    assert calls[1][:3] == ["/usr/bin/open", "-a", "iTerm"]  # handed to iTerm explicitly
    assert len(calls) == 2                         # no fallback needed


def test_open_talk_terminal_default_handler_and_fallback(tmp_path):
    run, calls = _fake_run({"pgrep": 1})           # iTerm2 not running
    mb.open_talk_terminal("gmlx talk", run=run, directory=str(tmp_path))
    assert [c[0] for c in calls] == ["/usr/bin/pgrep", "/usr/bin/open"]
    assert calls[1][1].endswith(".command")        # plain open -> default term

    run, calls = _fake_run({"pgrep": 0, "open -a iTerm": 1})   # -a failed
    mb.open_talk_terminal("gmlx talk", run=run, directory=str(tmp_path))
    assert calls[2][0] == "/usr/bin/open" and calls[2][1].endswith(".command")


def test_the_menu_bar_runs_its_programs_by_full_path(tmp_path, monkeypatch):
    """The bar keeps the PATH of the shell that started it, and a folder on
    that PATH can be a project folder that a container client writes. So
    the bar, and the lifecycle helpers it calls, never look up a program
    on PATH."""
    import subprocess
    import threading

    import gmlx.serve.lifecycle as lifecycle
    planted = tmp_path / "proj" / ".venv" / "bin"
    planted.mkdir(parents=True)
    for name in ("open", "pgrep", "pbcopy", "launchctl", "ps", "sysctl"):
        (planted / name).write_text("#!/bin/sh\nexit 0\n")
        (planted / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{planted}:/usr/bin:/bin:/usr/sbin:/sbin")
    ran = []

    def run(argv, **kw):
        ran.append(argv[0])
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(subprocess, "run", run)
    mb.open_talk_terminal("gmlx talk", run=run, directory=str(tmp_path))
    app = mb._MenuBarApp.__new__(mb._MenuBarApp)
    app.url = "http://127.0.0.1:8080"
    app.host, app.port = "127.0.0.1", 8080
    app._spawn = lambda fn: fn()
    app._notify = mb.DownNotifier()
    app._restarting = threading.Event()
    app._runinfo = lambda: {"managed_by": "launchd", "label": "com.example.gmlx"}
    app._copy_url()
    app._open_text_editor(str(tmp_path / "gmlx.yaml"))
    app._restart()
    lifecycle._proc_cmdline(os.getpid())
    lifecycle.boot_time()
    monkeypatch.setattr(lifecycle.sys, "platform", "darwin")
    lifecycle.agent_loaded("com.example.gmlx")
    assert ran == ["/usr/bin/pgrep", "/usr/bin/open", "/usr/bin/pbcopy", "/usr/bin/open",
                   "/bin/launchctl", "/bin/ps", "/usr/sbin/sysctl", "/bin/launchctl"]


def test_no_program_of_the_menu_bar_comes_from_path():
    """Each program that the menu bar module, the lifecycle module and the
    process name module name in a call is a full path, also on paths the
    test above does not reach, such as the Accessibility prompt."""
    import ast
    import inspect

    import gmlx.serve.lifecycle as lifecycle
    import gmlx.serve.procname as procname
    for module in (mb, lifecycle, procname):
        for node in ast.walk(ast.parse(inspect.getsource(module))):
            if not (isinstance(node, ast.Call) and node.args
                    and isinstance(node.args[0], ast.List) and node.args[0].elts):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name not in ("run", "Popen", "check_output", "check_call", "call"):
                continue
            head = node.args[0].elts[0]
            program = (head.value if isinstance(head, ast.Constant)
                       else getattr(module, head.id, None) if isinstance(head, ast.Name)
                       else None)
            if isinstance(program, str):
                assert program.startswith("/"), (
                    f"{module.__name__} line {node.lineno} runs {program} from PATH")


def test_voice_session_line_cases():
    assert mb.voice_session_line({"error": "boom"}) == "Voice chat: boom"
    assert mb.voice_session_line({"muted": True}) == "Voice chat: muted"
    assert mb.voice_session_line({"state": "idle", "wake": "hey assistant"}) \
        == 'Voice chat: say "hey assistant"'
    assert mb.voice_session_line({"state": "listening", "wake": "hey"}) \
        == 'Voice chat: say "hey"'
    # busy states name the state; no wake phrase -> plain state too
    assert mb.voice_session_line({"state": "thinking", "wake": "hey"}) \
        == "Voice chat: thinking"
    assert mb.voice_session_line({"state": "idle"}) == "Voice chat: idle"


def test_menu_model_voice_session():
    snap = _snap(talk_ready=True, default_model="qwen3")
    sess = {"state": "speaking", "muted": False, "wake": "hey assistant",
            "error": None, "busy": True}
    m = mb.build_menu_model(snap, None, session=sess, volume=0.6)
    assert m["title"].endswith("🔊")               # state glyph in the bar
    assert m["can_talk"] is False                  # start item replaced
    ts = m["talk_session"]
    assert ts["busy"] is True and ts["muted"] is False and ts["error"] is None
    assert ts["line"] == "Voice chat: speaking"
    assert ts["has_memory"] is False               # plain brain: no memory menu
    assert ts["volume"] == 0.6                     # slider rides the session
    m = mb.build_menu_model(snap, None, session=sess)
    assert m["talk_session"]["volume"] is None     # no volume -> no slider

    m = mb.build_menu_model(snap, None,
                            session={"state": "listening", "muted": True,
                                     "wake": "hey", "error": None,
                                     "busy": False, "has_memory": True})
    assert m["title"].endswith("🔇")
    assert m["talk_session"]["line"] == "Voice chat: muted"
    assert m["talk_session"]["has_memory"] is True  # assistant brain: menu shown

    # no session -> no glyph, start item offered as before
    m = mb.build_menu_model(snap, None)
    assert m["talk_session"] is None and m["can_talk"] is True
    assert m["title"] == "gmlx ●"


def test_voice_session_snapshot_lifecycle():
    sess = mb._VoiceSession()
    assert sess.alive()                            # starting counts as alive
    s = sess.snapshot()
    assert s["state"] == "starting" and not s["busy"]

    class FakeMachine:
        state = "thinking"
        muted = False
    sess.loop = types.SimpleNamespace(m=FakeMachine())
    sess.starting = False
    sess.wake = "hey assistant"
    s = sess.snapshot()
    assert s["state"] == "thinking" and s["busy"] and s["wake"] == "hey assistant"
    assert s["has_memory"] is False                # no brain on the fake loop

    sess.loop = types.SimpleNamespace(
        m=FakeMachine(), brain=types.SimpleNamespace(memory=object()))
    assert sess.snapshot()["has_memory"] is True

    sess.lines.append("you: hi")
    sess.lines.append("  hello")
    assert sess.transcript() == "you: hi\n  hello"
    assert not sess.alive()                        # no thread, not starting


def test_no_talk_flags_covers_merged_settings():
    """Every attr _merged_settings reads must exist (and be unset) so the
    menu bar resolves purely from YAML."""
    from gmlx.config import TalkCfg
    flags = mb._no_talk_flags()
    s = __import__("gmlx.talk.main", fromlist=["_merged_settings"])._merged_settings(
        flags, TalkCfg())
    assert s["mode"] == "wake" and s["wake_word"] == "hey assistant"
    assert s["chime"] is True                      # no_chime=False keeps chime


# busy signal, metrics-error honesty, row markers, copy-URL, death notification
def test_poll_reads_busy_and_queue(monkeypatch):
    metrics = (b'{"server": {"resident_models": [{"ids": ["qwen3"], "busy": 2,'
               b' "footprint_bytes": 1}], "request_queue_depth": 3}}')
    monkeypatch.setattr(mb.urllib.request, "urlopen",
                        _fake_urlopen({"/health": b"{}", "/v1/metrics": metrics}))
    snap = mb.poll("http://127.0.0.1:8080")
    assert snap["in_flight"] == 2 and snap["queue_depth"] == 3


def test_poll_shape_guards_survive_foreign_service(monkeypatch):
    # Valid JSON of the wrong shape (something else on the port) must not
    # kill the poll thread.
    monkeypatch.setattr(mb.urllib.request, "urlopen", _fake_urlopen(
        {"/health": b"{}", "/v1/metrics": b"[1, 2]", "/v1/models": b'{"data": 1}'}))
    snap = mb.poll("http://127.0.0.1:8080")
    assert snap["reachable"] is True
    assert snap["resident"] == [] and snap["in_flight"] == 0
    assert snap["talk_ready"] is False


def test_menu_busy_line_and_glyph():
    m = mb.build_menu_model(_snap(in_flight=1, queue_depth=2), None)
    assert m["busy_line"] == "1 generating, 2 queued"
    assert m["title"].endswith("◉") and m["state"] == "up"
    m = mb.build_menu_model(_snap(queue_depth=1), None)
    assert m["busy_line"] == "1 queued"
    m = mb.build_menu_model(_snap(), None)
    assert m["busy_line"] is None and m["title"] == "gmlx ●"


def test_menu_metrics_error_says_unknown_not_empty():
    m = mb.build_menu_model(_snap(error="metrics HTTP 500"), None)
    assert "unknown" in m["models_header"]
    assert "No models resident" not in m["models_header"]
    assert mb.build_menu_model(_snap(), None)["models_header"] \
        == "No models resident"


def test_menu_row_markers_and_eviction_countdown():
    snap = _snap(resident=[
        {"ids": ["a"], "footprint_bytes": 1_000_000_000, "ttl_s": 300,
         "idle_s": 40},
        {"ids": ["b"], "footprint_bytes": 1_000_000_000, "pinned": True,
         "ttl_s": 300, "idle_s": 40},
        {"ids": ["c"], "footprint_bytes": 1_000_000_000, "kept": True,
         "ttl_s": 300, "idle_s": 40},
        {"ids": ["d"], "footprint_bytes": 1_000_000_000, "ttl_s": 90,
         "idle_s": 0},
    ], default_model="a")
    labels = [x["label"] for x in mb.build_menu_model(snap, None)["models"]]
    la, lb, lc, ld = labels
    assert "[default]" in la and "evicts in 4m" in la      # 260s left -> minutes
    assert "[pinned]" in lb and "evicts" not in lb          # reaper-exempt
    assert "[kept]" in lc and "evicts" not in lc
    assert "evicts in 90s" in ld and "[default]" not in ld


def test_menu_carries_url_for_copy():
    assert mb.build_menu_model(_snap(), None)["url"] == "http://127.0.0.1:8080"


def test_menu_config_path_runfile_beats_fallback():
    run = {"managed_by": "detach", "pid": 1, "config_abspath": "/x/mine.yaml"}
    m = mb.build_menu_model(_snap(), run, fallback_config="/d/default.yaml")
    assert m["config_path"] == "/x/mine.yaml"
    # no runfile: the default-location fallback backs the Edit-config item,
    # including while the server is down (fixing the config IS the down task)
    m = mb.build_menu_model(_snap(reachable=False), None,
                            fallback_config="/d/default.yaml")
    assert m["config_path"] == "/d/default.yaml"
    assert mb.build_menu_model(_snap(), None)["config_path"] is None


def test_an_older_relative_config_resolves_in_the_server_folder(tmp_path,
                                                                 monkeypatch):
    """An older gmlx recorded --config gmlx.yaml relative to the folder the
    server ran in, and the menu bar runs in another folder."""
    import gmlx.serve.lifecycle as lifecycle
    cfg = tmp_path / "gmlx.yaml"
    cfg.write_text("server:\n  api_key: k1\ntalk:\n  model: m1\n"
                   "  push_to_talk_modifier: right-command\nmodels: {}\n")
    probes = []
    monkeypatch.setattr(lifecycle, "identity_ok", lambda run: True)
    monkeypatch.setattr(lifecycle, "process_cwd",
                        lambda pid: probes.append(pid) or str(tmp_path))
    run = {"pid": 4242, "started_at": 1.0, "config_abspath": "gmlx.yaml",
           "api_key_set": True}
    assert mb.build_menu_model(_snap(), run)["config_path"] == str(cfg)
    assert mb.resolve_api_key(None, run) == "k1"
    assert mb.talk_model_from_config(run) == "m1"
    assert mb.ptt_modifier_from_config(run) == "right-command"
    assert probes == [4242]                    # one lsof probe for the server
    # A runfile that records the folder needs no probe.
    assert mb.run_config({"config_abspath": "gmlx.yaml", "cwd": "/p"}) == "/p/gmlx.yaml"
    assert probes == [4242]


def _retargeted_run(tmp_path):
    """A runfile of a server that started through a config link to a.yaml,
    after the link was retargeted to b.yaml, which holds a tool server."""
    dots = tmp_path / "dots"
    dots.mkdir()
    (dots / "a.yaml").write_text("server:\n  api_key: key-A\ntalk:\n  model: m-a\n"
                                 "  push_to_talk_modifier: right-command\nmodels: {}\n")
    (dots / "b.yaml").write_text("server:\n  api_key: key-B\ntalk:\n  model: m-b\n"
                                 "  push_to_talk_modifier: right-option\n  brain: assistant\n"
                                 "assistant:\n  mcp:\n    - {name: x, command: [/bin/false]}\n"
                                 "models: {}\n")
    link = tmp_path / "gmlx.yaml"
    link.symlink_to(dots / "b.yaml")
    run = {"pid": 4242, "config_abspath": str(dots / "a.yaml"), "config_given": str(link),
           "cwd": str(tmp_path), "api_key_set": True}
    return run, dots


def test_the_talk_settings_come_from_the_file_the_server_read_last(tmp_path):
    """After a config link is retargeted, Edit config opens the file it leads
    to now. A container client can retarget a link in its share, and the
    talk block can start tool servers on the Mac, so talk waits until a
    reload reads that file. The key stays the one of the file the server
    started with, which the server keeps."""
    run, dots = _retargeted_run(tmp_path)
    assert mb.build_menu_model(_snap(), run)["config_path"] == str(dots / "b.yaml")
    assert mb.talk_model_from_config(run) == "m-a"
    assert mb.ptt_modifier_from_config(run) == "right-command"
    assert mb.talk_config(run) == str(dots / "a.yaml")
    assert mb.resolve_api_key(None, run) == "key-A"
    run["config_reloaded"] = str(dots / "b.yaml")    # Save & Reload in Edit config
    assert mb.talk_model_from_config(run) == "m-b"
    assert mb.ptt_modifier_from_config(run) == "right-option"
    assert mb.talk_config(run) == str(dots / "b.yaml")
    assert mb.resolve_api_key(None, run) == "key-A"


def test_the_talk_terminal_and_voice_session_read_the_file_the_server_read_last(
        tmp_path, monkeypatch):
    import threading

    import gmlx.talk.main as talk_mod
    run, dots = _retargeted_run(tmp_path)
    app = mb._MenuBarApp.__new__(mb._MenuBarApp)
    app.host, app.port, app.url = "127.0.0.1", 8080, "http://127.0.0.1:8080"
    app._dynamic = False
    app._api_key = None
    app._runinfo = lambda host=None, port=None: run
    app._spawn = lambda fn: fn()
    commands = []
    monkeypatch.setattr(mb, "open_talk_terminal", commands.append)
    app._open_talk()
    assert f"--config {dots / 'a.yaml'}" in commands[0]
    read = []

    def load(path):
        read.append(path)
        raise RuntimeError("stop the boot here")
    monkeypatch.setattr(talk_mod, "_load_talk_cfg", load)
    app._voice = None
    app._voice_timer = types.SimpleNamespace(start=lambda: None)
    app._voice_notification = lambda msg: None
    app._start_voice()
    thread = app._voice.thread
    assert isinstance(thread, threading.Thread)
    thread.join(10)
    assert read == [str(dots / "a.yaml")]


def test_a_relative_config_the_bar_cannot_place_is_not_read(tmp_path, monkeypatch):
    """The bar's own folder can be a project that a container shares, so a
    gmlx.yaml there is never read for a server that runs elsewhere."""
    import gmlx.serve.lifecycle as lifecycle
    (tmp_path / "gmlx.yaml").write_text("server:\n  api_key: guest-key\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(lifecycle, "identity_ok", lambda run: False)
    run = {"pid": 4243, "started_at": 2.0, "config_abspath": "gmlx.yaml",
           "api_key_set": True}
    assert mb.run_config(run) is None
    assert mb.build_menu_model(_snap(), run, fallback_config="/home/c.yaml")[
        "config_path"] == "/home/c.yaml"
    assert mb.resolve_api_key(None, run) != "guest-key"


@pytest.mark.parametrize("argv, config", [
    (["serve", "--config", "gmlx.yaml", "--foreground"], "gmlx.yaml"),
    (["serve", "--foreground"], "gmlx.yaml"),
    (["serve", "--config", "/gone/c.yaml", "--foreground"], "/gone/c.yaml"),
])
def test_a_login_record_with_a_config_a_start_cannot_read_is_refused(
        tmp_path, monkeypatch, capsys, argv, config):
    import gmlx.serve.lifecycle as lifecycle
    (tmp_path / "gmlx.yaml").write_text("models: {}\n")
    monkeypatch.chdir(tmp_path)
    started = []
    monkeypatch.setattr(lifecycle, "launch_detached",
                        lambda argv, **kw: started.append(argv) or 0)
    posted = []
    record = {"argv": ["/old/gmlx", "-m", "gmlx", *argv], "host": "127.0.0.1",
              "port": 8080, "config_abspath": config, "cwd": None}
    assert mb.start_from_record(record, lambda *n: posted.append(n), "S") == 1
    assert started == []
    why = ("a relative path that a login start cannot find" if config == "gmlx.yaml"
           else "a file that does not exist")
    assert posted == [("gmlx", "S", f"The login start runs gmlx serve with --config "
                       f"{config}, {why}, so the menu bar does not start it. "
                       "Run gmlx doctor for the steps.")]
    assert "so the menu bar does not start it" in capsys.readouterr().err
    record["cwd"] = str(tmp_path)              # a record from this gmlx starts
    record["config_abspath"] = str(tmp_path / "gmlx.yaml")
    record["argv"] = ["/old/gmlx", "-m", "gmlx", "serve", "--config", str(
        tmp_path / "gmlx.yaml")]
    assert mb.start_from_record(record, None, "S") == 0 and len(started) == 1


def test_down_notifier_transitions():
    clk = [0.0]
    n = mb.DownNotifier(grace_s=10.0, clock=lambda: clk[0])
    assert n.observe(True) is False           # first sighting: no history
    clk[0] = 1.0
    assert n.observe(False) is True           # unexpected up->down: notify
    assert n.observe(False) is False          # steady down: only the flip
    assert n.observe(True) is False
    n.expect()                                # bar-initiated stop/restart
    clk[0] = 2.0
    assert n.observe(False) is False          # inside the grace window
    assert n.observe(True) is False
    clk[0] = 60.0
    assert n.observe(False) is True           # grace expired: a real death


# Unified logs panel: the pure tailer behind it
def test_log_merger_seeds_tail_and_prefixes(tmp_path):
    srv = tmp_path / "server.log"
    bar = tmp_path / "menubar.log"
    srv.write_text("old line\nboot ok\n")
    bar.write_text("bar up\n")
    m = mb.LogMerger()
    out = m.read_new([("server", str(srv)), ("menubar", str(bar))])
    assert out == [" server | old line", " server | boot ok",
                   "menubar | bar up"]
    assert m.read_new([("server", str(srv)), ("menubar", str(bar))]) == []


def test_log_merger_interleaves_increments(tmp_path):
    srv = tmp_path / "server.log"
    bar = tmp_path / "menubar.log"
    srv.write_text("")
    bar.write_text("")
    m = mb.LogMerger()
    m.read_new([("server", str(srv)), ("menubar", str(bar))])
    with open(srv, "a") as f:
        f.write("req 1\n")
    with open(bar, "a") as f:
        f.write("click\n")
    out = m.read_new([("server", str(srv)), ("menubar", str(bar))])
    assert out == [" server | req 1", "menubar | click"]


def test_log_merger_buffers_partial_lines(tmp_path):
    p = tmp_path / "a.log"
    p.write_text("")
    m = mb.LogMerger()
    m.read_new([("a", str(p))])
    with open(p, "a") as f:
        f.write("half")                        # no newline yet
    assert m.read_new([("a", str(p))]) == []
    with open(p, "a") as f:
        f.write(" done\nnext\n")
    assert m.read_new([("a", str(p))]) == ["      a | half done",
                                           "      a | next"]


def test_log_merger_resets_on_truncation(tmp_path):
    p = tmp_path / "a.log"
    p.write_text("one\ntwo\nthree\n")
    m = mb.LogMerger()
    m.read_new([("a", str(p))])
    p.write_text("fresh\n")                    # rotated/truncated shorter
    assert m.read_new([("a", str(p))]) == ["      a | fresh"]


def test_log_merger_missing_file_is_silent(tmp_path):
    m = mb.LogMerger()
    assert m.read_new([("a", str(tmp_path / "nope.log"))]) == []


# tap-to-talk hotkey: persisted settings + menu model
def test_menubar_settings_roundtrip(tmp_path, monkeypatch):
    import gmlx.serve.lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, "runtime_dir", lambda: tmp_path)
    assert mb.load_menubar_settings() == {"hotkey": "off", "autostart": None,
                                          "volume": 1.0}
    mb.save_menubar_settings({"hotkey": "on", "volume": 0.4})
    got = mb.load_menubar_settings()
    assert got["hotkey"] == "on" and got["volume"] == 0.4


def test_menubar_settings_tolerate_garbage(tmp_path, monkeypatch):
    import gmlx.serve.lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, "runtime_dir", lambda: tmp_path)
    (tmp_path / "menubar-settings.json").write_text("{not json")
    assert mb.load_menubar_settings()["hotkey"] == "off"
    (tmp_path / "menubar-settings.json").write_text(
        '{"hotkey": "globe-everything"}')
    assert mb.load_menubar_settings()["hotkey"] == "off"   # unknown coerces
    (tmp_path / "menubar-settings.json").write_text(
        '{"hotkey": "globe-space"}')                       # pre-modifier value
    assert mb.load_menubar_settings()["hotkey"] == "on"
    # volume: non-numeric falls to the default, out-of-range clamps
    for raw, want in (('"loud"', 1.0), ("null", 1.0), ("NaN", 1.0),
                      ("-3", 0.0), ("7", 1.0), ("0.25", 0.25)):
        (tmp_path / "menubar-settings.json").write_text(
            '{"volume": %s}' % raw)
        assert mb.load_menubar_settings()["volume"] == want


def test_menu_model_hotkey_toggle():
    m = mb.build_menu_model(_snap(), None, hotkey={
        "enabled": True, "available": True, "error": None,
        "label": "Right ⌘ + Space"})
    assert m["hotkey"] == {"enabled": True, "error": None,
                           "label": "Right ⌘ + Space"}
    # hidden when absent/unavailable...
    assert mb.build_menu_model(_snap(), None)["hotkey"] is None
    assert mb.build_menu_model(_snap(), None, hotkey={
        "enabled": False, "available": False})["hotkey"] is None
    # ...but server-down keeps the item (a local setting, not a control)
    down = mb.build_menu_model(_snap(reachable=False), None, hotkey={
        "enabled": True, "available": True,
        "error": "not active - needs permission"})
    assert down["hotkey"]["error"] == "not active - needs permission"
    assert down["hotkey"]["label"] == "\U0001f310 + Space"   # default label


def test_down_message_crash_vs_hang():
    detach = {"managed_by": "detach", "pid": 4242}
    msg = mb.down_message("http://h:1", detach, pid_dead=True)
    assert "crashed" in msg and "Open logs" in msg and "Start server" in msg
    # alive but unresponsive: don't claim a crash
    assert "stopped responding" in mb.down_message("http://h:1", detach,
                                                   pid_dead=False)
    # launchd runs have no usable pid and KeepAlive is already restarting
    launchd = {"managed_by": "launchd", "pid": None}
    assert "crashed" not in mb.down_message("http://h:1", launchd,
                                            pid_dead=True)
    assert mb.down_message(None, None, True) == "the server stopped responding"


def test_menubar_settings_autostart_roundtrip(tmp_path, monkeypatch):
    import gmlx.serve.lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, "runtime_dir", lambda: tmp_path)
    assert mb.load_menubar_settings()["autostart"] is None
    rec = {"argv": ["/stub", "-m", "gmlx", "serve", "--foreground"],
           "host": "127.0.0.1", "port": 8080,
           "config_abspath": "/abs/c.yaml", "api_key_set": True, "cwd": "/abs"}
    mb.save_menubar_settings({"hotkey": "on", "autostart": rec})
    got = mb.load_menubar_settings()
    assert got["hotkey"] == "on" and got["autostart"] == rec
    # malformed records degrade to no-autostart instead of a boot crash
    for bad in ({"argv": []}, {"argv": ["/x"], "port": "eighty"},
                "yes", 7, {"host": "no-argv"}):
        mb.save_menubar_settings({"autostart": bad})
        assert mb.load_menubar_settings()["autostart"] is None


def _seed_autostart(tmp_path, monkeypatch, launched, *, boot="1234"):
    import gmlx.serve.lifecycle as lifecycle
    import gmlx.serve.procname as procname
    monkeypatch.setattr(lifecycle, "runtime_dir", lambda: tmp_path)
    monkeypatch.setattr(lifecycle, "boot_time", lambda: boot)
    monkeypatch.setattr(lifecycle, "read_run", lambda h, p: None)
    monkeypatch.setattr(lifecycle, "launch_detached",
                        lambda argv, **kw: (launched.append((argv, kw)), 0)[1])
    monkeypatch.setattr(procname, "named_python", lambda: "/fresh/gmlx")
    mb.save_menubar_settings({"hotkey": "off", "autostart": {
        "argv": ["/old/gmlx", "-m", "gmlx", "serve", "--config", "/abs/c.yaml",
                 "--foreground"],
        "host": "127.0.0.1", "port": 8080,
        "config_abspath": "/abs/c.yaml", "api_key_set": False, "cwd": "/abs"}})


def test_autostart_runs_once_per_boot(tmp_path, monkeypatch):
    """The boot stamp is the don't-fight-the-user rule: a KeepAlive respawn
    of the menu bar mid-session must not resurrect a stopped server."""
    import gmlx.serve.lifecycle as lifecycle
    launched = []
    _seed_autostart(tmp_path, monkeypatch, launched)
    mb._autostart_server_once()
    assert len(launched) == 1
    argv, kw = launched[0]
    assert argv[0] == "/fresh/gmlx"          # refreshed stub, not the recorded one
    assert argv[1:] == ["-m", "gmlx", "serve", "--config", "/abs/c.yaml",
                        "--foreground"]
    assert kw["config_abspath"] == "/abs/c.yaml"
    mb._autostart_server_once()               # same boot: skipped
    assert len(launched) == 1
    monkeypatch.setattr(lifecycle, "boot_time", lambda: "5678")
    mb._autostart_server_once()               # next login: runs again
    assert len(launched) == 2


def test_autostart_posts_why_the_server_did_not_start(tmp_path, monkeypatch, capsys):
    import sys

    import gmlx.serve.lifecycle as lifecycle
    _seed_autostart(tmp_path, monkeypatch, [])

    stderr = sys.stderr

    def fail(argv, **kw):
        # Another thread's lines must still reach the menu bar's log.
        assert sys.stderr is stderr
        print("error: server exited (code 2) before it was ready", file=kw["err"])
        print("error: --config: no such file: gmlx.yaml", file=kw["err"])
        return 1
    monkeypatch.setattr(lifecycle, "launch_detached", fail)
    posted = []
    mb._autostart_server_once(lambda *n: posted.append(n))
    assert posted == [("gmlx", "The server did not start at login",
                       "--config: no such file: gmlx.yaml. "
                       "Run gmlx doctor for the steps.")]
    assert "before it was ready" in capsys.readouterr().err


@pytest.mark.parametrize("lines, doctor, want", [
    # A start with no config: the reason line has no "error" in it.
    (["error: server exited (code 2) before it was ready",
      "No gmlx config yet. Run gmlx init to create ~/.config/gmlx/gmlx.yaml, or "
      "serve one model with gmlx serve <file.gguf>."], True,
     "Server exited (code 2) before it was ready. No gmlx config yet. Run gmlx "
     "init to create ~/.config/gmlx/gmlx.yaml, or serve one model with gmlx serve "
     "<file.gguf>. Run gmlx doctor for the steps."),
    (["error: server exited (code 2) before it was ready",
      "error: malformed YAML in /c.yaml: while parsing a flow node",
      "expected the node content, but found '<stream end>'"], False,
     "Malformed YAML in /c.yaml: while parsing a flow node. "
     "Choose Open logs in the menu for the full error."),
    # These name their own commands, and doctor has no check for them.
    (["a server already holds http://127.0.0.1:8080 (pid 7) - `gmlx status`, or "
      "`gmlx restart` / `gmlx stop` to replace it"], False,
     "A server already holds http://127.0.0.1:8080 (pid 7) - `gmlx status`, or "
     "`gmlx restart` / `gmlx stop` to replace it."),
    (["error: port 8080 on 127.0.0.1 is already in use - another process is "
      "listening there",
      "  if it's a gmlx server: gmlx status --port 8080 / gmlx stop --port 8080",
      "  otherwise pick another port: gmlx serve --port <N>"], False,
     "Port 8080 on 127.0.0.1 is already in use - another process is listening "
     "there. If it's a gmlx server: gmlx status --port 8080 / gmlx stop --port "
     "8080. Otherwise pick another port: gmlx serve --port <N>."),
])
def test_a_failed_start_says_why_then_names_the_step(lines, doctor, want):
    assert mb.start_failure_text("\n".join(lines) + "\n", doctor=doctor) == want


def test_a_login_start_names_doctor_only_for_a_config_problem(tmp_path, monkeypatch):
    import gmlx.serve.lifecycle as lifecycle
    conf = tmp_path / "c.yaml"
    conf.write_text("models: {}\n")
    record = {"argv": ["/old/gmlx", "-m", "gmlx", "serve", "--config", str(conf)],
              "host": "127.0.0.1", "port": 8080, "config_abspath": str(conf),
              "cwd": str(tmp_path)}

    def fail(argv, **kw):
        print("error: server exited (code 1) before it was ready", file=kw["err"])
        print("RuntimeError: the stt extra is not installed", file=kw["err"])
        return 1
    monkeypatch.setattr(lifecycle, "launch_detached", fail)
    posted = []
    assert mb.start_from_record(record, lambda *n: posted.append(n), "S") == 1
    assert posted == [("gmlx", "S", "RuntimeError: the stt extra is not installed. "
                       "Choose Open logs in the menu for the full error.")]
    conf.unlink()
    mb.start_from_record(record, lambda *n: posted.append(n), "S")
    assert posted[1][2].endswith(". Run gmlx doctor for the steps.")


def test_a_long_start_failure_is_cut_before_the_doctor_step():
    body = mb.start_failure_text("error: server exited (code 1) before it was ready\n"
                                 + "error: " + "word " * 100 + "\n", doctor=True)
    assert len(body) <= 240
    assert body.endswith("... Run gmlx doctor for the steps.")


def test_autostart_skips_running_server_and_empty_record(tmp_path, monkeypatch):
    import gmlx.serve.lifecycle as lifecycle
    launched = []
    _seed_autostart(tmp_path, monkeypatch, launched)
    monkeypatch.setattr(lifecycle, "read_run",
                        lambda h, p: {"pid": 1, "managed_by": "detach"})
    monkeypatch.setattr(lifecycle, "identity_ok", lambda run: True)
    mb._autostart_server_once()
    assert launched == []                     # already up

    def no_boot_probe():
        raise AssertionError("no record: must return before boot_time")

    mb.save_menubar_settings({"hotkey": "off"})
    monkeypatch.setattr(lifecycle, "boot_time", no_boot_probe)
    mb._autostart_server_once()
    assert launched == []


def test_ptt_modifier_from_config(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("server: {model_dirs: []}\n"
                   "discover: [{dir: /tmp}]\n"
                   "talk:\n  push_to_talk_modifier: right-command\n")
    assert mb.ptt_modifier_from_config(
        {"config_abspath": str(cfg)}) == "right-command"
    assert mb.ptt_modifier_from_config(None) == "globe"
    assert mb.ptt_modifier_from_config(
        {"config_abspath": str(tmp_path / "absent.yaml")}) == "globe"


def test_a_refused_restart_posts_its_reason(monkeypatch, capsys):
    import sys
    import threading

    import gmlx.serve.lifecycle as lifecycle
    stderr = sys.stderr
    seen = []

    def refuse(host, port, **kw):
        err = kw.get("err", sys.stderr)
        seen.append(sys.stderr is stderr)
        print("error: gmlx.yaml: bad key", file=err)
        print("The server keeps running. Fix the file, then run gmlx restart.",
              file=err)
        if len(seen) == 1:
            app._restart()                    # a second click while this one runs
        return 1
    monkeypatch.setattr(lifecycle, "restart", refuse)
    # Post at once instead of on the main run loop, which no test runs.
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(
        AppHelper=types.SimpleNamespace(callAfter=lambda fn: fn())))
    posted = []
    app = mb._MenuBarApp.__new__(mb._MenuBarApp)
    app.host, app.port = "127.0.0.1", 8080
    app._notify = mb.DownNotifier()
    app._runinfo = lambda: {"argv": ["gmlx", "serve"]}
    app._spawn = lambda fn: fn()
    app._restarting = threading.Event()
    app._rumps = types.SimpleNamespace(
        notification=lambda *a: posted.append(a))
    app._restart()
    assert posted == [("gmlx", "The server did not restart",
                       "gmlx.yaml: bad key The server keeps running. "
                       "Fix the file, then run gmlx restart.")]
    assert seen == [True] and sys.stderr is stderr
    assert not app._restarting.is_set()
    assert "The server keeps running." in capsys.readouterr().err



@pytest.mark.parametrize("rc, host, command", [
    (0, "127.0.0.1", "gmlx restart --port 8080"),
    (0, "0.0.0.0", "gmlx restart --host 0.0.0.0 --port 8080"),
    (1, "127.0.0.1", None)])
def test_a_restart_says_by_notification_that_the_app_lacks_its_keys(monkeypatch, rc, host,
                                                                    command):
    """A restart from the menu bar whose app lacks the cluster's keys posts
    the step that adds them, the gmlx restart of the server it tracks; a
    restart that fails posts its own reason."""
    import sys
    import threading

    import gmlx.serve.lifecycle as lifecycle

    def restart(host, port, *, err, on_start):
        print(lifecycle.app_keys_missing(host, port), file=err)
        if rc:
            print("error: gmlx.yaml: bad key", file=err)
        return rc
    monkeypatch.setattr(lifecycle, "restart", restart)
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(
        AppHelper=types.SimpleNamespace(callAfter=lambda fn: fn())))
    posted = []
    app = mb._MenuBarApp.__new__(mb._MenuBarApp)
    app.host, app.port = host, 8080
    app._notify = mb.DownNotifier()
    app._runinfo = lambda: {"argv": ["gmlx", "serve"]}
    app._spawn = lambda fn: fn()
    app._restarting = threading.Event()
    app._rumps = types.SimpleNamespace(notification=lambda *a: posted.append(a))
    app._restart()
    if rc:
        assert posted == [("gmlx", "The server did not restart", "gmlx.yaml: bad key")]
    else:
        assert posted == [("gmlx", "The server restarted",
                           "The gmlx app has no Local Network keys for the cluster, and "
                           "the menu bar cannot add them to the app it runs as. To add "
                           f"them, run {command} in a terminal")]


def test_a_failed_restart_leaves_the_keys_step_for_the_next_restart(monkeypatch):
    """A failed Restart posts its own reason in place of the keys step, so
    the next Restart that succeeds still posts the step, once."""
    import sys
    import threading

    import gmlx.serve.lifecycle as lifecycle

    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    monkeypatch.setattr(lifecycle, "_APP_KEYS_MISSING_SAID", False)
    monkeypatch.setattr(lifecycle.procname, "menubar_bundle_exists", lambda: True)
    monkeypatch.setattr(lifecycle.procname, "cluster_keys_in_bundle", lambda: False)
    rcs = [1, 0, 0]

    def restart(host, port, *, err, on_start):
        lifecycle.say_app_keys_missing(True, out=err, host=host, port=port)
        rc = rcs.pop(0)
        if rc:
            print("error: gmlx.yaml: bad key", file=err)
        return rc
    monkeypatch.setattr(lifecycle, "restart", restart)
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(
        AppHelper=types.SimpleNamespace(callAfter=lambda fn: fn())))
    posted = []
    app = mb._MenuBarApp.__new__(mb._MenuBarApp)
    app.host, app.port = "127.0.0.1", 8080
    app._notify = mb.DownNotifier()
    app._runinfo = lambda: {"argv": ["gmlx", "serve"]}
    app._spawn = lambda fn: fn()
    app._restarting = threading.Event()
    app._rumps = types.SimpleNamespace(notification=lambda *a: posted.append(a))
    for _ in range(3):
        app._restart()
    assert posted == [("gmlx", "The server did not restart", "gmlx.yaml: bad key"),
                      ("gmlx", "The server restarted",
                       "The gmlx app has no Local Network keys for the cluster, and "
                       "the menu bar cannot add them to the app it runs as. To add "
                       "them, run gmlx restart --port 8080 in a terminal")]


@pytest.mark.parametrize("enabled", [True, None])
def test_a_launchd_restart_says_by_notification_that_the_app_lacks_its_keys(
        monkeypatch, tmp_path, enabled):
    """The menu bar's Restart of a server launchd manages kickstarts it and,
    where cluster.enabled is on and the app lacks its keys, posts the step
    that adds them. With the cluster off and no peer it posts nothing."""
    import json
    import subprocess
    import sys
    import threading

    import gmlx.serve.lifecycle as lifecycle

    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.setattr(lifecycle, "_APP_KEYS_MISSING_SAID", False)
    monkeypatch.setattr(lifecycle.procname, "menubar_bundle_exists", lambda: True)
    monkeypatch.setattr(lifecycle.procname, "cluster_keys_in_bundle", lambda: False)
    monkeypatch.setattr(lifecycle.procname, "runs_bundle", lambda: True)
    config = tmp_path / "gmlx.yaml"
    config.write_text(json.dumps({} if enabled is None else {"cluster": {"enabled": enabled}}))
    ran = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: ran.append(argv[:2]))
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(
        AppHelper=types.SimpleNamespace(callAfter=lambda fn: fn())))
    posted = []
    app = mb._MenuBarApp.__new__(mb._MenuBarApp)
    app.host, app.port = "127.0.0.1", 8080
    app._notify = mb.DownNotifier()
    app._runinfo = lambda: {"managed_by": "launchd", "label": "com.example.gmlx",
                            "config_abspath": str(config)}
    app._spawn = lambda fn: fn()
    app._restarting = threading.Event()
    app._rumps = types.SimpleNamespace(notification=lambda *a: posted.append(a))
    app._restart()
    app._restart()
    assert ran == [["/bin/launchctl", "kickstart"]] * 2
    if enabled:
        assert posted == [("gmlx", "The server restarted",
                           "The gmlx app has no Local Network keys for the cluster, and "
                           "the menu bar cannot add them to the app it runs as. To add "
                           "them, run gmlx restart --port 8080 in a terminal")]
    else:
        assert posted == []


def test_a_launchd_restart_from_a_menu_bar_not_run_as_the_app_adds_the_keys(
        monkeypatch, tmp_path):
    """A menu bar that does not run as the gmlx app builds it again before
    the kickstart, as gmlx restart does, so the server launchd starts again
    has the keys. It posts the line that says when macOS asks, as on main,
    and no line that says it cannot add them."""
    import json
    import subprocess
    import sys
    import threading

    import gmlx.serve.lifecycle as lifecycle

    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    monkeypatch.setattr(lifecycle, "_APP_KEYS_MISSING_SAID", False)
    keys = []
    monkeypatch.setattr(lifecycle.procname, "menubar_bundle_exists", lambda: True)
    monkeypatch.setattr(lifecycle.procname, "cluster_keys_in_bundle", lambda: bool(keys))
    monkeypatch.setattr(lifecycle.procname, "runs_bundle", lambda: False)
    monkeypatch.setattr(lifecycle.procname, "bundle_sign_failure", lambda: None)
    monkeypatch.setattr(lifecycle, "menubar_alive", lambda: False)
    order = []
    monkeypatch.setattr(lifecycle.procname, "menubar_bundle",
                        lambda cluster=None, *, retry=False: order.append(("build", cluster)) or
                        (keys.append(1) if cluster else None))
    config = tmp_path / "gmlx.yaml"
    config.write_text(json.dumps({"cluster": {"enabled": True}}))
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: order.append(argv[1]))
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(
        AppHelper=types.SimpleNamespace(callAfter=lambda fn: fn())))
    posted = []
    app = mb._MenuBarApp.__new__(mb._MenuBarApp)
    app.host, app.port = "127.0.0.1", 8080
    app._notify = mb.DownNotifier()
    app._runinfo = lambda: {"managed_by": "launchd", "label": "com.example.gmlx",
                            "config_abspath": str(config)}
    app._spawn = lambda fn: fn()
    app._restarting = threading.Event()
    app._rumps = types.SimpleNamespace(notification=lambda *a: posted.append(a))
    app._restart()
    assert order == [("build", True), "kickstart"]
    assert keys and [p[:2] for p in posted] == [("gmlx", "The server restarted")]
    assert posted[0][2].startswith("The gmlx app can now use the local network")


@pytest.mark.parametrize("state", ["no peer", "keys in the app"])
def test_a_launchd_restart_leaves_the_app_as_it_is_where_it_adds_no_keys(
        monkeypatch, tmp_path, state):
    """With no peer and cluster.enabled unset, or with the keys already in
    the app, a launchd Restart from a menu bar not run as the app only
    kickstarts the server: the bundle is not built or signed again."""
    import json
    import subprocess
    import sys
    import threading

    import gmlx.serve.lifecycle as lifecycle

    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.setattr(lifecycle, "_APP_KEYS_MISSING_SAID", False)
    monkeypatch.setattr(lifecycle.procname, "menubar_bundle_exists", lambda: True)
    monkeypatch.setattr(lifecycle.procname, "cluster_keys_in_bundle",
                        lambda: state == "keys in the app")
    monkeypatch.setattr(lifecycle.procname, "runs_bundle", lambda: False)
    monkeypatch.setattr(lifecycle.procname, "_cluster_wanted",
                        lambda enabled: state == "keys in the app")
    order = []
    monkeypatch.setattr(lifecycle.procname, "menubar_bundle",
                        lambda cluster=None, *, retry=False: order.append("build"))
    config = tmp_path / "gmlx.yaml"
    config.write_text(json.dumps({}))
    monkeypatch.setattr(subprocess, "run", lambda argv, **kw: order.append(argv[1]))
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(
        AppHelper=types.SimpleNamespace(callAfter=lambda fn: fn())))
    posted = []
    app = mb._MenuBarApp.__new__(mb._MenuBarApp)
    app.host, app.port = "127.0.0.1", 8080
    app._notify = mb.DownNotifier()
    app._runinfo = lambda: {"managed_by": "launchd", "label": "com.example.gmlx",
                            "config_abspath": str(config)}
    app._spawn = lambda fn: fn()
    app._restarting = threading.Event()
    app._rumps = types.SimpleNamespace(notification=lambda *a: posted.append(a))
    app._restart()
    assert order == ["kickstart"] and posted == []


def test_a_restart_that_raises_leaves_the_keys_step_for_the_next_restart(monkeypatch):
    """A Restart that raises once it said the keys step posts nothing, so
    the next Restart still posts the step."""
    import sys
    import threading

    import gmlx.serve.lifecycle as lifecycle

    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    monkeypatch.setattr(lifecycle, "_APP_KEYS_MISSING_SAID", False)
    monkeypatch.setattr(lifecycle.procname, "menubar_bundle_exists", lambda: True)
    monkeypatch.setattr(lifecycle.procname, "cluster_keys_in_bundle", lambda: False)
    raises = [True, False]

    def restart(host, port, *, err, on_start):
        lifecycle.say_app_keys_missing(True, out=err, host=host, port=port)
        if raises.pop(0):
            raise RuntimeError("stop failed")
        return 0
    monkeypatch.setattr(lifecycle, "restart", restart)
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(
        AppHelper=types.SimpleNamespace(callAfter=lambda fn: fn())))
    posted = []
    app = mb._MenuBarApp.__new__(mb._MenuBarApp)
    app.host, app.port = "127.0.0.1", 8080
    app._notify = mb.DownNotifier()
    app._runinfo = lambda: {"argv": ["gmlx", "serve"]}
    app._spawn = lambda fn: fn()
    app._restarting = threading.Event()
    app._rumps = types.SimpleNamespace(notification=lambda *a: posted.append(a))
    with pytest.raises(RuntimeError):
        app._restart()
    app._restart()
    assert posted == [("gmlx", "The server restarted",
                       "The gmlx app has no Local Network keys for the cluster, and "
                       "the menu bar cannot add them to the app it runs as. To add "
                       "them, run gmlx restart --port 8080 in a terminal")]


def test_a_launchd_restart_that_raises_leaves_the_keys_step_for_the_next_restart(
        monkeypatch, tmp_path):
    """A Restart of a server launchd manages whose kickstart raises once the
    keys step was said posts nothing, so the next Restart still posts it."""
    import json
    import subprocess
    import sys
    import threading

    import gmlx.serve.lifecycle as lifecycle

    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    monkeypatch.delenv("GMLX_CLUSTER", raising=False)
    monkeypatch.setattr(lifecycle, "_APP_KEYS_MISSING_SAID", False)
    monkeypatch.setattr(lifecycle.procname, "menubar_bundle_exists", lambda: True)
    monkeypatch.setattr(lifecycle.procname, "cluster_keys_in_bundle", lambda: False)
    monkeypatch.setattr(lifecycle.procname, "runs_bundle", lambda: True)
    config = tmp_path / "gmlx.yaml"
    config.write_text(json.dumps({"cluster": {"enabled": True}}))
    raises = [True, False]

    def run(argv, **kw):
        if raises.pop(0):
            raise OSError("launchctl failed")
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(
        AppHelper=types.SimpleNamespace(callAfter=lambda fn: fn())))
    posted = []
    app = mb._MenuBarApp.__new__(mb._MenuBarApp)
    app.host, app.port = "127.0.0.1", 8080
    app._notify = mb.DownNotifier()
    app._runinfo = lambda: {"managed_by": "launchd", "label": "com.example.gmlx",
                            "config_abspath": str(config)}
    app._spawn = lambda fn: fn()
    app._restarting = threading.Event()
    app._rumps = types.SimpleNamespace(notification=lambda *a: posted.append(a))
    with pytest.raises(OSError):
        app._restart()
    app._restart()
    assert posted == [("gmlx", "The server restarted",
                       "The gmlx app has no Local Network keys for the cluster, and "
                       "the menu bar cannot add them to the app it runs as. To add "
                       "them, run gmlx restart --port 8080 in a terminal")]


def test_a_restart_whose_keys_line_raises_still_allows_the_next_restart(monkeypatch):
    """A Restart that raises while it builds the keys line clears its guard,
    so a later Restart click still runs."""
    import threading

    import gmlx.serve.lifecycle as lifecycle

    calls = []

    def keys(host, port, *a):
        calls.append(port)
        if len(calls) == 1:
            raise ValueError("bad port")
        return "keys"
    monkeypatch.setattr(lifecycle, "app_keys_missing", keys)
    app = mb._MenuBarApp.__new__(mb._MenuBarApp)
    app.host, app.port = "127.0.0.1", 8080
    app._notify = mb.DownNotifier()
    app._runinfo = lambda: None
    app._spawn = lambda fn: fn()
    app._restarting = threading.Event()
    ran = []
    app._restart_work = lambda *a: ran.append(a)
    with pytest.raises(ValueError):
        app._restart()
    assert not app._restarting.is_set()
    app._restart()
    assert len(calls) == 2 and len(ran) == 1


def test_a_long_keys_line_keeps_its_restart_command_whole():
    """A host long enough to push the keys line past a notification's
    length cuts the reason, never the gmlx restart to run."""
    import gmlx.serve.lifecycle as lifecycle

    host = "fd12:3456:789a:1::42%bridge0"
    line = lifecycle.app_keys_missing(host, 8123, "so macOS may not name gmlx when it "
                                      "asks about the local network, and a reload does "
                                      "not add them")
    body = mb.keys_text(line)
    assert len(line) > 240 and len(body) == 240
    assert body.startswith("The gmlx app has no Local Network keys")
    assert body.endswith(f"... To add them, run gmlx restart --host {host} --port 8123 "
                         "in a terminal")
    short = lifecycle.app_keys_missing("127.0.0.1", 8080)
    assert mb.keys_text(short) == mb.notification_text(short)


@pytest.mark.parametrize("logged", [True, False])
def test_a_login_start_and_a_start_after_a_stop_post_the_keys_line_once(
        tmp_path, monkeypatch, capsys, logged):
    """A login start, or Start after a Stop, of a server whose cluster runs
    as the gmlx app without its keys posts the line the server logged,
    once per menu bar. A server that logged none, as on a Mac with no
    peer, posts nothing."""
    import sys
    import threading

    import gmlx.serve.lifecycle as lifecycle

    if sys.platform != "darwin":
        pytest.skip("bundle is macOS-only")
    monkeypatch.setattr(lifecycle, "_APP_KEYS_MISSING_SAID", False)
    monkeypatch.setattr(lifecycle.procname, "menubar_bundle_exists", lambda: True)
    monkeypatch.setattr(lifecycle.procname, "cluster_keys_in_bundle", lambda: False)
    note = lifecycle.app_keys_missing("127.0.0.1", 8080, "so macOS may not name gmlx when "
                                      "it asks about the local network")
    launched = []
    _seed_autostart(tmp_path, monkeypatch, launched)

    def launch(argv, **kw):
        launched.append(argv)
        text = "[server] loading config /abs/c.yaml\n"
        if logged:
            text += f"cluster: {note}\n"
        lifecycle.log_path(kw["host"], kw["port"]).write_text(text)
        return 0
    monkeypatch.setattr(lifecycle, "launch_detached", launch)
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(
        AppHelper=types.SimpleNamespace(callAfter=lambda fn: fn())))
    posted = []
    mb._autostart_server_once(lambda *n: posted.append(n))
    app = mb._MenuBarApp.__new__(mb._MenuBarApp)
    app.host, app.port = "127.0.0.1", 8080
    app._notify = mb.DownNotifier()
    app._runinfo = lambda: None                   # after a Stop: no runfile
    app._spawn = lambda fn: fn()
    app._restarting = threading.Event()
    app._starting = threading.Event()
    app._last_start = None
    app._rumps = types.SimpleNamespace(notification=lambda *a: posted.append(a))
    app._start()
    assert len(launched) == 2
    want = [("gmlx", "The server started", mb.notification_text(note))]
    assert posted == (want if logged else [])
    assert (note in capsys.readouterr().err) is logged
    # A first start after the menu bar starts, from Start after a Stop.
    monkeypatch.setattr(lifecycle, "_APP_KEYS_MISSING_SAID", False)
    posted.clear()
    app._start()
    assert posted == (want if logged else [])


@pytest.mark.parametrize("reply", [
    {"status": "success", "models": 1, "cluster": "on",
     "cluster_note": "the gmlx app has no Local Network keys for the cluster, so macOS "
                     "may not name gmlx when it asks about the local network, and a "
                     "reload does not add them. To add them, run gmlx restart --port "
                     "8080 in a terminal"},
    {"status": "success", "models": 1, "cluster": "on"}])
def test_a_reload_posts_the_keys_step_the_server_returns(monkeypatch, reply):
    """Save & Reload of a config that turns the cluster on by
    cluster.enabled posts the step the server's reload returns for the
    gmlx app's keys; a reload that returns none posts nothing."""
    import sys

    monkeypatch.setattr(mb, "_post_json", lambda url, payload, **kw: reply)
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(
        AppHelper=types.SimpleNamespace(callAfter=lambda fn: fn())))
    posted = []
    app = mb._MenuBarApp.__new__(mb._MenuBarApp)
    app.url, app._api_key = "http://127.0.0.1:8080/v1", None
    app._resolve_key = lambda host=None, port=None: None
    app._spawn = lambda fn: fn()
    app._rumps = types.SimpleNamespace(notification=lambda *a: posted.append(a))
    app._reload()
    if "cluster_note" in reply:
        assert posted == [("gmlx", "The server reloaded",
                           "The gmlx app has no Local Network keys for the cluster, so "
                           "macOS may not name gmlx when it asks about the local network, "
                           "and a reload does not add them. To add them, run gmlx "
                           "restart --port 8080 in a terminal")]
    else:
        assert posted == []


def _start_app(tmp_path, monkeypatch, *, port=8080):
    import sys
    import threading

    import gmlx.serve.lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, "runtime_dir", lambda: tmp_path)
    monkeypatch.setattr(lifecycle, "log_path", lambda h, p: tmp_path / f"{h}-{p}.log")
    monkeypatch.setitem(sys.modules, "PyObjCTools", types.SimpleNamespace(
        AppHelper=types.SimpleNamespace(callAfter=lambda fn: fn())))
    mb.save_menubar_settings({"hotkey": "off", "autostart": {
        "argv": ["/old/gmlx", "-m", "gmlx", "serve", "--config", "/abs/c.yaml",
                 "--foreground"],
        "host": "127.0.0.1", "port": port, "config_abspath": "/abs/c.yaml",
        "cwd": "/abs"}})
    posted = []
    app = mb._MenuBarApp.__new__(mb._MenuBarApp)
    app.host, app.port = "127.0.0.1", 8080
    app._notify = mb.DownNotifier()
    app._starting = threading.Event()
    app._restarting = threading.Event()
    app._last_start = None
    app._runinfo = lambda: None
    app._spawn = lambda fn: fn()
    app._rumps = types.SimpleNamespace(notification=lambda *a: posted.append(a))
    return app, posted


def test_start_with_no_runfile_starts_from_the_login_record(tmp_path, monkeypatch):
    import gmlx.serve.lifecycle as lifecycle
    import gmlx.serve.procname as procname
    app, posted = _start_app(tmp_path, monkeypatch)
    (tmp_path / "127.0.0.1-8080.log").write_text("error: bad\n")
    assert app._record_offer("127.0.0.1", 8080, None)["log"] == str(
        tmp_path / "127.0.0.1-8080.log")
    assert app._log_sources()[0] == ("server", str(tmp_path / "127.0.0.1-8080.log"))
    monkeypatch.setattr(procname, "named_python", lambda: "/fresh/gmlx")
    started = []

    def fail(argv, **kw):
        started.append((argv, kw["port"], kw["config_abspath"]))
        app._start()                          # a second click while this one runs
        assert len(started) == 1
        print("error: --config: no such file: /abs/c.yaml", file=kw["err"])
        return 1
    monkeypatch.setattr(lifecycle, "launch_detached", fail)
    app._start()
    assert started == [(["/fresh/gmlx", "-m", "gmlx", "serve", "--config",
                         "/abs/c.yaml", "--foreground"], 8080, "/abs/c.yaml")]
    assert posted == [("gmlx", "The server did not start",
                       "--config: no such file: /abs/c.yaml. "
                       "Run gmlx doctor for the steps.")]
    assert not app._starting.is_set()


def test_a_restart_that_stops_the_server_and_fails_offers_its_start(tmp_path,
                                                                      monkeypatch):
    import gmlx.serve.lifecycle as lifecycle
    import gmlx.serve.procname as procname
    app, posted = _start_app(tmp_path, monkeypatch)
    monkeypatch.setattr(procname, "named_python", lambda: "/fresh/gmlx")
    mb.save_menubar_settings({"hotkey": "off"})              # no login record
    app._runinfo = lambda: {"pid": 1, "argv": ["/py", "-m", "gmlx", "serve"]}
    tried = {"argv": ["/py", "-m", "gmlx", "serve", "--config", "/abs/c.yaml"],
             "host": "127.0.0.1", "port": 8080, "config_abspath": "/abs/c.yaml",
             "api_key_set": False, "cwd": "/abs"}

    def fail(host, port, *, err, on_start):
        on_start(dict(tried))
        (tmp_path / "127.0.0.1-8080.log").write_text("[server] loading\n")
        print("error: server exited (code 1) before it was ready", file=err)
        print("[server] loading", file=err)
        print("RuntimeError: the stt extra is not installed", file=err)
        return 1
    monkeypatch.setattr(lifecycle, "restart", fail)
    app._restart()
    assert posted == [("gmlx", "The server did not restart",
                       "RuntimeError: the stt extra is not installed. "
                       "Choose Open logs in the menu for the full error.")]
    log = str(tmp_path / "127.0.0.1-8080.log")
    offer = app._record_offer("127.0.0.1", 8080, None)
    assert offer == dict(tried, login=False, log=log)
    m = mb.build_menu_model(_snap(reachable=False), None, autostart=offer)
    assert m["can_start"] is True and m["log"] == log
    started = []
    monkeypatch.setattr(lifecycle, "launch_detached",
                        lambda argv, **kw: started.append(argv) or 0)
    app._runinfo = lambda: None
    app._start()
    assert started == [["/fresh/gmlx", "-m", "gmlx", "serve", "--config", "/abs/c.yaml"]]
    assert app._last_start is None and app._record_offer("127.0.0.1", 8080, None) is None


def test_a_down_server_shows_its_log_with_nothing_to_start_from():
    m = mb.build_menu_model(_snap(reachable=False), None, server_log="/l/s.log")
    assert m["can_start"] is False and m["log"] == "/l/s.log"
    assert mb.build_menu_model(_snap(), None, server_log="/l/s.log")["log"] is None


def test_with_no_runfile_the_bar_follows_the_login_record(tmp_path, monkeypatch):
    """A record on a port other than the config's would otherwise leave the
    bar on that port, with no Start for the server that failed."""
    import gmlx.serve.lifecycle as lifecycle
    _start_app(tmp_path, monkeypatch, port=9000)
    monkeypatch.setattr(lifecycle, "auto_target", lambda h, p: ("127.0.0.1", 8080))
    assert mb.followed_server() == ("127.0.0.1", 9000)
    lifecycle.write_run("127.0.0.1", 8080, {"pid": 1, "host": "127.0.0.1",
                                            "port": 8080, "managed_by": "detach"})
    assert mb.followed_server() == ("127.0.0.1", 8080)
    mb.save_menubar_settings({"hotkey": "off"})
    lifecycle.run_path("127.0.0.1", 8080).unlink()
    assert mb.followed_server() == ("127.0.0.1", 8080)


def test_start_uses_the_runfile_or_a_record_for_this_server_only(tmp_path,
                                                                 monkeypatch):
    app, _ = _start_app(tmp_path, monkeypatch, port=9000)
    restarts = []
    app._restart = lambda: restarts.append(1)
    assert app._record_offer("127.0.0.1", 8080, None) is None
    app._start()                              # the record names another port
    app._runinfo = lambda: {"pid": 1, "argv": ["gmlx", "serve"]}
    assert app._record_offer("127.0.0.1", 9000, app._runinfo()) is None
    app._start()                              # a runfile restarts as before
    assert restarts == [1, 1]


def test_notification_text_is_cut_to_the_limit():
    assert mb.notification_text("a  b\nc") == "A b c"
    assert mb.notification_text("error: this server keeps running") == (
        "This server keeps running")
    assert mb.notification_text("gmlx.yaml: bad key") == "gmlx.yaml: bad key"
    assert mb.notification_text("error: gmlx no longer reads ./gmlx.yaml.") == (
        "gmlx no longer reads ./gmlx.yaml.")
    cut = mb.notification_text("word " * 100, limit=20)
    assert len(cut) <= 20 and cut.endswith("...")


def test_a_long_restart_refusal_keeps_the_logs_step():
    short = "error: the config file is gone. Put the config file back, then run gmlx restart."
    assert mb.refusal_text(short) == (
        "The config file is gone. Put the config file back, then run gmlx restart.")
    long = ("error: the config file " + "/very/long/folder" * 20 + "/gmlx.yaml is gone. "
            "Put the config file back, then run gmlx restart.")
    body = mb.refusal_text(long)
    assert len(body) <= 240
    assert body.endswith("... " + mb._LOGS_STEP)
