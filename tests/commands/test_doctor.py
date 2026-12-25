#!/usr/bin/env python3
"""``gmlx doctor`` - check assembly, statuses, exit codes, and the
conditional rows. CPU-only: every environment-touching check is a
module-level seam, monkeypatched per test; the end-to-end tests use a tmp
config and a minted GGUF."""
from __future__ import annotations

from gmlx.memory import ceiling as _mc
import json
import os

import numpy as np
import pytest

from gguf import GGMLQuantizationType as GT  # noqa: E402
from gguf import GGUFWriter  # noqa: E402

import gmlx.commands.doctor as doctor  # noqa: E402

# Bound before the autouse pin below so the server tests can call the real one.
_real_check_server = doctor.check_server
_real_check_launcher = doctor.check_launcher
_real_running_configs = doctor._running_configs
_real_check_agents = doctor.check_agents
_real_check_login_start = doctor.check_login_start
_real_check_macos = doctor.check_macos


def _mint(path):
    w = GGUFWriter(str(path), "llama")
    w.add_tensor("plain.f32", np.zeros((4, 16), dtype=np.float32),
                 raw_dtype=GT.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _cfg(tmp_path, body):
    lib = tmp_path / "lib"
    lib.mkdir(exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(body.replace("<LIB>", str(lib)))
    return cfg, lib


_BASE = """
server:
  model_dirs:
    - <LIB>
models:
  m:
    path: m.gguf
"""


@pytest.fixture(autouse=True)
def _quiet_env(monkeypatch):
    """Pin the environment-dependent checks so tests are hermetic."""
    monkeypatch.setattr(doctor, "check_macos",
                        lambda: doctor._check("macos", "PASS", "pinned"))
    monkeypatch.setattr(doctor, "check_runtime",
                        lambda: doctor._check("runtime", "PASS", "pinned"))
    monkeypatch.setattr(doctor, "check_kernels",
                        lambda: doctor._check("kernels", "PASS", "pinned"))
    monkeypatch.setattr(doctor, "check_server",
                        lambda: doctor._check("server", "SKIP", "pinned"))
    monkeypatch.setattr(doctor, "check_hf_token",
                        lambda: doctor._check("hf token", "SKIP", "pinned"))
    monkeypatch.setattr(doctor, "check_launcher", lambda: None)
    monkeypatch.setattr(doctor, "check_container", lambda: None)
    monkeypatch.setattr(doctor, "check_agents", lambda: None)
    monkeypatch.setattr(doctor, "check_login_start", lambda: None)
    # Keep tests hermetic from whatever server the host machine is running.
    monkeypatch.setattr(doctor, "_running_configs", lambda path: [])


@pytest.mark.parametrize("version,status,detail", [
    ("26.6.2", "PASS", "macOS 26.6.2"),
    ("26.2", "PASS", "macOS 26.2"),
    ("26.1", "WARN", "macOS 26.1 is older than 26.2"),
    ("26", "WARN", "macOS 26 is older than 26.2"),
    ("15.7.3", "WARN", "macOS 15.7.3 is older than 26.2"),
    ("", "WARN", "version unknown, gmlx needs macOS 26.2 or newer"),
])
def test_macos_version(monkeypatch, version, status, detail):
    monkeypatch.setattr(doctor.sys, "platform", "darwin")
    monkeypatch.setattr(doctor, "_macos_version", lambda: version)
    c = _real_check_macos()
    assert c["name"] == "macos" and c["status"] == status
    assert c["detail"].startswith(detail)


def test_macos_skips_off_darwin(monkeypatch):
    monkeypatch.setattr(doctor.sys, "platform", "linux")
    assert _real_check_macos()["status"] == "SKIP"


def test_all_pass_exit_zero(tmp_path, capsys):
    cfg, lib = _cfg(tmp_path, _BASE)
    _mint(lib / "m.gguf")
    rc = doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "doctor" in out.splitlines()[0]
    assert "all checks passed." in out
    assert "PASS  config" in out and "PASS  models" in out
    assert "1 model, all paths present" in out


def test_missing_model_fails(tmp_path, capsys):
    cfg, _lib = _cfg(tmp_path, _BASE)          # m.gguf never minted
    rc = doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL  models" in out and "m: missing path" in out
    assert "1 check failed." in out


def test_warns_do_not_fail(tmp_path, capsys):
    # An unknown family is a load-time warnings.warn, not a ConfigError; the
    # config row goes WARN and the exit code stays 0. (Dangling aliases and
    # defaults.model are hard ConfigErrors and fail the config check instead.)
    body = _BASE + "    family: martian\n"
    cfg, lib = _cfg(tmp_path, body)
    _mint(lib / "m.gguf")
    rc = doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "WARN  config" in out and "1 warning" in out
    assert "unknown family" in out


def test_broken_config_fails(tmp_path, capsys):
    body = _BASE + "aliases:\n  ghost: nowhere\n"
    cfg, lib = _cfg(tmp_path, body)
    _mint(lib / "m.gguf")
    rc = doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL  config" in out and "ghost" in out
    assert "SKIP  models" in out


def test_no_config_is_warn(tmp_path, monkeypatch, capsys):
    from gmlx import config as cfgmod
    monkeypatch.setattr(cfgmod, "default_config_paths",
                        lambda **kw: [tmp_path / "absent.yaml"])
    rc = doctor.cmd_doctor([])
    out = capsys.readouterr().out
    assert rc == 0
    assert "WARN  config" in out and "gmlx init" in out
    assert "SKIP  models" in out


def test_explicit_missing_config_is_usage_error(tmp_path, capsys):
    rc = doctor.cmd_doctor(["--config", str(tmp_path / "absent.yaml")])
    assert rc == 2
    assert "no config file" in capsys.readouterr().err


def test_conditional_rows_absent_without_features(tmp_path, capsys):
    cfg, lib = _cfg(tmp_path, _BASE)
    _mint(lib / "m.gguf")
    doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert "extras" not in out and "ffmpeg" not in out
    assert "mcp tools" not in out


def test_conditional_rows_present_with_features(tmp_path, monkeypatch, capsys):
    body = """
server:
  model_dirs:
    - <LIB>
  stt: whisper-turbo
models:
  m:
    path: m.gguf
talk:
  brain: assistant
assistant:
  mcp:
    - name: fs
      command: [definitely-not-a-real-binary, /tmp]
"""
    cfg, lib = _cfg(tmp_path, body)
    _mint(lib / "m.gguf")
    import gmlx.commands.extras as extras
    monkeypatch.setattr(extras, "extra_installed", lambda x: x != "assistant")
    monkeypatch.setattr(extras, "ffmpeg_present", lambda: False)
    rc = doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL  extras" in out and "assistant" in out
    assert "FAIL  ffmpeg" in out and "brew install ffmpeg" in out
    assert "WARN  mcp tools" in out
    assert "fs: definitely-not-a-real-binary" in out


def test_the_extras_check_fails_an_mcp_release_from_2_on(tmp_path, monkeypatch):
    from importlib import metadata

    import gmlx.commands.extras as extras
    from gmlx.config import load_config
    cfg, lib = _cfg(tmp_path, """
server:
  model_dirs:
    - <LIB>
models:
  m:
    path: m.gguf
assistant:
  mcp:
    - name: fs
      command: [npx, -y, server-filesystem, /tmp]
""")
    monkeypatch.setattr(extras, "extra_installed", lambda x: True)
    monkeypatch.setattr(metadata, "version", lambda name: "2.3.0")
    row = doctor.check_extras(load_config(cfg))
    assert row["status"] == "FAIL"
    assert "mcp 2.3.0 is installed" in row["detail"]
    monkeypatch.setattr(metadata, "version", lambda name: "1.30.0")
    assert doctor.check_extras(load_config(cfg))["status"] == "PASS"


def test_the_ffmpeg_check_looks_where_the_server_looks(tmp_path, monkeypatch):
    """The server runs the ffmpeg on its PATH, but never one in a folder
    that a container session shared read-write. The row says which ffmpeg
    the server runs, and which folder on PATH it skips."""
    import json

    from gmlx.container import settings
    from gmlx.container.state import data_path
    from gmlx.safe_path import canonical
    monkeypatch.setattr(doctor, "_needed_extras", lambda cfg: ["tts"] if cfg else [])
    share, ports = tmp_path / "proj", tmp_path / "opt" / "local" / "bin"
    for folder in (share / ".venv" / "bin", ports):
        folder.mkdir(parents=True)
        (folder / "ffmpeg").write_text("#!/bin/sh\n")
        (folder / "ffmpeg").chmod(0o755)
    monkeypatch.setattr(settings, "SYSTEM_PATH", str(tmp_path / "nowhere" / "bin"))
    monkeypatch.setenv("PATH", f"{share}/.venv/bin:{ports}:/usr/bin:/bin")
    assert doctor.check_ffmpeg(object()) == {"name": "ffmpeg", "status": "PASS",
                                             "detail": f"{share}/.venv/bin/ffmpeg"}
    data_path().mkdir(parents=True, exist_ok=True)
    (data_path() / "shared.json").write_text(json.dumps({"shared": [canonical(share)]}))
    check = doctor.check_ffmpeg(object())
    assert check["status"] == "WARN"
    assert check["detail"] == (
        f"The server runs {ports}/ffmpeg. It does not look in {share}/.venv/bin, because "
        f"that PATH entry lies in {canonical(share)}, a folder that a container session "
        "shared read-write.")
    monkeypatch.setenv("PATH", f"{share}/.venv/bin:/usr/bin:/bin")
    check = doctor.check_ffmpeg(object())
    assert check["status"] == "FAIL"
    assert check["detail"].startswith("The gmlx server finds no ffmpeg on its PATH")
    assert "brew install ffmpeg" in check["detail"]


def test_assistant_exposure_warn_names_scoping(tmp_path, monkeypatch, capsys):
    import gmlx.commands.extras as extras
    monkeypatch.setattr(extras, "extra_installed", lambda x: True)
    body = """
server:
  model_dirs:
    - <LIB>
  host: 0.0.0.0
  assistant_allow_remote: true
  assistants:
    open-helper:
      model: m
    scoped-helper:
      model: m
      mcp:
        - name: w
          url: http://127.0.0.1:1/mcp
models:
  m:
    path: m.gguf
"""
    cfg, lib = _cfg(tmp_path, body)
    _mint(lib / "m.gguf")
    rc = doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0                       # WARNs do not fail doctor
    assert "WARN  assistants" in out
    assert "non-loopback 0.0.0.0" in out
    assert "open-helper (inherits full assistant.mcp tools)" in out
    assert "scoped-helper (own mcp list, 1 server)" in out
    # loopback bind: no exposure row
    body2 = body.replace("host: 0.0.0.0", "host: 127.0.0.1")
    (tmp_path / "b").mkdir()
    cfg2, lib2 = _cfg(tmp_path / "b", body2)
    _mint(lib2 / "m.gguf")
    doctor.cmd_doctor(["--config", str(cfg2)])
    assert "WARN  assistants" not in capsys.readouterr().out


def test_mcp_row_scans_alias_lists_too(tmp_path, monkeypatch, capsys):
    import gmlx.commands.extras as extras
    monkeypatch.setattr(extras, "extra_installed", lambda x: True)
    body = """
server:
  model_dirs:
    - <LIB>
  assistants:
    helper:
      model: m
      mcp:
        - name: fs
          command: [definitely-not-a-real-binary, /tmp]
models:
  m:
    path: m.gguf
"""
    cfg, lib = _cfg(tmp_path, body)
    _mint(lib / "m.gguf")
    doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert "WARN  mcp tools" in out
    assert "fs: definitely-not-a-real-binary" in out


def test_mcp_row_checks_the_shared_list_for_chat(tmp_path, monkeypatch, capsys):
    # `gmlx chat --assistant` reads assistant.mcp even when talk and every
    # alias do not, so doctor checks it.
    import gmlx.commands.extras as extras
    monkeypatch.setattr(extras, "extra_installed", lambda x: True)
    body = """
server:
  model_dirs:
    - <LIB>
assistant:
  mcp:
    - name: shared
      command: [definitely-not-a-real-binary]
models:
  m:
    path: m.gguf
"""
    cfg, lib = _cfg(tmp_path, body)
    _mint(lib / "m.gguf")
    doctor.cmd_doctor(["--config", str(cfg)])
    assert "shared: definitely-not-a-real-binary" in capsys.readouterr().out


def test_deep_reads_headers(tmp_path, capsys):
    cfg, lib = _cfg(tmp_path, _BASE)
    _mint(lib / "m.gguf")
    rc = doctor.cmd_doctor(["--config", str(cfg), "--deep"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "headers ok" in out


def test_json_shape(tmp_path, capsys):
    cfg, lib = _cfg(tmp_path, _BASE)
    _mint(lib / "m.gguf")
    rc = doctor.cmd_doctor(["--config", str(cfg), "--json"])
    v = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert v["ok"] is True and v["version"]
    names = [c["name"] for c in v["checks"]]
    assert names[:6] == ["macos", "runtime", "kernels", "config", "models",
                         "server"]
    assert all({"name", "status", "detail"} <= set(c) for c in v["checks"])


def test_doctor_prints_running_server_row(tmp_path, monkeypatch, capsys):
    # The server row a user actually reads: a healthy background server prints
    # PASS with the running-at host:port (pid) detail through the real
    # check_server, end to end in cmd_doctor (the autouse pin is overridden).
    import gmlx.serve.lifecycle as lifecycle
    monkeypatch.setattr(doctor, "check_server", _real_check_server)
    monkeypatch.setattr(lifecycle, "list_runs",
                        lambda: [{"host": "127.0.0.1", "port": 8080,
                                  "pid": 1234}])
    monkeypatch.setattr(lifecycle, "identity_ok", lambda run: True)
    monkeypatch.setattr(lifecycle, "_health_ok", lambda h, p: True)
    cfg, lib = _cfg(tmp_path, _BASE)
    _mint(lib / "m.gguf")
    rc = doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "PASS  server" in out
    assert "running at 127.0.0.1:8080 (pid 1234)" in out


def test_stale_server_warns(monkeypatch):
    import gmlx.serve.lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, "list_runs",
                        lambda: [{"host": "127.0.0.1", "port": 8080,
                                  "pid": 99999999}])
    monkeypatch.setattr(lifecycle, "identity_ok", lambda run: False)
    c = _real_check_server()
    assert c["status"] == "WARN"
    assert "1 stale run file [127.0.0.1:8080]" in c["detail"]


def test_healthy_server_passes(monkeypatch):
    import gmlx.serve.lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, "list_runs",
                        lambda: [{"host": "127.0.0.1", "port": 8080,
                                  "pid": 1234}])
    monkeypatch.setattr(lifecycle, "identity_ok", lambda run: True)
    monkeypatch.setattr(lifecycle, "_health_ok", lambda h, p: True)
    c = _real_check_server()
    assert c["status"] == "PASS"
    assert "running at 127.0.0.1:8080 (pid 1234)" in c["detail"]


def test_an_ipv6_server_shows_its_host_in_brackets(monkeypatch):
    import gmlx.serve.lifecycle as lifecycle
    runs = [{"host": "::", "port": 8080, "pid": 1234},
            {"host": "::1", "port": 8081, "pid": 99999999}]
    monkeypatch.setattr(lifecycle, "list_runs", lambda: runs)
    monkeypatch.setattr(lifecycle, "identity_ok", lambda run: run["pid"] == 1234)
    monkeypatch.setattr(lifecycle, "_health_ok", lambda h, p: True)
    assert _real_check_server()["detail"] == (
        "running at [::]:8080 (pid 1234); 1 stale run file [[::1]:8081] "
        "(gmlx stop cleans up)")
    monkeypatch.setattr(lifecycle, "_health_ok", lambda h, p: False)
    assert _real_check_server()["detail"].startswith(
        "[::]:8080 (pid 1234) not answering /health")


@pytest.mark.parametrize("healthy", [True, False])
def test_a_headless_server_is_not_a_stale_run_file(monkeypatch, healthy):
    """A headless agent's runfile records no pid, and gmlx stop refuses it."""
    import gmlx.serve.lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, "list_runs",
                        lambda: [{"host": "127.0.0.1", "port": 9001, "pid": None,
                                  "managed_by": "launchd"}])
    monkeypatch.setattr(lifecycle, "identity_ok", lambda run: False)
    monkeypatch.setattr(lifecycle, "_health_ok", lambda h, p: healthy)
    c = _real_check_server()
    assert "stale" not in c["detail"]
    if healthy:
        assert c == {"name": "server", "status": "PASS",
                     "detail": "running at 127.0.0.1:9001 (managed by launchd)"}
    else:
        assert c["status"] == "WARN" and c["detail"] == (
            "127.0.0.1:9001 (managed by launchd) not answering /health")


def test_services_bare_repo_id_is_not_a_local_dir():
    """A bare HF repo id (org/name) contains a separator but is a repo
    reference; it must not FAIL as a missing local directory."""
    import types

    cfg = types.SimpleNamespace(
        embeddings="mlx-community/bge-m3-mlx-8bit",
        rerank=None, stt=None, tts=None, model_dirs=[])
    row = doctor.check_services(cfg)
    assert row["status"] == "PASS"


def test_services_missing_local_dir_still_fails(tmp_path):
    import types

    cfg = types.SimpleNamespace(
        embeddings=str(tmp_path / "not-there"),
        rerank=None, stt=None, tts=None, model_dirs=[])
    row = doctor.check_services(cfg)
    assert row["status"] == "FAIL"


# launcher: the renamed interpreter copy must actually execute - an
# interpreter swap under the venv can strand it (dyld abort before main()).
def test_launcher_pass_with_working_stub(monkeypatch):
    import sys as _sys

    if _sys.platform != "darwin":
        pytest.skip("launcher stub is macOS-only")
    import gmlx.serve.procname as procname
    monkeypatch.setattr(procname, "named_python", lambda: _sys.executable)
    c = _real_check_launcher()
    assert c["status"] == "PASS"


def test_launcher_fail_reports_dyld_line(monkeypatch, tmp_path):
    import sys as _sys

    if _sys.platform != "darwin":
        pytest.skip("launcher stub is macOS-only")
    import gmlx.serve.procname as procname
    bad = tmp_path / "gmlx"
    bad.write_text("#!/bin/sh\n"
                   "echo 'dyld[1]: Library not loaded: @executable_path/../"
                   "lib/libpython3.12.dylib' >&2\nexit 134\n")
    bad.chmod(0o755)
    monkeypatch.setattr(procname, "named_python", lambda: str(bad))
    c = _real_check_launcher()
    assert c["status"] == "FAIL"
    assert "Library not loaded" in c["detail"]


def test_launcher_warn_when_no_stub(monkeypatch):
    import sys as _sys

    if _sys.platform != "darwin":
        pytest.skip("launcher stub is macOS-only")
    import gmlx.serve.procname as procname
    monkeypatch.setattr(procname, "named_python", lambda: None)
    monkeypatch.setattr(procname, "named_python_failure", lambda: "codesign failed (boom)")
    c = _real_check_launcher()
    assert c["status"] == "WARN"
    assert "codesign failed (boom)" in c["detail"]
    assert "cluster off" in c["detail"]


# Extras follow the RUNNING server's config too: `serve --config talk.yaml`
# enables features the default-location config leaves commented out, and a
# doctor that only reads the latter would pass while wake mode degrades.
def test_extras_row_follows_running_server_config(tmp_path, monkeypatch, capsys):
    cfg, lib = _cfg(tmp_path, _BASE)               # no features configured
    _mint(lib / "m.gguf")
    talk_body = _BASE + "talk:\n  wake_word: hey\n"
    served = tmp_path / "served.yaml"
    served.write_text(talk_body.replace("<LIB>", str(lib)))

    from gmlx import config as cfgmod
    import gmlx.commands.extras as extras
    served_cfg = cfgmod.load_config(str(served))
    monkeypatch.setattr(doctor, "_running_configs",
                        lambda path: [(served_cfg, str(served))])
    monkeypatch.setattr(extras, "extra_installed", lambda x: False)
    monkeypatch.setattr(extras, "missing_extra_modules",
                        lambda x: ["sherpa_onnx"])
    monkeypatch.setattr(extras, "ffmpeg_present", lambda: True)
    rc = doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL  extras" in out
    assert "talk (sherpa_onnx)" in out
    assert f"[server config {served}]" in out
    # The command depends on how gmlx was installed (uv tool / pipx / pip),
    # so assert the row carries whatever this environment's is.
    import gmlx.commands.extras as extras
    assert extras.install_hint("talk") in out
    assert "PASS  ffmpeg" in out                   # audio need carried over too


def test_running_configs_skip_stale_and_primary(tmp_path, monkeypatch):
    import gmlx.serve.lifecycle as lifecycle
    lib = tmp_path / "lib"
    lib.mkdir()
    primary = tmp_path / "cfg.yaml"
    other = tmp_path / "other.yaml"
    for p in (primary, other):
        p.write_text(_BASE.replace("<LIB>", str(lib)))
    monkeypatch.setattr(lifecycle, "list_runs", lambda: [
        {"config_abspath": str(primary), "pid": 1},   # doctor already has it
        {"config_abspath": str(other), "pid": 2},     # stale -> skipped
        {"config_abspath": None, "pid": 3},           # discovery start
    ])
    monkeypatch.setattr(lifecycle, "identity_ok", lambda run: False)
    assert _real_running_configs(str(primary)) == []
    monkeypatch.setattr(lifecycle, "identity_ok", lambda run: True)
    got = _real_running_configs(str(primary))
    assert [p for _cfg2, p in got] == [str(other)]


def test_running_configs_read_an_old_relative_config_in_the_server_folder(
        tmp_path, monkeypatch):
    """An older gmlx recorded --config gmlx.yaml relative to the server's
    folder, and doctor runs in another folder that can hold a gmlx.yaml."""
    import gmlx.serve.lifecycle as lifecycle
    lib = tmp_path / "lib"
    lib.mkdir()
    (tmp_path / "srv").mkdir()
    (tmp_path / "here").mkdir()
    served = tmp_path / "srv" / "gmlx.yaml"
    served.write_text(_BASE.replace("<LIB>", str(lib)))
    (tmp_path / "here" / "gmlx.yaml").write_text(_BASE.replace("<LIB>", str(lib)))
    monkeypatch.chdir(tmp_path / "here")
    monkeypatch.setattr(lifecycle, "identity_ok", lambda run: True)
    monkeypatch.setattr(lifecycle, "list_runs", lambda: [
        {"config_abspath": "gmlx.yaml", "pid": 1, "cwd": str(tmp_path / "srv")},
        {"config_abspath": "gmlx.yaml", "pid": 2}])
    monkeypatch.setattr(lifecycle, "process_cwd", lambda pid: None)
    assert [p for _cfg2, p in _real_running_configs(None)] == [str(served)]


# launchd agents row
def test_agents_row_states(monkeypatch, tmp_path):
    import sys as _sys
    if _sys.platform != "darwin":
        pytest.skip("launchd is macOS-only")
    import gmlx.serve.lifecycle as lifecycle
    plists = [tmp_path / "com.gmlx.commands.menubar.plist",
              tmp_path / "com.gmlx.serve.server.127-0-0-1-8080.plist"]
    for p in plists:
        p.write_text("x")
    monkeypatch.setattr(doctor, "_agent_plists", lambda: sorted(plists))
    monkeypatch.setattr(lifecycle, "agent_loaded", lambda label: True)
    c = _real_check_agents()
    assert c["status"] == "PASS" and "2 agents" in c["detail"]
    monkeypatch.setattr(lifecycle, "agent_loaded",
                        lambda label: label == "com.gmlx.commands.menubar")
    c = _real_check_agents()
    assert c["status"] == "WARN"
    assert "com.gmlx.serve.server.127-0-0-1-8080" in c["detail"]
    assert "gmlx service" in c["detail"]


def test_a_login_start_of_a_bare_serve_warns(monkeypatch, tmp_path):
    """0.4.19 wrote such starts. A bare serve now needs a config, so they
    exit at every login, with the reason only in a log."""
    import plistlib
    import sys as _sys

    import gmlx.commands.menubar as mb
    import gmlx.config as config
    if _sys.platform != "darwin":
        pytest.skip("launchd is macOS-only")
    user_config = tmp_path / "gmlx.yaml"
    monkeypatch.setattr(config, "default_config_paths", lambda **kw: [user_config])

    def starts(menu_argv, agent_args):
        monkeypatch.setattr(mb, "load_menubar_settings",
                            lambda: {"autostart": {"argv": menu_argv}})
        agent = tmp_path / "com.gmlx.serve.server.127-0-0-1-8081.plist"
        agent.write_bytes(plistlib.dumps({"ProgramArguments": [
            "/app/gmlx", "serve", *agent_args, "--host", "127.0.0.1", "--port", "8081",
            "--foreground", "--launchd"]}))
        menu = tmp_path / "com.gmlx.commands.menubar.plist"
        menu.write_bytes(plistlib.dumps({"ProgramArguments": [
            "/app/gmlx", "launch", "menubar", "--foreground", "--launchd"]}))
        monkeypatch.setattr(doctor, "_agent_plists", lambda: [menu, agent])
        return _real_check_login_start()

    bare = ["/py", "-m", "gmlx", "serve", "--host", "127.0.0.1", "--port", "8080"]
    c = starts(bare, [])
    assert c["status"] == "WARN"
    assert c["detail"] == (
        "the menu bar's server autostart and com.gmlx.serve.server.127-0-0-1-8081 "
        "start gmlx serve with no config, which exits at login. Run gmlx init to "
        "create ~/.config/gmlx/gmlx.yaml. A headless agent stays stopped until the "
        f"next login, so after gmlx init, run launchctl kickstart gui/{os.getuid()}/"
        "com.gmlx.serve.server.127-0-0-1-8081, or log out and log in again. To remove "
        "the start instead, run gmlx service uninstall --port 8081. gmlx service "
        "uninstall also removes the menu bar's login item.")
    # With no menu bar login item, the uninstall removes the agent only.
    monkeypatch.setattr(doctor, "_agent_plists", lambda: [
        tmp_path / "com.gmlx.serve.server.127-0-0-1-8081.plist"])
    assert _real_check_login_start()["detail"].endswith(
        "To remove the start instead, run gmlx service uninstall --port 8081.")
    assert starts(bare, ["--models-dir", "/m"])["detail"].endswith(
        "or remove the start with gmlx service uninstall.")
    # A config, a model or a model folder makes the start work, and so does
    # a user-level config.
    conf = tmp_path / "c.yaml"
    conf.write_text("models: {}\n")
    assert starts([*bare, "--config", str(conf)], ["/m/a.gguf"]) is None
    assert starts(bare, ["--models-dir", "/m"])["detail"].startswith(
        "the menu bar's server autostart starts gmlx serve")
    user_config.write_text("models: {}\n")
    assert starts(bare, []) is None


def test_doctor_warns_for_a_login_start_whose_config_it_cannot_read(tmp_path,
                                                                     monkeypatch):
    """An older gmlx recorded --config gmlx.yaml relative to the folder it ran
    in, and launchd runs a login start in /."""
    import plistlib
    import sys as _sys

    import gmlx.commands.menubar as mb
    import gmlx.config as config
    if _sys.platform != "darwin":
        pytest.skip("launchd is macOS-only")
    user_config = tmp_path / "gmlx.yaml"
    monkeypatch.setattr(config, "default_config_paths", lambda **kw: [user_config])
    old = ["/py", "-m", "gmlx", "serve", "--config", "gmlx.yaml", "--port", "8080"]
    monkeypatch.setattr(mb, "load_menubar_settings",
                        lambda: {"autostart": {"argv": old, "port": 8080}})
    monkeypatch.setattr(doctor, "_agent_plists", lambda: [])
    c = _real_check_login_start()
    assert c["status"] == "WARN"
    assert c["detail"] == (
        "the menu bar's server autostart starts gmlx serve with --config gmlx.yaml, a "
        "relative path that a login start cannot find, so the server does not start "
        "at login. Move the gmlx.yaml that the server should read at login to "
        "~/.config/gmlx/gmlx.yaml, then run gmlx stop, then run gmlx service install.")

    user_config.write_text("models: {}\n")
    agent = tmp_path / "com.gmlx.serve.server.127-0-0-1-8081.plist"
    agent.write_bytes(plistlib.dumps({"ProgramArguments": [
        "/app/gmlx", "serve", "--config", "/gone/gmlx.yaml", "--host", "127.0.0.1",
        "--port", "8081", "--foreground", "--launchd"]}))
    monkeypatch.setattr(doctor, "_agent_plists", lambda: [agent])
    assert _real_check_login_start()["detail"] == (
        "the menu bar's server autostart starts gmlx serve with --config gmlx.yaml, a "
        "relative path that a login start cannot find, so the server does not start "
        "at login. com.gmlx.serve.server.127-0-0-1-8081 starts gmlx serve with "
        "--config /gone/gmlx.yaml, a file that does not exist, so the server does not "
        "start at login. Run gmlx stop, then run gmlx service install --config <full "
        "path>, then run gmlx service install --headless --port 8081 --config <full "
        "path>, where <full path> names the gmlx.yaml to start at login.")


def test_a_login_start_step_keeps_a_host_other_than_the_default(tmp_path,
                                                               monkeypatch):
    """The agent's name holds its host, so an install without --host would
    add a second agent and leave the broken one."""
    import plistlib
    import sys as _sys

    import gmlx.commands.menubar as mb
    import gmlx.config as config
    if _sys.platform != "darwin":
        pytest.skip("launchd is macOS-only")
    user_config = tmp_path / "gmlx.yaml"
    user_config.write_text("models: {}\n")
    monkeypatch.setattr(config, "default_config_paths", lambda **kw: [user_config])
    monkeypatch.setattr(mb, "load_menubar_settings", lambda: {"autostart": {
        "argv": ["/py", "-m", "gmlx", "serve", "--config", "gmlx.yaml"],
        "host": "0.0.0.0", "port": 8080}})
    agent = tmp_path / "com.gmlx.serve.server.0-0-0-0-8081.plist"
    agent.write_bytes(plistlib.dumps({"ProgramArguments": [
        "/app/gmlx", "serve", "--config", "/gone/gmlx.yaml", "--host", "0.0.0.0",
        "--port", "8081", "--foreground", "--launchd"]}))
    monkeypatch.setattr(doctor, "_agent_plists", lambda: [agent])
    assert _real_check_login_start()["detail"].endswith(
        "Run gmlx stop --host 0.0.0.0, then run gmlx service install --host 0.0.0.0 "
        "--config <full path>, then run gmlx service install --headless --host "
        "0.0.0.0 --port 8081 --config <full path>, where <full path> names the "
        "gmlx.yaml to start at login.")


def test_agents_row_absent_without_plists(monkeypatch):
    monkeypatch.setattr(doctor, "_agent_plists", lambda: [])
    assert _real_check_agents() is None


# memory row: RAM vs configured model sizes
def _ram(monkeypatch, n_bytes):
    import gmlx.load.memfit as memfit
    monkeypatch.setattr(memfit, "total_ram_bytes", lambda: n_bytes)


def test_memory_row_passes_when_models_fit(tmp_path, monkeypatch, capsys):
    cfg, lib = _cfg(tmp_path, _BASE)
    _mint(lib / "m.gguf")
    _ram(monkeypatch, 64 * 1024**3)
    rc = doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "PASS  memory" in out and "64 GB RAM; configured models fit" in out


def test_memory_row_warns_on_over_ram_model(tmp_path, monkeypatch, capsys):
    cfg, lib = _cfg(tmp_path, _BASE)
    _mint(lib / "m.gguf")
    _ram(monkeypatch, 256)                  # tiny "machine": m.gguf is over
    rc = doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0                          # advisory WARN, not a failure
    assert "WARN  memory" in out
    assert "larger than RAM: m (" in out
    assert "stream: experts" in out


@pytest.mark.parametrize("ram_gib", [256, 128])
def test_memory_row_judges_a_model_without_its_file_read_tables(
        tmp_path, monkeypatch, capsys, ram_gib):
    """DeepSeek-V4.1-Flash 1017 UD-IQ2_XXS: 300.5 GB, 135.2 GB of it an
    engram table the load reads from the file. A 256 GB Studio holds the
    rest, so the row passes; a 128 GB M5 Max does not."""
    import gmlx.commands.manage as manage
    import gmlx.serve.capacity as cap
    cfg, lib = _cfg(tmp_path, _BASE)
    _mint(lib / "m.gguf")
    _ram(monkeypatch, ram_gib * 1024**3)
    monkeypatch.setattr(manage, "_model_size_bytes",
                        lambda path, dirs: 300_469_616_416)
    monkeypatch.setattr(cap, "deferred_table_bytes",
                        lambda path, *a, **k: 135_172_021_600)
    assert doctor.cmd_doctor(["--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    if ram_gib == 256:
        assert "PASS  memory" in out and "configured models fit" in out
    else:
        assert "WARN  memory" in out
        assert "larger than RAM: m (279.8 GB)" in out


def test_memory_row_skips_streamed_models(tmp_path, monkeypatch, capsys):
    body = _BASE + "    stream: experts\n"
    cfg, lib = _cfg(tmp_path, body)
    _mint(lib / "m.gguf")
    _ram(monkeypatch, 256)
    rc = doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "PASS  memory" in out            # streamed on purpose: no warning


def test_memory_row_skips_without_ram_probe(tmp_path, monkeypatch, capsys):
    cfg, lib = _cfg(tmp_path, _BASE)
    _mint(lib / "m.gguf")
    _ram(monkeypatch, None)
    rc = doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "SKIP  memory" in out and "could not read machine RAM" in out


# memory row: streaming plan for stream: experts entries
def _mint_moe(path):
    w = GGUFWriter(str(path), "llama")
    w.add_uint32("llama.block_count", 1)
    w.add_uint32("llama.expert_count", 8)
    w.add_uint32("llama.expert_used_count", 2)
    w.add_tensor("token_embd.weight", np.zeros((32, 64), dtype=np.float16))
    w.add_tensor("blk.0.attn_q.weight", np.zeros((64, 64), dtype=np.float16))
    for kind in ("gate", "up", "down"):
        w.add_tensor(f"blk.0.ffn_{kind}_exps.weight",
                     np.zeros((8, 64, 64), dtype=np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _ws(monkeypatch, n_bytes):
    """Pin the working set: the CPU default device (CI) has none to read."""
    monkeypatch.setattr(_mc, "working_set_bytes", lambda: n_bytes)


def test_memory_row_reports_streaming_plan(tmp_path, monkeypatch, capsys):
    body = _BASE + "    stream: experts\n"
    cfg, lib = _cfg(tmp_path, body)
    _mint_moe(lib / "m.gguf")
    _ram(monkeypatch, 64 * 1024**3)
    _ws(monkeypatch, 48e9)
    rc = doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "PASS  memory" in out
    assert "configured models fit; streaming: m: fits in RAM, streaming is optional" in out


def test_memory_row_warns_when_every_token_weights_exceed_ceiling(
        tmp_path, monkeypatch, capsys):
    from gmlx.stream import plan as sp
    from gmlx.stream.budget import KvRoom
    body = _BASE + "    stream: experts\n"
    cfg, lib = _cfg(tmp_path, body)
    _mint_moe(lib / "m.gguf")
    _ram(monkeypatch, 64 * 1024**3)
    _ws(monkeypatch, 48e9)

    def too_big(model, **kw):
        return sp.BoxPlan(
            ram_bytes=64 * 1024**3, working_set_bytes=48e9, ceiling_bytes=45e9,
            room=KvRoom(4e9, 32768, 1, 0, 0, 0, priced=False), arena_bytes=0,
            expert_bytes=model.expert_bytes, ring_fits=False, floor_bytes=0,
            short_bytes=9e9,
            verdict=sp.VERDICT_TOO_BIG)
    monkeypatch.setattr(sp, "box_plan", too_big)
    rc = doctor.cmd_doctor(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0                          # advisory
    assert "WARN  memory" in out
    assert "cannot stream: m: every-token weights 0.0 GB + KV room 4.0 GB exceed the 45.0 GB ceiling by 9.0 GB" in out
    assert "every-token weights must fit under the memory ceiling" in out


# stream marks row: a `stream: experts` key discovery wrote that no longer holds
@pytest.mark.parametrize("marked,shell,own,row", [
    (True, None, None, True), (False, None, None, False),
    (True, "0", None, False), (True, "0", "auto", True)])
def test_the_stream_marks_row_names_a_mark_the_model_fits_without(
        tmp_path, monkeypatch, capsys, marked, shell, own, row):
    """Flash-Next marked before its table, which alone brings it under the
    budget, streamed on its own: the row sends the user to sync-models. A
    key the user wrote is theirs, and the row says nothing. A shell
    GMLX_STREAM_PLE=0 holds the table, which keeps the mark, unless the
    model's own ``tables`` key reads it from the file."""
    import gmlx.config as config_mod
    import gmlx.load.discovery as discovery
    from helpers import FLASH_NEXT, flash_next_under_its_table

    note = f"  # {discovery.STREAM_MARK_NOTE}" if marked else ""
    cfg, lib = _cfg(tmp_path, _BASE.replace("m.gguf", FLASH_NEXT)
                    + f"    stream: experts{note}\n"
                    + (f"    tables: {own}\n" if own else ""))
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    if shell is not None:
        monkeypatch.setenv("GMLX_STREAM_PLE", shell)
        monkeypatch.setattr(config_mod, "SHELL_STREAM_PLE", shell)
    flash_next_under_its_table(monkeypatch, lib)
    _ram(monkeypatch, 64 * 1024**3)
    _ws(monkeypatch, 48e9)
    assert doctor.cmd_doctor(["--config", str(cfg)]) == 0
    out = capsys.readouterr().out
    line = ("WARN  stream marks  m: discovery set `stream: experts`, and the "
            "model fits in memory now; run `gmlx sync-models` to drop the key")
    assert (line in out) is row
    assert ("stream marks" in out) is row


def test_the_mcp_row_names_a_tool_server_that_gmlx_will_not_run(tmp_path, monkeypatch):
    """gmlx never runs a tool server from a folder that a container session
    shared read-write, so the row does not pass it as a command on PATH."""
    import json
    from types import SimpleNamespace

    from gmlx.config import McpServerCfg
    from gmlx.container.settings import forget_step
    from gmlx.container.state import data_path
    from gmlx.safe_path import canonical
    share = tmp_path / "proj"
    (share / "bin").mkdir(parents=True)
    tool = share / "bin" / "mcp-tool"
    tool.write_text("#!/bin/sh\n")
    tool.chmod(0o755)
    cfg = SimpleNamespace(assistant=SimpleNamespace(mcp=[
        McpServerCfg(name="fs", command=[str(tool)]),
        McpServerCfg(name="named", command=["mcp-tool"])]), assistants={})
    monkeypatch.setenv("PATH", f"{share}/bin:/usr/bin:/bin")
    assert doctor.check_mcp(cfg)["status"] == "PASS"
    data_path().mkdir(parents=True, exist_ok=True)
    (data_path() / "shared.json").write_text(json.dumps({"shared": [canonical(share)]}))
    assert doctor.check_mcp(cfg) == {"name": "mcp tools", "status": "WARN", "detail": (
        f"missing binaries: named: mcp-tool (gmlx does not look in {share}/bin, because "
        f"that PATH entry lies in {canonical(share)}, a folder that a container session "
        f"shared read-write); will not run fs: {tool}, which lies in "
        f"{canonical(share)}, a folder that a container session shared read-write "
        f"({forget_step(canonical(share)).rstrip('.')})")}
    assert "gmlx launch --forget-share" in forget_step(canonical(share))
