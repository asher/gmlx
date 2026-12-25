"""Multi-turn environment step types, Python env loader, and persistent JSONL env worker."""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import selectors
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from gmlx.tune.rl_reward import (
    _ACTIVE_WORKER_PIDS,
    _SpawnedProc,
    _spawn_isolated_worker,
)


class EnvWorkerError(RuntimeError):
    """Fatal environment worker error (timeout, crash, or malformed protocol)."""


class EnvItemError(RuntimeError):
    """Per-item environment error raised when ``on_env_error == 'abort'``."""


@dataclass
class EnvStepInput:
    """One completed assistant turn passed to a multi-turn environment."""

    episode_id: str
    prompt_id: str | None
    prompt_idx: int
    sample_idx: int
    turn: int
    prompt_text: str
    text: str
    thinking_text: str
    answer_text: str
    finish_reason: str
    meta: dict[str, Any]


@dataclass
class EnvStepOutput:
    """Environment response for one episode turn."""

    observation: str = ""
    done: bool = False
    reward: float = 0.0
    role: str = "user"
    error: str | None = None


def load_env_callable(
    spec: str,
) -> Callable[[Sequence[EnvStepInput]], Sequence[EnvStepOutput | Mapping[str, Any]]]:
    """Load ``module:func`` or ``path/to/file.py:func`` into an environment step callable."""
    if ":" not in spec:
        raise ValueError(
            f"env spec {spec!r} must have the form 'module:fn' or 'file.py:fn'"
        )
    target, attr = spec.rsplit(":", 1)
    target = target.strip()
    attr = attr.strip()
    if not target or not attr:
        raise ValueError(
            f"env spec {spec!r} must have non-empty module/file and function names"
        )
    expanded = os.path.expanduser(target)
    if expanded.endswith(".py") or os.path.isfile(expanded):
        if not os.path.isfile(expanded):
            raise ValueError(f"env file not found: {expanded}")
        parent_dir = os.path.dirname(os.path.abspath(expanded))
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)
        mod_spec = importlib.util.spec_from_file_location("_gmlx_rl_env", expanded)
        if mod_spec is None or mod_spec.loader is None:
            raise ValueError(f"cannot load env module from {expanded}")
        mod = importlib.util.module_from_spec(mod_spec)
        sys.modules["_gmlx_rl_env"] = mod
        try:
            mod_spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop("_gmlx_rl_env", None)
            raise
    else:
        cwd = os.getcwd()
        if "" not in sys.path and cwd not in sys.path:
            sys.path.insert(0, cwd)
        mod = importlib.import_module(target)
    fn = getattr(mod, attr, None)
    if fn is None or not callable(fn):
        raise ValueError(
            f"env attribute {attr!r} in {target!r} is missing or not callable"
        )
    return fn


def _type_label(val: Any) -> str:
    t = type(val)
    return t.__name__ if t.__module__ == "builtins" else f"{t.__module__}.{t.__name__}"


def _parse_item_result(
    idx: int,
    *,
    obs: Any,
    done: Any,
    reward: Any,
    role: Any,
    err: Any,
    on_env_error: str,
    source: str,
) -> tuple[EnvStepOutput, bool, bool]:
    """Validate one environment item response and apply ``on_env_error``.

    Returns ``(output, valid, is_error)``.
    """
    has_err = err is not None and err != ""
    bad_reason: str | None = None
    parsed_reward = 0.0
    parsed_done = True
    parsed_obs = ""
    parsed_role = "user"

    if has_err:
        bad_reason = str(err)
    else:
        if not isinstance(done, (bool, np.bool_)):
            bad_reason = f"'done' must be a bool, got {_type_label(done)}"
        else:
            is_done = bool(done)
            if not (isinstance(obs, str) or (is_done and obs is None)):
                bad_reason = (
                    f"'observation' must be a string, got {_type_label(obs)}"
                )
            elif isinstance(reward, (bool, np.bool_)) or not isinstance(
                reward, (int, float, np.integer, np.floating)
            ):
                bad_reason = f"invalid reward {reward!r}"
            elif not math.isfinite(float(reward)):
                bad_reason = f"non-finite reward {reward!r}"
            elif role is not None and (not isinstance(role, str) or not role.strip()):
                bad_reason = f"'role' must be a non-empty string, got {role!r}"
            else:
                parsed_done = is_done
                parsed_obs = "" if obs is None else str(obs)
                parsed_reward = float(reward)
                parsed_role = "user" if role is None else str(role)

    if bad_reason is not None:
        if on_env_error == "abort":
            raise EnvItemError(
                f"{source} failed for item {idx}: {bad_reason}"
            )
        if on_env_error == "mask":
            return (
                EnvStepOutput(observation="", done=True, reward=0.0, error=bad_reason),
                False,
                True,
            )
        return (
            EnvStepOutput(observation="", done=True, reward=0.0, error=bad_reason),
            True,
            True,
        )

    return (
        EnvStepOutput(
            observation=parsed_obs,
            done=parsed_done,
            reward=parsed_reward,
            role=parsed_role,
            error=None,
        ),
        True,
        False,
    )


def coerce_env_outputs(
    raw_outputs: Any,
    expected_len: int,
    *,
    on_env_error: str,
) -> tuple[list[EnvStepOutput], list[bool], int]:
    """Validate and coerce the return value of an in-process ``env_step_fn``."""
    if isinstance(raw_outputs, (str, bytes)) or not isinstance(raw_outputs, Sequence):
        raise EnvItemError(
            f"env_step_fn must return a sequence of length {expected_len}, "
            f"got {type(raw_outputs).__name__}"
        )
    if len(raw_outputs) != expected_len:
        raise EnvItemError(
            f"env_step_fn returned {len(raw_outputs)} item(s), expected {expected_len}"
        )
    outputs: list[EnvStepOutput] = []
    valid: list[bool] = []
    n_errors = 0
    for idx, entry in enumerate(raw_outputs):
        if isinstance(entry, EnvStepOutput):
            obs = entry.observation
            done = entry.done
            reward = entry.reward
            role = entry.role
            err = entry.error
        elif isinstance(entry, Mapping):
            obs = entry.get("observation", "")
            done = entry.get("done", False)
            reward = entry.get("reward", 0.0)
            role = entry.get("role", "user")
            err = entry.get("error")
        else:
            if on_env_error == "abort":
                raise EnvItemError(
                    f"env_step_fn item {idx} must be EnvStepOutput or dict, "
                    f"got {type(entry).__name__}"
                )
            n_errors += 1
            outputs.append(
                EnvStepOutput(
                    observation="",
                    done=True,
                    reward=0.0,
                    error=f"invalid output type {type(entry).__name__}",
                )
            )
            valid.append(on_env_error != "mask")
            continue
        out, ok, is_err = _parse_item_result(
            idx,
            obs=obs,
            done=done,
            reward=reward,
            role=role,
            err=err,
            on_env_error=on_env_error,
            source="env_step_fn",
        )
        if is_err:
            n_errors += 1
        outputs.append(out)
        valid.append(ok)
    return outputs, valid, n_errors


class EnvWorker:
    """Persistent JSONL multi-turn environment subprocess spawned with ``shell=False``.

    Runs in its own process group (registered in ``_ACTIVE_WORKER_PIDS``) so
    the first Ctrl-C lets the current step finish cleanly and the second
    Ctrl-C kills the worker process group immediately.
    """

    def __init__(self, cmd: str | Sequence[str], *, timeout: float = 60.0):
        if isinstance(cmd, str):
            argv = shlex.split(cmd)
        else:
            argv = [str(x) for x in cmd]
        if not argv:
            raise ValueError("env_cmd must not be empty")
        t = float(timeout)
        if not (math.isfinite(t) and t > 0.0):
            raise ValueError(f"env_timeout must be finite and > 0, got {timeout}")
        self.argv = argv
        self.timeout = t
        self._proc: _SpawnedProc | subprocess.Popen[bytes] | None = None
        self._buf = b""
        self._failed = False
        self._first_error: str | None = None

    def _mark_failed(self, msg: str) -> None:
        self._failed = True
        if self._first_error is None:
            self._first_error = msg

    def _failed_message(self) -> str:
        if self._first_error:
            return (
                f"env worker {self.argv!r} previously failed "
                f"({self._first_error}) and cannot be restarted"
            )
        return (
            f"env worker {self.argv!r} previously failed and cannot be restarted"
        )

    def start(self) -> None:
        if self._failed:
            raise EnvWorkerError(self._failed_message())
        if self._proc is not None:
            return
        argv = list(self.argv)
        if os.sep not in argv[0]:
            resolved = shutil.which(argv[0])
            if resolved is None:
                raise EnvWorkerError(
                    f"failed to start env worker {self.argv!r}: executable not found"
                )
            argv[0] = resolved
        try:
            self._proc = _spawn_isolated_worker(argv)
        except OSError as e:
            raise EnvWorkerError(
                f"failed to start env worker {self.argv!r}: {e}"
            ) from e
        _ACTIVE_WORKER_PIDS.add(self._proc.pid)
        self._buf = b""
        proc = self._proc
        rc = proc.poll()
        if rc is None and proc.stdout is not None:
            sel = selectors.DefaultSelector()
            try:
                sel.register(proc.stdout.fileno(), selectors.EVENT_READ)
                events = sel.select(timeout=0.15)
            finally:
                sel.close()
            if events:
                try:
                    rc = proc.wait(timeout=0.05)
                except subprocess.TimeoutExpired:
                    rc = None
        if rc is not None:
            msg = f"env worker {self.argv!r} exited immediately with code {rc}"
            self._mark_failed(msg)
            self.close()
            raise EnvWorkerError(msg)

    def check_alive(self) -> None:
        """Raise ``EnvWorkerError`` if a started worker exited since startup."""
        if self._failed:
            raise EnvWorkerError(self._failed_message())
        proc = self._proc
        if proc is None:
            return
        rc = proc.poll()
        if rc is not None:
            msg = f"env worker {self.argv!r} exited unexpectedly with code {rc}"
            self._mark_failed(msg)
            self.close()
            raise EnvWorkerError(msg)

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        self._buf = b""
        if proc is None:
            return
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        _ACTIVE_WORKER_PIDS.discard(proc.pid)

    def __enter__(self) -> "EnvWorker":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False

    def _write_line(self, payload: bytes, *, deadline: float) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise EnvWorkerError("env worker is not running")
        fd = proc.stdin.fileno()
        os.set_blocking(fd, False)
        view = memoryview(payload)
        sent = 0
        sel = selectors.DefaultSelector()
        try:
            sel.register(fd, selectors.EVENT_WRITE)
            while sent < len(view):
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise EnvWorkerError(
                        f"env worker timed out writing request after {self.timeout:.1f}s"
                    )
                events = sel.select(timeout=rem)
                if not events:
                    raise EnvWorkerError(
                        f"env worker timed out writing request after {self.timeout:.1f}s"
                    )
                try:
                    n = os.write(fd, view[sent:])
                except BlockingIOError:
                    continue
                except OSError as e:
                    rc = proc.poll()
                    raise EnvWorkerError(
                        f"failed writing to env worker (returncode={rc}): {e}"
                    ) from e
                if n <= 0:
                    rc = proc.poll()
                    raise EnvWorkerError(
                        f"env worker stdin closed unexpectedly (returncode={rc})"
                    )
                sent += n
        finally:
            sel.close()

    def _read_line(self, *, deadline: float | None = None) -> bytes:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise EnvWorkerError("env worker is not running")
        if deadline is None:
            deadline = time.monotonic() + self.timeout
        fd = proc.stdout.fileno()
        sel = selectors.DefaultSelector()
        try:
            sel.register(fd, selectors.EVENT_READ)
            while True:
                nl = self._buf.find(b"\n")
                if nl >= 0:
                    line = self._buf[:nl]
                    self._buf = self._buf[nl + 1 :]
                    return line
                rem = deadline - time.monotonic()
                if rem <= 0.0:
                    raise EnvWorkerError(
                        f"env worker timed out after {self.timeout:.1f}s"
                    )
                events = sel.select(timeout=rem)
                if not events:
                    raise EnvWorkerError(
                        f"env worker timed out after {self.timeout:.1f}s"
                    )
                try:
                    chunk = os.read(fd, 65536)
                except OSError as e:
                    raise EnvWorkerError(
                        f"failed reading from env worker: {e}"
                    ) from e
                if not chunk:
                    rc = proc.poll()
                    raise EnvWorkerError(
                        f"env worker closed stdout unexpectedly (returncode={rc})"
                    )
                self._buf += chunk
        finally:
            sel.close()

    def step_batch(
        self,
        step: int,
        turn: int,
        items: Sequence[EnvStepInput],
        *,
        on_env_error: str,
    ) -> tuple[list[EnvStepOutput], list[bool], int]:
        """Send one turn batch to the worker and return ``(outputs, valid, n_errors)``."""
        if not items:
            return [], [], 0
        if self._proc is None:
            self.start()
        wire_items = [
            {
                "episode_id": it.episode_id,
                "prompt_id": (
                    it.prompt_id
                    if it.prompt_id is not None
                    else f"{it.prompt_idx}:{it.sample_idx}"
                ),
                "turn": int(it.turn),
                "text": it.text,
                "answer_text": it.answer_text,
                "thinking_text": it.thinking_text,
                "finish_reason": it.finish_reason,
                "meta": it.meta,
            }
            for it in items
        ]
        payload = (
            json.dumps(
                {
                    "type": "step",
                    "step": int(step),
                    "turn": int(turn),
                    "items": wire_items,
                },
                ensure_ascii=True,
            )
            + "\n"
        ).encode("utf-8")
        deadline = time.monotonic() + self.timeout
        try:
            self._write_line(payload, deadline=deadline)
            raw_line = self._read_line(deadline=deadline)
            try:
                resp = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                raise EnvWorkerError(
                    f"env worker emitted malformed JSON: {e}"
                ) from e
            if not isinstance(resp, dict):
                raise EnvWorkerError(
                    f"env worker response must be a JSON object, got {type(resp).__name__}"
                )
            n_expected = len(items)
            raw_obs = resp.get("observations")
            raw_dones = resp.get("dones")
            raw_rewards = resp.get("rewards")
            for field_name, val in (
                ("observations", raw_obs),
                ("dones", raw_dones),
                ("rewards", raw_rewards),
            ):
                if not isinstance(val, list) or len(val) != n_expected:
                    raise EnvWorkerError(
                        f"env worker response {field_name!r} must be a list of "
                        f"length {n_expected}, got {type(val).__name__}"
                        + (
                            f" of length {len(val)}"
                            if isinstance(val, list)
                            else ""
                        )
                    )
            raw_roles = resp.get("roles")
            if raw_roles is not None and (
                not isinstance(raw_roles, list) or len(raw_roles) != n_expected
            ):
                raise EnvWorkerError(
                    f"env worker response 'roles' must be a list of length {n_expected}, "
                    f"got {type(raw_roles).__name__}"
                    + (
                        f" of length {len(raw_roles)}"
                        if isinstance(raw_roles, list)
                        else ""
                    )
                )
            raw_errors = resp.get("errors")
            if raw_errors is not None and (
                not isinstance(raw_errors, list) or len(raw_errors) != n_expected
            ):
                raise EnvWorkerError(
                    f"env worker response 'errors' must be a list of length {n_expected}, "
                    f"got {type(raw_errors).__name__}"
                    + (
                        f" of length {len(raw_errors)}"
                        if isinstance(raw_errors, list)
                        else ""
                    )
                )
        except EnvWorkerError as exc:
            self._mark_failed(str(exc))
            self.close()
            raise

        roles_list = raw_roles if raw_roles is not None else [None] * len(items)
        err_list = raw_errors if raw_errors is not None else [None] * len(items)
        outputs: list[EnvStepOutput] = []
        valid: list[bool] = []
        n_errors = 0
        for idx in range(len(items)):
            out, ok, is_err = _parse_item_result(
                idx,
                obs=raw_obs[idx],
                done=raw_dones[idx],
                reward=raw_rewards[idx],
                role=roles_list[idx],
                err=err_list[idx],
                on_env_error=on_env_error,
                source="env worker",
            )
            if is_err:
                n_errors += 1
            outputs.append(out)
            valid.append(ok)
        return outputs, valid, n_errors

    def close_episodes(self, episode_ids: Sequence[str]) -> None:
        """Send a no-response ``close_episodes`` notification after a rollout step."""
        if not episode_ids or self._proc is None:
            return
        # Capture whether an outer exception is already unwinding BEFORE entering
        # any local except block (inside `except`, sys.exc_info() is non-None).
        in_exception = sys.exc_info()[0] is not None
        rc = self._proc.poll()
        if rc is not None:
            msg = f"env worker {self.argv!r} exited unexpectedly with code {rc}"
            self._mark_failed(msg)
            self.close()
            if not in_exception:
                raise EnvWorkerError(msg)
            return
        payload = (
            json.dumps(
                {"type": "close_episodes", "episode_ids": [str(e) for e in episode_ids]},
                ensure_ascii=True,
            )
            + "\n"
        ).encode("utf-8")
        try:
            self._write_line(payload, deadline=time.monotonic() + min(self.timeout, 5.0))
        except EnvWorkerError as exc:
            self._mark_failed(str(exc))
            self.close()
            if not in_exception:
                raise
