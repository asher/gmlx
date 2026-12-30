"""Prompt JSONL loading, Python verifier loading, and persistent JSONL reward worker."""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import selectors
import shlex
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from gmlx.gen.rollout import RolloutTrajectory


class RewardWorkerError(RuntimeError):
    """Fatal reward worker error (timeout, crash, or malformed protocol)."""


class RewardItemError(RuntimeError):
    """Per-item reward error raised when ``on_reward_error == 'abort'``."""


def load_reward_callable(spec: str) -> Callable[..., float]:
    """Load ``module:func`` or ``path/to/file.py:func`` into a Python callable."""
    if ":" not in spec:
        raise ValueError(
            f"reward spec {spec!r} must have the form 'module:fn' or 'file.py:fn'"
        )
    target, attr = spec.rsplit(":", 1)
    target = target.strip()
    attr = attr.strip()
    if not target or not attr:
        raise ValueError(
            f"reward spec {spec!r} must have non-empty module/file and function names"
        )
    expanded = os.path.expanduser(target)
    if expanded.endswith(".py") or os.path.isfile(expanded):
        if not os.path.isfile(expanded):
            raise ValueError(f"reward file not found: {expanded}")
        parent_dir = os.path.dirname(os.path.abspath(expanded))
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)
        mod_spec = importlib.util.spec_from_file_location("_gmlx_rl_reward", expanded)
        if mod_spec is None or mod_spec.loader is None:
            raise ValueError(f"cannot load reward module from {expanded}")
        mod = importlib.util.module_from_spec(mod_spec)
        sys.modules["_gmlx_rl_reward"] = mod
        try:
            mod_spec.loader.exec_module(mod)
        except BaseException:
            sys.modules.pop("_gmlx_rl_reward", None)
            raise
    else:
        cwd = os.getcwd()
        if "" not in sys.path and cwd not in sys.path:
            sys.path.insert(0, cwd)
        mod = importlib.import_module(target)
    fn = getattr(mod, attr, None)
    if fn is None or not callable(fn):
        raise ValueError(f"reward attribute {attr!r} in {target!r} is missing or not callable")
    return fn


def _read_jsonl(path: str, *, label: str = "prompts") -> list[dict[str, Any]]:
    expanded = os.path.expanduser(path)
    if not os.path.isfile(expanded):
        raise ValueError(f"{label} file not found: {path}")
    rows: list[dict[str, Any]] = []
    with open(expanded, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
            if not isinstance(obj, dict):
                raise ValueError(
                    f"{path}:{lineno}: expected a JSON object, got {type(obj).__name__}"
                )
            rows.append(obj)
    return rows


def load_prompts_jsonl(
    path: str, eval_path: str | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load training and held-out eval prompts from JSONL.

    Rows in ``path`` with ``"split": "eval"`` go to the eval list; other rows
    (missing ``split`` or ``"split": "train"``) go to the train list. When
    ``eval_path`` is provided, its rows are appended to the eval list.
    """
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for row in _read_jsonl(path):
        split = row.get("split")
        if split == "eval":
            eval_rows.append(row)
        elif split in (None, "train"):
            train_rows.append(row)
        else:
            raise ValueError(
                f"{path}: unsupported split {split!r}; expected 'train' or 'eval'"
            )
    if eval_path is not None:
        eval_rows.extend(_read_jsonl(eval_path))
    if not train_rows:
        raise ValueError(f"{path}: no training prompts found")
    return train_rows, eval_rows


def load_eval_prompts_jsonl(path: str) -> list[dict[str, Any]]:
    """Load all prompt rows from JSONL for standalone ``--eval-only`` runs.

    Accepts rows with missing ``split``, ``"split": "train"``, or
    ``"split": "eval"`` and evaluates all of them in file order.
    """
    rows: list[dict[str, Any]] = []
    for row in _read_jsonl(path):
        split = row.get("split")
        if split not in (None, "train", "eval"):
            raise ValueError(
                f"{path}: unsupported split {split!r}; expected 'train' or 'eval'"
            )
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no prompts found")
    return rows


def resolve_stratify_value(
    row: Mapping[str, Any],
    key: str,
    *,
    row_idx: int,
    label: str = "prompt row",
) -> str:
    """Resolve dotted ``key`` in ``row`` to a non-empty scalar string."""
    cur: Any = row
    for seg in key.split("."):
        if not isinstance(cur, Mapping) or seg not in cur:
            raise ValueError(
                f"{label} {row_idx}: missing stratify key {key!r}; "
                "ensure every training row has a non-empty scalar value at that path"
            )
        cur = cur[seg]
    if isinstance(cur, str):
        stripped = cur.strip()
        if not stripped:
            raise ValueError(
                f"{label} {row_idx}: stratify key {key!r} is empty; "
                "expected a non-empty scalar value"
            )
        return f"str:{stripped}"
    if isinstance(cur, bool):
        return "bool:true" if cur else "bool:false"
    if isinstance(cur, int):
        return f"num:{cur}"
    if isinstance(cur, float):
        if not math.isfinite(cur):
            raise ValueError(
                f"{label} {row_idx}: stratify key {key!r} is non-finite ({cur!r}); "
                "expected a finite scalar value"
            )
        norm = 0.0 if cur == 0.0 else cur
        if norm.is_integer():
            return f"num:{int(norm)}"
        return f"num:{norm!r}"
    raise ValueError(
        f"{label} {row_idx}: stratify key {key!r} must be a non-empty scalar, "
        f"got {type(cur).__name__}"
    )


def validate_stratify_key(
    items: Sequence[dict[str, Any]],
    key: str,
    *,
    label: str = "prompt row",
) -> list[str]:
    """Validate that every row in ``items`` has a valid scalar at dotted ``key``."""
    return [
        resolve_stratify_value(row, key, row_idx=idx, label=label)
        for idx, row in enumerate(items)
    ]


def validate_prompt_items(
    prompts: Sequence[dict[str, Any]],
    *,
    system_prompt: str | None = None,
    thinking: str | None = None,
    reasoning_effort: str | None = None,
    apply_chat_template: bool = True,
) -> None:
    """Validate prompt row schema and template flag conflicts before model load."""
    if not apply_chat_template:
        if system_prompt is not None:
            raise ValueError(
                "apply_chat_template=False (--no-chat-template) cannot be "
                "combined with system_prompt"
            )
        if thinking is not None:
            raise ValueError(
                "apply_chat_template=False (--no-chat-template) cannot be "
                "combined with thinking"
            )
        if reasoning_effort is not None:
            raise ValueError(
                "apply_chat_template=False (--no-chat-template) cannot be "
                "combined with reasoning_effort"
            )
    for idx, item in enumerate(prompts):
        if not isinstance(item, dict):
            raise ValueError(f"prompt row {idx} must be a dict, got {type(item).__name__}")
        row_id = item.get("id")
        if row_id is not None and (
            isinstance(row_id, bool) or not isinstance(row_id, (str, int))
        ):
            raise ValueError(
                f"prompt row {idx}: 'id' must be a string or int, "
                f"got {type(row_id).__name__}"
            )
        meta = item.get("meta")
        if meta is not None and not isinstance(meta, dict):
            raise ValueError(
                f"prompt row {idx}: 'meta' must be a dict, got {type(meta).__name__}"
            )
        if not apply_chat_template:
            if "messages" in item:
                raise ValueError(
                    f"prompt row {idx}: apply_chat_template=False (--no-chat-template) "
                    "refuses 'messages' rows; provide 'prompt' text instead"
                )
            if "prompt" not in item:
                raise ValueError(
                    f"prompt row {idx}: apply_chat_template=False (--no-chat-template) "
                    "requires a 'prompt' field"
                )
            if not isinstance(item["prompt"], str) or not item["prompt"]:
                raise ValueError(
                    f"prompt row {idx}: 'prompt' must be a non-empty string"
                )
        elif "messages" in item:
            msgs = item["messages"]
            if not isinstance(msgs, list) or not msgs:
                raise ValueError(
                    f"prompt row {idx}: 'messages' must be a non-empty list of dicts"
                )
            for m_idx, msg in enumerate(msgs):
                if (
                    not isinstance(msg, dict)
                    or not isinstance(msg.get("role"), str)
                    or not isinstance(msg.get("content"), str)
                ):
                    raise ValueError(
                        f"prompt row {idx}: messages[{m_idx}] must be a dict with "
                        "string 'role' and 'content'"
                    )
            if system_prompt is not None and msgs[0]["role"] == "system":
                raise ValueError(
                    f"prompt row {idx}: cannot combine system_prompt "
                    "(--system-prompt) with a row that already starts with a "
                    "'system' message"
                )
        elif "prompt" in item:
            if not isinstance(item["prompt"], str):
                raise ValueError(
                    f"prompt row {idx}: 'prompt' must be a string, "
                    f"got {type(item['prompt']).__name__}"
                )
        else:
            raise ValueError(
                f"prompt row {idx}: prompt row must contain 'messages' or 'prompt'"
            )


def load_dpo_pairs_jsonl(
    path: str, eval_path: str | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load training and held-out eval preference pairs from JSONL.

    Rows in ``path`` with ``"split": "eval"`` go to the eval list; other rows
    (missing ``split`` or ``"split": "train"``) go to the train list. When
    ``eval_path`` is provided, its rows are appended to the eval list.
    """
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    for row in _read_jsonl(path, label="preference pairs"):
        split = row.get("split")
        if split == "eval":
            eval_rows.append(row)
        elif split in (None, "train"):
            train_rows.append(row)
        else:
            raise ValueError(
                f"{path}: unsupported split {split!r}; expected 'train' or 'eval'"
            )
    if eval_path is not None:
        eval_rows.extend(_read_jsonl(eval_path, label="preference pairs"))
    if not train_rows:
        raise ValueError(f"{path}: no training preference pairs found")
    return train_rows, eval_rows


def validate_dpo_pair_items(
    pairs: Sequence[dict[str, Any]],
    *,
    system_prompt: str | None = None,
    thinking: str | None = None,
    reasoning_effort: str | None = None,
    apply_chat_template: bool = True,
) -> None:
    """Validate preference pair schema (prompt plus chosen/rejected text)."""
    validate_prompt_items(
        pairs,
        system_prompt=system_prompt,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
        apply_chat_template=apply_chat_template,
    )
    for idx, item in enumerate(pairs):
        for field in ("chosen", "rejected"):
            val = item.get(field)
            if not isinstance(val, str) or not val:
                raise ValueError(
                    f"preference pair {idx}: {field!r} must be a non-empty string"
                )


class _SpawnedProc:
    """Minimal Popen-like handle for a process spawned in its own process group.

    Uses ``os.posix_spawn(..., setpgroup=0)`` on POSIX so Python never calls
    ``fork()`` beside Metal-mapped arenas on macOS and Ctrl-C sent to the
    parent's terminal process group does not kill the reward worker.
    """

    def __init__(self, argv: list[str], pid: int, stdin: Any, stdout: Any):
        self.argv = argv
        self.pid = pid
        self.stdin = stdin
        self.stdout = stdout
        self.returncode: int | None = None

    def poll(self) -> int | None:
        if self.returncode is not None:
            return self.returncode
        wpid, status = os.waitpid(self.pid, os.WNOHANG)
        if wpid == 0:
            return None
        self.returncode = os.waitstatus_to_exitcode(status)
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        if self.returncode is not None:
            return self.returncode
        if timeout is None:
            _wpid, status = os.waitpid(self.pid, 0)
            self.returncode = os.waitstatus_to_exitcode(status)
            return self.returncode
        deadline = time.monotonic() + float(timeout)
        while True:
            rc = self.poll()
            if rc is not None:
                return rc
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(self.argv, timeout)
            time.sleep(0.01)

    def _signal(self, sig: int) -> None:
        if self.returncode is not None:
            return
        try:
            os.killpg(self.pid, sig)
        except OSError:
            try:
                os.kill(self.pid, sig)
            except OSError:
                pass

    def terminate(self) -> None:
        self._signal(signal.SIGTERM)

    def kill(self) -> None:
        self._signal(signal.SIGKILL)


def _spawn_isolated_worker(argv: list[str]) -> _SpawnedProc | subprocess.Popen[bytes]:
    if hasattr(os, "posix_spawn") and hasattr(os, "POSIX_SPAWN_DUP2"):
        r_in, w_in = os.pipe()
        r_out, w_out = os.pipe()
        try:
            file_actions = [
                (os.POSIX_SPAWN_DUP2, r_in, 0),
                (os.POSIX_SPAWN_DUP2, w_out, 1),
                (os.POSIX_SPAWN_CLOSE, r_in),
                (os.POSIX_SPAWN_CLOSE, w_in),
                (os.POSIX_SPAWN_CLOSE, r_out),
                (os.POSIX_SPAWN_CLOSE, w_out),
            ]
            pid = os.posix_spawn(
                argv[0],
                argv,
                dict(os.environ),
                file_actions=file_actions,
                setpgroup=0,
            )
        except BaseException:
            for fd in (r_in, w_in, r_out, w_out):
                try:
                    os.close(fd)
                except OSError:
                    pass
            raise
        os.close(r_in)
        os.close(w_out)
        return _SpawnedProc(
            argv,
            pid,
            os.fdopen(w_in, "wb", buffering=0),
            os.fdopen(r_out, "rb", buffering=0),
        )
    return subprocess.Popen(
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=None,
        shell=False,
        close_fds=False,
        start_new_session=True,
        bufsize=0,
    )


_ACTIVE_WORKER_PIDS: set[int] = set()


def has_active_workers() -> bool:
    """Return True if any isolated reward worker process group is active."""
    return bool(_ACTIVE_WORKER_PIDS)


def kill_active_workers_now() -> None:
    """Force-kill active isolated reward worker process groups immediately."""
    for pid in list(_ACTIVE_WORKER_PIDS):
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass


class RewardWorker:
    """Persistent JSONL reward subprocess spawned with ``shell=False`` and ``stderr=None``.

    Runs in its own process group so Ctrl-C in the parent terminal lets the
    current step finish cleanly and export before shutdown. Enforces per-batch
    response deadlines with ``selectors`` on ``stdout`` so slow workers abort
    without ``signal.alarm`` and heavy stderr output cannot deadlock on an
    unread pipe.
    """

    def __init__(self, cmd: str | Sequence[str], *, timeout: float = 30.0):
        if isinstance(cmd, str):
            argv = shlex.split(cmd)
        else:
            argv = [str(x) for x in cmd]
        if not argv:
            raise ValueError("reward_cmd must not be empty")
        t = float(timeout)
        if not (math.isfinite(t) and t > 0.0):
            raise ValueError(f"reward_timeout must be finite and > 0, got {timeout}")
        self.argv = argv
        self.timeout = t
        self._proc: _SpawnedProc | subprocess.Popen[bytes] | None = None
        self._buf = b""

    def start(self) -> None:
        if self._proc is not None:
            return
        argv = list(self.argv)
        if os.sep not in argv[0]:
            resolved = shutil.which(argv[0])
            if resolved is None:
                raise RewardWorkerError(
                    f"failed to start reward worker {self.argv!r}: executable not found"
                )
            argv[0] = resolved
        try:
            self._proc = _spawn_isolated_worker(argv)
        except OSError as e:
            raise RewardWorkerError(
                f"failed to start reward worker {self.argv!r}: {e}"
            ) from e
        _ACTIVE_WORKER_PIDS.add(self._proc.pid)
        self._buf = b""
        # Detect missing scripts or import-time crashes before loading the model.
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
            self.close()
            raise RewardWorkerError(
                f"reward worker {self.argv!r} exited immediately with code {rc}"
            )

    def check_alive(self) -> None:
        """Raise ``RewardWorkerError`` if a started worker exited since startup."""
        proc = self._proc
        if proc is None:
            return
        rc = proc.poll()
        if rc is not None:
            self.close()
            raise RewardWorkerError(
                f"reward worker {self.argv!r} exited unexpectedly with code {rc}"
            )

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

    def __enter__(self) -> "RewardWorker":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> bool:
        self.close()
        return False

    def _write_line(self, payload: bytes, *, deadline: float) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RewardWorkerError("reward worker is not running")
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
                    raise RewardWorkerError(
                        f"reward worker timed out writing request after {self.timeout:.1f}s"
                    )
                events = sel.select(timeout=rem)
                if not events:
                    raise RewardWorkerError(
                        f"reward worker timed out writing request after {self.timeout:.1f}s"
                    )
                try:
                    n = os.write(fd, view[sent:])
                except BlockingIOError:
                    continue
                except OSError as e:
                    rc = proc.poll()
                    raise RewardWorkerError(
                        f"failed writing to reward worker (returncode={rc}): {e}"
                    ) from e
                if n <= 0:
                    rc = proc.poll()
                    raise RewardWorkerError(
                        f"reward worker stdin closed unexpectedly (returncode={rc})"
                    )
                sent += n
        finally:
            sel.close()

    def _read_line(self, *, deadline: float | None = None) -> bytes:
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise RewardWorkerError("reward worker is not running")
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
                    raise RewardWorkerError(
                        f"reward worker timed out after {self.timeout:.1f}s"
                    )
                events = sel.select(timeout=rem)
                if not events:
                    raise RewardWorkerError(
                        f"reward worker timed out after {self.timeout:.1f}s"
                    )
                try:
                    chunk = os.read(fd, 65536)
                except OSError as e:
                    raise RewardWorkerError(
                        f"failed reading from reward worker: {e}"
                    ) from e
                if not chunk:
                    rc = proc.poll()
                    raise RewardWorkerError(
                        f"reward worker closed stdout unexpectedly (returncode={rc})"
                    )
                self._buf += chunk
        finally:
            sel.close()

    def score_batch(
        self,
        step: int,
        trajs: Sequence[RolloutTrajectory],
        *,
        on_reward_error: str,
    ) -> tuple[list[float], list[bool], int]:
        """Score a batch of trajectories and return ``(rewards, valid, n_errors)``."""
        if self._proc is None:
            self.start()
        items = [
            {
                "id": t.prompt_id if t.prompt_id is not None else f"{t.prompt_idx}:{t.sample_idx}",
                "prompt": t.prompt_text,
                "text": t.text,
                "answer_text": t.answer_text,
                "thinking_text": t.thinking_text,
                "finish_reason": t.finish_reason,
                "meta": t.meta,
            }
            for t in trajs
        ]
        payload = (
            json.dumps({"step": int(step), "items": items}, ensure_ascii=True) + "\n"
        ).encode("utf-8")
        deadline = time.monotonic() + self.timeout
        try:
            self._write_line(payload, deadline=deadline)
            raw_line = self._read_line(deadline=deadline)
            try:
                resp = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                raise RewardWorkerError(
                    f"reward worker emitted malformed JSON: {e}"
                ) from e
            if not isinstance(resp, dict):
                raise RewardWorkerError(
                    f"reward worker response must be a JSON object, got {type(resp).__name__}"
                )
            raw_rewards = resp.get("rewards")
            if not isinstance(raw_rewards, list) or len(raw_rewards) != len(trajs):
                raise RewardWorkerError(
                    f"reward worker response 'rewards' must be a list of length {len(trajs)}, "
                    f"got {type(raw_rewards).__name__}"
                    + (
                        f" of length {len(raw_rewards)}"
                        if isinstance(raw_rewards, list)
                        else ""
                    )
                )
            raw_errors = resp.get("errors")
            if raw_errors is not None and (
                not isinstance(raw_errors, list) or len(raw_errors) != len(trajs)
            ):
                raise RewardWorkerError(
                    f"reward worker response 'errors' must be a list of length {len(trajs)}, "
                    f"got {type(raw_errors).__name__}"
                    + (
                        f" of length {len(raw_errors)}"
                        if isinstance(raw_errors, list)
                        else ""
                    )
                )
        except RewardWorkerError:
            self.close()
            raise
        err_list = raw_errors if raw_errors is not None else []

        rewards: list[float] = []
        valid: list[bool] = []
        n_errors = 0
        for i, val in enumerate(raw_rewards):
            item_err = err_list[i] if i < len(err_list) else None
            has_err = item_err is not None and item_err != ""
            bad = has_err
            parsed = 0.0
            if not bad:
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    bad = True
                else:
                    parsed = float(val)
                    if not math.isfinite(parsed):
                        bad = True
            if bad:
                n_errors += 1
                if on_reward_error == "abort":
                    detail = f" ({item_err})" if has_err else ""
                    if has_err and isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                        raise RewardItemError(
                            f"reward worker reported error for item {i}{detail}"
                        )
                    raise RewardItemError(
                        f"reward worker returned invalid reward {val!r} "
                        f"for item {i}{detail}"
                    )
                if on_reward_error == "mask":
                    rewards.append(0.0)
                    valid.append(False)
                else:
                    rewards.append(0.0)
                    valid.append(True)
                continue
            rewards.append(parsed)
            valid.append(True)
        return rewards, valid, n_errors
