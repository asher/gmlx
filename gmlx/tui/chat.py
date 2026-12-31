"""``gmlx chat`` - interactive chat REPL on a GGUF K-quant model.

Loads the GGUF once (the same loader path as ``gmlx run``) and chats over
a persistent mlx-lm prompt cache, so each turn prefills only the new message.
The basic loop mirrors ``mlx_lm.chat`` (``/exit`` quits, ``/reset`` restarts), and
the terminal it runs in is upgraded:

* the ``prompt_toolkit`` prompt (a core dependency) gives zsh/fish-grade
  editing: completion menus that pop **as you
  type** a ``/command``, fish-style ghost suggestions from history (accept
  with the right arrow), a bottom toolbar showing the live sampling settings,
  staged-block count and last reply's tok/s, clean multi-line bracketed
  paste, and Alt-Enter (or Shift-Enter in terminals that send ESC CR for it)
  to insert a newline without submitting. With ``GMLX_CHAT_INPUT=readline``,
  or without the package, :mod:`readline` provides line editing and Tab
  completion (the fallback shim);
* up-arrow history is persisted across sessions
  (``$XDG_CACHE_HOME/gmlx/chat_history.ptk``; the readline shim keeps
  ``chat_history`` beside it, which the first prompt_toolkit start copies
  over); ``--no-history`` keeps
  the session ephemeral (no file read or written; in-session recall still
  works);
* lines starting with ``/`` are commands: ``/history [on|off|clear]`` controls
  persistence at runtime; ``/temp`` / ``/top-p`` / ``/top-k`` / ``/min-p`` /
  ``/max-tokens`` / ``/repetition-penalty`` / ``/presence-penalty`` /
  ``/frequency-penalty`` adjust sampling for subsequent replies (``/sampling``
  shows the current values - all eight are also startup flags, so a model
  card's full sampling recommendation fits on the command line);
* a reasoning model's thinking is stripped of its control markers and streamed
  in the theme's thinking style in a gutter-framed block that closes with a
  ``thought for Xs * N tok``
  payoff (the answer stays normal-weight); ``hide`` collapses it to a live
  spinner that resolves to the same payoff. **Ctrl-O** toggles expand<->collapse
  live during a reply; ``/reasoning [show|hide|raw]`` (startup ``--reasoning``)
  sets the default and reaches ``raw`` (verbatim). The stored turn keeps the raw
  text, so this is display-only. **Ctrl-T** while the model is thinking closes
  the thinking block early (as if the thinking budget had just run out) so the
  answer starts now;
* ``/load <file>`` prefills the *next* prompt with a text file's contents
  (via the readline startup hook), so it can be edited before Enter sends it;
  Tab completes ``/command`` names, ``/history`` arguments, and file paths
  after ``/load`` and ``/!``;
* ``/! <command>`` runs a shell command and **stages** its output (a fenced
  block with a ``$ command`` header and an ``[exit N in T]`` footer) so it is
  attached to your *next* message - ask a question about the output and both
  land in one turn. Long output is middle-truncated; several ``/!`` blocks
  stack; Enter on an empty prompt sends the staged blocks alone; ``/drop``
  discards them. Ctrl-C interrupts the command, not the session;
* with ``--mmproj`` the session is **multimodal**: ``/image <path>`` and
  ``/audio <path>`` stage media for the next message exactly like ``/!``
  stages text, and **dragging a file from Finder into the terminal works
  directly** - the terminal pastes the path, the REPL recognizes it and
  stages it. Media markers stay on the turn that sent them, so follow-up
  questions reference earlier images correctly. (VLM turns re-prefill the
  conversation each time; the KV-cached fast path is text-only for now.)
* on a model with speech output, ``/speak on`` has the model speak its
  replies while their text prints, and ``/speak save DIR`` writes each
  one to a WAV file. The conversation keeps a spoken reply as its text;
* ``/reset`` restarts the conversation; ``/clear`` also wipes the screen;
* sessions **autosave** per turn (schema-v1 JSON under
  ``$XDG_DATA_HOME/gmlx/chats``; ``--no-autosave`` opts out). ``/save``,
  ``/sessions``, ``/load-session <name|N>`` and ``--resume [NAME]`` restore a
  conversation - settings and transcript come back immediately and the history
  prefills with the next message; ``/export [file.md]`` writes a markdown
  transcript with thinking in collapsed ``<details>`` blocks;
* **Esc or Ctrl-C during a reply cancels it** and returns to the prompt (the
  partial reply stays in the cache; ``/reset`` clears it); Ctrl-C at an
  idle prompt or **Ctrl-D** exits.

With ``--speculative`` the session runs MTP speculative decoding (native-head
qwen3.5/3.6, or a ``--draft-gguf`` assistant for gemma4): replies stream through
mlx-vlm's MTP engine over the same persistent cache, for a decode speedup. It's
for text turns only (with ``--mmproj``, media turns decode without it) and samples
on temperature/top-p/top-k/min-p only.

Each completed reply prints a one-line ``N tok @ X tok/s`` stat.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
import time
from typing import Any, cast

from gmlx.commands.adapter_flag import (add_adapter_flag, adapter_paths,
                                        duplicate_adapter)
from gmlx.commands.cvec_flag import (add_cvec_flags, cvec_paths,
                                     duplicate_cvec, resolve_layer_range)


class _ChatExit(Exception):
    """Deferred-setup failure (raised at the background-load join) carrying
    the exit code the synchronous path would have returned."""

    def __init__(self, code: int):
        super().__init__(code)
        self.code = code


def _build_parser(prog: str = "gmlx chat") -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Interactive chat REPL on a GGUF K-quant model - multi-turn "
        "over a persistent KV cache, with /commands for sampling, "
        "staging files/shell output, and (with --mmproj) images and "
        "audio. Type '/help' inside the REPL for the command list; "
        "Esc or Ctrl-C cancels a reply.",
        add_help=False,
    )
    from gmlx.commands.cli import add_condensed_help
    add_condensed_help(ap, (
        "gguf", "--assistant", "--server", "--config", "--profile", "--system-prompt",
        "--reasoning", "--thinking", "--mmproj", "--max-tokens", "--temp",
        "--top-p", "--min-p", "--max-kv-size", "--stream-experts",
        "--resume", "--theme", "--verbose",
    ))
    ap.add_argument(
        "gguf", nargs="?", default=None,
        help="Path to the GGUF file (sharded ok), or a config model id. "
        "Optional with --assistant/--server (server default model).",
    )

    # Server-backed assistant mode (no local load; mirrors `gmlx talk`).
    ap.add_argument(
        "--assistant",
        action="store_true",
        help="Chat through the built-in tool-loop assistant on a running "
        "(auto-started) server: MCP tools + long-term memory from the "
        "config's assistant: block. The positional is a served model id.",
    )
    ap.add_argument(
        "--server",
        action="store_true",
        help="Plain server client: chat on a running (auto-started) server "
        "with no assistant extras (no tools, no memory). The positional is "
        "a served model id. Engages automatically with --base-url, --host, "
        "--port, --api-key or --no-start, or when the config's server is "
        "already up and serves the requested model.",
    )
    ap.add_argument(
        "--local",
        action="store_true",
        help="Load in-process even when the config's server is running "
        "(skips the automatic --server client mode).",
    )
    ap.add_argument(
        "--base-url",
        default=None,
        help="Server OpenAI base URL (default http://HOST:PORT/v1).",
    )
    ap.add_argument("--host", default=None, help="Server host.")
    ap.add_argument("--port", type=int, default=None, help="Server port.")
    ap.add_argument("--api-key", default=None, help="Server API key.")
    ap.add_argument(
        "--no-start", action="store_true", help="Never auto-start a server."
    )
    ap.add_argument(
        "--start-timeout",
        type=float,
        default=180.0,
        metavar="S",
        help="Auto-start wait (default 180; 0 = wait forever).",
    )

    # Load options (the `run` subset that applies to an interactive session;
    # shared builders keep the two surfaces in sync).
    from gmlx.commands.cli import (
        add_config_profile_args,
        add_kv_cache_args,
        add_load_args,
        add_placement_args,
        add_sampling_args,
        add_speculative_args,
        add_verbosity_arg,
        add_vlm_shared_args,
    )

    ap.add_argument(
        "--hf-source",
        default=None,
        help="Load config from this HF id / local dir instead of "
        "synthesizing it from GGUF metadata.",
    )
    add_config_profile_args(ap)
    add_load_args(ap)
    ap.add_argument(
        "--no-chat-template",
        action="store_true",
        help="Send each turn verbatim, applying no chat template (for base / "
        "non-instruct GGUFs that carry no template). Plain-text models only.",
    )
    add_adapter_flag(
        ap,
        help="GGUF LoRA adapter applied live over the base at load, at "
        "this strength (default 1); base stays K-quant, no merge. Repeat "
        "for more adapters. /adapter changes the strength live. Text path "
        "only, not --mmproj.",
    )
    add_cvec_flags(
        ap,
        help="GGUF control vector applied to the residual stream at load, "
        "at this strength (default 1, negative values invert steering). "
        "Repeat to sum multiple vectors. /cvec changes the strength live. "
        "Text path only (not --mmproj).",
    )
    mmproj_group = ap.add_mutually_exclusive_group()
    mmproj_group.add_argument(
        "--mmproj",
        default=None,
        metavar="PATH",
        help="Vision/audio projector GGUF (general.architecture="
        "clip). Enables multimodal chat: /image and /audio "
        "stage media, dragging a file into the terminal "
        "stages it too.",
    )
    mmproj_group.add_argument(
        "--no-mmproj",
        action="store_true",
        help="Load the text model only, without the mmproj that the "
        "config gives this model.",
    )
    # MTP speculative decoding - the same group `gmlx run` exposes (shared builder,
    # so the two surfaces stay in sync and a config's `speculative: true` applies here).
    add_speculative_args(ap)
    add_verbosity_arg(ap)

    # Sampling (all runtime-adjustable in-chat via the matching /command).
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=0,
        metavar="N",
        help="Per-reply decode-token cap; default 0 = generate until the "
        "model stops. Pass N to cap (adjustable in-chat via /max-tokens; "
        "0 removes the cap).",
    )
    add_sampling_args(ap)
    ap.add_argument(
        "--stop",
        action="append",
        default=None,
        metavar="STR",
        help="Stop sequence - the reply ends (trimmed) when it appears. Repeatable.",
    )

    # KV cache + prefill memory knobs.
    add_kv_cache_args(ap)

    # VLM-only (--mmproj).
    add_vlm_shared_args(ap)
    ap.add_argument(
        "--reasoning",
        choices=("show", "hide", "raw"),
        default="show",
        help="How to display a reasoning model's thinking: 'show' styles it under "
        "a label and strips the control markers (default), 'hide' drops it and "
        "prints only the answer, 'raw' passes everything through verbatim. "
        "Toggle live with /reasoning.",
    )
    ap.add_argument(
        "--render",
        choices=("auto", "plain", "lite", "rich"),
        default="auto",
        help="Reply rendering: 'rich' full markdown, 'lite' ANSI markdown, "
        "'plain' raw text. Default auto: rich when installed on a color TTY. "
        "Switch live with /render.",
    )
    ap.add_argument(
        "--theme",
        default=None,
        help="Color theme (see /theme for the list). Default: the config's "
        "top-level `theme:`, else dark.",
    )
    ap.add_argument(
        "--colorblind",
        action="store_true",
        help="Colorblind-friendly accents (Okabe-Ito) for any theme.",
    )

    # Chat-template controls.
    ap.add_argument(
        "--system-prompt",
        default=None,
        help="System message, sent on the first turn (and after each reset).",
    )

    ap.add_argument(
        "--no-autosave",
        action="store_true",
        help="Don't autosave the session after each turn.",
    )
    ap.add_argument(
        "--resume",
        nargs="?",
        const="",
        default=None,
        metavar="NAME",
        help="Resume a saved session (default: this model's latest).",
    )
    ap.add_argument(
        "--no-history",
        action="store_true",
        help="Don't read or write the prompt-history file "
        "(in-session recall still works).",
    )

    # Execution-placement knobs (same surface as `gmlx run`; text-only).
    add_placement_args(ap)
    return ap


def parse_template_config(raw: str | None) -> dict:
    """Parse ``--chat-template-config`` early so a JSON typo fails fast."""
    import json

    if not raw:
        return {}
    try:
        out = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"--chat-template-config is not valid JSON: {e}") from e
    if not isinstance(out, dict):
        raise ValueError("--chat-template-config must be a JSON object")
    from .reasoning import normalize_template_kwargs

    return normalize_template_kwargs(out)


def _template_text(args) -> str:
    """The chat template that will actually render: an explicit
    ``--chat-template`` (inline or file), else the GGUF's embedded one.
    Best-effort - "" when unavailable - used only to pick the right
    thinking/effort variable spelling."""
    ct = getattr(args, "chat_template", None)
    if ct:
        p = os.path.expanduser(ct)
        if os.path.exists(p):
            try:
                with open(p) as f:
                    return f.read()
            except OSError:
                return ""
        return ct
    path = getattr(args, "gguf", None)
    if not path or not os.path.exists(os.path.expanduser(str(path))):
        return ""
    try:
        from gmlx.load.headerscan import scan_gguf
        from gmlx.load.tokenizer import bundled_chat_template_for_arch

        kv = scan_gguf(os.path.expanduser(str(path)), include_tensors=False).kv
        # A template gmlx ships for this arch replaces the embedded one at
        # load, so it is the one whose switch spelling counts.
        t = (bundled_chat_template_for_arch(kv.get("general.architecture"))
             or kv.get("tokenizer.chat_template"))
    except Exception:
        return ""
    if t is None:
        return ""
    return t if isinstance(t, str) else bytes(t).decode(errors="replace")


def fold_thinking_flag(args, tkw: dict, *, prefill: bool = False) -> dict:
    """Fold ``--thinking on|off|adaptive`` and ``--reasoning-effort LEVEL``
    into the template kwargs, spelled as the variables this model's chat
    template actually reads. ``tkw`` (the ``--chat-template-config`` blob)
    passes through verbatim; the dedicated flags overlay it. See
    :func:`gmlx.tui.reasoning.map_thinking_controls` for the spelling table.
    On a template with no thinking switch, ``--thinking off`` sets a
    thinking budget of 0 unless ``--thinking-budget`` is set. ``prefill``
    (chat) records the text each rendered prompt gets appended as
    ``args.thinking_prefill``."""
    t = getattr(args, "thinking", None)
    effort = getattr(args, "reasoning_effort", None)
    if t is None and effort is None:
        return tkw
    from .reasoning import map_thinking_controls, off_by_budget, thinking_prefill

    template = _template_text(args)
    if (getattr(args, "thinking_budget", None) is None
            and off_by_budget(t, template)):
        args.thinking_budget = 0
        args.thinking_off_budget = True
    if prefill:
        args.thinking_prefill = thinking_prefill(t, template)
    return map_thinking_controls(
        tkw, t, effort, template,
        warn=lambda msg: print(f"[thinking] {msg}", file=sys.stderr),
        prefill=prefill)


def parse_logit_bias(raw: str | None) -> dict | None:
    """Parse ``--logit-bias`` ('{"token_id": bias}') into ``{int: float}``."""
    import json

    if not raw:
        return None
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"--logit-bias is not valid JSON: {e}") from e
    if not isinstance(doc, dict):
        raise ValueError("--logit-bias must be a JSON object of token-id: bias")
    try:
        return {int(k): float(v) for k, v in doc.items()}
    except (TypeError, ValueError) as e:
        raise ValueError(
            f"--logit-bias keys must be token ids, values numbers: {e}"
        ) from e


def parse_resize_shape(raw: str | None) -> list | None:
    """Parse ``--resize-shape`` ('448' or '672x448') into the 1- or 2-int
    list mlx-vlm's ``normalize_resize_shape`` accepts."""
    if not raw:
        return None
    try:
        parts = [int(p) for p in raw.lower().replace("x", " ").split()]
    except ValueError as e:
        raise ValueError(f"--resize-shape must be N or WxH: {e}") from e
    if len(parts) not in (1, 2):
        raise ValueError("--resize-shape must be N or WxH")
    return parts


# Terminal shim: history, /commands, completion


@dataclasses.dataclass
class ChatState:
    """Mutable REPL session state, shared by the input wiring, slash
    commands, turn plumbing, and session save/restore. Field defaults are
    the values reads assume before the field's first assignment."""

    # line editor wiring (_wire_input / _wire_history / _wire_ptk)
    readline: Any = None
    history_enabled: bool = False   # /history on|off (persistence at exit)
    history_loaded: bool = False    # history file read once per session
    ptk_session: Any = None
    input_fn: Any = None      # scripted-input seam for the e2e loop tests
    # --adapter strengths, and the strengths /adapter put in effect.
    adapter_strengths: tuple | None = None
    adapter_live: tuple | None = None
    # --control-vector strengths, live strengths, modes, and bound model for /cvec.
    cvec_strengths: tuple | None = None
    cvec_live: tuple | None = None
    cvec_modes: tuple | None = None
    cvec_model: Any = None

    # staged input for the next turn
    staged: list = dataclasses.field(default_factory=list)         # /! blocks
    staged_images: list = dataclasses.field(default_factory=list)
    staged_audio: list = dataclasses.field(default_factory=list)
    # Speech companion of a text model that reads audio through one, and
    # whether the model wants one at all.
    asr: str | None = None
    asr_wanted: bool = False
    # The user text of an empty line with staged audio, for a model that
    # transcribes through its own speech encoder.
    audio_instruction: str = ""
    # /speak: why it is refused here (None when the model speaks), and
    # whether replies are played, saved to a folder, or both.
    speak_refusal: str | None = "this model has no speech output"
    speak_play: bool = False
    speak_dir: str | None = None
    speak_player: Any = None
    pending_send: str | None = None      # /retry auto-resend
    pending_insert: str | None = None    # /load prompt prefill

    # presentation
    theme: Any = None
    colorblind: bool = False
    render: str = "plain"
    reasoning: str = "show"

    # conversation + per-turn plumbing
    vlm: bool = False
    system_prompt: str | None = None
    thinking_budget: int | None = None
    thinking_off_budget: bool = False  # the budget is /thinking off's
    thinking_start_token: str | None = None
    thinking_end_token: str | None = None
    bias_rules: tuple = ()
    dry_mult: float = 0.0
    dry_base: float = 1.75
    dry_alen: int = 2
    dry_last_n: int = -1
    dry_breakers: tuple = ()
    loop_damping: float = 0.0
    soft_budget: int | None = None
    template_kwargs: dict | None = None  # live per-turn render kwargs (/thinking)
    template_text: str = ""              # template source, for switch mapping
    thinking_prefill: str = ""           # appended to each turn's render
    render_fallback_logged: bool = False
    sampling: dict = dataclasses.field(default_factory=dict)
    # Sampling keys the user set: a flag on the command line or a /command.
    sampling_explicit: set = dataclasses.field(default_factory=set)
    transcript: list = dataclasses.field(default_factory=list)
    replay_messages: list | None = None  # deferred history prefill (--resume)
    turn_checkpoint: dict | None = None
    ctx_used: int | None = None
    ctx_max: int | None = None
    last_stats: dict | None = None
    last_tps: float | None = None
    last_think_open: bool = False
    last_header_open: bool = False

    # session bookkeeping
    session_stats: dict | None = None
    session_meta: dict | None = None
    session_name: str | None = None
    session_created: str | None = None
    session_list: list | None = None
    model_name: str | None = None
    model_info: dict | None = None
    autosave: Any = None
    clipboard_runner: Any = None

    # --assistant mode
    assistant_brain: Any = None
    assistant_extra: dict | None = None
    served_ids: list | None = None       # server mode: chat ids the server lists
    assistant_baseline: dict | None = None
    assistant_touched: set | None = None

    def take(self, name: str):
        """Read an optional field and clear it to None - a single-consumer
        handoff (staged sends, deferred replays)."""
        v = getattr(self, name)
        setattr(self, name, None)
        return v

    def take_list(self, name: str) -> list:
        """Read a list field and reset it to a fresh empty list."""
        v = getattr(self, name)
        setattr(self, name, [])
        return v


def _history_path():
    from pathlib import Path

    cache = Path(os.environ.get("XDG_CACHE_HOME") or "~/.cache").expanduser()
    return cache / "gmlx" / "chat_history"


def _wire_history(state: ChatState, readline) -> None:
    """Set up prompt-history persistence on ``state``.

    ``state.history_enabled`` is consulted at exit, so ``/history on|off`` can flip
    persistence mid-session. The file is only read once (``history_loaded``) -
    on startup when enabled, or lazily by ``/history on`` - so a later save
    merges prior history instead of overwriting it with just this session.
    """
    state.readline = readline
    if readline is None:
        return

    import atexit

    hist = _history_path()
    if state.history_enabled:
        try:
            if hist.exists():
                readline.read_history_file(hist)
            state.history_loaded = True
        except OSError:
            pass

    def _save() -> None:
        if not state.history_enabled:
            return
        try:
            hist.parent.mkdir(parents=True, exist_ok=True)
            readline.set_history_length(1000)
            readline.write_history_file(hist)
        except OSError:
            pass

    atexit.register(_save)


# /! - run a shell command, stage its output for the next turn

# Chars of command output kept per /! block (head + tail around a marker), so
# a stray `cat bigfile` can't blow the context.
_SHELL_OUTPUT_LIMIT = 16_000


def _truncate_middle(text: str, limit: int = _SHELL_OUTPUT_LIMIT) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return (
        text[:half].rstrip("\n")
        + f"\n[... {len(text) - 2 * half} chars truncated ...]\n"
        + text[-half:].lstrip("\n")
    )


def _run_shell(command: str) -> tuple[str, int, float]:
    """Run ``command`` in a shell; return (merged stdout+stderr, exit code,
    seconds). stdin is /dev/null so interactive commands can't wedge the REPL;
    Ctrl-C interrupts the child's process group and re-raises."""
    import signal
    import subprocess
    import time

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        command,
        shell=True,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate()
    except KeyboardInterrupt:
        try:
            os.killpg(proc.pid, signal.SIGINT)
            proc.wait(timeout=5)
        except (subprocess.TimeoutExpired, ProcessLookupError, OSError):
            proc.kill()
            proc.wait()
        raise
    return out, proc.returncode, time.perf_counter() - t0


def _shell_block(command: str, out: str, code: int, secs: float) -> str:
    """Format a /! result the way it lands in the chat turn."""
    body = _truncate_middle(out.rstrip("\n"))
    lines = [f"$ {command}"]
    if body:
        lines.append(body)
    lines.append(f"[exit {code} in {secs:.2f}s]")
    return "\n".join(lines)


def _handle_shell(command: str, state: ChatState) -> None:
    if not command:
        print("[chat] usage: /! <command> (stages output for your next message)")
        return
    try:
        out, code, secs = _run_shell(command)
    except KeyboardInterrupt:
        print("\n[chat] command canceled (nothing staged)")
        return
    block = _shell_block(command, out, code, secs)
    print(block)
    state.staged.append(block)
    n = len(state.staged)
    print(
        f"[chat] staged ({n} block{'s' if n > 1 else ''}) - attached to your "
        f"next message; Enter alone sends as-is, '/drop' discards"
    )


def _pairs_with_companion(args) -> bool:
    from gmlx import asr

    return asr.pairs_with_companion(args.gguf)


def _chat_companion(args) -> str | None:
    """The speech companion of a text model that reads audio through one,
    or None."""
    from gmlx import asr

    if not asr.pairs_with_companion(args.gguf):
        return None
    path = asr.companion_path(args.gguf, getattr(args, "asr", None),
                              getattr(args, "no_asr", False))
    return path


def _audio_turn(state: ChatState, tok, messages: list, template_kwargs: dict,
                starts_cache: bool) -> tuple[list[int], str] | None:
    """The prompt ids and rendered text of a turn with staged audio on a
    text model with a speech companion, or None without staged audio. The
    clips become audio parts before the typed text and the markers take the
    transcripts. The turn's checkpoint keeps the transcripts as text, so a
    replay renders the same message without the audio."""
    from gmlx import asr
    from gmlx.serve.media_programs import decode_mono

    clips = state.take_list("staged_audio")
    if not clips or state.asr is None:
        return None
    speech = asr.companion(state.asr)
    print(f"[chat] transcribing {len(clips)} clip(s)")
    texts = [speech.transcribe(decode_mono(c, speech.sample_rate)) for c in clips]
    user = messages[-1]
    line = user["content"]
    user["content"] = [{"type": "audio"}] * len(clips) + [{"type": "text", "text": line}]
    prompt_text = tok.apply_chat_template(messages, tokenize=False,
                                          add_generation_prompt=True, **template_kwargs)
    ids = _encode_turn(tok, prompt_text, starts_cache)
    marker = asr.marker_id(tok)
    if marker is None:
        raise ValueError("the model's tokenizer has no audio marker token")
    ids = asr.splice(list(ids), marker, texts,
                     lambda t: tok.encode(t, add_special_tokens=False))
    cp = state.turn_checkpoint
    if cp is not None:
        cp["user_content"] = "\n".join([t or asr.EMPTY_TRANSCRIPT for t in texts] + [line])
    return ids, prompt_text


def _speak_refusal(args, vlm_mtp: bool) -> str | None:
    """Why ``/speak`` is refused on this model, or None when it speaks."""
    from gmlx.load.discovery import projector_caps

    if not projector_caps(getattr(args, "mmproj", None)).speech_out:
        return "this model has no speech output"
    if vlm_mtp:
        return "speech output does not run with a drafter"
    return None


def _speech_context(args) -> int | None:
    """The trained context of a model that hears audio through its speech
    encoder (the mmproj), else None."""
    from gmlx.commands.cli import is_speech_encoder

    if not is_speech_encoder(getattr(args, "mmproj", None)):
        return None
    from gmlx.models.nemotron_h.transcription import CONTEXT_TOKENS

    return CONTEXT_TOKENS


def _speech_clips(processor, held: list, new: list) -> tuple[list, list]:
    """``held`` and ``new`` as 16 kHz samples, each clip read once (a
    restored session holds paths). Raises OSError, ValueError or
    RuntimeError for a clip that does not read, or past the model's
    clip and duration limits."""
    import numpy as np

    from gmlx._vendor.mlx_vlm.utils import load_audio

    fe = processor.feature_extractor

    def read(c):
        if isinstance(c, np.ndarray):
            return c
        return load_audio(os.path.expanduser(c), sr=fe.sampling_rate)

    held, new = [read(c) for c in held], [read(c) for c in new]
    fe.check(held + new)
    return held, new


def _speech_prompt_tokens(processor, prompt: str, clips: list) -> int:
    """Tokens of a speech model's prompt once each audio marker is its
    clip's audio tokens."""
    text = prompt.replace(processor.audio_token, "")
    fe = processor.feature_extractor
    return (len(processor.tokenizer.encode(text, add_special_tokens=False))
            + sum(fe.tokens(len(c)) for c in clips))


def _transcription_sampling(explicit: set) -> dict:
    """The sampling of a turn that transcribes: greedy, but for the knobs
    the user set."""
    greedy = {"temp": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
              "repetition_penalty": 1.0}
    return {k: v for k, v in greedy.items() if k not in explicit}


def _compose_user_content(state: ChatState, line: str) -> str:
    """Prepend any staged /! blocks to the typed message (or send them alone
    on an empty line). Also records the composed text in the current turn
    checkpoint (the transcript's user message)."""
    staged = state.take_list("staged")
    if not staged:
        content = line
    else:
        blocks = "\n\n".join(f"```\n{b}\n```" for b in staged)
        content = f"{blocks}\n\n{line}" if line.strip() else blocks
    cp = state.turn_checkpoint
    if cp is not None:
        cp["user_content"] = content
    return content


# Media staging (--mmproj): /image, /audio, and dragged-in file paths

_IMAGE_EXTS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
}
_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aiff", ".aif"}


def _detect_dropped_media(line: str) -> tuple[list[str], list[str]] | None:
    """Recognize a line that is entirely media-file paths - what a terminal
    pastes when files are dragged in (shell-escaped, possibly several).
    Returns ``(images, audios)``, or None if any token is not an existing
    image/audio file."""
    import shlex

    try:
        tokens = shlex.split(line)
    except ValueError:
        return None
    if not tokens:
        return None
    images, audios = [], []
    for t in tokens:
        p = os.path.expanduser(t)
        if not os.path.isfile(p):
            return None
        ext = os.path.splitext(p)[1].lower()
        if ext in _IMAGE_EXTS:
            images.append(p)
        elif ext in _AUDIO_EXTS:
            audios.append(p)
        else:
            return None
    return images, audios


def _stage_media(state: ChatState, images: list[str], audios: list[str]) -> None:
    if state.asr and audios and not images:
        state.staged_audio.extend(audios)
        n = len(state.staged_audio)
        print(f"[chat] staged {n} audio - transcribed and attached to your "
              f"next message ('/drop' discards)")
        return
    if state.asr_wanted and audios and not state.asr:
        from gmlx import asr

        print(f"[chat] audio is off: {asr.NO_COMPANION}")
        return
    if not state.vlm:
        print(
            "[chat] this looks like media, but the session is text-only - "
            "restart with --mmproj <projector.gguf> to chat about "
            "images/audio"
        )
        return
    if images:
        state.staged_images.extend(images)
    if audios:
        state.staged_audio.extend(audios)
    n_i = len(state.staged_images)
    n_a = len(state.staged_audio)
    parts = [
        p
        for p, n in (
            (f"{n_i} image{'s' if n_i != 1 else ''}", n_i),
            (f"{n_a} audio", n_a),
        )
        if n
    ]
    print(
        f"[chat] staged {' + '.join(parts)} - attached to your next message "
        f"('/drop' discards)"
    )


def _handle_media_command(cmd: str, arg: str, state: ChatState) -> None:
    """``/image <path...>`` / ``/audio <path...>`` - stage media files."""
    import shlex

    kind = cmd[1:]
    if not arg:
        print(f"[chat] usage: /{kind} <file> (stages it for your next message)")
        return
    try:
        tokens = shlex.split(arg)
    except ValueError as e:
        print(f"[chat] /{kind}: {e}")
        return
    paths = []
    for t in tokens:
        p = os.path.expanduser(t)
        if not os.path.isfile(p):
            print(f"[chat] /{kind}: no such file: {t}")
            return
        paths.append(p)
    _stage_media(
        state, paths if kind == "image" else [], paths if kind == "audio" else []
    )


# Runtime-adjustable sampling knobs: /command -> (state key, parser).
_SAMPLING_COMMANDS = {
    "/temp": ("temp", float),
    "/top-p": ("top_p", float),
    "/top-k": ("top_k", int),
    "/min-p": ("min_p", float),
    "/max-tokens": ("max_tokens", int),
    "/xtc-probability": ("xtc_probability", float),
    "/xtc-threshold": ("xtc_threshold", float),
    "/repetition-penalty": ("repetition_penalty", float),
    "/repetition-context-size": ("repetition_context_size", int),
    "/presence-penalty": ("presence_penalty", float),
    "/frequency-penalty": ("frequency_penalty", float),
}


def _print_shim_help(state: ChatState) -> None:
    status = "on" if state.history_enabled else "off"
    print("[chat] commands:")
    print(f"- '/history [on|off|clear]' control prompt-history saving ({status})")
    print("- '/temp /top-p /top-k /min-p /max-tokens <value>' adjust sampling "
          "(max-tokens 0 = no cap)")
    print("- '/xtc-probability /xtc-threshold <value>' adjust XTC sampling")
    print(
        "- '/repetition-penalty /presence-penalty /frequency-penalty "
        "/repetition-context-size <value>' adjust penalties"
    )
    print("- '/sampling' to show the current sampling settings")
    print(
        "- '/system [text|off]' show or set the system prompt "
        "(setting restarts the chat)"
    )
    print("- '/thinking [on|off|adaptive|default]' the model's reasoning switch")
    print("- '/thinking-budget [N|off]' cap thinking tokens per reply")
    print("- '/thinking-soft-budget [N|off]' nudge thinking close near N tokens")
    print("- '/thinking-loop-damping [F|off]' damp repeated backtrack pivots")
    print("- '/dry [MULT|off]' set DRY repetition penalty multiplier")
    print("- '/bias-rule [show|add RULE|RULE|clear|off]' show, add, clear, or override bias rules")
    print("- '/adapter [on|off|STRENGTH]' set the --adapter strength live")
    print("- '/cvec [on|off|STRENGTH|mode add|project|clamp]' set --control-vector live")
    print(
        "- '/reasoning [show|hide|raw]' control how thinking is displayed "
        "(Ctrl-O collapses/expands it live during a reply)"
    )
    print("- Ctrl-T while the model is thinking: wrap up and answer now")
    print("- '/render [plain|lite|rich]' set reply markdown rendering")
    print("- '/theme [NAME] [cb]' set the color theme ('cb' = colorblind accents)")
    print("- '/model [id]' model card; server mode: switch served id, transcript kept - '/stats' session totals")
    print(
        "- '/retry' regenerate the last reply - '/undo' remove the last "
        "exchange entirely"
    )
    print("- '/copy' copy the last answer (thinking stripped) to the clipboard")
    print(
        "- '/save [name]' / '/sessions' / '/load-session <name|N>' save, list, "
        "and restore sessions (autosaved per turn unless --no-autosave)"
    )
    print("- '/export [file.md]' write the conversation as markdown")
    print("- '/load <file>' prefill the next prompt from a text file (edit, Enter)")
    print(
        "- '/! <command>' run a shell command, stage its output for the next "
        "message ('/drop' discards)"
    )
    if state.vlm:
        print(
            "- '/image <file>' / '/audio <file>' stage media for the next "
            "message (or just drag a file in)"
        )
    if state.speak_refusal is None and state.assistant_brain is None:
        print(
            "- '/speak [on|off|save DIR]' have the model speak its replies: "
            "play them, or save each one as a WAV file"
        )
    if state.assistant_brain is not None:
        print(
            "- '/memory [forget ID|clear]' list or edit the assistant's "
            "long-term memory"
        )
    print("- '/reset' restart the conversation - '/clear' also wipes the screen")
    print("- '/exit' or '/quit' (or Ctrl-D) leave the chat")
    if state.ptk_session is not None:
        print(
            "- Alt-Enter inserts a newline (Shift-Enter too, if your terminal "
            "sends ESC CR for it); Tab completes /commands and paths"
        )
    else:
        print("- '/help' to display these commands; Tab completes /commands and paths")


def _print_sampling(state: ChatState) -> None:
    s = state.sampling
    knobs = "  ".join(f"{k.replace('_', '-')}={v}" for k, v in sorted(s.items()))
    print(f"[chat] sampling: {knobs}")


def _cache_tokens(cache) -> int:
    """Tokens held in a KV cache (max per-layer offset); 0 for None/empty."""
    if not cache:
        return 0
    return max((int(getattr(c, "offset", 0)) for c in cache), default=0)


def _fmt_k(n) -> str:
    n = int(n)
    return f"{n / 1000:.1f}k" if n >= 1000 else str(n)


def _can_trim(cache, n: int | None = None) -> bool:
    """True when every layer cache can rewind (a rotating cache that has
    wrapped its window cannot). Caches with a depth-aware ``_can_trim(n)``
    probe (kvarn, pooling) are asked about this specific depth."""
    if not cache:
        return False
    for c in cache:
        probe = getattr(c, "_can_trim", None)
        if n is not None and callable(probe):
            if not probe(n):
                return False
        elif not bool(getattr(c, "is_trimmable", lambda: False)()):
            return False
    return True


def _trim_to(cache, checkpoint: int, lm=None) -> bool:
    """Rewind a KV cache to ``checkpoint`` tokens; clears the mrope bookkeeping
    on ``lm`` (mirrors ``_prefill_into_cache``) so the next turn re-derives it."""
    n = _cache_tokens(cache) - int(checkpoint)
    if n <= 0:
        return True
    if not _can_trim(cache, n):
        return False
    for c in cache:
        got = c.trim(n)
        # A layer refusing after its probe passed: report failure so the
        # caller rebuilds (the partially trimmed cache is discarded).
        if got is not None and not isinstance(got, bool) and int(got) != n:
            return False
    if lm is not None:
        for attr in ("_position_ids", "_rope_deltas"):
            if hasattr(lm, attr):
                setattr(lm, attr, None)
    return True


def _begin_turn(state: ChatState, *, cache, first_turn: bool, vlm_lens=(0, 0, 0)) -> None:
    """Checkpoint the pre-turn session shape (for the transcript, /retry, /undo).
    ``_compose_user_content`` fills in the composed user text; staged media are
    captured here, before the generation paths pop them."""
    _publish_adapter(state)
    state.turn_checkpoint = {
        "cache_before": _cache_tokens(cache),
        "first_turn_before": first_turn,
        "vlm_lens": tuple(vlm_lens),
        "images": list(state.staged_images),
        "audios": list(state.staged_audio),
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "user_content": "",
    }


def _fmt_stat_line(stats: dict, ctx_used, ctx_max) -> str:
    parts = []
    if stats.get("prompt_tokens"):
        p = f"prompt {_fmt_k(stats['prompt_tokens'])} tok"
        if stats.get("prompt_tps"):
            p += f" @ {stats['prompt_tps']:.0f} tok/s"
        parts.append(p)
    # Queue wait + prefill, as one number: everything before the first token
    # arrived. The gen rate beside it is decode-only, so nothing is blended.
    if stats.get("ttft_s", 0.0) >= 0.1:
        parts.append(f"ttft {stats['ttft_s']:.1f}s")
    if stats.get("gen_tokens"):
        parts.append(
            f"gen {_fmt_k(stats['gen_tokens'])} tok @ {stats.get('gen_tps', 0.0):.1f} tok/s"
        )
    if stats.get("rounds"):
        parts.append(
            f"accept {stats.get('accept_rate', 0.0) * 100:.0f}% · "
            f"{stats.get('mean_accept_len', 0.0):.1f}/round"
        )
    if ctx_used:
        c = f"ctx {_fmt_k(ctx_used)}"
        if ctx_max:
            c += f"/{_fmt_k(ctx_max)}"
        parts.append(c)
    return "[chat] " + " · ".join(parts)


def _end_turn(state: ChatState, reply: str, canceled: bool, cache=None) -> None:
    """Record the finished turn in the transcript, fold session totals, and
    print the stat line."""
    cp = state.take("turn_checkpoint")
    if cp is None:
        return
    stats = state.last_stats or {}
    now = time.strftime("%Y-%m-%dT%H:%M:%S")
    entry = {
        "user": {
            "role": "user",
            "content": cp.get("user_content", ""),
            "ts": cp.get("ts", now),
            "images": cp.get("images", []),
            "audios": cp.get("audios", []),
        },
        "assistant": {
            "role": "assistant",
            "content": reply or "",
            "ts": now,
            "canceled": bool(canceled),
            "think_open": state.last_think_open,
            "header_open": state.last_header_open,
            "stats": stats,
        },
        "cache_before": cp.get("cache_before", 0),
        "first_turn_before": cp.get("first_turn_before", True),
        "render_kwargs": cp.get("render_kwargs"),
        "vlm_lens": cp.get("vlm_lens", (0, 0, 0)),
    }
    if "brain_before" in cp:      # assistant turns rewind by brain checkpoint
        entry["brain_before"] = cp["brain_before"]
    if "dry_history_before" in cp:
        entry["dry_history_before"] = cp["dry_history_before"]
    state.transcript.append(entry)
    ss = state.session_stats
    if ss is not None:
        ss["turns"] += 1
        ss["prompt_tok"] += stats.get("prompt_tokens", 0)
        ss["gen_tok"] += stats.get("gen_tokens", 0)
        if stats.get("gen_tps"):
            ss["gen_time"] += stats.get("gen_tokens", 0) / stats["gen_tps"]
        ss["accepted"] += stats.get("accepted", 0)
        ss["drafted"] += stats.get("drafted", 0)
        ss["rounds"] += stats.get("rounds", 0)
    used = _cache_tokens(cache)
    if not used:
        used = stats.get("prompt_tokens", 0) + stats.get("gen_tokens", 0)
    state.ctx_used = used or None
    if not canceled and stats.get("gen_tokens"):
        line = _fmt_stat_line(stats, state.ctx_used, state.ctx_max)
        theme = state.theme
        print(theme.paint("stat", line) if theme is not None else line)
    hook = state.autosave
    if hook is not None:
        hook()


def _print_session_stats(state: ChatState) -> None:
    ss = state.session_stats
    if not ss or not ss["turns"]:
        print("[chat] no completed turns yet")
        return
    parts = [
        f"{ss['turns']} turn{'s' if ss['turns'] != 1 else ''}",
        f"prompt {_fmt_k(ss['prompt_tok'])} tok",
        f"gen {_fmt_k(ss['gen_tok'])} tok",
    ]
    if ss["gen_time"] > 0:
        parts.append(f"{ss['gen_tok'] / ss['gen_time']:.1f} tok/s avg")
    if ss["drafted"]:
        parts.append(f"accept {ss['accepted'] / ss['drafted'] * 100:.0f}%")
    mins, secs = divmod(int(time.monotonic() - ss["t0"]), 60)
    parts.append(f"{mins}m{secs:02d}s" if mins else f"{secs}s")
    print("[chat] session: " + " · ".join(parts))


def _model_type(config) -> str:
    """``model_type`` from a config that is a dict (text path) or an object
    (mlx-vlm ModelConfig)."""
    if isinstance(config, dict):
        return config.get("model_type", "")
    return getattr(config, "model_type", "")


def _build_model_info(args, config, drafter, vlm_mtp: bool) -> dict:
    """Model card, built once post-load (a header-only GGUF re-read)."""
    info: dict = {"path": os.path.abspath(args.gguf)}
    try:
        from gmlx.load.preflight import preflight

        pf = preflight(args.gguf, arch=args.arch)
        info.update(
            arch=pf.arch,
            n_tensors=pf.n_tensors,
            n_params=pf.n_params,
            codecs=dict(
                sorted(pf.codec_histogram.items(), key=lambda kv: -kv[1])
            ),
            size_bytes=sum(os.stat(s).st_size for s in pf.shards),
            n_shards=len(pf.shards),
        )
    except Exception:  # noqa: S110 - info panel; the fields stay absent
        pass
    info["model_type"] = _model_type(config)
    if args.mmproj:
        info["mmproj"] = os.path.abspath(args.mmproj)
        try:
            info["size_bytes"] = info.get("size_bytes", 0) + os.stat(args.mmproj).st_size
        except OSError:
            pass
    if getattr(args, "adapter", None):
        info["adapter"] = ", ".join(f"{p} at strength {st:g}"
                                    for p, st in args.adapter)
    if getattr(args, "control_vector", None):
        info["cvec"] = ", ".join(f"{p} at strength {st:g}"
                                 for p, st in args.control_vector)
    if drafter is not None:
        kind = _drafter_kind_label(drafter, args)
        block = getattr(getattr(drafter, "config", None), "block_size", None)
        info["drafter"] = f"{kind} MTP" + (f" (block {block})" if block else "")
        if vlm_mtp:
            info["drafter"] += ", text-only turns"
    return info


_DRAFTER_KIND_LABELS = {"dflash2": "DFlash2", "dflash": "DFlash"}


def _drafter_kind_label(drafter, args) -> str:
    label = _DRAFTER_KIND_LABELS.get(getattr(drafter, "kind_label", None) or "")
    if label:
        return label
    return "assistant" if getattr(args, "draft_gguf", None) else "native-head"


def _print_model_info(state: ChatState) -> None:
    info = state.model_info
    if not info:
        print("[chat] model info unavailable")
        return
    name = state.model_name or os.path.basename(info.get("path", ""))
    print(f"[chat] model: {name}")
    shards = f" ({info['n_shards']} shards)" if info.get("n_shards", 1) > 1 else ""
    if info.get("size_bytes"):
        print(f"  path     {info['path']}{shards} · {info['size_bytes'] / 1e9:.1f} GB")
    else:
        print(f"  path     {info['path']}{shards}")
    arch_bits = [info.get("arch", "?")]
    if info.get("model_type") and info.get("model_type") != info.get("arch"):
        arch_bits.append(f"-> {info['model_type']}")
    if info.get("n_params"):
        arch_bits.append(f"· {info['n_params'] / 1e9:.1f}B params")
    if info.get("n_tensors"):
        arch_bits.append(f"· {info['n_tensors']} tensors")
    print(f"  arch     {' '.join(arch_bits)}")
    if info.get("codecs"):
        top = list(info["codecs"].items())
        shown = "  ".join(f"{c} x{n}" for c, n in top[:6])
        if len(top) > 6:
            shown += f"  +{len(top) - 6} more"
        print(f"  codecs   {shown}")
    if state.ctx_max:
        print(f"  context  {_fmt_k(state.ctx_max)} max")
    if info.get("drafter"):
        print(f"  drafter  {info['drafter']}")
    if info.get("mmproj"):
        print(f"  mmproj   {info['mmproj']}")
    if info.get("adapter"):
        print(f"  adapter  {info['adapter']}")
    if info.get("cvec"):
        print(f"  cvec     {info['cvec']}")


def _strip_thinking(text: str, start_in_thinking: bool = False,
                    start_in_header: bool = False) -> str:
    """The answer portion of a raw reply (reasoning spans + markers removed)."""
    from .sessions import split_thinking

    return split_thinking(text, start_in_thinking, start_in_header)[1]


def _session_doc(state: ChatState) -> dict:
    """Schema-v1 session document from the live REPL state."""
    msgs = []
    for e in state.transcript:
        msgs.append(dict(e["user"]))
        msgs.append(dict(e["assistant"]))
    doc = {
        "model": dict(state.session_meta or {}),
        "system_prompt": state.system_prompt,
        "sampling": dict(state.sampling),
        "reasoning": state.reasoning,
        "render": state.render,
        "theme": getattr(state.theme, "name", None),
        "colorblind": bool(state.colorblind),
        "thinking_budget": state.thinking_budget,
        "messages": msgs,
    }
    if state.session_created:
        doc["created"] = state.session_created
    return doc


def _copy_to_clipboard(text: str, runner=None) -> str | None:
    """Copy ``text``; returns the mechanism used, or None when nothing worked.
    Tries pbcopy / xclip / wl-copy, then the OSC 52 terminal escape."""
    import shutil
    import subprocess

    def _run(argv, data):
        subprocess.run(argv, input=data.encode(), check=True)

    # An injected runner (tests) also decides availability.
    for argv in (["pbcopy"], ["xclip", "-selection", "clipboard"], ["wl-copy"]):
        if runner is not None or shutil.which(argv[0]):
            try:
                (runner or _run)(argv, text)
                return argv[0]
            except Exception:
                continue
    if sys.stderr.isatty():
        import base64

        payload = base64.b64encode(text.encode()).decode()
        sys.stderr.write(f"\x1b]52;c;{payload}\x07")
        sys.stderr.flush()
        return "osc52"
    return None


def _copy_last_answer(state: ChatState) -> None:
    transcript = state.transcript
    if not transcript:
        print("[chat] nothing to copy yet")
        return
    a = transcript[-1]["assistant"]
    text = _strip_thinking(a.get("content", ""), a.get("think_open", False),
                           a.get("header_open", False))
    if not text:
        print("[chat] the last reply has no answer text to copy")
        return
    how = _copy_to_clipboard(text, runner=state.clipboard_runner)
    if how is None:
        print("[chat] no clipboard mechanism available")
    else:
        print(f"[chat] copied {len(text)} chars ({how})")


def _slash_drop(cmd, arg, state):
    n = (
        len(state.take_list("staged"))
        + len(state.take_list("staged_images"))
        + len(state.take_list("staged_audio"))
    )
    print(f"[chat] dropped {n} staged item{'s' if n != 1 else ''}")
    return None


def _served_mode_flag(state) -> str:
    """The flag that put chat on the server: --server or --assistant."""
    info = state.model_info or {}
    return "--server" if info.get("model_type") == "server" else "--assistant"


def _slash_media(cmd, arg, state):
    if state.assistant_brain is not None:
        print(f"[chat] {cmd[1:]} attachments are not available with "
              f"{_served_mode_flag(state)}")
        return None
    _handle_media_command(cmd, arg, state)
    return None


def _slash_speak(cmd, arg, state):
    if state.assistant_brain is not None:
        print(f"[chat] /speak is not available with {_served_mode_flag(state)}")
        return None
    from . import chat_speech

    chat_speech.command(arg, state)
    return None


def _knob_display(key, value):
    """Knob value for display; max-tokens 0 means "no cap"."""
    if key == "max_tokens" and not value:
        return "0 (no cap - replies run until the model stops)"
    return value


def _slash_sampling_knob(cmd, arg, state):
    key, cast = _SAMPLING_COMMANDS[cmd]
    if not arg:
        print(f"[chat] {cmd[1:]} = {_knob_display(key, state.sampling[key])}")
        return None
    try:
        state.sampling[key] = cast(arg)
    except ValueError:
        print(f"[chat] {cmd} needs a {cast.__name__}, got {arg!r}")
        return None
    state.sampling_explicit.add(key)
    if (state.assistant_brain is not None
            and key in _ASSISTANT_SAMPLING):
        # An explicit /command rides along even when it lands back on
        # the session baseline; otherwise the knob silently drops out
        # of the forwarded payload and the server default applies.
        state.assistant_touched.add(key)
    print(f"[chat] {cmd[1:]} = {_knob_display(key, state.sampling[key])} "
          f"(next reply)")
    return None


def _slash_sampling(cmd, arg, state):
    _print_sampling(state)
    return None


def _slash_reasoning(cmd, arg, state):
    if not arg:
        print(f"[chat] reasoning = {state.reasoning}")
        return None
    if arg not in ("show", "hide", "raw"):
        print("[chat] /reasoning needs one of: show, hide, raw")
        return None
    state.reasoning = arg
    print(f"[chat] reasoning = {arg} (next reply)")
    return None


def _slash_rewind(cmd, arg, state):
    return cmd[1:]  # the REPL loop owns the cache/history rewind


def _slash_exit(cmd, arg, state):
    return "exit"


def _slash_reset(cmd, arg, state):
    print("[chat] conversation reset")
    return "reset"


def _slash_system(cmd, arg, state):
    if not arg:
        cur = state.system_prompt
        print(f"[chat] system prompt: {cur}" if cur
              else "[chat] no system prompt set")
        return None
    state.system_prompt = None if arg == "off" else arg
    what = "cleared" if arg == "off" else "set"
    print(f"[chat] system prompt {what} (conversation reset)")
    return "reset"


def _adapter_strength_text(strengths) -> str:
    return ", ".join(f"{s:g}" for s in strengths)


def _publish_adapter(state) -> None:
    """Publish the strengths in effect as the chat row's vector. Strength
    is absolute: the adapters install at strength 1."""
    if state.adapter_live is None:
        return
    import gmlx.lora_rows as lora_rows

    lora_rows.publish_tuple(state.adapter_live, 1)


def _slash_adapter(cmd, arg, state):
    """Set the --adapter strength for the next turns without a reload: the
    chat row's strength rides the lora_rows channel. ``on`` is the
    command-line strength, ``off`` is 0, and a number applies to every
    adapter."""
    import math

    if state.adapter_strengths is None:
        print("[chat] no adapter is loaded; start chat with --adapter "
              "PATH[:STRENGTH]")
        return None
    if not arg:
        print(f"[chat] adapter strength: "
              f"{_adapter_strength_text(state.adapter_live)}")
        return None
    if arg == "on":
        live = state.adapter_strengths
    elif arg == "off":
        live = (0.0,) * len(state.adapter_strengths)
    else:
        try:
            value = float(arg)
        except ValueError:
            value = math.nan
        if not math.isfinite(value) or "_" in arg:
            print("[chat] usage: /adapter [on|off|STRENGTH]")
            return None
        live = (value,) * len(state.adapter_strengths)
    state.adapter_live = tuple(live)
    _publish_adapter(state)
    print(f"[chat] adapter strength: {_adapter_strength_text(live)}")
    return None


def _slash_cvec(cmd, arg, state):
    """Set the --control-vector strength or application mode for the next turns
    without a reload. ``on`` restores the command-line strength, ``off`` sets 0,
    a number sets every loaded vector's strength, and ``mode add|project|clamp``
    changes how vectors apply to the residual stream."""
    import math

    if state.cvec_strengths is None:
        print("[chat] no control vector is loaded; start chat with "
              "--control-vector PATH[:STRENGTH]")
        return None
    if not arg:
        mode_note = ""
        if getattr(state, "cvec_modes", None):
            uniq = list(dict.fromkeys(state.cvec_modes))
            if uniq != ["add"]:
                mode_note = f" (mode: {', '.join(uniq)})"
        print(f"[chat] cvec strength: "
              f"{_adapter_strength_text(state.cvec_live)}{mode_note}")
        return None
    parts = arg.split()
    if parts[0] == "mode":
        from gmlx.load.cvec import CVEC_APPLY_MODES

        if len(parts) != 2 or parts[1] not in CVEC_APPLY_MODES:
            print(f"[chat] usage: /cvec mode {'|'.join(CVEC_APPLY_MODES)}")
            return None
        new_modes = (parts[1],) * len(state.cvec_strengths)
        from gmlx.load.cvec_runtime import cvec_state

        model = getattr(state, "cvec_model", None)
        st = cvec_state(model) if model is not None else None
        if st is not None:
            st.set_static_modes(new_modes)
        state.cvec_modes = new_modes
        print(f"[chat] cvec mode: {parts[1]}")
        return None
    if arg == "on":
        live = state.cvec_strengths
    elif arg == "off":
        live = (0.0,) * len(state.cvec_strengths)
    else:
        try:
            value = float(arg)
        except ValueError:
            value = math.nan
        if not math.isfinite(value) or "_" in arg:
            print("[chat] usage: /cvec [on|off|STRENGTH|mode add|project|clamp]")
            return None
        live = (value,) * len(state.cvec_strengths)
    from gmlx.load.cvec_runtime import cvec_state

    model = getattr(state, "cvec_model", None)
    st = cvec_state(model) if model is not None else None
    if st is not None:
        st.set_static_strengths(live)
    state.cvec_live = tuple(live)
    print(f"[chat] cvec strength: {_adapter_strength_text(live)}")
    return None


def _slash_memory(cmd, arg, state):
    _chat_memory_cmd(arg, state)
    return None


# Switch variables map_thinking_controls can set; /thinking default clears them.
_THINKING_SWITCH_KEYS = ("thinking_mode", "enable_thinking", "thinking")


def _slash_thinking(cmd, arg, state):
    """Toggle the model's own reasoning switch per turn. Server mode sets or
    clears the forwarded ``thinking`` request field (the server maps it onto
    the template's spelling); local mode maps it here and mutates the live
    template kwargs."""
    if arg and arg not in ("on", "off", "adaptive", "default"):
        print("[chat] /thinking takes on, off, adaptive, or default")
        return None
    if state.assistant_brain is not None:
        extra = state.assistant_extra
        if not arg:
            print(f"[chat] thinking = {extra.get('thinking', 'default')}")
        elif arg == "default":
            extra.pop("thinking", None)
            print("[chat] thinking = default (next reply)")
        else:
            extra["thinking"] = arg
            print(f"[chat] thinking = {arg} (next reply)")
        return None
    tkw = state.template_kwargs
    if tkw is None:
        print("[chat] no chat template on this path - /thinking unavailable")
        return None
    if not arg:
        current = next((f"{k}={tkw[k]}" for k in _THINKING_SWITCH_KEYS
                        if k in tkw), "on" if state.thinking_prefill else "default")
        print(f"[chat] thinking = {current}")
        return None
    from .reasoning import effort_dialect

    for k in _THINKING_SWITCH_KEYS:
        tkw.pop(k, None)
    # Where off is an effort level (Inkling, Qwen4), it is the switch too.
    dialect = effort_dialect(state.template_text)
    if (dialect is not None and dialect[1] is not None
            and tkw.get("reasoning_effort") == dialect[1]):
        tkw.pop("reasoning_effort")
    state.thinking_prefill = ""
    if state.thinking_off_budget:
        state.thinking_budget = None
        state.thinking_off_budget = False
    if arg == "default":
        print("[chat] thinking = default (next reply)")
        return None
    from .reasoning import (
        adaptive_minimax,
        map_thinking_controls,
        off_by_budget,
        thinking_prefill,
    )

    mapped = map_thinking_controls(
        {}, arg, None, state.template_text,
        warn=lambda msg: print(f"[thinking] {msg}"), prefill=True)
    tkw.update(mapped)
    state.thinking_prefill = thinking_prefill(arg, state.template_text)
    if off_by_budget(arg, state.template_text):
        if state.thinking_budget is not None:
            print(f"[chat] thinking-budget = {state.thinking_budget} still "
                  "applies; '/thinking-budget 0' turns thinking off")
            return None
        # No switch to flip: close each thinking block as it opens.
        state.thinking_budget = 0
        state.thinking_off_budget = True
        mapped = True
    if mapped or adaptive_minimax(state.template_text):
        print(f"[chat] thinking = {arg} (next reply)")
    return None


def _slash_thinking_budget(cmd, arg, state):
    if state.assistant_brain is not None:
        print("[chat] the server owns thinking budgets - not available "
              f"with {_served_mode_flag(state)}")
        return None
    if arg and arg != "off":
        try:
            state.thinking_budget = int(arg)
        except ValueError:
            print(f"[chat] /thinking-budget needs an int or 'off', got {arg!r}")
            return None
        state.thinking_off_budget = False
        print(f"[chat] thinking-budget = {arg} (next reply)")
        return None
    if arg == "off":
        state.thinking_budget = None
        state.thinking_off_budget = False
        print("[chat] thinking-budget = off (next reply)")
        return None
    tb = state.thinking_budget
    print(f"[chat] thinking-budget = {tb if tb is not None else 'off'}")
    return None


def _slash_bias_rule(cmd, arg, state):
    from gmlx.gen.bias_rules import (
        merge_bias_rule_overrides,
        normalize_bias_rules,
        parse_bias_rule,
    )

    if not arg or arg == "show":
        rules = [r.to_dict() for r in state.bias_rules]
        if state.assistant_brain is not None:
            extra = state.assistant_extra or {}
            if rules:
                print(
                    f"[chat] bias-rule = {rules} "
                    "(replaces server profile bias_rules)"
                )
            elif "bias_rules" in extra:
                print("[chat] bias-rule = off (clears server profile)")
            else:
                print("[chat] bias-rule = not set locally (server profile applies)")
        else:
            print(f"[chat] bias-rule = {rules if rules else 'off'}")
        return None
    if arg in ("clear", "off"):
        state.bias_rules = ()
        if state.assistant_brain is not None and state.assistant_extra is not None:
            state.assistant_extra["bias_rules"] = []
            state.assistant_extra["text_bias"] = {}
            print(
                "[chat] bias-rule = off (clears server profile bias_rules and "
                "text_bias for next reply)"
            )
        else:
            print("[chat] bias-rule = off (next reply)")
        return None
    raw = arg[4:].strip() if arg.startswith("add ") else arg
    try:
        spec = parse_bias_rule(raw, where="/bias-rule")
        if (
            spec.bias == 0.0
            and not state.bias_rules
            and state.assistant_brain is not None
        ):
            print(
                "[chat] /bias-rule cannot clear a single server-profile rule "
                "without local rules. Use '/bias-rule clear' to clear all "
                "rules or pass replacement rules explicitly"
            )
            return None
        prev_rules = [r.to_dict() for r in state.bias_rules]
        merged = merge_bias_rule_overrides(state.bias_rules, [spec], where_override="/bias-rule")
        if (
            spec.bias == 0.0
            and spec.scope != "all"
            and merged == prev_rules
            and any(
                r.scope == "all"
                and (
                    (spec.preset is not None and r.preset == spec.preset)
                    or (spec.text is not None and r.text == spec.text)
                )
                for r in state.bias_rules
            )
        ):
            target = spec.preset if spec.preset is not None else repr(spec.text)
            print(
                f"[chat] /bias-rule: {target} has scope 'all', so clearing "
                f"scope {spec.scope!r} had no effect. Clear with scope 'all' "
                "or replace the rule"
            )
            return None
        state.bias_rules = normalize_bias_rules(merged)
    except ValueError as e:
        print(f"[chat] /bias-rule: {e}")
        return None
    if state.assistant_brain is not None and state.assistant_extra is not None:
        state.assistant_extra["bias_rules"] = [r.to_dict() for r in state.bias_rules]
        tb_note = (
            ". Profile text_bias still applies unless cleared with '/bias-rule clear'"
            if "text_bias" not in state.assistant_extra
            else ""
        )
        print(
            f"[chat] bias-rule = {[r.to_dict() for r in state.bias_rules] or 'off'} "
            f"(replaces server profile bias_rules on next reply{tb_note})"
        )
    else:
        print(f"[chat] bias-rule = {[r.to_dict() for r in state.bias_rules] or 'off'} (next reply)")
    return None


def _slash_dry(cmd, arg, state):
    from gmlx.gen.penalties import validate_dry_params

    if not arg:
        if (
            state.assistant_brain is not None
            and "dry_multiplier" not in (state.assistant_extra or {})
        ):
            print("[chat] dry = not set locally (server profile applies)")
        else:
            print(
                f"[chat] dry = {state.dry_mult:g} "
                f"(base={state.dry_base:g}, allowed={state.dry_alen}, last_n={state.dry_last_n})"
            )
        return None
    raw = "0" if arg == "off" else arg
    if "_" in raw:
        print(f"[chat] /dry needs a finite number >= 0 or 'off', got {arg!r}")
        return None
    try:
        mult_val = float(raw)
        mult, base, alen, last_n, breakers = validate_dry_params(
            dry_multiplier=mult_val,
            dry_base=state.dry_base,
            dry_allowed_length=state.dry_alen,
            dry_penalty_last_n=state.dry_last_n,
            dry_sequence_breakers=state.dry_breakers or None,
        )
    except ValueError as e:
        print(f"[chat] /dry needs a finite number >= 0 or 'off': {e}")
        return None
    if mult == 0.0:
        mult = 0.0
    state.dry_mult = mult
    state.dry_base = base
    state.dry_alen = alen
    state.dry_last_n = last_n
    state.dry_breakers = breakers
    if state.assistant_brain is not None and state.assistant_extra is not None:
        state.assistant_extra["dry_multiplier"] = mult
    print(f"[chat] dry = {mult:g} (next reply)" if mult > 0.0 else "[chat] dry = off (next reply)")
    return None


def _slash_thinking_loop_damping(cmd, arg, state):
    from gmlx.gen.thinking_budget import validate_thinking_steering

    if not arg:
        if (
            state.assistant_brain is not None
            and "thinking_loop_damping" not in (state.assistant_extra or {})
        ):
            print(
                "[chat] thinking-loop-damping = not set locally "
                "(server profile applies)"
            )
        else:
            print(
                f"[chat] thinking-loop-damping = {state.loop_damping:g}"
                if state.loop_damping > 0.0
                else "[chat] thinking-loop-damping = off"
            )
        return None
    raw = "0" if arg == "off" else arg
    if "_" in raw:
        print(
            f"[chat] /thinking-loop-damping needs a finite number >= 0 or 'off', got {arg!r}"
        )
        return None
    try:
        damping, _ = validate_thinking_steering(
            thinking_loop_damping=float(raw),
            thinking_soft_budget=state.soft_budget,
        )
    except ValueError as e:
        print(f"[chat] /thinking-loop-damping needs a finite number >= 0 or 'off': {e}")
        return None
    if damping == 0.0:
        damping = 0.0
    state.loop_damping = damping
    if state.assistant_brain is not None and state.assistant_extra is not None:
        state.assistant_extra["thinking_loop_damping"] = damping
    print(
        f"[chat] thinking-loop-damping = {damping:g} (next reply)"
        if damping > 0.0
        else "[chat] thinking-loop-damping = off (next reply)"
    )
    return None


def _slash_thinking_soft_budget(cmd, arg, state):
    from gmlx.gen.thinking_budget import validate_thinking_steering

    if not arg:
        if (
            state.assistant_brain is not None
            and "thinking_soft_budget" not in (state.assistant_extra or {})
        ):
            print(
                "[chat] thinking-soft-budget = not set locally "
                "(server profile applies)"
            )
        else:
            print(
                f"[chat] thinking-soft-budget = "
                f"{state.soft_budget if state.soft_budget is not None else 'off'}"
            )
        return None
    if arg == "off":
        soft_raw = -1
    elif "_" in arg:
        print(f"[chat] /thinking-soft-budget needs an int or 'off', got {arg!r}")
        return None
    else:
        try:
            soft_raw = int(arg)
        except ValueError:
            print(f"[chat] /thinking-soft-budget needs an int or 'off', got {arg!r}")
            return None
    try:
        _, soft = validate_thinking_steering(
            thinking_loop_damping=state.loop_damping,
            thinking_soft_budget=soft_raw,
        )
    except ValueError as e:
        print(f"[chat] /thinking-soft-budget: {e}")
        return None
    state.soft_budget = soft
    if state.assistant_brain is not None and state.assistant_extra is not None:
        state.assistant_extra["thinking_soft_budget"] = -1 if soft is None else soft
    print(
        f"[chat] thinking-soft-budget = {soft if soft is not None else 'off'} (next reply)"
    )
    return None


def _slash_copy(cmd, arg, state):
    _copy_last_answer(state)
    return None


def _slash_save(cmd, arg, state):
    from . import sessions

    if not state.transcript:
        print("[chat] nothing to save yet")
        return None
    name = arg or state.session_name or sessions.default_session_name(
        (state.session_meta or {}).get("path", "chat")
    )
    try:
        path = sessions.save_session(_session_doc(state), name)
    except OSError as e:
        print(f"[chat] /save: {e}")
        return None
    state.session_name = name
    print(f"[chat] saved {path}")
    return None


def _slash_export(cmd, arg, state):
    from . import sessions

    if not state.transcript:
        print("[chat] nothing to export yet")
        return None
    name = state.session_name or sessions.default_session_name(
        (state.session_meta or {}).get("path", "chat")
    )
    try:
        path = sessions.export_markdown(_session_doc(state), arg or f"{name}.md")
    except OSError as e:
        print(f"[chat] /export: {e}")
        return None
    print(f"[chat] exported {path}")
    return None


def _slash_sessions(cmd, arg, state):
    from . import sessions

    rows = sessions.list_sessions()
    if not rows:
        print(f"[chat] no saved sessions in {sessions.sessions_dir()}")
        return None
    state.session_list = [r["name"] for r in rows]
    for i, r in enumerate(rows, 1):
        n = r["turns"]
        print(
            f"  {i:2d}. {r['name']}  ({n} turn{'s' if n != 1 else ''}, "
            f"{r['model']}, {r['updated']})"
        )
    print("[chat] '/load-session <name|number>' restores one")
    return None


def _slash_load_session(cmd, arg, state):
    if not arg:
        print("[chat] usage: /load-session <name|number> ('/sessions' lists)")
        return None
    ref = arg
    if arg.isdigit():
        from . import sessions

        names = state.session_list
        if names is None:
            names = [r["name"] for r in sessions.list_sessions()]
        if not (1 <= int(arg) <= len(names)):
            print(f"[chat] no session #{arg} ('/sessions' lists)")
            return None
        ref = names[int(arg) - 1]
    return ("load-session", ref)


def _slash_model(cmd, arg, state):
    brain = state.assistant_brain
    if brain is None:
        if arg:
            print("[chat] /model <id> switches served models in server mode "
                  "only (local chat loads one GGUF)")
        else:
            _print_model_info(state)
        return None
    if not arg:
        cur = _served_head(brain.model)
        ids = [f"*{i}" if i == cur else i for i in (state.served_ids or [cur])]
        print(f"[chat] model: {brain.model} via {brain.base_url}")
        print(f"  served   {'  '.join(ids)}  (/model <id> switches, transcript kept)")
        return None
    # Refresh the served list from the server: a config reload may have
    # added ids since connect (and the list is the completion source).
    try:
        from gmlx.talk.client import probe_capabilities

        state.served_ids = (probe_capabilities(brain.base_url, brain.api_key)
                            .get("chat_ids") or state.served_ids)
    except Exception as e:                 # noqa: BLE001 - keep the last list
        print(f"[chat] could not refresh served ids ({e}); using the last list")
    head, _, prof = arg.partition("@")
    served = state.served_ids or []
    if head not in served:
        print(f"[chat] {head!r} is not served - served ids: "
              f"{', '.join(served) or '(none)'}")
        return None
    if not prof:                            # keep the current profile spelling
        _, _, prof = brain.model.partition("@")
    new = f"{head}@{prof}" if prof else head
    if new == brain.model:
        print(f"[chat] model already {new}")
        return None
    old = brain.model
    brain.model = new
    state.model_name = new[:24]
    if state.session_meta:
        state.session_meta["path"] = new
    kept = len(brain.messages) // 2
    print(f"[chat] model {old} -> {new} ({kept} turn{'s' if kept != 1 else ''} "
          "of transcript kept; the next reply re-reads it under the new id)")
    return None


def _served_head(model_request: str) -> str:
    """The served id of a ``id@profile`` request spelling."""
    return model_request.partition("@")[0]


def _slash_stats(cmd, arg, state):
    _print_session_stats(state)
    return None


def _slash_render(cmd, arg, state):
    from .render import rich_available

    if not arg:
        print(f"[chat] render = {state.render}")
        return None
    if arg not in ("plain", "lite", "rich"):
        print("[chat] /render needs one of: plain, lite, rich")
        return None
    if arg == "rich" and not rich_available():
        from gmlx.commands.extras import install_hint
        print(f"[chat] rich not installed ({install_hint('chat')})")
        return None
    state.render = arg
    print(f"[chat] render = {arg} (next reply)")
    return None


def _slash_theme(cmd, arg, state):
    from .reasoning import want_color
    from .theme import list_themes, resolve_theme

    if not arg:
        cur = state.theme
        cb = " +colorblind" if state.colorblind else ""
        print(
            f"[chat] theme = {cur.name if cur else 'dark'}{cb} - "
            f"options: {', '.join(list_themes())} ('/theme NAME [cb]')"
        )
        return None
    parts = arg.split()
    cb = len(parts) > 1 and parts[1] in ("cb", "colorblind")
    try:
        state.theme = resolve_theme(parts[0], colorblind=cb, color=want_color())
    except ValueError as e:
        print(f"[chat] {e}")
        return None
    state.colorblind = cb
    print(f"[chat] theme = {parts[0]}{' +colorblind' if cb else ''} (next reply)")
    return None


def _slash_clear(cmd, arg, state):
    print("\033[2J\033[H", end="")
    print("[chat] conversation reset")
    return "reset"


def _slash_load(cmd, arg, state):
    from pathlib import Path

    if not arg:
        print("[chat] usage: /load <text file> (prefills the next prompt)")
        return None
    try:
        text = Path(arg).expanduser().read_text()
    except (OSError, UnicodeDecodeError) as e:
        print(f"[chat] /load: {e}")
        return None
    state.pending_insert = text.rstrip("\n")
    print(f"[chat] loaded {arg} ({len(text)} chars) - edit, then Enter")
    return None


def _slash_history(cmd, arg, state):
    readline = state.readline
    ptk = state.ptk_session is not None
    if not ptk and readline is None:
        print("[chat] history unavailable (no readline on this build)")
        return None
    if arg == "off":
        state.history_enabled = False
        print("[chat] history off (this session will not be saved)")
    elif arg == "on":
        if ptk:
            _ptk_history_reload(state.ptk_session.history)
        elif not state.history_loaded:
            try:
                if _history_path().exists():
                    readline.read_history_file(_history_path())
                state.history_loaded = True
            except OSError:
                pass
        state.history_enabled = True
        print("[chat] history on")
    elif arg == "clear":
        if ptk:
            state.ptk_session.history.get_strings().clear()
        else:
            readline.clear_history()
        for p in (_history_path(), _history_path().with_suffix(".ptk")):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        print("[chat] history cleared")
    else:
        status = "on" if state.history_enabled else "off"
        path = _history_path().with_suffix(".ptk") if ptk else _history_path()
        print(f"[chat] history is {status} ({path})")
    return None


_SLASH_HANDLERS = {
    **{c: _slash_sampling_knob for c in _SAMPLING_COMMANDS},
    "/drop": _slash_drop,
    "/image": _slash_media,
    "/audio": _slash_media,
    "/speak": _slash_speak,
    "/sampling": _slash_sampling,
    "/reasoning": _slash_reasoning,
    "/retry": _slash_rewind,
    "/undo": _slash_rewind,
    "/exit": _slash_exit,
    "/quit": _slash_exit,
    "/reset": _slash_reset,
    "/system": _slash_system,
    "/adapter": _slash_adapter,
    "/cvec": _slash_cvec,
    "/memory": _slash_memory,
    "/thinking": _slash_thinking,
    "/thinking-budget": _slash_thinking_budget,
    "/thinking-soft-budget": _slash_thinking_soft_budget,
    "/thinking-loop-damping": _slash_thinking_loop_damping,
    "/dry": _slash_dry,
    "/bias-rule": _slash_bias_rule,
    "/copy": _slash_copy,
    "/save": _slash_save,
    "/export": _slash_export,
    "/sessions": _slash_sessions,
    "/load-session": _slash_load_session,
    "/model": _slash_model,
    "/stats": _slash_stats,
    "/render": _slash_render,
    "/theme": _slash_theme,
    "/clear": _slash_clear,
    "/load": _slash_load,
    "/history": _slash_history,
}


def _handle_slash(line: str, state: ChatState) -> str | tuple | None:
    """Handle a ``/command`` line. Returns a verb the REPL loop acts on
    (``"reset"``, ``"retry"``, ``"undo"``, ``"exit"``, or
    ``("load-session", ref)``), else ``None``. Unknown commands (including
    ``/help``) print the command list."""
    if line.strip().startswith("/!"):
        _handle_shell(line.strip()[2:].strip(), state)
        return None
    cmd, _, arg = line.strip().partition(" ")
    handler = _SLASH_HANDLERS.get(cmd)
    if handler is None:
        _print_shim_help(state)
        return None
    return handler(cmd, arg.strip(), state)


# /! and /help have no table entry: the shell prefix short-circuits before
# dispatch, and /help rides the unknown-command path.
_ALL_COMMANDS = sorted([*_SLASH_HANDLERS, "/!", "/help"])


def _completion_options(buf: str, text: str,
                        served: list | None = None) -> list[str] | None:
    """Completion candidates for ``text`` (the word being completed) given the
    full line ``buf`` - shared by the readline and prompt_toolkit backends.

    Completes command names on a leading ``/``, the on/off/clear arguments of
    ``/history``, and filesystem paths after ``/load`` and ``/!``. Ordinary
    chat text yields no matches, so completion stays inert outside the
    command surface.
    """
    import glob

    if buf.startswith("/history "):
        return [o for o in ("on", "off", "clear") if o.startswith(text)]
    if buf.startswith("/model "):
        return [o for o in (served or ()) if o.startswith(text)]
    if buf.startswith("/reasoning "):
        return [o for o in ("show", "hide", "raw") if o.startswith(text)]
    if buf.startswith("/render "):
        return [o for o in ("plain", "lite", "rich") if o.startswith(text)]
    if buf.startswith("/thinking "):
        return [o for o in ("on", "off", "adaptive", "default")
                if o.startswith(text)]
    if buf.startswith("/thinking-budget "):
        return [o for o in ("off",) if o.startswith(text)]
    if buf.startswith(("/thinking-soft-budget ", "/thinking-loop-damping ", "/dry ")):
        return [o for o in ("off",) if o.startswith(text)]
    if buf.startswith("/bias-rule "):
        return [
            o for o in ("show", "clear", "off", "no_emoji", "ascii_only", "no_cjk")
            if o.startswith(text)
        ]
    if buf.startswith("/load-session "):
        from .sessions import list_sessions

        return [s["name"] for s in list_sessions() if s["name"].startswith(text)]
    if buf.startswith("/theme "):
        from .theme import list_themes

        head = buf.split(" ", 2)
        if len(head) > 2:  # completing the modifier
            return [o for o in ("cb",) if o.startswith(text)]
        return [o for o in list_themes() if o.startswith(text)]
    if buf.startswith(("/load ", "/! ", "/image ", "/audio ", "/export ")):
        return [
            m + ("/" if os.path.isdir(m) else "")
            for m in sorted(glob.glob(os.path.expanduser(text) + "*"))
        ]
    if text.startswith("/"):
        return [c + " " for c in _ALL_COMMANDS if c.startswith(text)]
    return None


def _make_completer(readline, state: ChatState):
    """A readline completer over :func:`_completion_options`."""

    def complete(text: str, index: int):
        options = _completion_options(readline.get_line_buffer(), text,
                                      state.served_ids)
        if options is None:
            return None
        return options[index] if index < len(options) else None

    return complete


def _wire_completion(readline, state: ChatState) -> None:
    """Bind Tab to the /command completer (GNU readline or libedit)."""
    readline.set_completer(_make_completer(readline, state))
    # The default delims include "/" - drop it so "/te" and "/load src/f"
    # complete as whole tokens.
    readline.set_completer_delims(" \t\n")
    backend = getattr(readline, "backend", None)  # py3.13+; None earlier
    is_libedit = (
        backend == "editline"
        if backend is not None
        else "libedit" in (readline.__doc__ or "")
    )
    if is_libedit:
        readline.parse_and_bind("bind ^I rl_complete")
    else:
        readline.parse_and_bind("tab: complete")


def _ptk_history_reload(hist) -> None:
    """Drop prompt_toolkit's one-shot load cache so the next prompt re-reads the
    history file. ``History.load()`` fills ``_loaded_strings`` once, so a session
    started with ``--no-history`` would never pick the file up on ``/history on``.
    Both attributes are prompt_toolkit internals and the ``[chat]`` extra leaves
    it unpinned: if a future release renames them, enabling still works for this
    session's own entries - it just won't backfill the file."""
    if hasattr(hist, "_loaded") and hasattr(hist, "_loaded_strings"):
        hist._loaded = False
        hist._loaded_strings = []


def _ptk_key_bindings():
    """Alt-Enter inserts a newline instead of submitting. Terminals configured
    to send ESC CR for Shift-Enter (iTerm2, VS Code, Windows Terminal) hit the
    same binding; unconfigured ones send a plain CR, which submits."""
    from prompt_toolkit.key_binding import KeyBindings

    kb = KeyBindings()

    @kb.add("escape", "enter")
    def _insert_newline(event):
        event.current_buffer.insert_text("\n")

    return kb


def _copy_readline_history(src, dst) -> None:
    """One-time copy of readline's history file into prompt_toolkit's
    format, written beside ``dst`` and moved into place, so a crash leaves
    no partial file. Parsed here, not through readline: its history is
    process-global and already loaded. A libedit file opens with a
    ``_HiStOrY_V2_`` line and escapes spaces, tabs and backslashes as
    ``\\NNN`` octal; a GNU file is plain lines. Any OSError skips the copy."""
    import datetime
    import logging
    import re

    try:
        text = src.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        logging.getLogger(__name__).debug("history copy skipped: %s", e)
        return
    lines = text.split("\n")
    libedit = bool(lines) and lines[0].startswith("_HiStOrY_V2_")
    if libedit:
        lines = lines[1:]
    entries = []
    for line in lines:
        if not line:
            continue
        if libedit:
            line = re.sub(r"\\([0-7]{3})",
                          lambda m: chr(int(m.group(1), 8)), line)
        entries.append(line)
    tmp = dst.with_name(dst.name + ".tmp")
    stamp = datetime.datetime.now()
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            for entry in entries:
                f.write(f"\n# {stamp}\n")
                for part in entry.split("\n"):
                    f.write(f"+{part}\n")
        os.replace(tmp, dst)
    except OSError as e:
        logging.getLogger(__name__).debug("history copy failed: %s", e)
        try:
            tmp.unlink()
        except OSError:
            pass


def _wire_ptk(state: ChatState) -> bool:
    """Upgrade the prompt to a prompt_toolkit session. Returns False to fall
    back to readline: with ``GMLX_CHAT_INPUT=readline``, or when the package
    is missing from a damaged venv (it is a core dependency).

    Adds over the readline shim: completion menus while typing a /command,
    fish-style ghost suggestions from history, a bottom toolbar (live
    sampling settings, staged-block count, last reply tok/s), and proper
    bracketed paste. History persists to ``chat_history.ptk`` (prompt_toolkit
    format) next to readline's file, which the first start copies over;
    ``state.history_enabled`` gates both loading and storing, so
    ``/history on|off`` works mid-session.
    """
    if os.environ.get("GMLX_CHAT_INPUT") == "readline":
        return False
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
        from prompt_toolkit.completion import Completer, Completion
        from prompt_toolkit.history import FileHistory
    except ImportError:
        return False

    hist_file = _history_path().with_suffix(".ptk")
    try:
        hist_file.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        return False
    if not hist_file.exists() and _history_path().exists():
        _copy_readline_history(_history_path(), hist_file)

    class _ToggleableFileHistory(FileHistory):
        def load_history_strings(self):
            if not state.history_enabled:
                return
            yield from super().load_history_strings()

        def store_string(self, string: str) -> None:
            if state.history_enabled:
                super().store_string(string)

    class _SlashCompleter(Completer):
        def get_completions(self, document, complete_event):
            text = document.get_word_before_cursor(WORD=True)
            options = _completion_options(document.text_before_cursor, text,
                                          state.served_ids)
            for o in options or ():
                yield Completion(o, start_position=-len(text))

    def _toolbar():
        s = state.sampling
        # (part, droppable) pairs: on a narrow terminal the sampling knobs
        # go first so the tail stats (ctx, staged, tok/s) survive whole.
        # prompt_toolkit would otherwise clip the toolbar tail-first, which
        # cuts exactly the live numbers a small pane is watched for.
        parts = []
        if state.model_name:
            parts.append((state.model_name, False))
        # In server mode the served profile decides sampling, and this client
        # forwards only the knobs it actually set (see _sync_assistant_extra).
        # Showing an unforwarded knob would report a value the reply never
        # used, so those stay off the toolbar until something moves them.
        for key, label in (("temp", "temp"), ("top_p", "top-p")):
            if _knob_shown(state, key):
                parts.append((f"{label}={s[key]:g}", True))
        parts.append((f"max-tok={s['max_tokens'] or 'off'}", True))
        if state.ctx_used and state.ctx_max:
            parts.append(
                (f"ctx {_fmt_k(state.ctx_used)}/{_fmt_k(state.ctx_max)}",
                 False))
        if state.staged:
            parts.append((f"+{len(state.staged)} staged", False))
        if state.staged_images:
            parts.append((f"+{len(state.staged_images)} img", False))
        if state.staged_audio:
            parts.append((f"+{len(state.staged_audio)} aud", False))
        if state.last_tps:
            parts.append((f"{state.last_tps:.1f} tok/s", False))
        try:
            from prompt_toolkit.application import get_app
            width = get_app().output.get_size().columns
        except Exception:  # noqa: BLE001 - no app yet: keep everything
            width = None
        if width:
            while (len(" · ".join(p for p, _ in parts)) > width
                   and any(d for _, d in parts)):
                parts.pop(next(i for i, (_, d) in enumerate(parts) if d))
        return " · ".join(p for p, _ in parts)

    from prompt_toolkit.styles import DynamicStyle

    state.ptk_session = PromptSession(
        style=DynamicStyle(lambda: _ptk_style(state.theme)),
        history=_ToggleableFileHistory(hist_file),
        auto_suggest=AutoSuggestFromHistory(),
        completer=_SlashCompleter(),
        complete_while_typing=True,
        bottom_toolbar=_toolbar,
        key_bindings=_ptk_key_bindings(),
    )
    state.history_loaded = True
    return True


def _ptk_style(theme):
    """The toolbar style of ``theme``, read on each redraw so /theme applies at
    once. prompt_toolkit draws the toolbar in reverse video by default, so a
    theme's colors turn that off. No style when color is off."""
    from prompt_toolkit.styles import Style

    toolbar = getattr(theme, "ptk_toolbar", None)
    if not toolbar or not any(getattr(theme, "sgr", {}).values()):
        return Style([])
    return Style.from_dict({"bottom-toolbar": f"noreverse {toolbar}"})


def _wire_input(no_history: bool) -> ChatState:
    """Set up the line editor: prompt_toolkit when installed, else readline.
    Piped/scripted stdin skips prompt_toolkit (it needs a real tty) so
    ``printf 'hi\\nq\\n' | gmlx chat ...`` works."""
    state = ChatState(history_enabled=not no_history)
    if sys.stdin.isatty() and _wire_ptk(state):
        return state
    try:
        import readline
    except ImportError:  # pragma: no cover - absent on some builds
        readline = None
    _wire_history(state, readline)
    if readline is not None:
        _wire_completion(readline, state)
    return state


def _read_input(state: ChatState, prompt: str) -> str:
    """Read a prompt line, honoring a pending /load prefill."""
    pending = state.take("pending_insert")
    # Scripted-input seam: a caller may inject ``state.input_fn`` (called
    # with the prompt and any pending /load prefill) to drive the REPL without
    # a terminal - used by the end-to-end loop tests.
    hook = state.input_fn
    if hook is not None:
        return hook(prompt, pending)
    session = state.ptk_session
    if session is not None:
        return session.prompt(prompt, default=pending or "")
    readline = state.readline
    if pending is None:
        return input(prompt)
    if readline is None:
        print("[chat] (no readline: sending the loaded text as-is)")
        return pending
    # Startup hook fires as input() starts: the text lands in the line
    # buffer, editable, and is submitted only on Enter.
    readline.set_startup_hook(lambda t=pending: readline.insert_text(t))
    try:
        return input(prompt)
    finally:
        readline.set_startup_hook(None)


# REPL


def _handoff_esc(state: ChatState) -> bool:
    """Whether an Esc was typed during the prompt->generation handoff.

    prompt_toolkit's app teardown keeps reading the tty while it waits for a
    cursor-position response, so an Esc pressed right after submit never
    reaches the tty queue _EscCancel watches: a lone \\x1b is held in the
    vt100 parser as an ambiguous sequence prefix, and completed keys are
    stored as typeahead for the next prompt. Drain both: an Escape is a
    cancel request; anything else (typed-ahead text) is put back."""
    session = state.ptk_session
    if session is None:
        return False
    try:
        from prompt_toolkit.input.typeahead import get_typeahead, store_typeahead
        from prompt_toolkit.keys import Keys

        keys = get_typeahead(session.input)
        flush_keys = getattr(session.input, "flush_keys", None)
        if flush_keys is not None:
            keys += flush_keys()
    except Exception:
        return False
    esc = any(k.key == Keys.Escape for k in keys)
    if keys and not esc:
        store_typeahead(session.input, keys)
    return esc


class _EscCancel:
    """Watch for control keys while a reply streams.

    The terminal goes into cbreak for the duration (keypresses readable
    immediately, not echoed into the streaming text; Ctrl-C still signals).
    ``pressed()`` polls stdin without blocking and drains whatever arrived,
    so arrow-key escape tails don't leak into the next prompt. Esc cancels;
    Ctrl-O (``\\x0f``) fires ``on_toggle`` (collapse/expand thinking); Ctrl-T
    (``\\x14``) finishes thinking early - normally it arrives as SIGINFO (the
    tty's status character survives cbreak), the raw byte is the fallback for
    terminals with the status character unset. Inert when stdin is not a tty.
    """

    def __init__(self, on_toggle=None):
        self._on_toggle = on_toggle

    def __enter__(self):
        self.fd = None
        if sys.stdin.isatty():
            import termios
            import tty

            self.fd = sys.stdin.fileno()
            self._saved = termios.tcgetattr(self.fd)
            # TCSADRAIN, not the default TCSAFLUSH: an Esc typed during the
            # prompt->generation handoff must survive the mode switch so the
            # first pressed() poll cancels at token 1. TCSAFLUSH discards it.
            tty.setcbreak(self.fd, termios.TCSADRAIN)
        return self

    def pressed(self) -> bool:
        import select

        if self.fd is None:
            return False
        hit = False
        while select.select([sys.stdin], [], [], 0)[0]:
            ch = os.read(self.fd, 1)
            if ch == b"\x1b":
                hit = True
            elif ch == b"\x0f" and self._on_toggle is not None:
                self._on_toggle()
            elif ch == b"\x14":
                from gmlx.gen.thinking_budget import finish_thinking_now

                finish_thinking_now()
        return hit

    def __exit__(self, *exc):
        import termios

        if self.fd is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self._saved)


class _RateTicker:
    """Windowed live tok/s for the streaming ticker, from exact cumulative
    token counts only: local generation chunks carry ``generation_tokens``,
    and gmlx servers stream the same count per chunk when the client asks
    for ``timings_per_token`` (adapted into the same field). Chunks without
    a count are ignored - no estimated rates. Returns a new status string
    at most a few times a second, else None.

    A server turn can span several requests (the assistant tool loop), each
    restarting its count at 0; a count below the last one seen rolls the
    previous request's total into a base offset so the ticker stays
    cumulative across rounds."""

    WINDOW_S = 2.0
    PUSH_S = 0.3

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._window: list[tuple[float, float]] = []
        self._base = 0
        self._last_n = 0
        self._last_push = 0.0
        self._last_text = None

    def push(self, r) -> str | None:
        n = int(getattr(r, "generation_tokens", 0) or 0)
        if not n:
            return None
        if n < self._last_n:
            self._base += self._last_n
        self._last_n = n
        total = float(self._base + n)
        t = self._clock()
        self._window.append((t, total))
        while self._window and t - self._window[0][0] > self.WINDOW_S:
            self._window.pop(0)
        if t - self._last_push < self.PUSH_S or len(self._window) < 2:
            return None
        dt = self._window[-1][0] - self._window[0][0]
        if dt < 0.5:
            return None
        rate = (self._window[-1][1] - self._window[0][1]) / dt
        text = f"{rate:.0f} tok/s"
        if text == self._last_text:
            self._last_push = t
            return None
        self._last_push = t
        self._last_text = text
        return text



def _stream_reply(
    chunks,
    state: ChatState,
    stops: list | None = None,
    start_in_thinking: bool = False,
    start_in_header: bool = False,
    drafter=None,
) -> tuple[str, bool]:
    """Print a streaming reply; Esc or Ctrl-C cancels it (the session keeps
    running) and a ``stops`` sequence ends it cleanly (trimmed). Reasoning
    ("thinking") spans are stripped of their control markers and dimmed (or
    hidden) per ``state.reasoning`` - ``start_in_thinking`` seeds the case
    where the chat template pre-opens ``<think>`` so only the close is streamed,
    and ``start_in_header`` the harmony/ATEM case where the prompt stops
    mid-header at ``<|start|>assistant``.
    Returns ``(text_so_far, canceled)`` - the *raw* text (markers intact) so
    multi-turn history stays faithful - and records the reply's tok/s for the
    stat line + toolbar when it completes."""
    from gmlx.gen.generation import StopScanner
    from .reasoning import ReasoningFilter, ReasoningPrinter, want_color

    scanner = StopScanner(stops) if stops else None
    state.last_think_open = bool(start_in_thinking)
    state.last_header_open = bool(start_in_header)
    display = state.reasoning
    rf = None if display == "raw" else ReasoningFilter(
        start_in_thinking=start_in_thinking, start_in_header=start_in_header)
    theme = state.theme
    renderer = None
    if state.render in ("lite", "rich") and display != "raw":
        from .render import StreamRenderer

        renderer = StreamRenderer(state.render, theme)
    printer = ReasoningPrinter(
        display=display,
        color=want_color(),
        theme=theme,
        answer_sink=renderer.feed if renderer else None,
    )
    ticker = _RateTicker() if renderer is not None else None

    def _toggle() -> None:
        # Ctrl-O: collapse<->expand thinking, live for this reply and persisted as
        # the default for the next (raw is left alone - set it via /reasoning).
        if state.reasoning == "raw":
            return
        new = "hide" if state.reasoning == "show" else "show"
        state.reasoning = new
        printer.set_display(new)

    def _show(text: str) -> None:
        if rf is None:
            printer.feed_spans([(text, "answer")])
        else:
            printer.feed_spans(rf.feed(text))

    reply: list[str] = []

    def _accept(text: str) -> str:
        reply.append(text)  # raw (markers intact) -> return value + KV faithful
        _show(text)
        return text

    def _spin_until_first(it):
        # Nothing streams until prefill (and any one-time decode staging)
        # finishes; animate the wait so it does not look like a hang.
        it = iter(it)
        try:
            if sys.stderr.isatty():
                from gmlx.spinner import Spinner

                with Spinner("prefill"):
                    first = next(it)
            else:
                first = next(it)
        except StopIteration:
            return
        yield first
        yield from it

    last, canceled, stopped = None, False, False
    pre_canceled = _handoff_esc(state)
    try:
        with _EscCancel(on_toggle=_toggle) as esc:
            for r in _spin_until_first(chunks):
                if pre_canceled:
                    canceled = True
                    break
                if scanner is None:
                    _accept(r.text)
                else:
                    out, stopped = scanner.feed(r.text)
                    if out:
                        _accept(out)
                printer.tick()
                if ticker is not None:
                    status = ticker.push(r)
                    if status is not None:
                        renderer.set_status(status)
                last = r
                if stopped or esc.pressed():
                    canceled = not stopped
                    break
            else:
                if scanner is not None:
                    tail = scanner.flush()
                    if tail:
                        _accept(tail)
        if rf is not None:
            printer.feed_spans(rf.flush())
    except KeyboardInterrupt:
        canceled = True
    finally:
        printer.close(canceled=canceled)
        if renderer is not None:
            renderer.finalize()
    stats: dict = {}
    if last is not None:
        stats = {
            "prompt_tokens": int(getattr(last, "prompt_tokens", 0) or 0),
            "prompt_tps": float(getattr(last, "prompt_tps", 0.0) or 0.0),
            "gen_tokens": int(getattr(last, "generation_tokens", 0) or 0),
            "gen_tps": float(getattr(last, "generation_tps", 0.0) or 0.0),
        }
        ttft = float(getattr(last, "ttft_s", 0.0) or 0.0)
        if ttft:
            stats["ttft_s"] = ttft
        accepts = list(getattr(drafter, "accept_lens", None) or [])
        drafts = list(getattr(drafter, "draft_lens", None) or [])
        if drafts:
            stats["accepted"] = int(sum(accepts))
            stats["drafted"] = int(sum(drafts))
            stats["rounds"] = len(drafts)
            stats["accept_rate"] = stats["accepted"] / max(1, stats["drafted"])
            stats["mean_accept_len"] = stats["accepted"] / max(1, len(accepts))
        state.last_tps = stats["gen_tps"]
    state.last_stats = stats
    if canceled:
        print("\n[chat] reply canceled - /retry regenerates, /reset restarts the chat")
    else:
        print()
        cap = int((state.sampling or {}).get("max_tokens") or 0)
        # Gate on finish_reason where the stream reports one ("length" = cap
        # hit); the token-count heuristic only backstops chunk shapes without
        # it, so an EOS landing exactly on the cap-th token stays silent.
        finish = getattr(last, "finish_reason", None)
        cap_hit = (finish == "length" if finish is not None
                   else stats.get("gen_tokens", 0) >= cap)
        if cap and not stopped and cap_hit:
            print(f"[chat] note: reply stopped at the max-tokens cap ({cap}) - "
                  "raise it, or `/max-tokens 0` to generate until the model "
                  "stops", file=sys.stderr)
    return "".join(reply), canceled


def _spoken_reply(state: ChatState, model, processor, prompt, images, audios,
                  sampling: dict, logit_bias, resize_shape, kv_kwargs: dict,
                  stops) -> tuple[str, bool]:
    """Stream one spoken reply: print its text, play or save its speech.
    Returns ``(text, canceled)`` as :func:`_stream_reply` does."""
    from gmlx._vendor.mlx_lm.sample_utils import (make_logits_processors,
                                                  make_sampler)
    from gmlx.gen.generation import build_steering_processors
    from gmlx.gen.thinking_budget import prompt_opens_thinking, think_tokenizer_for
    from gmlx.models.lfm3 import speak

    from . import chat_speech

    spoken = chat_speech.SpokenReply(
        model.speech_capabilities()["sample_rate"],
        state.speak_player if state.speak_play else None)
    rep = sampling["repetition_penalty"]
    processors = make_logits_processors(
        logit_bias=logit_bias or None,
        repetition_penalty=None if rep in (0.0, 1.0) else rep,
        repetition_context_size=sampling["repetition_context_size"],
        presence_penalty=sampling["presence_penalty"] or None,
        frequency_penalty=sampling["frequency_penalty"] or None)
    # speak.stream_speech applies logits_processors only on text slots, never
    # on interleaved audio frames.
    vtok = think_tokenizer_for(processor)
    if vtok is not None:
        from gmlx.gen.generation import encode_prompt

        sp_start_in = isinstance(prompt, str) and prompt_opens_thinking(
            prompt, state.thinking_start_token, state.thinking_end_token,
            tokenizer=vtok)
        sp_prompt_ids = None
        if isinstance(prompt, str):
            try:
                sp_prompt_ids = encode_prompt(vtok, prompt)
            except Exception:  # noqa: BLE001 - best-effort prompt encoding
                sp_prompt_ids = None
        steering = build_steering_processors(
            vtok,
            bias_rules=state.bias_rules or None,
            dry_multiplier=state.dry_mult,
            dry_base=state.dry_base,
            dry_allowed_length=state.dry_alen,
            dry_penalty_last_n=state.dry_last_n,
            dry_sequence_breakers=state.dry_breakers or None,
            thinking_loop_damping=state.loop_damping,
            thinking_soft_budget=state.soft_budget,
            thinking_budget=state.thinking_budget,
            start_in_thinking=sp_start_in,
            thinking_start_token=state.thinking_start_token,
            thinking_end_token=state.thinking_end_token,
            prompt=prompt if isinstance(prompt, str) else None,
            prompt_ids=sp_prompt_ids,
        )
        if steering:
            processors = list(processors) + steering
    extra = {} if resize_shape is None else {"resize_shape": resize_shape}
    events = speak.stream_speech(
        model, processor, prompt, image=list(images) or None,
        audio=list(audios) or None, mode=speak.INTERLEAVED,
        max_tokens=sampling["max_tokens"],
        sampler=make_sampler(temp=sampling["temp"], top_p=sampling["top_p"],
                             top_k=sampling["top_k"], min_p=sampling["min_p"]),
        logits_processors=processors,
        prefill_step_size=(kv_kwargs.get("prefill_step_size")
                           or speak.DEFAULT_PREFILL_STEP),
        max_kv_size=kv_kwargs.get("max_kv_size"), **extra)
    reply, canceled = _stream_reply(spoken.chunks(events), state, stops=stops)
    if canceled:
        spoken.cancel()
    if not spoken.audio:
        if not canceled:
            print("[chat] the model gave no speech for this reply")
    elif state.speak_dir:
        try:
            path = spoken.save(state.speak_dir)
        except OSError as e:
            print(f"[chat] speech not saved: {e}")
        else:
            print(f"[chat] speech: {spoken.seconds:.1f} s saved to {path}")
    return reply, canceled


def _opens_thinking(prompt) -> bool:
    """Whether a rendered ``prompt`` pre-opens a ``<think>`` block (so the model
    streams only the close). Tolerant of token-id prompts - returns False for
    non-strings, so callers pass the string render where they have one."""
    from gmlx.gen.thinking_budget import prompt_opens_thinking

    return prompt_opens_thinking(prompt)


def _encode_turn(tok, prompt_text, starts_cache: bool) -> list:
    """The ids of one turn's render. A render that starts the cache is a
    whole prompt and encodes as ``gmlx run`` encodes one
    (``encode_prompt``). A later turn continues the cached sequence, so its
    render adds no special tokens."""
    if starts_cache:
        from gmlx.gen.generation import encode_prompt

        return encode_prompt(tok, prompt_text)
    return tok.encode(prompt_text, add_special_tokens=False)


def _conversation(state) -> list:
    """The conversation the cache holds, as template messages: the system
    prompt, then each recorded turn (a canceled one with its partial
    reply). The deferred replay (--resume, a rebuilt cache) prefills the
    same list."""
    msgs = []
    if state.system_prompt:
        msgs.append({"role": "system", "content": state.system_prompt})
    for e in state.transcript:
        msgs.append({"role": "user", "content": e["user"].get("content", "")})
        msgs.append({"role": "assistant",
                     "content": e["assistant"].get("content", "")})
    return msgs


def _continuation(render, history: list, new: list) -> str | None:
    """The render of ``history + new`` (with the generation prompt) past
    the render of ``history`` (without), or None when the history render
    is not a prefix of it or the template refuses either list."""
    try:
        prev = render(history, False)
        full = render(history + list(new), True)
    except Exception:  # noqa: BLE001
        # The template refuses one of the lists; the caller renders the turn alone.
        return None
    if isinstance(prev, str) and isinstance(full, str) and prev \
            and full.startswith(prev):
        return full[len(prev):]
    return None


def _render_turn(tok, state, messages, starts_cache: bool, template_kwargs,
                 thinking_prefill: str | None = None) -> str:
    """The text one turn appends to the cache, the thinking prefill
    included. A turn that starts the cache renders ``messages`` whole. A
    later turn renders the whole conversation and keeps the text past the
    render of the cached history, so a header the template writes on every
    render (a system block, a BOS) is not repeated. The turn renders on its
    own, as before, when the template renders earlier turns differently
    once a turn follows, and when the template kwargs differ from the last
    turn's (a /thinking switch the template writes into its header)."""
    from .reasoning import with_thinking_prefill

    kwargs = dict(template_kwargs)
    cp = state.turn_checkpoint
    if cp is not None:
        cp["render_kwargs"] = kwargs

    def render(msgs, gen):
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=gen, **kwargs)

    text = None
    if (not starts_cache and state.transcript
            and state.transcript[-1].get("render_kwargs") == kwargs):
        text = _continuation(render, _conversation(state), messages)
        if text is None and not state.render_fallback_logged:
            state.render_fallback_logged = True
            import logging

            logging.getLogger(__name__).info(
                "the chat template renders earlier turns differently once a "
                "turn follows; later turns render on their own")
    if text is None:
        text = render(messages, True)
    return with_thinking_prefill(
        text, state.thinking_prefill if thinking_prefill is None else thinking_prefill)


def _prompt_opens_thinking_cfg(state, prompt_text, tokenizer=None) -> bool:
    """:func:`_opens_thinking` with the session's configured markers applied
    (the seed for the MTP path's ^T finish-thinking hook)."""
    from gmlx.gen.thinking_budget import prompt_opens_thinking

    return prompt_opens_thinking(
        prompt_text, state.thinking_start_token, state.thinking_end_token,
        tokenizer=tokenizer)


def _opens_header(prompt) -> bool:
    """Whether a rendered ``prompt`` stops inside a harmony/ATEM message header
    (see ``reasoning.prompt_opens_header``)."""
    from .reasoning import prompt_opens_header

    return prompt_opens_header(prompt)


def _vlm_message(
    model_type: str,
    content: str,
    role: str = "user",
    n_images: int = 0,
    n_audios: int = 0,
):
    """Render one message the way mlx-vlm's ``apply_chat_template`` would -
    but at the turn that sends it. mlx-vlm places all media markers on the
    *last* user message of a conversation, which breaks multi-turn re-prefill
    (an image sent three turns ago would migrate to the newest message);
    rendering per-turn pins each marker to its own turn."""
    from gmlx._vendor.mlx_vlm.prompt_utils import MODEL_CONFIG, get_message_json

    if model_type not in MODEL_CONFIG:
        return {"role": role, "content": content}
    return get_message_json(
        model_type,
        content,
        role,
        skip_image_token=n_images == 0,
        skip_audio_token=n_audios == 0,
        num_images=n_images,
        num_audios=n_audios,
    )


# --assistant: the server-backed tool-loop turn engine.

# chat sampling key -> chat-completions payload key, forwarded per round when
# the flag was passed or the /command changed it (untouched knobs stay unset
# so the server's own profile sampling applies).
_ASSISTANT_SAMPLING = {
    "temp": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
    "min_p": "min_p",
    "xtc_probability": "xtc_probability",
    "xtc_threshold": "xtc_threshold",
    "repetition_penalty": "repetition_penalty",
    "repetition_context_size": "repetition_context_size",
    "presence_penalty": "presence_penalty",
    "frequency_penalty": "frequency_penalty",
}

# (attr, flag) pairs that cannot be honored server-side; passing one with
# --assistant is a hard error rather than a silently different conversation.
_ASSISTANT_REJECT = (
    ("adapter", "--adapter"),
    ("control_vector", "--control-vector"),
    ("control_vector_layer_range", "--control-vector-layer-range"),
    ("control_vector_mode", "--control-vector-mode"),
    ("mmproj", "--mmproj"),
    ("no_mmproj", "--no-mmproj"),
    ("asr", "--asr"),
    ("no_asr", "--no-asr"),
    ("chat_template", "--chat-template"),
    ("no_chat_template", "--no-chat-template"),
    ("chat_template_config", "--chat-template-config"),
    ("rope_scaling", "--rope-scaling"),
    ("rope_scale", "--rope-scale"),
    ("rope_freq_base", "--rope-freq-base"),
    ("rope_freq_scale", "--rope-freq-scale"),
    ("yarn_orig_ctx", "--yarn-orig-ctx"),
    ("yarn_ext_factor", "--yarn-ext-factor"),
    ("yarn_attn_factor", "--yarn-attn-factor"),
    ("yarn_beta_slow", "--yarn-beta-slow"),
    ("yarn_beta_fast", "--yarn-beta-fast"),
)

# (attr, flag, is-set) triples the server owns; each passed one gets a note.
_ASSISTANT_NOOP = (
    ("arch", "--arch"),
    ("hf_source", "--hf-source"),
    ("no_remap", "--no-remap"),
    ("no_zero_copy", "--no-zero-copy"),
    ("max_kv_size", "--max-kv-size"),
    ("speculative", "--speculative"),
    ("no_speculative", "--no-speculative"),
    ("draft_gguf", "--draft-gguf"),
    ("native_mtp", "--native-mtp"),
    ("kv_bits", "--kv-bits"),
    ("prefill_step_size", "--prefill-step-size"),
    ("stream_experts", "--stream-experts"),
    ("stream_cpu", "--stream-cpu"),
    ("moe_experts", "--moe-experts"),
    ("moe_expert_mass", "--moe-expert-mass"),
    ("moe_expert_probe", "--moe-expert-probe"),
    ("moe_miss_shed", "--moe-miss-shed"),
    ("moe_layer_shed", "--moe-layer-shed"),
    ("moe_prestage", "--moe-prestage"),
    ("thinking_budget", "--thinking-budget"),
    ("resize_shape", "--resize-shape"),   # only meaningful with --mmproj (rejected)
)


def _assistant_flag_gate(args, parser) -> int | None:
    """Reject/noop the local-load flags under --assistant/--server. Rejected
    flags exit 2; server-owned ones print one [chat] note and are ignored."""
    mode = "--server" if getattr(args, "server", False) else "--assistant"
    for attr, flag in _ASSISTANT_REJECT:
        if getattr(args, attr, None) not in (None, False):
            print(f"error: {flag} is not supported with {mode} "
                  "(the server owns the model and its template)",
                  file=sys.stderr)
            return 2
    noop = [flag for attr, flag in _ASSISTANT_NOOP
            if getattr(args, attr, None) not in (None, False)]
    for attr, flag in (("kv_group_size", "--kv-group-size"),
                       ("quantized_kv_start", "--quantized-kv-start"),
                       ("prefill_feeder", "--prefill-feeder"),
                       ("decode_feeder", "--decode-feeder"),
                       ("stochastic_mtp", "--stochastic-mtp"),
                       ("typical_accept", "--typical-accept")):
        if getattr(args, attr, None) != parser.get_default(attr):
            noop.append(flag)
    if noop:
        print(f"[chat] server owns {', '.join(noop)} - ignored with "
              f"{mode}")
    return None


# Flags that only mean something against a server; any one of them selects
# --server when neither --assistant nor --server is given.
_SERVER_TARGET_FLAGS = (("base_url", "--base-url"), ("host", "--host"),
                        ("port", "--port"), ("api_key", "--api-key"),
                        ("no_start", "--no-start"))


def _auto_server(args, parser) -> bool:
    """Whether a bare ``gmlx chat`` should become a --server client: the
    managed/config server already answers and serves the requested id, and no
    flag states local intent. Never starts anything; any probe failure means
    the local load proceeds untouched. An explicit GGUF path always loads
    locally (the file on disk is what was asked for - the server may hold
    older bytes at the same path); a hint names the served id when the
    config maps that file to one."""
    if args.local or args.assistant or args.server:
        return False
    if args.base_url or args.host or args.port or args.no_start:
        return False              # explicit targeting already chose --server
    for attr, _flag in _ASSISTANT_REJECT + _ASSISTANT_NOOP:
        if getattr(args, attr, None) not in (None, False):
            return False          # a local-load flag pins the local path
    for attr in ("kv_group_size", "quantized_kv_start",
                 "prefill_feeder", "decode_feeder",
                 "stochastic_mtp", "typical_accept"):
        if getattr(args, attr, None) != parser.get_default(attr):
            return False
    import gmlx.commands.launch as launch_mod
    import gmlx.serve.lifecycle as lifecycle
    try:
        host, port = lifecycle.auto_target(None, None)
        base = f"http://{host}:{port}/v1"
        if not launch_mod._server_ready(base, args.api_key):
            return False
        if not args.gguf:
            args.base_url = base  # server default (or its served-ids error)
            return True
        from gmlx.talk.client import probe_capabilities
        served = probe_capabilities(base, args.api_key).get("chat_ids") or []
    except Exception:             # noqa: BLE001 - probe hiccup = stay local
        return False
    requested = args.gguf
    if "@" in requested and not (requested.endswith(".gguf")
                                 or os.path.exists(os.path.expanduser(requested))):
        requested = requested.rpartition("@")[0] or requested
    if requested in served:
        args.base_url = base
        return True
    if requested.endswith(".gguf") or os.path.exists(
            os.path.expanduser(requested)):
        real = os.path.realpath(os.path.expanduser(requested))
        try:
            from gmlx.commands.launch import _discover_config
            cfg, _path = _discover_config()
            # models is {id: ModelCfg}; the values carry id + path.
            models = list((getattr(cfg, "models", None) or {}).values())
        except Exception:         # noqa: BLE001
            return False
        for m in models:
            if (m.id in served and m.path
                    and os.path.realpath(os.path.expanduser(m.path)) == real):
                print(f"[chat] note: the running server serves this file as "
                      f"'{m.id}' - `gmlx chat {m.id}` rides it without a "
                      "second load")
                break
    return False


def _setup_assistant(args):
    """Resolve the server + served model and build the AssistantBrain from
    the config's shared ``assistant:`` block (the same tools + memory store
    ``gmlx talk`` uses). Returns ``(brain, model_request, base_url, extra)``
    or an int exit code. ``extra`` is the live payload-extras dict the brain's
    stream seam reads every round."""
    import atexit

    import gmlx.commands.launch as launch_mod

    ns = argparse.Namespace(
        harness=None, rerun_label="chat", base_url=args.base_url,
        host=args.host, port=args.port, api_key=args.api_key,
        no_start=args.no_start, start_timeout=args.start_timeout,
        config_only=False)
    rc = launch_mod._ensure_server(ns)
    if rc is not None:
        return rc
    base_url, api_key = ns.base_url, ns.api_key

    from gmlx.talk.client import TalkClientError, probe_capabilities
    try:
        caps = probe_capabilities(base_url, api_key)
    except TalkClientError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    requested = args.gguf
    # Inline `<id>@<profile>` addressing: a served id can never contain '@'
    # (config validation rejects it), so split the head off for the
    # served-membership check and route the tail through --profile (mirrors
    # launch._pick_default; profile validity is the server's call -> 400).
    if requested and "@" in requested and not (
            requested.endswith(".gguf")
            or os.path.exists(os.path.expanduser(requested))):
        head, _, tail = requested.rpartition("@")   # last '@', per config.split_address
        if head:   # an empty head ("@coding") is malformed - leave it to fail the served check
            requested = head
            args.profile = args.profile or tail
    if requested and (requested.endswith(".gguf")
                      or os.path.exists(os.path.expanduser(requested))):
        mode = "--server" if getattr(args, "server", False) else "--assistant"
        print(f"error: {mode} chats through the server - pass a served "
              "model id, not a file (add it to your config's models:)",
              file=sys.stderr)
        return 2
    served = caps.get("chat_ids") or []
    model = requested or caps.get("default") or (
        served[0] if len(served) == 1 else None)
    if not model:
        ids = ", ".join(served) or "(none)"
        print(f"error: no model selected and the server has no default - "
              f"pass one of: {ids}", file=sys.stderr)
        return 2
    if requested and requested not in served:
        ids = ", ".join(served) or "(none)"
        print(f"error: {requested!r} is not served - served ids: {ids} "
              "(add it to your config)", file=sys.stderr)
        return 2
    model_request = f"{model}@{args.profile}" if args.profile else model

    # --server: same plumbing, no assistant extras (config tools and the
    # memory store stay off even where the config enables them).
    plain = getattr(args, "server", False)

    from gmlx.config import AssistantCfg
    a = AssistantCfg()
    if not plain:
        try:
            if args.config:
                import gmlx.config as cfgmod
                a = cfgmod.load_config(args.config).assistant
            else:
                from gmlx.commands.launch import _discover_config
                cfg, _path = _discover_config()
                if cfg is not None:
                    a = cfg.assistant
        except Exception as e:                # noqa: BLE001 - degrade
            print(f"[chat] config: {e} - assistant runs tool-less",
                  file=sys.stderr)

    from gmlx.assistant.brain import AssistantBrain
    from gmlx.talk.client import stream_chat as _stream_chat
    from gmlx.assistant.mcp import connect_servers
    mcp_host, registry, warns = connect_servers(
        () if plain else a.mcp, call_timeout_s=a.tool_timeout_s)
    for w in warns:
        print(f"[chat] {w}", file=sys.stderr)

    memory = None
    if a.memory.enabled and not plain:        # the same store talk uses
        from gmlx.assistant.memory import MemoryStore, make_extractor
        extractor = (make_extractor(base_url, model_request, api_key=api_key)
                     if a.memory.extract else None)
        memory = MemoryStore(base_url=base_url, api_key=api_key,
                             path=a.memory.path, top_k=a.memory.top_k,
                             extract=extractor, ttl_days=a.memory.ttl_days,
                             max_items=a.memory.max_items,
                             warn=lambda msg: print(f"[chat] {msg}",
                                                    file=sys.stderr))

    # Usage chunks are gated on stream_options server-side; sampling knobs
    # join this dict per turn (see _sync_assistant_extra). Per-chunk stream
    # timings feed the live tok/s ticker, but only gmlx servers know the
    # field (strict OpenAI backends reject unknown body params), so it rides
    # only when the models probe saw gmlx entries.
    extra: dict = {"stream_options": {"include_usage": True}}
    if caps.get("gmlx"):
        extra["timings_per_token"] = True

    def seam(burl, *, model, messages, max_tokens, api_key=None, tools=None,
             timeout=600.0):
        return _stream_chat(burl, model=model, messages=messages,
                            max_tokens=max_tokens, api_key=api_key,
                            tools=tools, timeout=timeout, extra=dict(extra))

    brain = AssistantBrain(
        base_url=base_url, model=model_request, api_key=api_key,
        system=None, max_tokens=1024, tools=registry,
        max_tool_rounds=a.max_tool_rounds, tool_timeout_s=a.tool_timeout_s,
        memory=memory, stream=seam)
    brain.served_ids = list(served)       # /model <id> switch + completion

    def cleanup():
        brain.close()                         # closes the memory store
        if mcp_host is not None:
            mcp_host.close()

    atexit.register(cleanup)
    return brain, model_request, base_url, extra


def _knob_forwarded(state, key: str) -> bool:
    """Whether a sampling knob rides along to the server: the CLI set it, or
    a /command moved it off the session baseline. Everything else is left for
    the served profile to resolve."""
    baseline = state.assistant_baseline
    touched = state.assistant_touched
    if baseline is None or touched is None:
        return False
    return key in touched or state.sampling[key] != baseline[key]


def _knob_shown(state, key: str) -> bool:
    """Whether the toolbar can name a sampling value. A local session owns
    every knob; a server-mode session owns only the forwarded ones."""
    if state.assistant_brain is None:
        return True
    return _knob_forwarded(state, key)


def _sync_assistant_extra(state) -> None:
    """Refresh the forwarded sampling knobs from the live /command values:
    a knob rides along once the CLI set it or a /command moved it off the
    session baseline; everything else stays server-side."""
    extra = state.assistant_extra
    for key, payload in _ASSISTANT_SAMPLING.items():
        if _knob_forwarded(state, key):
            extra[payload] = state.sampling[key]
        else:
            extra.pop(payload, None)


def _assistant_reply(brain, user_text: str, state: ChatState) -> tuple[str, bool]:
    """One assistant turn through the standard reply pipeline: brain events
    adapt into ``_stream_reply`` chunks (say -> text; status -> a transient
    line cleared on the first spoken span; done -> the stat objects the
    renderer already understands). Esc-cancel closes the adapter, which
    closes the brain turn - partial text commits, tool rounds stay atomic."""
    from types import SimpleNamespace

    from gmlx.talk.client import TalkClientError

    status_shown = [False]
    t0 = time.monotonic()
    t_first: list[float | None] = [None]  # first generated-token event

    def _clear_status():
        if status_shown[0]:
            sys.stdout.write("\r\x1b[K")
            sys.stdout.flush()
            status_shown[0] = False

    def _mark_first():
        if t_first[0] is None:
            t_first[0] = time.monotonic()

    open_think = [False]

    def _think_close():
        if open_think[0]:
            open_think[0] = False
            return "</think>"
        return ""

    def chunks():
        try:
            for kind, payload in brain.turn(user_text):
                if kind == "say":
                    _mark_first()
                    _clear_status()
                    yield SimpleNamespace(text=_think_close() + payload)
                elif kind == "think":
                    # Chain-of-thought streams through the same reasoning
                    # renderer as a local turn (state.reasoning, Ctrl-O):
                    # re-wrap the spans in <think> markers so _stream_reply's
                    # ReasoningFilter styles them.
                    _mark_first()
                    _clear_status()
                    if not open_think[0]:
                        open_think[0] = True
                        payload = "<think>" + payload
                    yield SimpleNamespace(text=payload)
                elif kind == "status":
                    _mark_first()         # thinking/tool events ride on tokens
                    _clear_status()
                    sys.stdout.write(f"[assistant] {payload}...")
                    sys.stdout.flush()
                    status_shown[0] = True
                elif kind == "count":
                    # Exact cumulative output tokens for this request round
                    # (gmlx per-chunk stream timings) - feeds the tok/s ticker.
                    _mark_first()
                    yield SimpleNamespace(text="", generation_tokens=payload)
                elif kind == "done":
                    tail = _think_close()
                    if tail:
                        yield SimpleNamespace(text=tail)
                    u = payload or {}
                    n = int(u.get("completion_tokens") or 0)
                    end = time.monotonic()
                    # ttft covers everything before the first token reached
                    # this client: queue wait plus prefill.
                    ttft = (t_first[0] - t0) if t_first[0] is not None else 0.0
                    tm = u.get("timings") or {}
                    gen_tps = float(tm.get("predicted_per_second") or 0.0)
                    if not gen_tps:
                        # No server timings (foreign server): decode-only
                        # wall-clock rate, so the wait never dilutes it.
                        dec = end - t0 - ttft
                        gen_tps = (n / dec) if dec > 0 and n else 0.0
                    yield SimpleNamespace(
                        text="",
                        prompt_tokens=int(u.get("prompt_tokens") or 0),
                        prompt_tps=float(tm.get("prompt_per_second") or 0.0),
                        generation_tokens=n,
                        generation_tps=gen_tps,
                        ttft_s=ttft)
        except TalkClientError as e:
            _clear_status()
            print(f"\n[chat] server error: {e}", file=sys.stderr)
        finally:
            _clear_status()

    return _stream_reply(chunks(), state)


def _chat_memory_cmd(arg: str, state: ChatState) -> None:
    """/memory - list / forget ID / clear, against the assistant's store."""
    brain = state.assistant_brain
    mem = getattr(brain, "memory", None) if brain is not None else None
    if mem is None:
        print("[chat] no memory store (--assistant with assistant.memory "
              "enabled only)")
        return
    words = arg.split()
    if not words:
        total = mem.count()
        if total == 0:
            print("[chat] no memories stored")
            return
        rows = mem.list_all(limit=20)
        header = f"[chat] {total} memories"
        if total > len(rows):
            header += f" (newest {len(rows)} shown)"
        lines = [header]
        now = time.time()
        for r in rows:
            text = " ".join(str(r["text"]).split())
            if len(text) > 60:
                text = text[:57] + "..."
            age_s = now - r["created"]
            age = (f"{age_s / 86400:.0f}d" if age_s >= 86400
                   else f"{age_s / 3600:.0f}h" if age_s >= 3600
                   else f"{age_s / 60:.0f}m")
            lines.append(f"  #{r['id']:<5} {age:>4}  x{r['recalled']:<3} "
                         f"{text}")
        print("\n".join(lines))
    elif words[0] == "forget" and len(words) == 2:
        try:
            mem_id = int(words[1].lstrip("#"))
        except ValueError:
            print("[chat] usage: /memory forget ID")
            return
        print(f"[chat] forgot #{mem_id}" if mem.delete(mem_id)
              else f"[chat] no memory #{mem_id}")
    elif words[0] == "clear":
        if words[1:] == ["yes"]:
            print(f"[chat] cleared {mem.clear()} memories")
        else:
            print(f"[chat] this deletes {mem.count()} memories - confirm "
                  "with: /memory clear yes")
    else:
        print("[chat] usage: /memory | /memory forget ID | /memory clear")


def _session_restore_settings(state: ChatState, doc: dict, name: str) -> None:
    """Restore session identity + settings (system prompt, sampling knobs,
    reasoning/render/thinking-budget, theme) from a saved session doc."""
    state.session_name = name
    state.session_created = doc.get("created")
    if doc.get("system_prompt") is not None:
        state.system_prompt = doc["system_prompt"]
    for k, v in (doc.get("sampling") or {}).items():
        if k in state.sampling:
            state.sampling[k] = v
    for k in ("reasoning", "render", "thinking_budget"):
        if doc.get(k) is not None:
            setattr(state, k, doc[k])
    if doc.get("theme"):
        from .reasoning import want_color
        from .theme import resolve_theme

        try:
            state.theme = resolve_theme(
                doc["theme"],
                colorblind=bool(doc.get("colorblind")),
                color=want_color(),
            )
            state.colorblind = bool(doc.get("colorblind"))
        except ValueError:
            pass


def _session_parse_messages(doc: dict, system_prompt) -> tuple[list, list, int]:
    """Pair the saved messages into transcript entries. Returns (replay
    messages, transcript, generated-token total); saved turns carry no cache
    checkpoint, so they never rewind in place."""
    replay, transcript, entry, n_tok = [], [], None, 0
    if system_prompt:
        replay.append({"role": "system", "content": system_prompt})
    for m in doc.get("messages") or []:
        role = m.get("role")
        if role == "user":
            entry = {
                "user": dict(m),
                "assistant": None,
                "cache_before": None,  # unknown checkpoint: no rewind
                "first_turn_before": False,
                "vlm_lens": (0, 0, 0),
            }
            replay.append({"role": "user", "content": m.get("content", "")})
        elif role == "assistant" and entry is not None:
            entry["assistant"] = dict(m)
            n_tok += int((m.get("stats") or {}).get("gen_tokens", 0) or 0)
            transcript.append(entry)
            replay.append(
                {"role": "assistant", "content": m.get("content", "")}
            )
            entry = None
    return replay, transcript, n_tok


def _session_rebuild_vlm_history(
    transcript, state: ChatState, model_type: str,
    vlm_msgs: list, vlm_images: list, vlm_audios: list,
) -> None:
    """Rebuild the VLM conversation lists from a restored transcript, mutating
    ``vlm_msgs``/``vlm_images``/``vlm_audios`` in place. VLM turns re-prefill
    from ``vlm_msgs`` each turn (markers pinned per turn), so the replay path
    ``replay_messages`` uses does not apply; missing media files are warned
    about and skipped."""
    missing = []
    if state.system_prompt:
        vlm_msgs.append(
            {"role": "system", "content": state.system_prompt}
        )
    for e in transcript:
        u = e["user"]
        imgs = list(u.get("images") or [])
        auds = list(u.get("audios") or [])
        missing += [f for f in imgs + auds if not os.path.isfile(f)]
        vlm_msgs.append(
            _vlm_message(
                model_type, u.get("content", ""), "user",
                len(imgs), len(auds),
            )
        )
        vlm_images.extend(imgs)
        vlm_audios.extend(auds)
        if e["assistant"]:
            vlm_msgs.append(
                _vlm_message(
                    model_type, e["assistant"].get("content", ""),
                    "assistant",
                )
            )
    if missing:
        print(
            f"[chat] warning: {len(missing)} media file(s) from the "
            "saved session no longer exist: " + ", ".join(missing[:3])
        )


class _ChatBackend:
    """One chat mode's loaded model stack (assistant / VLM+MTP / VLM / MTP
    text / plain text) plus its deferred-load machinery. ``new_text_cache``
    builds the per-conversation KV cache (None on paths without a local
    one); ``join`` finishes a pending background load and runs the deferred
    model-dependent setup."""

    def __init__(self):
        # Any: each mode loads its own model, tokenizer and processor kinds.
        self.model: Any = None
        self.tok: Any = None
        self.config: Any = None
        self.processor: Any = None
        self.drafter: Any = None
        self.model_type = ""
        self.load_pending = False
        self.new_text_cache: Any = lambda: None
        self._join: Any = None       # set on the background text path

    def join(self) -> bool:
        """Join the background text load; returns True when it ran (the
        caller rebinds model state), False when nothing was pending.
        Raises the load error, or _ChatExit from the deferred setup."""
        if not self.load_pending:
            return False
        self.load_pending = False
        self._join()
        return True


def _require_chat_template(tok, *, verbatim_hint: bool = False) -> None:
    if tok.chat_template is not None:
        return
    extra = (", or --no-chat-template to send turns verbatim"
             if verbatim_hint else "")
    print(
        "error: this GGUF carries no chat template (base model?) - "
        f"pass one with --chat-template{extra}",
        file=sys.stderr,
    )
    raise _ChatExit(1)


def rope_override_from_args(args):
    from gmlx.commands.cli import rope_override_from_args as from_args

    return from_args(args)


def _place_vlm_text_tower(args, model, kv_kwargs) -> None:
    """The placement of ``gmlx run``: it streams the text tower, and the
    vision tower stays resident. A streamed tower takes the wider
    streamed prefill chunk."""
    import gmlx.load.loadlog as loadlog
    from gmlx.commands.cli import _apply_placement
    from gmlx.stream.expert_streaming import _resolve_prefill_step

    lm = getattr(model, "language_model", model)
    _apply_placement(args, lm)
    step, defaulted = _resolve_prefill_step(
        lm, kv_kwargs.get("prefill_step_size"))
    if defaulted:
        loadlog.info(
            f"[prefill] streaming model: chunk size defaults to {step} "
            "(--prefill-step-size overrides)"
        )
    if step is not None:
        kv_kwargs["prefill_step_size"] = step


def _backend_vlm_mtp(args, kv_kwargs) -> _ChatBackend:
    # VLM loaded on mlx-vlm classes + an assistant drafter: text-only turns
    # run through the MTP engine over a persistent text KV cache
    # (model.language_model), while image/audio turns use the plain VLM
    # stream.
    from gmlx.cache.kv_cache import make_prompt_cache as _mtp_make_cache
    import gmlx.load.loadlog as loadlog
    from gmlx.spec.mtp_load import load_vlm_mtp_model

    b = _ChatBackend()
    with loadlog.load_ui(args.verbose, args.gguf):
        b.model, b.drafter, b.config, b.tok, b.processor = load_vlm_mtp_model(
            args.gguf,
            args.mmproj,
            arch=args.arch,
            draft_gguf_path=args.draft_gguf,
            chat_template=args.chat_template,
            zero_copy=not args.no_zero_copy,
            rope_override=rope_override_from_args(args),
            verbose=args.verbose,
            wire=not getattr(args, "stream_experts", False),
        )
    _place_vlm_text_tower(args, b.model, kv_kwargs)
    b.model_type = _model_type(b.config)
    _require_chat_template(b.tok)
    b.new_text_cache = lambda: _mtp_make_cache(b.model.language_model)
    return b


def _backend_vlm(args, kv_kwargs) -> _ChatBackend:
    import gmlx.load.loadlog as loadlog
    from gmlx.load.vlm import load_vlm_model

    b = _ChatBackend()
    with loadlog.load_ui(args.verbose, args.gguf):
        b.model, b.config, b.processor, *_ = load_vlm_model(
            args.gguf,
            args.mmproj,
            hf_source=args.hf_source,
            arch=args.arch,
            zero_copy=not args.no_zero_copy,
            rope_override=rope_override_from_args(args),
            verbose=args.verbose,
        )
    _place_vlm_text_tower(args, b.model, kv_kwargs)
    b.model_type = _model_type(b.config)
    return b


def _backend_mtp_text(args, kv_kwargs) -> _ChatBackend:
    # MTP speculative decoding: the target loads on mlx-vlm classes alongside
    # a drafter (native-head for qwen3.5/3.6, or a --draft-gguf assistant).
    # Each reply runs through mlx-vlm's MTP engine; the cache is reused
    # across turns exactly like the plain text path.
    from gmlx.cache.kv_cache import make_prompt_cache as _mtp_make_cache
    import gmlx.load.loadlog as loadlog
    from gmlx.commands.cli import (_apply_placement, _check_cli_adapter,
                                   _cli_adapter_hook)
    from gmlx.spec.mtp_load import load_mtp_model

    scope = _check_cli_adapter(args)
    b = _ChatBackend()
    with loadlog.load_ui(args.verbose, args.gguf), scope:
        b.model, b.drafter, b.config, b.tok = load_mtp_model(
            args.gguf,
            arch=args.arch,
            draft_gguf_path=args.draft_gguf,
            chat_template=args.chat_template,
            zero_copy=not args.no_zero_copy,
            rope_override=rope_override_from_args(args),
            verbose=args.verbose,
            wire=not getattr(args, "stream_experts", False),
            before_wire=_cli_adapter_hook(args, fold=False),
        )
    # Streaming placement applies to the target trunk only (the drafter
    # stays resident); same composition as the run/bench entry points.
    _apply_placement(args, getattr(b.model, "language_model", b.model))
    _require_chat_template(b.tok)

    mtp_kvarn_cfg = None
    if kv_kwargs.get("kv_bits") is not None:
        from gmlx.cache.kv_policy import pick_scheme

        args.kv_quant_scheme = pick_scheme(
            getattr(args, "kv_quant_scheme", None), b.model,
            kv_bits=kv_kwargs["kv_bits"],
            kv_group_size=kv_kwargs.get("kv_group_size"),
            kv_tail_tokens=getattr(args, "kv_tail_tokens", None),
            mtp=True, drafter=b.drafter)
    if (getattr(args, "kv_quant_scheme", None) or "uniform") == "kvarn":
        from gmlx.gen.generation import setup_kvarn_mtp_cache

        tail = int(getattr(args, "kv_tail_tokens", 1024) or 0)
        block = args.draft_block_size or int(getattr(b.drafter.config, "block_size", 3))
        probe = setup_kvarn_mtp_cache(
            b.model,
            b.drafter,
            kv_kwargs.get("kv_bits"),
            tail,
            block,
            out=sys.stderr,
        )
        if probe is not None:
            mtp_kvarn_cfg = {
                "kv_bits": kv_kwargs.get("kv_bits"),
                "kv_tail_tokens": tail,
            }
        # kvarn owns the width request; a declined scheme means fp16, not
        # a silent fall-through to the pooled packing.
        kv_kwargs["kv_bits"] = None

    # The cache is built once per session, before a turn picks its engine,
    # so the decline decides here.
    mtp_kv_policy = None
    if kv_kwargs.get("kv_bits") is not None:
        from gmlx.cache.kv_policy import resolve_and_report
        from gmlx.spec.kv_quant import mtp_kv_decline
        from gmlx.spec.speculative import use_owned_engine

        lm = b.model.language_model
        # temp=0.0: the session cache must serve every turn, including a
        # greedy one that routes to the stock round.
        owned = (os.environ.get("GMLX_OWNED_ROUND") != "0"
                 or use_owned_engine(b.drafter, 0.0))
        decline = mtp_kv_decline(lm, owned_round=owned)
        probe = _mtp_make_cache(lm)
        policy = resolve_and_report(
            probe, kv_bits=kv_kwargs["kv_bits"],
            kv_group_size=kv_kwargs.get("kv_group_size", 64),
            mtp=True, can_quantize_kv=decline is None, no_kv_reason=decline)
        if policy.verdict != "dropped":
            mtp_kv_policy = policy
        kv_kwargs["kv_bits"] = None

    def _new_text_cache():
        # Single-stream MTP uses a plain target KV cache the native drafter
        # reads back - one cache, reused across turns (like the text path).
        # No later converter runs here, so convert now.
        c = _mtp_make_cache(b.model.language_model)
        if mtp_kv_policy is not None:
            from gmlx.cache.kv_policy import quantize_stack

            quantize_stack(c, mtp_kv_policy)
        if mtp_kvarn_cfg is not None:
            from gmlx.gen.generation import convert_kvarn_cache

            convert_kvarn_cache(b.model, c, **mtp_kvarn_cfg)
        return c

    b.new_text_cache = _new_text_cache
    return b


def _backend_plain_text(args, kv_kwargs) -> _ChatBackend:
    from gmlx.cache.kv_cache import make_prompt_cache
    import gmlx.load.loadlog as loadlog
    from gmlx.envflags import env_bool
    from gmlx.load.loader import load_model

    from gmlx.commands.cli import _check_cli_adapter

    scope = _check_cli_adapter(args)
    b = _ChatBackend()

    def _load_text_model():
        # Entered on the thread that loads (the background load's own).
        with scope:
            return load_model(
                args.gguf,
                arch=args.arch,
                hf_source=args.hf_source,
                chat_template=args.chat_template,
                no_remap=args.no_remap,
                zero_copy=not args.no_zero_copy,
                rope_override=rope_override_from_args(args),
                verbose=args.verbose,
            )

    kv_policy = None        # set at the load join (kv-bits policy arm)
    kvarn_cfg = None        # set at the load join (kvarn scheme accepted)

    def _new_text_cache():
        c = make_prompt_cache(b.model, args.max_kv_size)
        if kv_policy is not None:
            from gmlx.cache.kv_policy import arm_stack

            arm_stack(c, kv_policy)
        if kvarn_cfg is not None:
            from gmlx.gen.generation import convert_kvarn_cache

            convert_kvarn_cache(b.model, c, **kvarn_cfg)
        return c

    b.new_text_cache = _new_text_cache

    def _post_text_load():
        # Model-dependent setup, deferred to the load join on the
        # background path. Prints bare, so it must run on the main
        # thread with the tty free.
        nonlocal kv_policy, kvarn_cfg
        if not args.no_chat_template:
            _require_chat_template(b.tok, verbatim_hint=True)

        from gmlx.commands.cli import _apply_cli_adapter, _apply_placement

        _apply_cli_adapter(args, b.model, b.config, fold=False)
        _apply_placement(args, b.model)
        from gmlx.stream.expert_streaming import _resolve_prefill_step

        step, defaulted = _resolve_prefill_step(
            b.model, kv_kwargs.get("prefill_step_size")
        )
        if defaulted:
            import gmlx.load.loadlog as loadlog

            loadlog.info(
                f"[prefill] streaming model: chunk size defaults to {step} "
                "(--prefill-step-size overrides)"
            )
        if step is not None:
            kv_kwargs["prefill_step_size"] = step

        if kv_kwargs.get("kv_bits") is not None:
            from gmlx.cache.kv_policy import pick_scheme

            args.kv_quant_scheme = pick_scheme(
                getattr(args, "kv_quant_scheme", None), b.model,
                kv_bits=kv_kwargs["kv_bits"],
                kv_group_size=kv_kwargs.get("kv_group_size"),
                quantized_kv_start=kv_kwargs.get("quantized_kv_start"),
                kv_tail_tokens=getattr(args, "kv_tail_tokens", None),
                rotating_window=args.max_kv_size)
        if (getattr(args, "kv_quant_scheme", None) or "uniform") == "kvarn":
            from gmlx.cache.kvarn_cache import kvarn_rotating_window
            from gmlx.gen.generation import setup_kvarn_cache

            tail = int(getattr(args, "kv_tail_tokens", 1024) or 0)
            start = kv_kwargs.get("quantized_kv_start", 0)
            probe = setup_kvarn_cache(
                b.model,
                kv_kwargs.get("kv_bits"),
                tail,
                args.max_kv_size,
                out=sys.stderr,
                quantized_kv_start=start,
            )
            if probe is not None:
                kvarn_cfg = {
                    "kv_bits": kv_kwargs.get("kv_bits"),
                    "kv_tail_tokens": tail,
                    "rotating_window": kvarn_rotating_window(
                        b.model, args.max_kv_size
                    ),
                    "quantized_kv_start": start,
                }
            kv_kwargs["kv_bits"] = None

        # Per-stack policy on the constructed cache: held layers lose
        # to_quantized so the stock converter skips them (rotating
        # windows would crash it), pools pack at rest, the rest quantize
        # per the serve carve-out.
        if kv_kwargs.get("kv_bits") is not None:
            from gmlx.cache.kv_policy import attention_kv_decline, resolve_and_report

            probe = make_prompt_cache(b.model, args.max_kv_size)
            decline = attention_kv_decline(b.model)
            policy = resolve_and_report(
                probe, kv_bits=kv_kwargs["kv_bits"],
                kv_group_size=kv_kwargs.get("kv_group_size", 64),
                quantized_kv_start=kv_kwargs.get("quantized_kv_start", 0),
                scheme=getattr(args, "kv_quant_scheme", None),
                max_kv_size=args.max_kv_size,
                can_quantize_kv=decline is None, no_kv_reason=decline)
            if policy.verdict == "dropped":
                kv_kwargs["kv_bits"] = None
            else:
                kv_policy = policy

    # Load in the background while the user types their first message.
    # Interactive tty only: piped stdin already holds its input (and the
    # scripted/e2e output order stays deterministic); verbose keeps its
    # inline diagnostics. GMLX_CHAT_BG_LOAD=0 restores the
    # synchronous load.
    b.load_pending = (
        env_bool("GMLX_CHAT_BG_LOAD", True)
        and sys.stdin.isatty()
        and not args.verbose
    )
    if not b.load_pending:
        with loadlog.load_ui(args.verbose, args.gguf):
            b.model, b.config, b.tok = _load_text_model()
        _post_text_load()
        return b

    import threading

    load_box: list = []

    def _bg_load():
        cap_holder = []
        try:
            with loadlog.capture(args.gguf) as cap:
                cap_holder.append(cap)
                result = _load_text_model()
            load_box.append(("ok", cap, result))
        except BaseException as e:
            load_box.append(
                ("err", cap_holder[0] if cap_holder else None, e))

    load_thread = threading.Thread(
        target=_bg_load, name="gmlx-chat-load", daemon=True)
    load_thread.start()

    def _join():
        # Join with a spinner while the load is still running, then run the
        # deferred model-dependent setup.
        if load_thread.is_alive():
            if sys.stderr.isatty():
                from gmlx.spinner import Spinner

                with Spinner(f"loading {os.path.basename(args.gguf)}"):
                    load_thread.join()
            else:
                load_thread.join()
        status, cap, payload = load_box[0]
        stray = cap.stray if cap is not None else ""
        if stray:
            # Third-party writes the loadlog router held back during the load.
            sys.stderr.write(stray if stray.endswith("\n") else stray + "\n")
        if status == "err":
            # Same merged reason line + dedupe flag as the run path, so the
            # CLI backstop doesn't stack a second "error:" line.
            from gmlx.load.loadlog import report_failure

            report_failure(payload, cap.stage if cap is not None else None)
            raise payload
        b.model, b.config, b.tok = payload
        if cap.summary:
            print(cap.summary)
        _post_text_load()

    b._join = _join
    return b


def _load_chat_backend(args, kv_kwargs, *, speculative: bool,
                       vlm_mtp: bool) -> _ChatBackend:
    """Load the model stack for the chat mode the flags resolved to.
    Raises _ChatExit for user-facing load errors (missing chat template)."""
    if args.assistant:
        # Server-backed: no local model, tokenizer, or KV cache.
        b = _ChatBackend()
        b.config = {}
        return b
    from gmlx.commands.tool_preflight import args_kv_fp16, check_or_exit

    check_or_exit(args.gguf,
                  streaming=getattr(args, "stream_experts", False),
                  kv_fp16=args_kv_fp16(args))
    from gmlx.commands.cli import stream_placement
    from gmlx.memory.ceiling import apply_local_cache_limit

    apply_local_cache_limit(
        (args.gguf, args.mmproj, getattr(args, "draft_gguf", None)),
        verbose=getattr(args, "verbose", False),
        stream=stream_placement(args))
    if vlm_mtp:
        return _backend_vlm_mtp(args, kv_kwargs)
    if args.mmproj is not None:
        return _backend_vlm(args, kv_kwargs)
    if speculative:
        return _backend_mtp_text(args, kv_kwargs)
    return _backend_plain_text(args, kv_kwargs)


def cmd_chat(argv: list[str] | None = None, prog: str = "gmlx chat") -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    parser = _build_parser(prog)
    args = parser.parse_args(argv)
    if args.stochastic_mtp is not None:
        from gmlx.spec.speculative import set_stoch_accept

        set_stoch_accept(args.stochastic_mtp)
    brain = None                  # --assistant: server-backed turn engine
    model_request = None
    base_url = None
    assistant_extra = None
    if args.local and (args.assistant or args.server):
        parser.error("--local loads in-process and cannot combine with "
                     "--assistant/--server")
    if args.server and args.assistant:
        parser.error("--assistant and --server are mutually exclusive "
                     "(--server is the assistant path minus its extras)")
    target_flag = next((flag for attr, flag in _SERVER_TARGET_FLAGS
                        if getattr(args, attr, None) not in (None, False)),
                       None)
    if target_flag and not (args.assistant or args.server):
        if args.local:
            parser.error(f"{target_flag} targets a server and cannot combine "
                         f"with --local")
        args.server = True        # a server-targeting flag implies --server
    if _auto_server(args, parser):
        args.server = True
        args.no_start = True      # the probe saw it up; never start one
        # The server-mode banner below names the id and url; it carries the
        # --local hint too when the server was picked up automatically.
        args.auto_server = True
    if args.server:
        args.assistant = True     # same server path; extras off in setup
    if args.assistant:
        rc = _assistant_flag_gate(args, parser)
        if rc is not None:
            return rc
        if args.gguf:
            from gmlx.commands.cli import split_path_intent

            split_path_intent(args)      # id@profile -> id + --profile
        logit_bias = parse_logit_bias(args.logit_bias)
        setup = _setup_assistant(args)
        if isinstance(setup, int):
            return setup
        brain, model_request, base_url, assistant_extra = setup
        args.gguf = model_request        # session naming/matching key
        if args.seed is not None:
            assistant_extra["seed"] = args.seed
        # The server owns the template, so it maps these onto the model's
        # own switch spelling (see reasoning.map_thinking_controls).
        if args.thinking is not None:
            assistant_extra["thinking"] = args.thinking
        if args.reasoning_effort is not None:
            assistant_extra["reasoning_effort"] = args.reasoning_effort
        if args.stop:
            assistant_extra["stop"] = list(args.stop)
        if logit_bias:
            assistant_extra["logit_bias"] = logit_bias
        from gmlx.commands.cli import _explicit_dests
        from gmlx.gen.bias_rules import normalize_bias_rules
        from gmlx.gen.penalties import validate_dry_params
        from gmlx.gen.thinking_budget import validate_thinking_steering

        explicit_cli = _explicit_dests(parser, argv)
        bias_rules = normalize_bias_rules(args.bias_rules, args.text_bias)
        dry_mult, dry_base, dry_alen, dry_last_n, dry_breakers = validate_dry_params(
            dry_multiplier=args.dry_multiplier,
            dry_base=args.dry_base,
            dry_allowed_length=args.dry_allowed_length,
            dry_penalty_last_n=args.dry_penalty_last_n,
            dry_sequence_breakers=args.dry_sequence_breakers,
        )
        loop_damping, soft_budget = validate_thinking_steering(
            thinking_loop_damping=args.thinking_loop_damping,
            thinking_soft_budget=args.thinking_soft_budget,
        )
        if bias_rules:
            assistant_extra["bias_rules"] = [r.to_dict() for r in bias_rules]
            if args.bias_rules or args.text_bias:
                print(
                    "[chat] note: --bias-rule/--text-bias replaces the server "
                    "profile's bias_rules (it cannot clear a single rule on the server)",
                    file=sys.stderr,
                )
        if dry_mult > 0.0 or "dry_multiplier" in explicit_cli:
            assistant_extra["dry_multiplier"] = dry_mult
        if dry_mult > 0.0 or "dry_base" in explicit_cli:
            assistant_extra["dry_base"] = dry_base
        if dry_mult > 0.0 or "dry_allowed_length" in explicit_cli:
            assistant_extra["dry_allowed_length"] = dry_alen
        if dry_mult > 0.0 or "dry_penalty_last_n" in explicit_cli:
            assistant_extra["dry_penalty_last_n"] = dry_last_n
        if args.dry_sequence_breakers is not None or "dry_sequence_breakers" in explicit_cli:
            assistant_extra["dry_sequence_breakers"] = list(dry_breakers)
        if loop_damping > 0.0 or "thinking_loop_damping" in explicit_cli:
            assistant_extra["thinking_loop_damping"] = loop_damping
        if "thinking_soft_budget" in explicit_cli:
            assistant_extra["thinking_soft_budget"] = args.thinking_soft_budget
        elif soft_budget is not None:
            assistant_extra["thinking_soft_budget"] = soft_budget
        template_kwargs = {}
        # A 1- or 2-int list, which mlx-vlm's normalize_resize_shape takes.
        resize_shape: Any = None
        speculative = False
        vlm_mtp = False
    else:
        if not args.gguf:
            # Not parser.error: that leads with the full usage dump, which is
            # exactly the wall of text a first-run user shouldn't wade through.
            print(
                "error: chat needs a model - a GGUF file or a configured "
                "model id:\n"
                "  gmlx chat ~/models/model.gguf          a local GGUF\n"
                "  gmlx chat <id>                         from your config "
                "(gmlx list shows ids)\n"
                "  gmlx pull                              download one first\n"
                "  gmlx chat --assistant NAME             talk to a running "
                "server instead", file=sys.stderr)
            raise SystemExit(2)
        # By-name config fallback (same rules as `gmlx run`): a positional that isn't
        # an on-disk file is resolved against the server config by id/alias, applying that
        # model's path + sampling/template/load settings.
        from gmlx.commands.cli import (
            _decide_table_cap,
            _ensure_stream_cb_caps,
            apply_family_defaults,
            maybe_load_from_config,
            normalize_kv_scheme,
            preload_wire_check,
            split_path_intent,
        )

        split_path_intent(args)
        rc = maybe_load_from_config(args, parser, argv)
        if rc is not None:
            return rc
        # A model that hears audio through its own speech encoder loads it
        # up front: audio can be staged at any turn.
        from gmlx.commands.cli import pair_speech_encoder
        try:
            pair_speech_encoder(args, always=True)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        # Chat holds the conversation, so its KV room is the serve
        # context's, or the speech model's trained context. Decided
        # before that first fit, as run decides it.
        _decide_table_cap(args)
        preload_wire_check(args, depth=_speech_context(args))
        _ensure_stream_cb_caps(args)
        from gmlx.serve.cb_phase import install_cb_phase_steps

        # The command-buffer caps of run, so a model decodes at the same
        # speed in chat as in run and serve.
        install_cb_phase_steps()
        gguf = os.path.expanduser(args.gguf)
        if not os.path.exists(gguf):
            if args.gguf.startswith(("hf:", "http://", "https://")):
                hint = (
                    " (remote refs work with `gmlx validate` / "
                    "`gmlx pull`; chat needs a local file)"
                )
            else:
                hint = (
                    " (not a file, and no matching model id/alias in your config - "
                    "see `gmlx list` or your config's models:)"
                )
            print(f"error: no such file: {args.gguf}{hint}", file=sys.stderr)
            return 2
        args.gguf = gguf
        normalize_kv_scheme(args)
        rc = apply_family_defaults(args, parser, argv)
        if rc is not None:
            return rc
        # chat prints the family note up front: its load is backgrounded and
        # joined mid-REPL, so there is no clean post-load spot for it.
        from gmlx.commands.cli import print_family_note
        print_family_note(args)
        if args.typical_accept is not None:
            from gmlx.spec.speculative import set_typical_accept

            try:
                set_typical_accept(args.typical_accept)
            except ValueError as e:
                print(f"error: {e}", file=sys.stderr)
                return 2
        if args.adapter and args.mmproj:
            print(
                "error: --adapter (live GGUF LoRA) on a --mmproj base is not "
                "supported yet.",
                file=sys.stderr,
            )
            return 2
        if args.control_vector and args.mmproj:
            print(
                "error: --control-vector on a --mmproj base is not supported yet.",
                file=sys.stderr,
            )
            return 2
        for path in adapter_paths(args.adapter):
            if not os.path.exists(os.path.expanduser(path)):
                print(f"error: --adapter: no such file: {path}", file=sys.stderr)
                return 2
        twice = duplicate_adapter(args.adapter)
        if twice is not None:
            print(f"error: --adapter: {twice} is given twice", file=sys.stderr)
            return 2
        for path in cvec_paths(args.control_vector):
            if not os.path.exists(os.path.expanduser(path)):
                print(f"error: --control-vector: no such file: {path}",
                      file=sys.stderr)
                return 2
        twice_cv = duplicate_cvec(args.control_vector)
        if twice_cv is not None:
            print(f"error: --control-vector: {twice_cv} is given twice",
                  file=sys.stderr)
            return 2
        if args.control_vector_layer_range is not None:
            if not args.control_vector:
                print("error: --control-vector-layer-range requires "
                      "--control-vector", file=sys.stderr)
                return 2
            try:
                resolve_layer_range(args.control_vector_layer_range)
            except ValueError as e:
                print(f"error: {e}", file=sys.stderr)
                return 2
        if args.mmproj and (
            args.stream_cpu
            or args.moe_experts is not None
            or args.moe_expert_mass is not None
            or args.moe_expert_probe
            or args.moe_miss_shed is not None
            or args.moe_layer_shed is not None
        ):
            print(
                "error: --stream-cpu/--moe-experts/--moe-expert-mass/"
                "--moe-expert-probe/--moe-miss-shed/--moe-layer-shed are "
                "text-only; drop --mmproj or the offload flags "
                "(--stream-experts works with --mmproj).",
                file=sys.stderr,
            )
            return 2
        from gmlx.commands.cli import (
            _vlm_mtp_decision,
            mtp_dropped_chat_flags,
            resolve_speculative,
        )

        # Native-head GGUFs auto-enable MTP (a separate --draft-gguf forces it); KV
        # flags the chat MTP path can't honor are dropped with a warning (--no-mtp honors
        # them via plain decoding). --no-speculative/--no-mtp (or config
        # 'speculative: false') turns it off.
        speculative, mtp_note = resolve_speculative(args, args.gguf)
        if mtp_note:
            print(mtp_note)
        # VLM x MTP: a loaded VLM (--mmproj) still serves text-only turns through the MTP
        # path when a drafter is available -- a --draft-gguf assistant (gemma4) or a
        # native head in the LLM GGUF (qwen3.5/3.6). Image/audio turns (or a conversation
        # that already holds media) fall back to the plain VLM path. (resolve_speculative
        # treats --mmproj as a hard MTP blocker, so the VLM x MTP decision is its own.)
        vlm_mtp, off_note = (_vlm_mtp_decision(args) if args.mmproj
                             else (False, ""))
        if off_note:
            print(off_note)
        # --stream-experts is absent: streaming composes with MTP here the
        # same way as run/bench (placement after load_mtp_model).
        if speculative and not vlm_mtp and (
            args.mmproj or args.stream_cpu
            or args.moe_experts is not None or args.moe_expert_mass is not None
            or args.moe_expert_probe or args.moe_miss_shed is not None
            or args.moe_layer_shed is not None
        ):
            which = next(
                name
                for name, on in (
                    ("--mmproj", args.mmproj),
                    ("--stream-cpu", args.stream_cpu),
                    ("--moe-experts", args.moe_experts is not None),
                    ("--moe-expert-mass", args.moe_expert_mass is not None),
                    ("--moe-expert-probe", args.moe_expert_probe),
                    ("--moe-miss-shed", args.moe_miss_shed is not None),
                    ("--moe-layer-shed", args.moe_layer_shed is not None),
                )
                if on
            )
            hint = (
                " (add --draft-gguf for text-only MTP turns on this VLM)"
                if which == "--mmproj"
                else " (MTP supports plain text bases only)"
            )
            print(
                f"error: {which} on an MTP base is not supported{hint}.",
                file=sys.stderr,
            )
            return 2
        if speculative or vlm_mtp:
            dropped = mtp_dropped_chat_flags(args)
            if dropped:
                print(
                    f"warning: {', '.join(dropped)} not applied on the MTP path "
                    f"(set --no-mtp to apply via plain decoding)",
                    file=sys.stderr,
                )
        template_kwargs = fold_thinking_flag(
            args, parse_template_config(args.chat_template_config),
            prefill=True)
        logit_bias = parse_logit_bias(args.logit_bias)
        from gmlx.gen.bias_rules import normalize_bias_rules
        from gmlx.gen.penalties import validate_dry_params
        from gmlx.gen.thinking_budget import validate_thinking_steering

        bias_rules = normalize_bias_rules(args.bias_rules, args.text_bias)
        dry_mult, dry_base, dry_alen, dry_last_n, dry_breakers = validate_dry_params(
            dry_multiplier=args.dry_multiplier,
            dry_base=args.dry_base,
            dry_allowed_length=args.dry_allowed_length,
            dry_penalty_last_n=args.dry_penalty_last_n,
            dry_sequence_breakers=args.dry_sequence_breakers,
        )
        loop_damping, soft_budget = validate_thinking_steering(
            thinking_loop_damping=args.thinking_loop_damping,
            thinking_soft_budget=args.thinking_soft_budget,
        )
        if getattr(args, "control_vector_mode", None) is not None and not args.control_vector:
            print("error: --control-vector-mode requires --control-vector",
                  file=sys.stderr)
            return 2
        resize_shape = parse_resize_shape(args.resize_shape)

    state = _wire_input(no_history=args.no_history)
    state.vlm = args.mmproj is not None
    state.bias_rules = tuple(bias_rules)
    state.dry_mult = dry_mult
    state.dry_base = dry_base
    state.dry_alen = dry_alen
    state.dry_last_n = dry_last_n
    state.dry_breakers = tuple(dry_breakers)
    state.loop_damping = loop_damping
    state.soft_budget = soft_budget
    state.speak_refusal = _speak_refusal(args, vlm_mtp)
    if args.adapter:
        import gmlx.lora_rows as lora_rows

        # One slot per adapter; each turn publishes the strengths.
        lora_rows.configure("static", len(args.adapter))
        state.adapter_strengths = tuple(float(st) for _p, st in args.adapter)
        state.adapter_live = state.adapter_strengths
    if args.control_vector:
        state.cvec_strengths = tuple(float(st) for _p, st in args.control_vector)
        state.cvec_live = state.cvec_strengths
        per_modes = getattr(args, "_cvec_modes", None)
        if per_modes:
            state.cvec_modes = tuple(per_modes)
        else:
            m = getattr(args, "control_vector_mode", None) or "add"
            state.cvec_modes = (m,) * len(args.control_vector)
    from gmlx.commands.cli import is_speech_encoder
    if is_speech_encoder(args.mmproj):
        from gmlx.models.nemotron_h.transcription import transcription_instruction
        state.audio_instruction = transcription_instruction()
    state.asr = None if state.vlm else _chat_companion(args)
    state.asr_wanted = state.asr is not None or (
        not state.vlm and _pairs_with_companion(args))
    state.reasoning = args.reasoning
    state.template_kwargs = template_kwargs
    if brain is None:
        state.template_text = _template_text(args)
        state.thinking_prefill = getattr(args, "thinking_prefill", "")
    from .reasoning import want_color as _want_color
    from .render import resolve_render_mode
    from .theme import register_user_themes, resolve_theme

    # Config-defined themes + default (`themes:` / `theme:` in gmlx.yaml).
    # Best-effort: chat must start with or without a config, and a malformed
    # theme definition warns rather than blocking the session.
    cfg_theme = None
    import gmlx.config as cfgmod

    try:
        _theme_cfg, _ = cfgmod.load_cli_config(getattr(args, "config", None))
    except cfgmod.ConfigError:
        _theme_cfg = None
    if _theme_cfg is not None:
        for w in register_user_themes(_theme_cfg.themes):
            print(f"warning: {w}", file=sys.stderr)
        cfg_theme = _theme_cfg.theme

    _color = _want_color()
    try:
        state.theme = resolve_theme(
            args.theme or cfg_theme or "dark",
            colorblind=args.colorblind, color=_color
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    state.colorblind = args.colorblind
    render_mode, render_note = resolve_render_mode(
        args.render, tty=sys.stdout.isatty(), color=_color
    )
    state.render = render_mode
    if render_note:
        print(f"[chat] {render_note}")
    state.transcript = []
    state.session_stats = {
        "t0": time.monotonic(),
        "turns": 0,
        "prompt_tok": 0,
        "gen_tok": 0,
        "gen_time": 0.0,
        "accepted": 0,
        "drafted": 0,
        "rounds": 0,
    }
    from gmlx.commands.cli import _explicit_dests
    state.sampling_explicit = _explicit_dests(parser, argv) & {
        "temp", "top_p", "top_k", "min_p", "max_tokens", "repetition_penalty"}
    state.sampling = {
        "temp": args.temp,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_p": args.min_p,
        "max_tokens": args.max_tokens,
        "xtc_probability": args.xtc_probability,
        "xtc_threshold": args.xtc_threshold,
        "repetition_penalty": args.repetition_penalty,
        "repetition_context_size": args.repetition_context_size,
        "presence_penalty": args.presence_penalty,
        "frequency_penalty": args.frequency_penalty,
    }
    # KV-cache + prefill knobs shared by every turn (both backends).
    kv_kwargs = {
        "max_kv_size": args.max_kv_size,
        "kv_bits": args.kv_bits,
        "kv_group_size": args.kv_group_size,
        "quantized_kv_start": args.quantized_kv_start,
    }
    if args.prefill_step_size is not None:
        kv_kwargs["prefill_step_size"] = args.prefill_step_size
    if args.mmproj:
        from gmlx.commands.cli import vlm_declines_kvarn
        if vlm_declines_kvarn(args):
            kv_kwargs["kv_bits"] = None

    if brain is not None:
        state.assistant_brain = brain
        state.assistant_extra = assistant_extra
        state.served_ids = list(getattr(brain, "served_ids", None) or [])
        state.assistant_baseline = dict(state.sampling)
        state.assistant_touched = {
            k for k in _ASSISTANT_SAMPLING
            if getattr(args, k) != parser.get_default(k)
        }
    elif args.seed is not None:
        import mlx.core as mx

        mx.random.seed(args.seed)

    try:
        backend = _load_chat_backend(
            args, kv_kwargs, speculative=speculative, vlm_mtp=vlm_mtp)
    except _ChatExit as e:
        return e.code
    model, tok, config = backend.model, backend.tok, backend.config
    processor, drafter = backend.processor, backend.drafter
    model_type = backend.model_type
    if args.mmproj and kv_kwargs.get("kv_bits") is not None:
        # The attention decline reads the built model, so it runs here and
        # not with the kvarn decline above. The image turn reads this dict.
        from gmlx.commands.cli import vlm_kv_width
        kv_kwargs["kv_bits"] = vlm_kv_width(args, model)
    cache = None
    if not backend.load_pending:
        cache = backend.new_text_cache()

    def _cfg_get(key):
        for c in (config, (config.get("text_config") if isinstance(config, dict) else None)):
            if c is None:
                continue
            v = c.get(key) if isinstance(c, dict) else getattr(c, key, None)
            if v:
                return v
        return None

    state.system_prompt = getattr(args, "system_prompt", None)
    state.thinking_budget = getattr(args, "thinking_budget", None)
    state.thinking_off_budget = bool(getattr(args, "thinking_off_budget", False))
    state.thinking_start_token = getattr(args, "thinking_start_token", None)
    state.thinking_end_token = getattr(args, "thinking_end_token", None)
    if args.assistant:
        # The session key is the served id, not a file path.
        model_key = model_request or ""
        state.ctx_max = None
        state.model_name = model_request[:24]
        state.model_info = {"path": f"{model_request} (via {base_url})",
                            "model_type": "server" if args.server
                            else "assistant"}
    else:
        model_key = os.path.abspath(args.gguf)
        try:
            from gmlx.load.discovery import derive_id

            state.model_name = derive_id(os.path.basename(args.gguf))[0][:24]
        except Exception:
            state.model_name = os.path.basename(args.gguf)[:24]

    def _bind_model_state():
        # Config-dependent state - deferred to the load join on the
        # background text path (the assistant branch bound its own above).
        if args.assistant:
            return
        state.ctx_max = args.max_kv_size or _cfg_get(
            "max_position_embeddings")
        speech_ctx = _speech_context(args)
        if speech_ctx:
            state.ctx_max = min(state.ctx_max or speech_ctx, speech_ctx)
        state.model_info = _build_model_info(args, config, drafter, vlm_mtp)
        state.session_meta["arch"] = (
            state.model_info.get("arch") or args.arch)
        state.cvec_model = model
        if (state.cvec_live is not None or state.cvec_modes is not None) and model is not None:
            from gmlx.load.cvec_runtime import cvec_state

            st = cvec_state(model)
            if st is not None:
                if state.cvec_live is not None:
                    st.set_static_strengths(state.cvec_live)
                if state.cvec_modes is not None:
                    st.set_static_modes(state.cvec_modes)

    state.session_meta = {
        "path": model_key,
        "arch": (state.model_info or {}).get("arch") or args.arch,
        "mmproj": os.path.abspath(args.mmproj) if args.mmproj else None,
        "draft_gguf": os.path.abspath(args.draft_gguf) if args.draft_gguf else None,
    }
    state.session_name = None
    if not backend.load_pending:
        _bind_model_state()
    if not args.no_autosave:

        def _autosave():
            # A turn was recorded, undone, or retried: keep the file current.
            # Skip creating a file until there is something to save.
            if not state.transcript and not state.session_name:
                return
            from . import sessions

            if not state.session_name:
                state.session_name = sessions.default_session_name(args.gguf)
            try:
                sessions.save_session(_session_doc(state), state.session_name)
            except OSError:
                pass

        state.autosave = _autosave

    def _finish_load():
        # Join the background text load, then rebind the model-dependent
        # locals. No-op elsewhere.
        nonlocal model, config, tok, cache
        if not backend.join():
            return
        model, config, tok = backend.model, backend.config, backend.tok
        cache = backend.new_text_cache()
        _bind_model_state()

    from gmlx.commands.extras import install_hint
    editor = (
        "prompt_toolkit"
        if state.ptk_session is not None
        else f"readline ({install_hint('chat')} for menu completion "
             "+ suggestions)"
    )
    print(
        f"[chat] '/help' lists commands - '/exit' or Ctrl-D quits - "
        f"Esc cancels a reply - editor: {editor}"
    )
    if state.vlm:
        print(
            "[chat] multimodal: /image or /audio stage media - or just drag "
            "a file from Finder into the prompt"
        )
    if state.speak_refusal is None and state.assistant_brain is None:
        print("[chat] this model speaks: '/speak on' has it speak its replies")
    if drafter is not None:
        kind = _drafter_kind_label(drafter, args)
        if vlm_mtp and _speech_context(args):
            print(f"[chat] MTP speculative decoding on text and audio turns "
                  f"({kind} drafter)")
        elif vlm_mtp:
            print(
                f"[chat] MTP speculative decoding on text-only turns "
                f"({kind} drafter); image/audio turns use the VLM path"
            )
        else:
            print(f"[chat] MTP speculative decoding on ({kind} drafter)")
    if brain is not None:
        if args.server:
            hint = (" (--local loads in-process)"
                    if getattr(args, "auto_server", False) else "")
            print(f"[chat] server mode: {model_request} via {base_url}{hint}")
        else:
            tools = ", ".join(brain.tools.names()) or "(none)"
            mem = (f" - memory: {brain.memory.count()} items"
                   if brain.memory is not None else "")
            print(f"[chat] assistant mode: {model_request} via {base_url} - "
                  f"tools: {tools}{mem}")
    first_turn = True
    vlm_msgs: list = []  # rendered messages (media markers pinned per turn)
    vlm_images: list = []  # media paths, in marker order across all turns
    vlm_audios: list = []
    # The clips the drafted path prefilled into ``cache``: while it holds
    # every clip of the conversation, a turn with audio drafts too.
    cached_clips = 0
    # Full conversation token history for DRY across cached multi-turn paths.
    dry_history_ids: list[int] = []

    def _turn_dry_prompt(
        turn_ids: Any, starts_cache: bool
    ) -> tuple[list[int] | None, list[int]]:
        from collections.abc import Mapping

        if starts_cache:
            dry_history_ids.clear()
        if turn_ids is None or isinstance(
            turn_ids, (Mapping, str, bytes, bytearray)
        ):
            return None, []
        try:
            ids_list = []
            for t in turn_ids:
                if isinstance(t, (bool, float, str, bytes, bytearray)):
                    return None, []
                ids_list.append(int(t))
        except (TypeError, ValueError):
            return None, []
        if state.dry_mult <= 0.0:
            return None, ids_list
        return list(dry_history_ids) + ids_list, ids_list

    def _record_dry_turn(turn_ids_list: list[int], reply_text: str) -> None:
        # Always track turn tokens so enabling /dry mid-session (or toggling it
        # off and back on) never drops earlier turns or splices across gaps.
        if not turn_ids_list:
            return
        dry_history_ids.extend(turn_ids_list)
        if reply_text:
            try:
                dry_history_ids.extend(
                    tok.encode(reply_text, add_special_tokens=False)
                )
            except Exception as e:  # noqa: BLE001 - best-effort DRY history
                import logging

                logging.getLogger(__name__).debug("DRY history encode failed: %s", e)

    def _reset_conversation():
        nonlocal cache, first_turn, cached_clips
        cached_clips = 0
        dry_history_ids.clear()
        if state.vlm:
            vlm_msgs.clear()
            vlm_images.clear()
            vlm_audios.clear()
            if vlm_mtp:
                cache = backend.new_text_cache()  # drop the text-turn KV history too
        else:
            cache = backend.new_text_cache()
        if brain is not None:
            brain.reset()
        first_turn = True
        state.transcript = []
        state.ctx_used = None
        state.session_name = None
        state.session_created = None
        state.take("replay_messages")  # stale pre-reset history

    def _pop_last_turn(verb: str):
        """Rewind one exchange (KV rewind + VLM history + ledger); the /retry
        and /undo backend. Trims the cache to the turn checkpoint when every
        layer supports it; otherwise (recurrent-state hybrids, a wrapped
        rotating cache, turns restored from a saved session) rebuilds - fresh
        cache, and the remaining history re-prefills with the next message via
        the same deferred-replay path --resume uses. Returns the popped ledger
        entry, or None with a notice."""
        nonlocal cache, first_turn, cached_clips
        transcript = state.transcript
        if not transcript:
            print(f"[chat] nothing to {verb}")
            return None
        entry = transcript[-1]
        rebuilt = False
        cp = entry.get("cache_before")
        held = _cache_tokens(cache)
        if cache is not None and (cp is None or held > cp):
            lm = getattr(model, "language_model", model)
            if cp is None or not _trim_to(cache, cp, lm=lm):
                cache = backend.new_text_cache()
                rebuilt = True
        m, i, a = entry.get("vlm_lens", (0, 0, 0))
        del vlm_msgs[m:], vlm_images[i:], vlm_audios[a:]
        # A rebuilt cache replays text only: its clips are gone.
        cached_clips = 0 if rebuilt else min(cached_clips, a)
        if brain is not None:
            # Truncate to the turn's brain checkpoint: an assistant turn can
            # append several messages (tool rounds), not just user+reply.
            bb = entry.get("brain_before")
            if bb is not None:
                del brain.messages[bb:]
            else:                        # restored session: rebuild history
                brain.messages = [
                    m2 for e in transcript[:-1] for m2 in (
                        {"role": "user", "content": e["user"].get("content", "")},
                        {"role": "assistant",
                         "content": e["assistant"].get("content", "")})]
        first_turn = entry.get("first_turn_before", first_turn)
        transcript.pop()
        state.ctx_used = (cp or None) if not rebuilt else None
        if rebuilt or not transcript:
            dry_history_ids.clear()
        elif held and not _cache_tokens(cache):
            dry_history_ids.clear()
        else:
            dhb = entry.get("dry_history_before")
            if dhb is not None:
                del dry_history_ids[dhb:]
        if rebuilt:
            # The fresh cache invalidates every recorded checkpoint; later
            # rewinds rebuild again rather than mis-trimming.
            for e in transcript:
                e["cache_before"] = None
            state.take("replay_messages")  # stale pre-pop history
            if transcript:
                if not state.vlm or vlm_mtp:
                    state.replay_messages = _conversation(state)
                first_turn = False
                print(
                    "[chat] this model's cache can't rewind in place - rebuilt; "
                    "the earlier history re-prefills with your next message"
                )
            else:
                first_turn = True
        elif transcript and held and not _cache_tokens(cache):
            # The popped turn prefilled the deferred replay (--resume, an
            # earlier rebuild), so the trim emptied the cache under the
            # history that remains: replay it with the next message.
            state.take("replay_messages")
            if not state.vlm or vlm_mtp:
                state.replay_messages = _conversation(state)
            first_turn = False
        hook = state.autosave
        if hook is not None:
            hook()
        return entry

    def _apply_session(doc: dict, name: str) -> None:
        """Restore settings + transcript from a saved session. The KV replay is
        deferred: the full history is prepended to the next turn's messages and
        prefills through the existing chunked path in one go."""
        nonlocal first_turn
        _reset_conversation()
        _session_restore_settings(state, doc, name)
        replay, transcript, n_tok = _session_parse_messages(
            doc, state.system_prompt)
        state.transcript = transcript
        if state.vlm:
            _session_rebuild_vlm_history(
                transcript, state, model_type,
                vlm_msgs, vlm_images, vlm_audios,
            )
        if brain is not None:
            # The brain holds the history itself; nothing prefills locally.
            brain.messages = [m for e in transcript for m in (
                {"role": "user", "content": e["user"].get("content", "")},
                {"role": "assistant",
                 "content": e["assistant"].get("content", "")})]
        if transcript:
            first_turn = False
            if (not state.vlm or vlm_mtp) and brain is None:
                state.replay_messages = replay
        n = len(transcript)
        print(
            f"[chat] resumed '{name}': {n} turn{'s' if n != 1 else ''}"
            + (f", {_fmt_k(n_tok)} gen tok" if n_tok else "")
            + (" - the history prefills with your next message"
               if brain is None else "")
        )

    if args.resume is not None:
        try:
            _finish_load()
        except _ChatExit as e:
            return e.code
        from . import sessions

        ref = args.resume or sessions.latest_for_model(model_key)
        if not ref:
            print("[chat] no saved session for this model - starting fresh")
        else:
            try:
                doc, spath = sessions.load_session(ref)
            except (OSError, ValueError) as e:
                print(f"error: --resume: {e}", file=sys.stderr)
                return 2
            mp = (doc.get("model") or {}).get("path")
            if mp and mp != model_key:
                print(
                    f"error: --resume: that session was recorded with {mp}",
                    file=sys.stderr,
                )
                return 2
            _apply_session(doc, spath.stem)

    from gmlx.commands.cli import _DIFFUSION_MAX_TOKENS, _UNCAPPED_MAX_TOKENS
    from gmlx.gen.thinking_budget import install_finish_thinking_key

    install_finish_thinking_key()  # ^T closes an open thinking block

    while True:
        parts = []
        if state.staged:
            parts.append(f"+{len(state.staged)}")
        if state.staged_images:
            parts.append(f"+{len(state.staged_images)}img")
        if state.staged_audio:
            parts.append(f"+{len(state.staged_audio)}aud")
        prompt_str = f"({' '.join(parts)}) >> " if parts else ">> "
        pending = state.take("pending_send")
        if pending is not None:
            line = pending
        else:
            try:
                line = _read_input(state, prompt_str)
            except EOFError:
                print()  # Ctrl-D: exit
                return 0
        word = line.strip()
        if word:
            # Before the /command branch: a file dragged from Finder pastes
            # as an absolute path, which also starts with "/".
            dropped = _detect_dropped_media(line)
            if dropped is not None:
                _stage_media(state, *dropped)
                continue
        if word.startswith("/"):
            verb = _handle_slash(line, state)
            if verb == "exit":
                return 0
            if verb is not None:
                # Every non-exit verb rebuilds or trims the KV cache, so it
                # needs the model; plain state commands (None verb) run
                # without joining the background load.
                try:
                    _finish_load()
                except _ChatExit as e:
                    return e.code
            if verb == "reset":
                _reset_conversation()
            elif verb == "undo":
                if _pop_last_turn("undo") is not None:
                    print("[chat] last exchange removed")
            elif verb == "retry":
                if (
                    state.staged
                    or state.staged_images
                    or state.staged_audio
                ):
                    print(
                        "[chat] staged items pending - send them or /drop "
                        "first, then /retry"
                    )
                else:
                    entry = _pop_last_turn("retry")
                    if entry is not None:
                        u = entry["user"]
                        if u.get("images"):
                            state.staged_images = list(u["images"])
                        if u.get("audios"):
                            state.staged_audio = list(u["audios"])
                        state.pending_send = u["content"]
                        print("[chat] regenerating...")
            elif isinstance(verb, tuple) and verb[0] == "load-session":
                from . import sessions

                try:
                    doc, spath = sessions.load_session(verb[1])
                except (OSError, ValueError) as e:
                    print(f"[chat] /load-session: {e}")
                else:
                    mp = (doc.get("model") or {}).get("path")
                    if mp and mp != model_key:
                        print(
                            f"[chat] that session was recorded with {mp} - "
                            "start gmlx chat on that file to resume it"
                        )
                    else:
                        _apply_session(doc, spath.stem)
            continue
        if not word and not (
            state.staged
            or state.staged_images
            or state.staged_audio
        ):
            continue

        try:
            _finish_load()          # taking a turn: join the background load
        except _ChatExit as e:
            return e.code
        _begin_turn(
            state,
            cache=cache,
            first_turn=first_turn,
            vlm_lens=(len(vlm_msgs), len(vlm_images), len(vlm_audios)),
        )
        if state.turn_checkpoint is not None:
            state.turn_checkpoint["dry_history_before"] = len(dry_history_ids)
        s = state.sampling
        rep = s["repetition_penalty"]
        # 0 = uncapped ("until the model stops"): the local generation loops
        # still need a finite bound - same sentinel resolution as `gmlx run`.
        eff_max = s["max_tokens"] or _UNCAPPED_MAX_TOKENS

        if brain is not None:
            # Server-backed assistant turn: the brain owns history and the
            # tool loop; /system and the sampling /commands apply per turn.
            state.turn_checkpoint["brain_before"] = len(brain.messages)
            brain.system = state.system_prompt
            # Uncapped omits max_tokens from the request (None) rather than
            # sending the sentinel: an explicit 1<<25 trips the server's
            # MAX_KV_SIZE context-budget check; omitted, the server default
            # (MLX_VLM_MAX_TOKENS) applies.
            brain.max_tokens = s["max_tokens"] or None
            _sync_assistant_extra(state)
            user_text = _compose_user_content(state, line)
            reply, canceled = _assistant_reply(brain, user_text, state)
            first_turn = False
            _end_turn(state, reply, canceled)
            continue

        if state.vlm:
            staged_imgs = state.staged_images
            staged_auds = state.staged_audio
            speech_ctx = _speech_context(args) or 0
            if (
                vlm_mtp
                and not vlm_images
                and not staged_imgs
                and (
                    (not vlm_audios and not staged_auds)
                    or (speech_ctx and cached_clips == len(vlm_audios))
                )
            ):
                # A turn while the cache holds the whole conversation: run the
                # MTP engine over the persistent cache (the incremental templating
                # + cache append of the plain MTP path). A speech model's clips
                # enter it as prompt rows. Also record the turn in vlm_msgs so a
                # later turn can re-prefill the full history on the VLM path; once
                # it does, the session stays there.
                from gmlx.gen.generation import stream_generate_speculative

                auds = []
                if staged_auds:
                    try:
                        held, auds = _speech_clips(
                            processor, vlm_audios, state.take_list("staged_audio"))
                    except (OSError, ValueError, RuntimeError) as e:
                        state.turn_checkpoint = None
                        print(f"[chat] message not sent: {e}")
                        continue
                    vlm_audios[:] = held
                transcribe = (bool(auds) and not line.strip()
                              and bool(state.audio_instruction))
                turn_kwargs, turn_sampling = template_kwargs, dict(s, max_tokens=eff_max)
                turn_prefill = None
                if transcribe:
                    line = state.audio_instruction
                    turn_kwargs = {**template_kwargs, "enable_thinking": False}
                    turn_prefill = ""
                    turn_sampling.update(
                        _transcription_sampling(state.sampling_explicit))
                messages = list(state.take("replay_messages") or [])
                starts_cache = first_turn or bool(messages)
                turn_msgs = []
                if first_turn and state.system_prompt:
                    sys_msg = {"role": "system", "content": state.system_prompt}
                    messages.append(sys_msg)
                    turn_msgs.append(sys_msg)  # same shape the VLM branch records
                user_text = _compose_user_content(state, line)
                user_msg = _vlm_message(model_type, user_text, "user", 0, len(auds))
                turn_msgs.append(user_msg)
                marked = (user_msg.get("content") if isinstance(user_msg, dict)
                          else None)
                messages.append({"role": "user", "content": (
                    marked if auds and isinstance(marked, str) else user_text)})
                prompt_text = _render_turn(
                    tok, state, messages, starts_cache, turn_kwargs, turn_prefill)
                rows = None
                if auds:
                    from gmlx.commands.cli import speech_prompt

                    prompt, rows = speech_prompt(model, processor, prompt_text, auds)
                    used = _cache_tokens(cache) + len(prompt)
                    if used >= speech_ctx:
                        state.turn_checkpoint = None
                        print(f"[chat] message not sent: the conversation would "
                              f"be {used:,} tokens, and the model's context is "
                              f"{speech_ctx:,}. /reset starts a new conversation")
                        continue
                    if transcribe and "max_tokens" not in state.sampling_explicit:
                        from gmlx.models.nemotron_h.transcription import (
                            output_budget,
                        )

                        rate = processor.feature_extractor.sampling_rate
                        turn_sampling["max_tokens"] = output_budget(
                            sum(len(c) for c in auds) / rate, used, speech_ctx)
                    turn_sampling["max_tokens"] = min(
                        turn_sampling["max_tokens"], speech_ctx - used)
                else:
                    prompt = _encode_turn(tok, prompt_text, starts_cache)
                vlm_msgs.extend(turn_msgs)
                vlm_audios.extend(auds)
                cached_clips += len(auds)
                first_turn = False
                vlm_mtp_dry_ids, vlm_mtp_turn_ids = _turn_dry_prompt(
                    prompt, starts_cache
                )
                reply, _canceled = _stream_reply(
                    stream_generate_speculative(
                        model,
                        drafter,
                        tok,
                        prompt,
                        prompt_cache=cache,
                        max_tokens=turn_sampling["max_tokens"],
                        temp=turn_sampling["temp"],
                        top_p=turn_sampling["top_p"],
                        top_k=turn_sampling["top_k"],
                        min_p=turn_sampling["min_p"],
                        repetition_penalty=turn_sampling["repetition_penalty"],
                        repetition_context_size=s["repetition_context_size"],
                        presence_penalty=s["presence_penalty"],
                        frequency_penalty=s["frequency_penalty"],
                        logit_bias=logit_bias,
                        bias_rules=state.bias_rules or None,
                        dry_multiplier=state.dry_mult,
                        dry_base=state.dry_base,
                        dry_allowed_length=state.dry_alen,
                        dry_penalty_last_n=state.dry_last_n,
                        dry_sequence_breakers=state.dry_breakers or None,
                        thinking_loop_damping=state.loop_damping,
                        thinking_soft_budget=state.soft_budget,
                        draft_block_size=args.draft_block_size,
                        thinking_budget=state.thinking_budget,
                        thinking_start_token=state.thinking_start_token,
                        thinking_end_token=state.thinking_end_token,
                        start_in_thinking=_prompt_opens_thinking_cfg(
                            state, prompt_text, tokenizer=tok),
                        prompt_rows=rows,
                        prefill_step_size=args.prefill_step_size,
                        dry_prompt_ids=vlm_mtp_dry_ids,
                    ),
                    state,
                    stops=args.stop,
                    start_in_thinking=_opens_thinking(prompt_text),
                    start_in_header=_opens_header(prompt_text),
                    drafter=drafter,
                )
                _record_dry_turn(vlm_mtp_turn_ids, reply)
                if reply:
                    vlm_msgs.append(_vlm_message(model_type, reply, "assistant"))
                _end_turn(state, reply, _canceled, cache=cache)
                continue
            from gmlx._vendor.mlx_vlm.generate import stream_generate as vlm_stream
            from gmlx._vendor.mlx_vlm.prompt_utils import get_chat_template

            imgs = state.take_list("staged_images")
            auds = state.take_list("staged_audio")
            speech_ctx = _speech_context(args)
            if speech_ctx:
                try:
                    if imgs:
                        raise ValueError("this model takes no images")
                    held, auds = _speech_clips(processor, vlm_audios, auds)
                except (OSError, ValueError, RuntimeError) as e:
                    state.turn_checkpoint = None
                    print(f"[chat] message not sent: {e}")
                    continue
                vlm_audios[:] = held
            transcribe = (bool(auds) and not line.strip()
                          and bool(state.audio_instruction))
            turn_kwargs, turn_prefill = template_kwargs, state.thinking_prefill
            turn_sampling = dict(s, max_tokens=eff_max)
            if transcribe:
                line = state.audio_instruction
                turn_kwargs = {**template_kwargs, "enable_thinking": False}
                turn_prefill = ""
                turn_sampling.update(
                    _transcription_sampling(state.sampling_explicit))
            turn_msgs = []
            if first_turn and state.system_prompt:
                turn_msgs.append(
                    {"role": "system", "content": state.system_prompt})
            turn_msgs.append(
                _vlm_message(
                    model_type,
                    _compose_user_content(state, line),
                    "user",
                    len(imgs),
                    len(auds),
                )
            )
            from .reasoning import with_thinking_prefill

            history = vlm_msgs + turn_msgs
            speaking = bool(state.speak_play or state.speak_dir)
            if speaking:
                from gmlx.models.lfm3 import speak

                from . import chat_speech

                history = chat_speech.messages(
                    history, speak.INTERLEAVED_SYSTEM)
            prompt = with_thinking_prefill(get_chat_template(
                processor, history, add_generation_prompt=True,
                **turn_kwargs
            ), turn_prefill)
            if speech_ctx:
                used = _speech_prompt_tokens(
                    processor, str(prompt), vlm_audios + auds)
                if used >= speech_ctx:
                    state.turn_checkpoint = None
                    print(f"[chat] message not sent: the conversation would "
                          f"be {used:,} tokens, and the model's context is "
                          f"{speech_ctx:,}. /reset starts a new conversation")
                    continue
                if transcribe and "max_tokens" not in state.sampling_explicit:
                    from gmlx.models.nemotron_h.transcription import (
                        output_budget,
                    )

                    rate = processor.feature_extractor.sampling_rate
                    seconds = sum(len(c) for c in auds) / rate
                    turn_sampling["max_tokens"] = output_budget(
                        seconds, used, speech_ctx)
                turn_sampling["max_tokens"] = min(
                    turn_sampling["max_tokens"], speech_ctx - used)
            vlm_msgs.extend(turn_msgs)
            vlm_images.extend(imgs)
            vlm_audios.extend(auds)
            first_turn = False
            if speaking:
                reply, _canceled = _spoken_reply(
                    state, model, processor, prompt, vlm_images, vlm_audios,
                    turn_sampling, logit_bias, resize_shape, kv_kwargs,
                    args.stop)
                if reply:
                    vlm_msgs.append(_vlm_message(model_type, reply, "assistant"))
                _end_turn(state, reply, _canceled)
                continue
            # No cross-turn KV cache on the VLM path yet: each turn
            # re-prefills the whole conversation (and re-encodes media).
            # mlx-vlm's own criteria enforces thinking_budget here; the
            # budget-less interruptible processor rides along only so ^T can
            # close a thinking block (mlx-vlm's generate_step applies extra
            # logits_processors with the same (tokens, logits) contract).
            from gmlx.gen.generation import build_steering_processors
            from gmlx.gen.thinking_budget import (
                clear_finish_key_target,
                make_thinking_budget_processor,
                prompt_opens_thinking,
                set_finish_key_target,
                think_tokenizer_for,
                vlm_budget_kwargs,
            )

            vtok = think_tokenizer_for(processor)
            vlm_prompt_ids = None
            if isinstance(prompt, str) and vtok is not None:
                from gmlx.gen.generation import encode_prompt

                try:
                    vlm_prompt_ids = encode_prompt(vtok, prompt)
                except Exception:  # noqa: BLE001 - best-effort prompt encoding
                    vlm_prompt_ids = None
            vlm_start_in = isinstance(prompt, str) and prompt_opens_thinking(
                prompt, state.thinking_start_token,
                state.thinking_end_token, tokenizer=vtok)
            vlm_procs = build_steering_processors(
                vtok,
                bias_rules=state.bias_rules or None,
                dry_multiplier=state.dry_mult,
                dry_base=state.dry_base,
                dry_allowed_length=state.dry_alen,
                dry_penalty_last_n=state.dry_last_n,
                dry_sequence_breakers=state.dry_breakers or None,
                thinking_loop_damping=state.loop_damping,
                thinking_soft_budget=state.soft_budget,
                thinking_budget=state.thinking_budget,
                start_in_thinking=vlm_start_in,
                thinking_start_token=state.thinking_start_token,
                thinking_end_token=state.thinking_end_token,
                prompt=prompt if isinstance(prompt, str) else None,
                prompt_ids=vlm_prompt_ids,
            )
            tbp = make_thinking_budget_processor(
                vtok,
                None,
                start_in_thinking=vlm_start_in,
                interruptible=True,
                start_token=state.thinking_start_token,
                end_token=state.thinking_end_token,
                prompt=prompt if isinstance(prompt, str) else None,
            )
            if tbp is not None:
                vlm_procs.append(tbp)
            set_finish_key_target(tbp)
            try:
                reply, _canceled = _stream_reply(
                    vlm_stream(
                        model,
                        processor,
                        prompt,
                        image=list(vlm_images) or None,
                        audio=list(vlm_audios) or None,
                        max_tokens=turn_sampling["max_tokens"],
                        temperature=turn_sampling["temp"],
                        top_p=turn_sampling["top_p"],
                        top_k=turn_sampling["top_k"],
                        min_p=turn_sampling["min_p"],
                        repetition_penalty=(
                            None if turn_sampling["repetition_penalty"]
                            in (0.0, 1.0) else turn_sampling["repetition_penalty"]),
                        repetition_context_size=s["repetition_context_size"],
                        presence_penalty=s["presence_penalty"] or None,
                        frequency_penalty=s["frequency_penalty"] or None,
                        logit_bias=logit_bias,
                        # mlx-vlm types it as a pair but also takes one int.
                        resize_shape=cast(Any, resize_shape),
                        thinking_budget=state.thinking_budget,
                        **vlm_budget_kwargs(
                            state.thinking_budget,
                            state.thinking_start_token,
                            state.thinking_end_token, processor,
                            prompt if isinstance(prompt, str) else None),
                        logits_processors=vlm_procs or None,
                        **kv_kwargs,
                    ),
                    state,
                    stops=args.stop,
                    start_in_thinking=_opens_thinking(prompt),
                    start_in_header=_opens_header(prompt),
                )
            finally:
                clear_finish_key_target()
            if reply:
                vlm_msgs.append(_vlm_message(model_type, reply, "assistant"))
            _end_turn(state, reply, _canceled)
            continue

        if drafter is not None:
            # MTP speculative decoding over the persistent cache (the same per-turn
            # templating + cache append as the plain text path below), with the
            # same sampler settings, penalties and logit bias.
            # ^T finish-thinking does work: the owned rounds inject the forced
            # close directly (see stream_generate_speculative).
            from gmlx.gen.generation import stream_generate_speculative

            messages = list(state.take("replay_messages") or [])
            starts_cache = first_turn or bool(messages)
            if first_turn and state.system_prompt:
                messages.append({"role": "system", "content": state.system_prompt})
            messages.append(
                {"role": "user", "content": _compose_user_content(state, line)}
            )
            prompt_text = _render_turn(
                tok, state, messages, starts_cache, template_kwargs)
            prompt = _encode_turn(tok, prompt_text, starts_cache)
            first_turn = False
            mtp_dry_ids, mtp_turn_ids = _turn_dry_prompt(prompt, starts_cache)
            reply, canceled = _stream_reply(
                stream_generate_speculative(
                    model,
                    drafter,
                    tok,
                    prompt,
                    prompt_cache=cache,
                    max_tokens=eff_max,
                    temp=s["temp"],
                    top_p=s["top_p"],
                    top_k=s["top_k"],
                    min_p=s["min_p"],
                    xtc_probability=s["xtc_probability"],
                    xtc_threshold=s["xtc_threshold"],
                    repetition_penalty=rep,
                    repetition_context_size=s["repetition_context_size"],
                    presence_penalty=s["presence_penalty"],
                    frequency_penalty=s["frequency_penalty"],
                    logit_bias=logit_bias,
                    bias_rules=state.bias_rules or None,
                    dry_multiplier=state.dry_mult,
                    dry_base=state.dry_base,
                    dry_allowed_length=state.dry_alen,
                    dry_penalty_last_n=state.dry_last_n,
                    dry_sequence_breakers=state.dry_breakers or None,
                    thinking_loop_damping=state.loop_damping,
                    thinking_soft_budget=state.soft_budget,
                    draft_block_size=args.draft_block_size,
                    thinking_budget=state.thinking_budget,
                    thinking_start_token=state.thinking_start_token,
                    thinking_end_token=state.thinking_end_token,
                    start_in_thinking=_prompt_opens_thinking_cfg(
                        state, prompt_text, tokenizer=tok),
                    prefill_step_size=args.prefill_step_size,
                    dry_prompt_ids=mtp_dry_ids,
                ),
                state,
                stops=args.stop,
                start_in_thinking=_opens_thinking(prompt_text),
                start_in_header=_opens_header(prompt_text),
                drafter=drafter,
            )
            _record_dry_turn(mtp_turn_ids, reply)
            _end_turn(state, reply, canceled, cache=cache)
            continue

        from gmlx.gen.diffusion import is_diffusion_model

        if is_diffusion_model(model):
            # Non-autoregressive: denoise a canvas via mlx-vlm. No cross-turn KV
            # cache, and the AR sampler/stop controls don't apply.
            from gmlx.gen.diffusion import stream as diffusion_stream

            messages = list(state.take("replay_messages") or [])
            starts_cache = first_turn or bool(messages)
            if first_turn and state.system_prompt:
                messages.append({"role": "system", "content": state.system_prompt})
            messages.append(
                {"role": "user", "content": _compose_user_content(state, line)}
            )
            prompt_text = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                **template_kwargs,
            )
            prompt = _encode_turn(tok, prompt_text, starts_cache)
            first_turn = False
            reply, canceled = _stream_reply(
                # Bounded canvas fallback shared with `gmlx run` - the
                # denoising canvas is allocated at max_tokens, so "until the
                # model stops" has no meaning here.
                diffusion_stream(model, tok, prompt,
                                 max_tokens=s["max_tokens"]
                                 or _DIFFUSION_MAX_TOKENS),
                state,
                stops=args.stop,
                start_in_thinking=_opens_thinking(prompt_text),
                start_in_header=_opens_header(prompt_text),
            )
            _end_turn(state, reply, canceled)
            continue

        from gmlx._vendor.mlx_lm.generate import stream_generate
        from gmlx._vendor.mlx_lm.sample_utils import make_logits_processors, make_sampler

        messages = list(state.take("replay_messages") or [])
        starts_cache = first_turn or bool(messages)
        if first_turn and state.system_prompt:
            messages.append({"role": "system", "content": state.system_prompt})
        messages.append({"role": "user", "content": _compose_user_content(state, line)})
        audio = (_audio_turn(state, tok, messages, template_kwargs, starts_cache)
                 if state.asr and not args.no_chat_template else None)
        if audio is not None:
            prompt, prompt_text = audio
        elif args.no_chat_template:
            # Base / non-instruct model: no template, just the raw turn(s).
            prompt = "\n".join(
                m["content"] for m in messages if isinstance(m.get("content"), str)
            )
            prompt_text = prompt
        else:
            # Render once, encode the render (``_encode_turn``); the string is
            # reused for thinking-budget seeding + reasoning detection.
            prompt_text = _render_turn(
                tok, state, messages, starts_cache, template_kwargs)
            prompt = _encode_turn(tok, prompt_text, starts_cache)

        xtc_kwargs = {}
        if s["xtc_probability"] > 0:
            xtc_kwargs = {
                "xtc_probability": s["xtc_probability"],
                "xtc_threshold": s["xtc_threshold"],
                "xtc_special_tokens": tok.encode("\n") + list(tok.eos_token_ids),
            }
        sampler = make_sampler(
            temp=s["temp"],
            top_p=s["top_p"],
            top_k=s["top_k"],
            min_p=s["min_p"],
            **xtc_kwargs,
        )
        from gmlx.load.tokenizer import merge_suppressed_tokens
        logit_bias = merge_suppressed_tokens(logit_bias, tok)
        logits_processors = make_logits_processors(
            logit_bias=logit_bias,
            repetition_penalty=None if rep in (0.0, 1.0) else rep,
            repetition_context_size=s["repetition_context_size"],
            presence_penalty=s["presence_penalty"] or None,
            frequency_penalty=s["frequency_penalty"] or None,
        )
        # Symbolic bias rules, DRY repetition penalty, and thinking-loop
        # damping / soft budget run ahead of the hard thinking-budget cap.
        from gmlx.gen.generation import build_steering_processors
        from gmlx.gen.thinking_budget import (
            clear_finish_key_target,
            make_thinking_budget_processor,
            prompt_opens_thinking,
            set_finish_key_target,
        )

        _chat_start_in = prompt_opens_thinking(
            prompt_text, state.thinking_start_token, state.thinking_end_token,
            tokenizer=tok,
        )
        _chat_prompt_ids = prompt
        if isinstance(prompt, str):
            from gmlx.gen.generation import encode_prompt

            try:
                _chat_prompt_ids = encode_prompt(tok, prompt)
            except Exception:  # noqa: BLE001 - best-effort prompt encoding
                _chat_prompt_ids = None
        _chat_dry_ids, _chat_turn_ids = _turn_dry_prompt(
            _chat_prompt_ids, starts_cache
        )
        steering_procs = build_steering_processors(
            tok,
            bias_rules=state.bias_rules or None,
            dry_multiplier=state.dry_mult,
            dry_base=state.dry_base,
            dry_allowed_length=state.dry_alen,
            dry_penalty_last_n=state.dry_last_n,
            dry_sequence_breakers=state.dry_breakers or None,
            thinking_loop_damping=state.loop_damping,
            thinking_soft_budget=state.soft_budget,
            thinking_budget=state.thinking_budget,
            start_in_thinking=_chat_start_in,
            thinking_start_token=state.thinking_start_token,
            thinking_end_token=state.thinking_end_token,
            prompt=prompt_text,
            prompt_ids=_chat_prompt_ids,
            dry_prompt_ids=_chat_dry_ids,
        )
        if steering_procs:
            logits_processors = list(logits_processors) + steering_procs

        tbp = make_thinking_budget_processor(
            tok,
            state.thinking_budget,
            start_in_thinking=_chat_start_in,
            interruptible=True,
            start_token=state.thinking_start_token,
            end_token=state.thinking_end_token,
            prompt=prompt_text,
        )
        if tbp is not None:
            logits_processors = list(logits_processors) + [tbp]
        first_turn = False  # the system prompt is in the cache either way
        set_finish_key_target(tbp)
        try:
            reply, canceled = _stream_reply(
                stream_generate(
                    model,
                    tok,
                    prompt,
                    max_tokens=eff_max,
                    sampler=sampler,
                    logits_processors=logits_processors,
                    prompt_cache=cache,
                    **kv_kwargs,
                ),
                state,
                stops=args.stop,
                start_in_thinking=_opens_thinking(prompt_text),
                start_in_header=_opens_header(prompt_text),
            )
        finally:
            clear_finish_key_target()
        _record_dry_turn(_chat_turn_ids, reply)
        _end_turn(state, reply, canceled, cache=cache)
