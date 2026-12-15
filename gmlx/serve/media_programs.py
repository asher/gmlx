"""The ffmpeg and ffprobe that the server runs to decode and encode audio.

mlx-audio and mlx-whisper run the ffmpeg that they find on PATH. The
server's PATH can hold a folder that a container client changes, such as a
project's .venv/bin. So the server finds both programs through
:mod:`gmlx.serve.programs`, which skips such folders and refuses a program
that leads into one.

A small audio file can decode to hours of samples, so the decoders read
ffmpeg's output in parts and stop ffmpeg at
:data:`~gmlx.serve.patches.media_gate.AUDIO_MAX_SAMPLES` samples.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading

from . import programs
from .programs import ProgramMissing, ProgramRefused

__all__ = ["ProgramMissing", "ProgramRefused", "decode", "decode_mono", "find", "log_programs",
           "private_file", "problem", "program"]

# The next step when the server cannot run ffmpeg or ffprobe. Homebrew's
# ffmpeg formula installs both.
_STEP = ("Install it with `brew install ffmpeg`, or start the server from a shell whose PATH "
         "holds your ffmpeg.")
# The refused program comes first in the search, so an install elsewhere does
# not help until that file is gone.
_REFUSED_STEP = "Remove that file, so that the server looks for another ffmpeg."


def _step(lookup: programs.Lookup) -> str:
    return _REFUSED_STEP if lookup.refusal is not None else _STEP


def find(name: str) -> str | None:
    """The path of program ``name`` that the server runs, or None."""
    lookup = programs.look_up(name)
    return lookup.path if lookup.refusal is None else None


def problem(name: str) -> str | None:
    """Why the server cannot run program ``name``, with the next step, or
    None when it can."""
    lookup = programs.look_up(name)
    return programs.problem(lookup, _step(lookup))


def program(name: str) -> str:
    """The path of program ``name``. Raises :class:`ProgramMissing` or
    :class:`ProgramRefused` when the server cannot run it. The server log
    names the program, and each PATH entry that the search skips."""
    lookup = programs.look_up(name)
    step = _step(lookup)
    programs.log(lookup, step)
    return programs.checked(lookup, step).path or ""


def log_programs(cfg) -> None:
    """Write to the server log which ffmpeg and ffprobe the server runs.
    The line of a missing program gives the install step only when ``cfg``
    serves transcription or speech. Otherwise the first request that needs
    the program writes the step."""
    advise = bool(getattr(cfg, "stt", None) or getattr(cfg, "tts", None))
    for name in ("ffmpeg", "ffprobe"):
        lookup = programs.look_up(name)
        programs.log(lookup, _step(lookup) if advise else "")


@contextlib.contextmanager
def private_file(data: bytes | bytearray, suffix: str):
    """Write ``data`` to a file in a new private folder and yield its path.
    The folder is removed afterwards."""
    folder = tempfile.mkdtemp(prefix="gmlx-media-")        # mode 0700
    try:
        path = os.path.join(folder, f"media{suffix}")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        yield path
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _run(argv: list[str], data: bytes | None) -> subprocess.CompletedProcess[bytes]:
    if data is None:
        return subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True)
    return subprocess.run(argv, input=data, capture_output=True)


# The most of a decoder's error output that the server keeps.
_STDERR_KEEP = 64 << 10


def _run_reading(argv: list[str], data: bytes | None, read) -> tuple[int, bool, bytes]:
    """Run ``argv`` with ``data`` on its input while ``read(fd)`` reads its
    output. ``read`` returns True to stop the program, when the output
    passes what the caller takes. Gives the exit code, whether it was
    stopped, and the start of the error output."""
    proc = subprocess.Popen(
        argv, stdin=subprocess.DEVNULL if data is None else subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    errors = bytearray()

    def feed() -> None:
        try:
            proc.stdin.write(data)
        except OSError:            # the decoder stopped reading, or was stopped
            pass
        finally:
            with contextlib.suppress(OSError):
                proc.stdin.close()

    def drain() -> None:
        while chunk := os.read(proc.stderr.fileno(), _STDERR_KEEP):
            errors.extend(chunk[:max(0, _STDERR_KEEP - len(errors))])

    helpers = [threading.Thread(target=drain, daemon=True)]
    if data is not None:
        helpers.append(threading.Thread(target=feed, daemon=True))
    for t in helpers:
        t.start()
    over = False
    try:
        over = read(proc.stdout.fileno())
    except BaseException:
        proc.kill()
        raise
    finally:
        if over:
            proc.kill()
        proc.wait()
        for t in helpers:
            t.join()
        proc.stdout.close()
        proc.stderr.close()
    return proc.returncode, over, bytes(errors)


def _run_bounded(argv: list[str], data: bytes | None, limit: int,
                 keep: bool = False) -> tuple[int, bytearray, bytes] | None:
    """Run ``argv`` with ``data`` on its input, and give its exit code, its
    output and the start of its error output. When the output passes
    ``limit`` bytes, the program is stopped and the result is None, so a
    small input that decodes to a large output never fills the memory.
    With ``keep``, the result is then the first ``limit`` bytes, as from a
    program that stopped there."""
    out = bytearray()

    def read(fd: int) -> bool:
        while chunk := os.read(fd, 1 << 20):
            out.extend(chunk)
            if len(out) > limit:
                return True
        return False

    code, over, errors = _run_reading(argv, data, read)
    if over:
        if keep:
            return 0, out[:limit], errors
        return None
    return code, out, errors


def _run_into(argv: list[str], buffer) -> tuple[int, int, bytes] | None:
    """Run ``argv`` with no input and read its output into ``buffer``, such
    as a numpy array's memory, with no copy. Gives the exit code, the bytes
    written and the start of the error output. When the output passes the
    buffer, the program is stopped and the result is None."""
    view = memoryview(buffer).cast("B")
    filled = 0

    def read(fd: int) -> bool:
        nonlocal filled
        while filled < len(view):
            # macOS refuses a read of 2 GiB or more.
            n = os.readv(fd, [view[filled:filled + (1 << 30)]])
            if n == 0:
                return False
            filled += n
        return bool(os.read(fd, 1))

    code, over, errors = _run_reading(argv, None, read)
    return None if over else (code, filled, errors)


def _limit_seconds(rate: int, channels: int) -> str:
    """ffmpeg's ``-t`` for a decode at ``rate`` Hz with ``channels``
    channels: one second past the limit, so that ffmpeg ends a long clip by
    itself and the output still shows that the clip passed the limit."""
    from .patches import media_gate as mg

    return str(math.ceil(mg.AUDIO_MAX_SAMPLES / (rate * channels)) + 1)


# The refusal for audio in which no track decodes to a sample.
_NO_SAMPLES = ("{field} decodes to no audio samples. Check that the clip plays, and send "
               "it again.")


def decode(source, field: str = "audio", sample_rate: int | None = None,
           nchannels: int | None = None, max_seconds: float | None = None,
           duration: float | None = None) -> tuple:
    """Decode audio bytes or an audio file to 16-bit samples at
    ``sample_rate`` with ``nchannels`` channels, each the decoded track's
    own when not given, and give the samples, the rate and the channel
    count. It takes the place of mlx-audio's ``_decode_ffmpeg``. The audio
    tracks are tried in order, and the first that gives samples is the one
    decoded. Audio in which no track gives a sample is refused. Bytes
    decode from a private file: ffmpeg cannot seek in a pipe, and from one,
    a container whose index follows the audio, such as an M4A with its moov
    box last, gives no samples.

    Audio over :data:`~.patches.media_gate.AUDIO_MAX_SAMPLES` samples at
    the output rate and channel count, or at a sample rate over
    :data:`~.patches.media_gate.AUDIO_MAX_RATE`, is refused, and the decode
    stops at that count. With ``max_seconds``, the decode stops after that
    many seconds instead, and no clip is refused for its length. With
    ``duration``, it gives the first ``round(duration * rate)`` frames, as
    mlx-audio's ``duration`` does, and the fewer of the two cuts with
    both."""
    if isinstance(source, (bytes, bytearray)):
        # Errors name the audio by its field, not by the private file.
        with private_file(source, ".audio") as path:
            return _decode(path, field, field, sample_rate, nchannels, max_seconds,
                           duration)
    return _decode(str(source), str(source), field, sample_rate, nchannels, max_seconds,
                   duration)


def _streams(stdout: bytes):
    """The "streams" entry of an ffprobe JSON body, or None when the body
    is no object, as a list or a string is. ValueError when it is not
    JSON."""
    body = json.loads(stdout.decode(errors="replace") or "{}")
    return body.get("streams") if isinstance(body, dict) else None


def _tracks(ffprobe: str, path: str, streams: list):
    """The audio tracks of ``streams`` to decode in turn, with their index.
    Past the first, only those in which ffprobe counts packets: a track
    with none gives no samples, and a file can hold up to ffprobe's stream
    limit of them. When ffprobe cannot count, every track."""
    yield 0, streams[0]
    if len(streams) < 2:
        return
    probe = _run([ffprobe, "-v", "quiet", "-print_format", "json", "-count_packets",
                  "-show_entries", "stream=index,nb_read_packets", "-select_streams", "a",
                  "-i", path], None)
    counted = None
    if probe.returncode == 0:
        try:
            counted = _streams(probe.stdout)
        except ValueError:
            counted = None
    if not isinstance(counted, list) or len(counted) != len(streams):
        counted = None
    for track in range(1, len(streams)):
        if counted is not None:
            # The JSON leaves out a count of none.
            try:
                if int(counted[track].get("nb_read_packets", 0)) <= 0:
                    continue
            except (TypeError, ValueError, AttributeError):
                pass
        yield track, streams[track]


def _decode(path: str, shown: str, field: str, sample_rate: int | None,
            nchannels: int | None, max_seconds: float | None,
            duration: float | None) -> tuple:
    """:func:`decode` of the file at ``path``, which errors name ``shown``."""
    import numpy as np

    from .patches import media_gate as mg

    def said(errors: bytes) -> str:
        return errors.decode(errors="replace").replace(path, shown)

    ffmpeg, ffprobe = program("ffmpeg"), program("ffprobe")
    probe = _run([ffprobe, "-v", "quiet", "-print_format", "json", "-show_streams",
                  "-select_streams", "a", "-i", path], None)
    if probe.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {said(probe.stderr)}")
    streams = _streams(probe.stdout)
    if not isinstance(streams, list) or not streams:
        raise RuntimeError("No audio streams found in file")
    failed, empty = None, False
    for track, stream in _tracks(ffprobe, path, streams):
        try:
            rate = int(stream.get("sample_rate", 44100))
            channels = int(stream.get("channels", 2))
        except (TypeError, ValueError):
            continue
        # A track the probe reads no rate or channels in, as one of a codec
        # ffmpeg lacks, gives no samples.
        if rate <= 0 or channels <= 0:
            continue
        if rate > mg.AUDIO_MAX_RATE:
            raise mg.audio_rate_refusal(field, rate)
        rate, channels = sample_rate or rate, nchannels or channels
        if rate > mg.AUDIO_MAX_RATE:
            raise mg.audio_rate_refusal(field, rate)
        # The duration in the header refuses a long clip before the decode.
        # It can be wrong, so the decode stops at the limit too.
        try:
            seconds = float(stream.get("duration", "nan"))
        except (TypeError, ValueError):
            seconds = math.nan
        frames, filters = None, []
        if max_seconds is not None and math.ceil(max_seconds * rate) * channels \
                <= mg.AUDIO_MAX_SAMPLES:
            frames = math.ceil(max_seconds * rate)
            limit_t = str(max_seconds)
        if duration is not None:
            cut = round(duration * rate)
            if cut * channels <= mg.AUDIO_MAX_SAMPLES and (frames is None or cut < frames):
                frames = cut
                # One frame more, so that ffmpeg's rounding cannot leave the
                # result short. -t cuts by timestamp, and a file's timestamps
                # can jump: asetpts numbers them by sample, so the cut lands
                # on the frame count.
                limit_t = f"{(cut + 1) / rate:.6f}"
                filters = ["-af", "asetpts=N/SR/TB"]
        if frames is None:
            if seconds * rate * channels > mg.AUDIO_MAX_SAMPLES:
                raise mg.audio_too_long(field, rate, channels)
            limit_t, limit = _limit_seconds(rate, channels), 2 * mg.AUDIO_MAX_SAMPLES
        elif frames == 0:
            return np.empty(0, dtype=np.int16), rate, channels
        else:
            limit = 2 * frames * channels
        # The track whose rate and channels the probe read.
        out = _run_bounded([ffmpeg, "-v", "error", "-i", path, "-map", f"0:a:{track}",
                            *filters, "-t", limit_t, "-f", "s16le", "-acodec", "pcm_s16le",
                            "-ar", str(rate), "-ac", str(channels), "pipe:1"],
                           None, limit, keep=frames is not None)
        if out is None:
            raise mg.audio_too_long(field, rate, channels)
        code, pcm, errors = out
        if pcm:
            if code != 0:
                raise RuntimeError(f"ffmpeg decoding failed: {said(errors)}")
            samples = np.frombuffer(pcm, dtype=np.int16)
            if frames is not None:
                samples = samples[:frames * channels]
            return samples, rate, channels
        if code != 0:
            failed = errors if failed is None else failed
        else:
            empty = True
    # No track gave samples. When each failed, the first says why.
    if failed is not None and not empty:
        raise RuntimeError(f"ffmpeg decoding failed: {said(failed)}")
    # ffmpeg can end with status 0 and no samples, as for a track that holds
    # none.
    refusal = _NO_SAMPLES.format(field=field)
    if failed is not None:
        refusal += f" ffmpeg said: {said(failed).strip()}"
    raise mg.MediaRefused(refusal)


def decode_mono(path: str, rate: int, field: str = "audio"):
    """Decode an audio file to mono float32 samples at ``rate``, as
    mlx-whisper's ``load_audio`` does. Audio over
    :data:`~.patches.media_gate.AUDIO_MAX_SAMPLES` samples is refused, and
    the decode stops at that count."""
    import numpy as np

    from .patches import media_gate as mg

    out = _run_bounded([program("ffmpeg"), "-v", "error", "-nostdin", "-threads", "0",
                        "-i", path, "-t", _limit_seconds(rate, 1), "-f", "s16le",
                        "-ac", "1", "-acodec", "pcm_s16le", "-ar", str(rate), "-"],
                       None, 2 * mg.AUDIO_MAX_SAMPLES)
    if out is None:
        raise mg.audio_too_long(field, rate, 1, "Split the recording, and send each "
                                                "part in its own request.")
    code, pcm, errors = out
    if code != 0:
        raise RuntimeError(f"ffmpeg cannot decode the audio: "
                           f"{errors.decode(errors='replace')}")
    return np.frombuffer(pcm, np.int16).astype(np.float32) / 32768.0
