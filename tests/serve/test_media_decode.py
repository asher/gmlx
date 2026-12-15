"""gmlx/serve/media_decode.py and the media limits of one request: a small
file that decodes to a large image, hours of audio or many video frames is
refused before the large allocation, on every route that decodes media."""

from __future__ import annotations

import base64
import importlib
import io
import json
import os
import struct
import subprocess
import sys
import threading
import tracemalloc
import wave
import zlib

import numpy as np
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from gmlx.container import settings
from gmlx.serve import media_decode as md
from gmlx.serve import media_programs, media_sinks, stt
from gmlx.serve.patches import media_gate as mg
from gmlx.serve.patches.media_gate import MediaRefused

_UTILS = importlib.import_module("gmlx._vendor.mlx_vlm.utils")
_AUDIO_IO = importlib.import_module("mlx_audio.audio_io")


# Crafted media

def _crc8(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return crc


def _crc16(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x8005) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


def _utf8_number(n: int) -> bytes:
    if n < 0x80:
        return bytes([n])
    if n < 0x800:
        return bytes([0xC0 | n >> 6, 0x80 | n & 0x3F])
    return bytes([0xE0 | n >> 12, 0x80 | n >> 6 & 0x3F, 0x80 | n & 0x3F])


def flac_silence(frames: int, rate: int = 8000, channels: int = 1,
                 declare_length: bool = True) -> bytes:
    """A FLAC file of ``frames`` blocks of 65,535 silent samples per
    channel, each block about 14 bytes: 1 KiB decodes to about 10 MiB."""
    block = 65535
    total = frames * block if declare_length else 0
    bits = (rate << 44) | ((channels - 1) << 41) | (15 << 36) | total
    info = (struct.pack(">HH", block, block) + b"\0" * 6 + bits.to_bytes(8, "big")
            + b"\0" * 16)
    out = bytearray(b"fLaC" + bytes([0x80, 0, 0, 34]) + info)
    for n in range(frames):
        head = (bytes([0xFF, 0xF8, 0x70, (channels - 1) << 4]) + _utf8_number(n)
                + struct.pack(">H", block - 1))
        head += bytes([_crc8(head)])
        frame = head + b"\0\0\0" * channels          # one constant subframe each
        out += frame + struct.pack(">H", _crc16(frame))
    return bytes(out)


def wav(samples: np.ndarray, rate: int, channels: int = 1) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.astype("<i2").tobytes())
    return out.getvalue()


def png_one_color(width: int, height: int) -> bytes:
    """A grayscale PNG of one color, built row by row, so the test never
    holds the decoded image."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data)))
    z = zlib.compressobj(9)
    row = b"\0" * (width + 1)
    idat = b"".join(z.compress(row) for _ in range(height)) + z.flush()
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


def _uri(data: bytes, kind: str = "image/png") -> str:
    return f"data:{kind};base64," + base64.b64encode(data).decode()


@pytest.fixture
def installed(monkeypatch):
    """The media checks over the real decoders."""
    monkeypatch.setattr(mg, "_allow_urls", False)
    media_sinks.install()
    yield
    media_sinks.uninstall()


# Audio

_ONE_BLOCK = flac_silence(1)


def _warm_audio_reader() -> None:
    """Read a one block clip, so that a traced read after it holds the
    decode alone. The first read imports miniaudio, and the interpreter's
    interned-string table can grow by megabytes during that import,
    depending on how many strings the process interned before it."""
    samples, _ = _AUDIO_IO.read(io.BytesIO(_ONE_BLOCK))
    assert len(samples) == 65535


def _refused_read_peak(data: bytes) -> tuple[MediaRefused, int]:
    """The refusal of ``data`` and the traced peak of its read, which
    imports nothing."""
    loaded = set(sys.modules)
    tracemalloc.start()
    try:
        with pytest.raises(MediaRefused) as err:
            _AUDIO_IO.read(io.BytesIO(data))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert set(sys.modules) - loaded == set()
    return err.value, peak


@pytest.mark.parametrize("declare_length", [True, False])
def test_flac_silence_is_refused_before_a_large_decode(installed, monkeypatch,
                                                       declare_length):
    monkeypatch.setattr(mg, "AUDIO_MAX_SAMPLES", 1 << 20)
    # 100 blocks: 1.3 KiB that decodes to 6.5 million samples.
    data = flac_silence(100, declare_length=declare_length)
    assert len(data) < 2048
    _warm_audio_reader()
    err, peak = _refused_read_peak(data)
    assert str(err) == (
        "audio decodes to more than 1,048,576 samples, the limit for one audio clip, "
        "which is 2 minutes at 8,000 Hz with 1 channel. Send a shorter clip, or split "
        "the recording.")
    # The decode stopped near the limit: 2 MiB of samples, not 13 MiB.
    assert peak < 6 << 20


# A child with the interned-string table on the verge of growing at the
# first audio read. "learn" interns new strings until the table grows by
# more than the bound and prints the count; a count N interns N - 128 of
# them, then traces the warm-up and the refused read.
_VERGE = r"""
import importlib.util, json, sys, tracemalloc

spec = importlib.util.spec_from_file_location("media_decode_tests", sys.argv[1])
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)
t.mg._allow_urls = False
t.media_sinks.install()
t.mg.AUDIO_MAX_SAMPLES = 1 << 20
data = t.flac_silence(100)
assert "miniaudio" not in sys.modules, "the first audio read no longer imports miniaudio"
keep = []


def pad(n):
    tracemalloc.start()
    last, grew = tracemalloc.get_traced_memory()[0], None
    for i in range(n):
        keep.append(sys.intern(f"_media_pad_{i}"))
        now = tracemalloc.get_traced_memory()[0]
        if now - last > 6 << 20:
            grew = i
            break
        last = now
    tracemalloc.stop()
    return grew


if sys.argv[2] == "learn":
    print(json.dumps({"grew": pad(1 << 20)}))
else:
    grew = pad(int(sys.argv[2]) - 128)
    tracemalloc.start()
    t._warm_audio_reader()
    warm = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    err, peak = t._refused_read_peak(data)
    print(json.dumps({"grew": grew, "warm": warm, "peak": peak}))
"""


def test_the_refused_read_leaves_the_interned_table_growth_to_the_warm_up():
    """The flac silence test traced 8 MB against its 6 MiB bound in some
    collections: the interned-string table grew by 7.7 MB while the first
    audio read imported miniaudio. A child puts the table on the verge of
    that growth at the first read. The warm-up takes the growth, and the
    refused read stays under the bound."""
    def child(arg):
        r = subprocess.run([sys.executable, "-c", _VERGE, __file__, arg],
                           capture_output=True, text=True, timeout=600,
                           env=dict(os.environ, PYTHONHASHSEED="0"))
        assert r.returncode == 0, r.stderr[-4000:]
        return json.loads(r.stdout.strip().splitlines()[-1])
    grew = child("learn")["grew"]
    assert grew is not None
    got = child(str(grew))
    assert got["grew"] is None
    assert got["peak"] < 6 << 20
    assert got["warm"] > 6 << 20


def test_chat_audio_refusal_is_a_400_of_the_generation_routes(installed, monkeypatch):
    from gmlx._vendor.mlx_vlm.server.generation import PromptTooLongError

    monkeypatch.setattr(mg, "AUDIO_MAX_SAMPLES", 1 << 20)

    class Processor:
        def __call__(self, **kwargs):
            raise AssertionError("the processor ran for a refused clip")
    with pytest.raises(PromptTooLongError, match="the limit for one audio clip"):
        _UTILS.prepare_inputs(Processor(), audio=[io.BytesIO(flac_silence(100))],
                              prompts="hi")
    # So is audio of no format the reader knows, which was a 500.
    with pytest.raises(PromptTooLongError, match="is not WAV, MP3, FLAC"):
        _UTILS.prepare_inputs(Processor(), audio=[io.BytesIO(b"\0" * 64)], prompts="hi")


def _tone(rate: int, seconds: float = 1.0) -> np.ndarray:
    """A 500 Hz sine at half scale, as 16-bit samples at ``rate``."""
    t = np.arange(round(rate * seconds)) / rate
    return np.rint(16384 * np.sin(2 * np.pi * 500 * t)).astype(np.int64)


def _tone_error(samples: np.ndarray, rate: int) -> float:
    """How far ``samples`` miss the 500 Hz sine at ``rate``, away from the
    ends, where a resampler's filter runs off the clip."""
    t = np.arange(len(samples)) / rate
    edge = rate // 20
    want = 0.5 * np.sin(2 * np.pi * 500 * t)
    return float(np.abs(samples[edge:-edge] - want[edge:-edge]).max())


def test_the_reader_keeps_the_file_s_rate_channels_and_samples():
    rng = np.random.default_rng(0)
    left, right = rng.integers(-3000, 3000, 2000), rng.integers(-3000, 3000, 2000)
    pair = np.stack([left, right], axis=1)
    stereo = wav(pair.reshape(-1), 8000, channels=2)
    got, rate = md.read_audio(io.BytesIO(stereo))
    assert rate == 8000 and got.dtype == np.float64 and np.array_equal(got, pair / 32768)
    got, rate = md.read_audio(io.BytesIO(stereo), dtype="float32")
    assert got.dtype == np.float32 and np.array_equal(got, (pair / 32768).astype(np.float32))
    mono = wav(left, 16000)
    got, rate = md.read_audio(io.BytesIO(mono), dtype="int16", always_2d=True)
    assert rate == 16000 and got.dtype == np.int16 and np.array_equal(got, left[:, None])
    # Two equal channels mix down to themselves, and one spreads to two.
    twin = wav(np.stack([left, left], axis=1).reshape(-1), 8000, channels=2)
    got, _ = md.read_audio(io.BytesIO(twin), nchannels=1, dtype="int16")
    assert np.array_equal(got, left)
    got, _ = md.read_audio(io.BytesIO(mono), nchannels=2, dtype="int16")
    assert np.array_equal(got, np.stack([left, left], axis=1))


@pytest.mark.parametrize("native, target", [(8000, 24000), (8000, 4000), (44100, 16000)])
def test_a_new_rate_resamples_through_the_fir_up_or_down(native, target):
    """The FIR keeps a tone within four 16-bit steps at the new rate, as
    mlx-audio 0.6 reads. miniaudio's own resampler, which took the
    upsampling before, misses it by far more."""
    clip = wav(_tone(native), native)
    got, rate = md.read_audio(io.BytesIO(clip), sample_rate=target, dtype="float32")
    assert rate == target and got.shape == (target,) and got.dtype == np.float32
    assert _tone_error(got, target) < 4 / 32768
    stereo = wav(np.repeat(_tone(native), 2), native, channels=2)
    pair, _ = md.read_audio(io.BytesIO(stereo), sample_rate=target, dtype="float32")
    assert pair.shape == (target, 2) and np.array_equal(pair[:, 0], got)
    steps, _ = md.read_audio(io.BytesIO(clip), sample_rate=target, dtype="int16")
    assert steps.dtype == np.int16
    assert np.array_equal(steps, np.clip(np.rint(got * 32768.0), -32768, 32767))


@pytest.mark.parametrize("target, frames", [(None, 799), (24000, 2398), (4000, 400)])
def test_duration_keeps_the_rounded_start_of_the_whole_read(target, frames):
    clip = wav(_tone(8000), 8000)
    whole, _ = md.read_audio(io.BytesIO(clip), sample_rate=target, dtype="float32")
    rate = target or 8000
    # 0.0999 s is 799.2 frames at 8 kHz: the count rounds, as mlx-audio's does.
    for seconds, count in ((0.0999, frames), (0.3, round(0.3 * rate)), (1e-6, 0),
                           (5.0, rate)):
        got, got_rate = md.read_audio(io.BytesIO(clip), sample_rate=target,
                                      dtype="float32", duration=seconds)
        assert got_rate == rate and got.shape == (count,), seconds
        assert np.array_equal(got, whole[:count]), seconds


def test_duration_stops_the_decode_of_a_clip_past_the_limit(monkeypatch):
    monkeypatch.setattr(mg, "AUDIO_MAX_SAMPLES", 1 << 20)
    data = flac_silence(100)            # 6.5 million samples at 8 kHz
    with pytest.raises(MediaRefused, match="the limit for one audio clip"):
        md.read_audio(io.BytesIO(data))
    for target, frames in ((None, 16000), (16000, 32000), (4000, 8000)):
        got, rate = md.read_audio(io.BytesIO(data), sample_rate=target, duration=2)
        assert rate == (target or 8000) and got.shape == (frames,) and not got.any()


@pytest.mark.parametrize("seconds", [0, -1.0, float("nan"), float("inf")])
def test_a_duration_that_is_not_a_positive_finite_number_is_refused(seconds):
    with pytest.raises(ValueError, match="duration must be a positive finite number"):
        md.read_audio(io.BytesIO(wav(_tone(8000), 8000)), duration=seconds)


def test_stock_load_audio_reads_a_model_file_through_the_installed_reader(
        installed, monkeypatch, tmp_path):
    """mlx-audio's load_audio, which TTS models read their voice prompts
    with, reads a model's own file at the model's rate through the reader
    gmlx installs. mlx-audio 0.6 hands the reader a duration."""
    import mlx_audio.utils as audio_utils

    path = tmp_path / "prompt.wav"
    path.write_bytes(wav(_tone(8000), 8000))
    monkeypatch.setattr(media_sinks, "_model_roots", (media_sinks.canonical(str(tmp_path)),))
    got = np.array(audio_utils.load_audio(str(path), sample_rate=24000))
    assert got.shape == (24000,) and _tone_error(got, 24000) < 4 / 32768


def test_the_installed_reader_takes_the_target_rate_and_channels(installed):
    """mlx-audio 0.5.6 callers pass sample_rate and nchannels to
    audio_io.read, which the installed reader takes."""
    clip = wav(np.arange(-800, 800, dtype=np.int64) * 3, 8000, channels=2)
    got, rate = _AUDIO_IO.read(io.BytesIO(clip), dtype="float32",
                               sample_rate=4000, nchannels=1)
    assert rate == 4000 and got.ndim == 1 and len(got) == 400
    for bad in ({"sample_rate": 0}, {"nchannels": -1}):
        with pytest.raises(ValueError, match="must be positive"):
            _AUDIO_IO.read(io.BytesIO(clip), **bad)


@pytest.mark.parametrize("name", ["a.m4a", "a.m4b", "a.mp4", "a.aac", "a.ogg",
                                  "a.opus", "a.webm", "a.caf", "a.aiff", "a.aifc"])
def test_the_container_files_mlx_audio_hands_ffmpeg_go_to_ffmpeg(tmp_path,
                                                                monkeypatch, name):
    seen = []

    def decode(source, field="audio", sample_rate=None, nchannels=None,
               max_seconds=None, duration=None):
        seen.append((source, sample_rate, nchannels, duration))
        return np.zeros(4, dtype=np.int16), sample_rate or 8000, nchannels or 1
    monkeypatch.setattr(media_programs, "decode", decode)
    path = tmp_path / name
    path.write_bytes(b"\0" * 16)
    md.read_audio(str(path), sample_rate=8000, nchannels=1, duration=2.5)
    assert seen == [(str(path), 8000, 1, 2.5)]


# An ID3v2 tag of no frames: the header alone, its size 0.
_ID3 = b"ID3\x04\0\0\0\0\0\0"


@pytest.mark.parametrize("head", [b"\0\0\0\x18ftypM4A ", b"OggS", b"\x1a\x45\xdf\xa3",
                                  b"caff", b"FORM\0\0\0\x20AIFF", b"FORM\0\0\0\x20AIFC",
                                  b"\xff\xf1\x50\x80", _ID3 + b"\xff\xf1\x50\x80",
                                  _ID3 + b"\0" * 300 + b"OggS"],
                         ids=["m4a", "ogg", "webm", "caf", "aiff", "aifc", "adts",
                              "id3-adts", "id3-padding-ogg"])
def test_the_container_bytes_mlx_audio_hands_ffmpeg_go_to_ffmpeg(monkeypatch, head):
    """Containers, AIFF and ADTS AAC go to ffmpeg, also after ID3 tags and
    the zero padding after them."""
    seen = []

    def decode(source, field="audio", sample_rate=None, nchannels=None,
               max_seconds=None, duration=None):
        seen.append(source)
        return np.zeros(4, dtype=np.int16), 8000, 1
    monkeypatch.setattr(media_programs, "decode", decode)
    data = head + b"\0" * 16
    md.read_audio(io.BytesIO(data))
    assert seen == [data]


def test_bytes_of_no_audio_format_are_refused_by_name():
    with pytest.raises(MediaRefused, match="^audio is not WAV, MP3, FLAC, AAC, M4A, Ogg, "
                                           "WebM, CAF or AIFF audio, the formats this "
                                           "server reads$"):
        md.read_audio(io.BytesIO(b"\0" * 64))


@pytest.mark.parametrize("head", [b"\xff\xf3\x64\xc4", b"\xff\xfb\x90\x64",
                                  _ID3 + b"\x55" * 8], ids=["mpeg2", "mpeg1", "id3"])
def test_mpeg_frames_and_tagged_bytes_go_to_miniaudio(monkeypatch, head):
    """An MPEG audio frame of any version, or ID3 tags before bytes of no
    other format, read as MP3."""
    monkeypatch.setattr(media_programs, "decode", lambda *a, **k: pytest.fail("ffmpeg"))
    with pytest.raises(MediaRefused, match="cannot be decoded as audio"):
        md.read_audio(io.BytesIO(head + b"\x55" * 64))


def test_ffmpeg_decodes_to_the_target_rate_and_channels(monkeypatch):
    """The target rate and channel count reach ffmpeg, and the limits count
    the samples at the target."""
    seen = []

    def run(argv, data, limit, keep=False):
        seen.append(argv)
        return 0, bytearray(b"\0\0" * 8), b""
    monkeypatch.setattr(media_programs, "_run_bounded", run)
    monkeypatch.setattr(media_programs, "program", lambda name: name)
    probe = b'{"streams": [{"sample_rate": "48000", "channels": 2, "duration": "50"}]}'
    monkeypatch.setattr(media_programs, "_run", lambda argv, data: type(
        "P", (), {"returncode": 0, "stderr": b"", "stdout": probe})())
    monkeypatch.setattr(mg, "AUDIO_MAX_SAMPLES", 16000 * 60)
    samples, rate, channels = media_programs.decode(b"x", sample_rate=16000,
                                                    nchannels=1)
    assert (rate, channels, len(samples)) == (16000, 1, 8)
    argv, = seen
    assert argv[argv.index("-ar") + 1] == "16000"
    assert argv[argv.index("-ac") + 1] == "1"
    assert argv[argv.index("-t") + 1] == "61"
    # 50 seconds at 48 kHz stereo is past the limit, and at the target it
    # is not; at 48 kHz mono it is past it again.
    with pytest.raises(MediaRefused, match="at 48,000 Hz with 1 channel"):
        media_programs.decode(b"x", nchannels=1)


@pytest.mark.parametrize("body", [b"[]", b'"streams"', b"null", b"3"])
def test_a_probe_body_that_is_no_object_reads_as_no_count(monkeypatch, body):
    """A JSON body that is no object: the packet count reads as none, so
    every track is tried, and the stream probe finds no audio streams."""
    monkeypatch.setattr(media_programs, "_run", lambda argv, data: type(
        "P", (), {"returncode": 0, "stderr": b"", "stdout": body})())
    streams = [{"index": i} for i in range(3)]
    assert [t for t, _ in media_programs._tracks("ffprobe", "x", streams)] == [0, 1, 2]
    monkeypatch.setattr(media_programs, "program", lambda name: name)
    with pytest.raises(RuntimeError, match="No audio streams found"):
        media_programs.decode(b"x")


def test_resampling_past_the_limit_is_refused_before_the_resample(installed,
                                                                  monkeypatch):
    import mlx_audio.utils as audio_utils

    monkeypatch.setattr(mg, "AUDIO_MAX_SAMPLES", 3000)
    monkeypatch.setattr(audio_utils, "resample_audio",
                        lambda *a, **k: pytest.fail("the resample ran"))
    clip = wav(np.zeros(2000), 1000)              # 2,000 samples at 1 kHz
    with pytest.raises(MediaRefused, match="at 16,000 Hz with 1 channel"):
        _UTILS.load_audio(clip, sr=16000)          # 32,000 samples at 16 kHz


def test_a_sample_rate_over_the_limit_is_refused(installed):
    with pytest.raises(MediaRefused, match="a sample rate of 400,000 Hz"):
        _AUDIO_IO.read(io.BytesIO(flac_silence(1, rate=400_000)))


@pytest.fixture
def endless_ffmpeg(tmp_path, monkeypatch):
    """An ffprobe that reports 48 kHz stereo, and an ffmpeg that writes
    zeros until it is stopped. The second gives the folder of a pid file
    the ffmpeg writes."""
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "ffprobe").write_text(
        "#!/bin/sh\ncat > /dev/null\n"
        """echo '{"streams": [{"sample_rate": "48000", "channels": 2}]}'\n""")
    (tools / "ffmpeg").write_text(
        f"#!/bin/sh\necho $$ > {tmp_path}/ffmpeg.pid\nexec cat /dev/zero\n")
    for name in ("ffprobe", "ffmpeg"):
        (tools / name).chmod(0o755)
    fixed = tmp_path / "fixed"
    fixed.mkdir()
    monkeypatch.setattr(settings, "SYSTEM_PATH", str(fixed))
    monkeypatch.setenv("PATH", f"{tools}:/usr/bin:/bin")
    monkeypatch.setattr(mg, "AUDIO_MAX_SAMPLES", 1 << 18)
    return tmp_path


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_an_endless_ffmpeg_decode_is_stopped_at_the_limit(endless_ffmpeg):
    with pytest.raises(MediaRefused, match="the limit for one audio clip, which is "
                                           "2 seconds at 48,000 Hz with 2 channels"):
        media_programs.decode(b"OggS" + b"\0" * 64)
    assert _gone(int((endless_ffmpeg / "ffmpeg.pid").read_text()))
    with pytest.raises(MediaRefused, match="Split the recording"):
        media_programs.decode_mono(str(endless_ffmpeg / "a.ogg"), 16000)
    assert _gone(int((endless_ffmpeg / "ffmpeg.pid").read_text()))


def test_ffmpeg_gets_a_time_limit_past_the_sample_limit(tmp_path, monkeypatch):
    seen = []

    def run(argv, data, limit, keep=False):
        seen.append((argv, limit))
        return 0, bytearray(b"\0\0"), b""
    monkeypatch.setattr(media_programs, "_run_bounded", run)
    monkeypatch.setattr(media_programs, "program", lambda name: name)
    monkeypatch.setattr(media_programs, "_run", lambda argv, data: type(
        "P", (), {"returncode": 0, "stderr": b"",
                  "stdout": b'{"streams": [{"sample_rate": "16000", "channels": 1}]}'})())
    monkeypatch.setattr(mg, "AUDIO_MAX_SAMPLES", 16000 * 60)
    media_programs.decode(b"x")
    media_programs.decode_mono("a.ogg", 16000)
    for argv, limit in seen:
        assert argv[argv.index("-t") + 1] == "61" and limit == 2 * 16000 * 60


def test_a_header_that_names_a_long_clip_is_refused_before_ffmpeg_runs(monkeypatch):
    monkeypatch.setattr(media_programs, "_run_bounded",
                        lambda *a: pytest.fail("ffmpeg ran"))
    monkeypatch.setattr(media_programs, "program", lambda name: name)
    probe = b'{"streams": [{"sample_rate": "16000", "channels": 1, "duration": "9000"}]}'
    monkeypatch.setattr(media_programs, "_run", lambda argv, data: type(
        "P", (), {"returncode": 0, "stderr": b"", "stdout": probe})())
    with pytest.raises(MediaRefused, match="2 hours 19 minutes at 16,000 Hz"):
        media_programs.decode(b"x")


def test_a_transcription_past_the_limit_is_a_400(monkeypatch):
    monkeypatch.setattr(stt, "import_mlx_whisper", lambda: object())
    monkeypatch.setattr(stt, "effective_model", lambda model, configured: configured)

    def decode_mono(path, rate, field="audio"):
        raise mg.audio_too_long(field, rate, 1, "Split the recording.")
    monkeypatch.setattr(media_programs, "decode_mono", decode_mono)
    with pytest.raises(stt.STTRequestError) as err:
        stt.run_transcription(b"x", filename="a.ogg", configured_model="m")
    assert err.value.status_code == 400
    assert str(err.value).startswith("the uploaded file decodes to more than 134,217,728 "
                                     "samples, the limit for one audio clip, which is 2 "
                                     "hours 19 minutes at 16,000 Hz with 1 channel.")


# Images

class _Stop(Exception):
    pass


class _Processor:
    """Stops prepare_inputs once every image has loaded."""

    def __call__(self, **kwargs):
        raise _Stop


class _StockLoads(list):
    """The size of each image that reached the stock loader, which would
    decode it. ``hook`` runs in the loader in place of the decode."""

    def __init__(self):
        super().__init__()
        self.hook = lambda: None

    def __call__(self, image, timeout=10):
        self.append(image.size)
        self.hook()
        return image


@pytest.fixture
def stock_loads(installed):
    loads = _StockLoads()
    checked = _UTILS.load_image
    # Set and put back by hand, so that uninstall then restores the stock
    # loader.
    _UTILS.load_image = media_sinks._image_loader(loads)
    yield loads
    _UTILS.load_image = checked


def test_many_large_one_color_pngs_are_refused_before_they_decode(stock_loads,
                                                                  monkeypatch):
    from gmlx._vendor.mlx_vlm.server.generation import PromptTooLongError

    side = 2048
    monkeypatch.setattr(mg, "MEDIA_MAX_TOTAL_PIXELS", 4 * side * side)
    image = _uri(png_one_color(side, side))
    assert len(image) < 16 << 10                     # 16 KiB for 4 megapixels
    with pytest.raises(PromptTooLongError) as err:
        _UTILS.prepare_inputs(_Processor(), images=[image] * 5, prompts="hi")
    assert isinstance(err.value, MediaRefused)
    assert str(err.value) == (
        "image of 2048x2048 pixels brings the images and video frames of this request "
        "to 20,971,520 decoded pixels, over the limit of 16,777,216 pixels for one "
        "request. Send fewer or smaller images, or a shorter or smaller video.")
    # The fifth image was refused from its header, before the stock decode.
    assert stock_loads == [(side, side)] * 4


def test_each_request_gets_its_own_count(stock_loads, monkeypatch):
    monkeypatch.setattr(mg, "MEDIA_MAX_TOTAL_PIXELS", 2 * 64 * 64)
    image = _uri(png_one_color(64, 64))
    for _ in range(3):
        with pytest.raises(ValueError, match="Failed to process inputs"):
            _UTILS.prepare_inputs(_Processor(), images=[image] * 2, prompts="hi")
    assert len(stock_loads) == 6


def test_too_many_images_are_refused(stock_loads, monkeypatch):
    monkeypatch.setattr(mg, "MEDIA_MAX_ITEMS", 3)
    image = _uri(png_one_color(2, 2))
    with pytest.raises(MediaRefused, match="this request holds 4 or more images, audio "
                                           "clips and videos, over the limit of 3"):
        _UTILS.prepare_inputs(_Processor(), images=[image] * 4, prompts="hi")
    assert len(stock_loads) == 3


def test_one_request_at_a_time_decodes_media(stock_loads):
    inside, release = threading.Event(), threading.Event()
    order = []

    def hook():
        order.append(threading.current_thread().name)
        if threading.current_thread().name == "first":
            inside.set()
            release.wait()
    stock_loads.hook = hook
    image = _uri(png_one_color(2, 2))

    def run():
        with pytest.raises(ValueError):
            _UTILS.prepare_inputs(_Processor(), images=[image], prompts="hi")
    first = threading.Thread(target=run, name="first")
    second = threading.Thread(target=run, name="second")
    first.start()
    inside.wait()
    second.start()
    # The second request waits for the lock while the first one decodes.
    assert not md._DECODE_LOCK.acquire(blocking=False)
    assert order == ["first"]
    release.set()
    first.join()
    second.join()
    assert order == ["first", "second"]


def test_the_gate_counts_inline_images_from_their_headers(monkeypatch):
    app = FastAPI()

    @app.post("/v1/messages")
    async def route():
        return {"ok": True}
    mg.install_media_gate(False, app=app)
    client = TestClient(app)
    monkeypatch.setattr(mg, "MEDIA_MAX_TOTAL_PIXELS", 3 * 1024 * 1024)
    png = png_one_color(1024, 1024)
    block = {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.b64encode(png).decode()}}
    part = {"type": "image_url", "image_url": {"url": _uri(png)}}
    ok = {"messages": [{"role": "user", "content": [block, part, block]}]}
    assert client.post("/v1/messages", json=ok).status_code == 200
    over = {"messages": [{"role": "user", "content": [block, part, block, part]}]}
    r = client.post("/v1/messages", json=over)
    assert r.status_code == 400
    assert "over the limit of 3,145,728 pixels for one request" in r.text
    monkeypatch.setattr(mg, "MEDIA_MAX_ITEMS", 2)
    r = client.post("/v1/messages", json=ok)
    assert r.status_code == 400 and "over the limit of 2 for one request" in r.text


def test_the_gate_refuses_one_image_over_the_limit_from_its_header():
    with pytest.raises(MediaRefused, match="9000x8000 pixels, over the limit of "
                                           "67,108,864 pixels for one image"):
        mg.check_body({"type": "input_image",
                       "image_url": _uri(png_one_color(9000, 8000))},
                      "/v1/responses")


def test_image_edits_count_their_reference_images(monkeypatch):
    monkeypatch.setattr(mg, "MEDIA_MAX_TOTAL_PIXELS", 2 * 64 * 64)
    image = _uri(png_one_color(64, 64))
    with mg._inline_image_files([image, image]) as paths:
        assert len(paths) == 2
    with pytest.raises(MediaRefused, match="image 3 brings"), \
            mg._inline_image_files([image] * 3):
        pass


# Video

def _video(path, frames: int, size=(64, 48)) -> str:
    # OpenCV writes the clip and decodes it; it comes with the video extra.
    cv2 = pytest.importorskip("cv2")
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, size)
    rng = np.random.default_rng(0)
    for _ in range(frames):
        w.write(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    w.release()
    return str(path)


@pytest.fixture
def opencv_reader(monkeypatch):
    """read_video takes OpenCV, as on a server without ffmpeg."""
    monkeypatch.setattr(media_programs, "find", lambda name: None)


def _stock_load_video():
    utils = importlib.import_module("gmlx._vendor.mlx_vlm.utils")
    stock = utils.load_video
    return utils, getattr(stock, "__wrapped__", stock)


def test_the_video_reader_gives_what_mlx_vlm_gives(tmp_path, opencv_reader):
    """The frames and the VideoMetadata of mlx-vlm's load_video, for loose
    sampling keywords, a VideoSampling and a processor's frame sampler."""
    path = _video(tmp_path / "v.avi", 40)
    utils, stock = _stock_load_video()

    def every_fifth(meta, fps=None, max_frames=None):
        return list(range(0, meta.total_num_frames, 5))

    calls = (((), {}), ((), {"fps": 5.0, "max_frames": 8}),
             ((), {"nframes": 6}),
             ((utils.VideoSampling(fps=4.0, max_frames=10),), {}),
             ((utils.VideoSampling(nframes=4),), {"fps": 1.0}),
             ((None,), {"frame_sampler": every_fifth}))
    for args, kwargs in calls:
        got, meta = md.read_video(path, *args, **kwargs)
        want, want_meta = stock(path, *args, **kwargs)
        assert isinstance(meta, utils.VideoMetadata)
        assert meta == want_meta and np.array_equal(got, want), (args, kwargs)


def test_the_video_reader_refuses_a_sampling_keyword_mlx_vlm_refuses(tmp_path, opencv_reader):
    path = _video(tmp_path / "v.avi", 8)
    _, stock = _stock_load_video()
    with pytest.raises(TypeError, match="unexpected keyword"):
        stock(path, frames=4)
    with pytest.raises(TypeError, match="unexpected keyword"):
        md.read_video(path, frames=4)


def test_a_sampled_video_past_the_pixel_limit_is_refused_before_a_frame_decodes(
        tmp_path, monkeypatch, opencv_reader):
    """A frame sampler picks the count, and the count is charged before
    the first frame decodes."""
    cv2 = pytest.importorskip("cv2")
    path = _video(tmp_path / "v.avi", 40)
    monkeypatch.setattr(mg, "MEDIA_MAX_TOTAL_PIXELS", 9 * 64 * 48)
    read = []
    capture = cv2.VideoCapture

    class Capture:
        def __init__(self, p):
            self.cap = capture(p)

        def __getattr__(self, name):
            return getattr(self.cap, name)

        def read(self):
            read.append(1)
            return self.cap.read()
    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    with pytest.raises(MediaRefused, match="video of 10 frames of 64x48 pixels brings"):
        md.read_video(path, frame_sampler=lambda meta, **k: list(range(0, 40, 4)))
    assert read == []


def test_a_video_past_the_pixel_limit_is_refused_before_a_frame_decodes(
        tmp_path, monkeypatch, opencv_reader):
    cv2 = pytest.importorskip("cv2")
    path = _video(tmp_path / "v.avi", 40)
    monkeypatch.setattr(mg, "MEDIA_MAX_TOTAL_PIXELS", 7 * 64 * 48)
    read = []
    capture = cv2.VideoCapture

    class Capture:
        def __init__(self, p):
            self.cap = capture(p)

        def __getattr__(self, name):
            return getattr(self.cap, name)

        def read(self):
            read.append(1)
            return self.cap.read()
    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    with pytest.raises(MediaRefused, match="video of 8 frames of 64x48 pixels brings"):
        md.read_video(path)
    assert read == []


_FIXTURES = os.path.join(os.path.dirname(__file__), "..", "fixtures")


def _torchcodec_clips():
    with open(os.path.join(_FIXTURES, "video_decode", "torchcodec.json")) as f:
        record = json.load(f)
    for name, want in record.items():
        folder = "video_decode" if os.path.exists(
            os.path.join(_FIXTURES, "video_decode", name)) else \
            os.path.join("embeddinggemma2_reference", "media")
        yield pytest.param(os.path.join(_FIXTURES, folder, name), want, id=name)


@pytest.fixture
def ffmpeg_reader():
    if not (media_programs.find("ffmpeg") and media_programs.find("ffprobe")):
        pytest.skip("no ffmpeg and ffprobe on PATH")


@pytest.mark.parametrize("path, want", list(_torchcodec_clips()))
def test_ffmpeg_reads_what_torchcodec_gives_transformers(path, want, ffmpeg_reader):
    """The frame count, rate and duration of torchcodec's exact mode, the
    shown size, and the same frames, recorded by
    scripts/embedder_oracle/video_decode_reference.py: a VP9 WebM with no
    frame count in its header, a clip whose frame rate changes, a clip
    turned a quarter, and an HD clip tagged BT.709."""
    import hashlib

    frames, meta = md.read_video(path, frame_sampler=lambda m, **k: want["indices"])
    assert meta.total_num_frames == want["frames"]
    assert meta.fps == pytest.approx(want["fps"], rel=1e-12)
    assert meta.duration == pytest.approx(want["duration"], rel=1e-12)
    assert (meta.width, meta.height) == (want["width"], want["height"])
    assert list(meta.frames_indices) == want["indices"]
    assert frames.shape == (len(want["indices"]), 3, want["height"], want["width"])
    assert hashlib.sha256(frames.tobytes()).hexdigest() == want["sha256"]


def test_a_turned_clip_gives_frames_mlx_takes(ffmpeg_reader):
    import mlx.core as mx

    path = os.path.join(_FIXTURES, "video_decode", "rot90.mp4")
    frames, _ = md.read_video(path, frame_sampler=lambda m, **k: [0, 8])
    assert all(s > 0 for s in frames.strides), frames.strides
    assert np.array_equal(np.array(mx.array(frames)), frames)


def test_ffmpeg_gives_a_frame_picked_twice_twice(ffmpeg_reader):
    path = os.path.join(_FIXTURES, "video_decode", "rot90.mp4")
    frames, meta = md.read_video(path, frame_sampler=lambda m, **k: [3, 3, 5])
    assert list(meta.frames_indices) == [3, 3, 5]
    assert np.array_equal(frames[0], frames[1]) and not np.array_equal(frames[1], frames[2])


def test_ffmpeg_reads_more_frames_than_one_select_sum_takes(ffmpeg_reader):
    # ffmpeg's expression parser refuses a sum of over 100 terms; mlx-vlm's
    # default sampling takes up to 768 frames.
    path = os.path.join(_FIXTURES, "embeddinggemma2_reference", "media", "scenes_40s.mp4")
    every, _ = md.read_video(path, frame_sampler=lambda m, **k: list(range(200)))
    assert every.shape[0] == 200
    some, _ = md.read_video(path, frame_sampler=lambda m, **k: [7, 150, 199])
    assert np.array_equal(some, every[[7, 150, 199]])


def test_ffmpeg_charges_the_frames_before_it_decodes_one(monkeypatch, ffmpeg_reader):
    path = os.path.join(_FIXTURES, "video_decode", "vfr.mp4")
    monkeypatch.setattr(mg, "MEDIA_MAX_TOTAL_PIXELS", 9 * 160 * 120)
    ran = []
    reading = media_programs._run_reading

    def run_reading(argv, *args, **kwargs):
        ran.append(os.path.basename(argv[0]))
        return reading(argv, *args, **kwargs)
    monkeypatch.setattr(media_programs, "_run_reading", run_reading)
    with pytest.raises(MediaRefused, match="video of 10 frames of 160x120 pixels brings"):
        md.read_video(path, frame_sampler=lambda m, **k: list(range(10)))
    assert "ffprobe" in ran and "ffmpeg" not in ran


def test_without_a_decoder_a_chat_video_is_a_400(installed, monkeypatch, opencv_reader):
    monkeypatch.setitem(sys.modules, "cv2", None)
    video = importlib.import_module("gmlx._vendor.mlx_vlm.generate.video")
    with open(os.path.join(_FIXTURES, "video_decode", "vfr.mp4"), "rb") as f:
        mp4 = _uri(f.read(), "video/mp4")
    with pytest.raises(HTTPException) as err:
        video.resolve_video_inputs(object(), [mp4])
    assert err.value.status_code == 400 and "ffmpeg or OpenCV" in err.value.detail


def test_mlx_vlm_samples_the_frames_of_an_inline_video(installed, tmp_path):
    """mlx-vlm 0.7.3 hands the loader a VideoSampling and reads frames and
    VideoMetadata back, through the installed loader and the gmlx reader."""
    with open(_video(tmp_path / "v.avi", 20), "rb") as f:
        data = f.read()
    video = importlib.import_module("gmlx._vendor.mlx_vlm.generate.video")
    frames, fps = video.sample_video_frames([_uri(data, "video/x-msvideo")],
                                            fps=2.0)
    assert len(frames) == 4 and frames[0].size == (64, 48)
    assert fps == pytest.approx(2.0)


def test_a_refused_video_in_the_frame_fallback_is_a_400(installed, monkeypatch):
    video = importlib.import_module("gmlx._vendor.mlx_vlm.generate.video")

    def read_video(*args, **kwargs):
        raise mg.too_many_request_pixels("video of 600 frames of 1920x1080 pixels", 1)
    monkeypatch.setattr(md, "read_video", read_video)
    mp4 = _uri(b"\x00\x00\x00\x18ftypmp42" + b"\0" * 16, "video/mp4")
    with pytest.raises(HTTPException) as err:
        video.resolve_video_inputs(object(), [mp4])
    assert err.value.status_code == 400 and "600 frames" in err.value.detail


def test_a_stereo_clip_is_mixed_down_then_resampled(installed):
    from mlx_audio.utils import resample_audio

    rng = np.random.default_rng(1)
    left, right = rng.integers(-3000, 3000, 4800), rng.integers(-3000, 3000, 4800)
    clip = wav(np.stack([left, right], axis=1).reshape(-1), 48000, channels=2)
    got = _UTILS.load_audio(clip, sr=16000)
    mono = (np.stack([left, right], axis=1).astype(np.float32) / 32768.0).mean(axis=1)
    assert got.dtype == np.float32 and got.shape == (1600,)
    assert np.array_equal(got, resample_audio(mono, 48000, 16000))
    # A mono clip gives what mlx-vlm gives.
    stock = media_sinks._originals[(_UTILS, "load_audio")]
    one = wav(left, 48000)
    assert np.array_equal(_UTILS.load_audio(one, sr=16000), stock(io.BytesIO(one), 16000))


def test_the_media_pass_wraps_a_binding_another_installer_wrapped_first(
        monkeypatch):
    """single_bos_fix wraps the server's and generate's prepare_inputs
    bindings. When it runs before the media checks install, those bindings
    still decode the request's media inside one decode pass."""
    import sys
    import types

    from gmlx.upstream import single_bos_fix

    utils = importlib.import_module("gmlx._vendor.mlx_vlm.utils")
    importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    passes = []

    def stock(processor, images=None, audio=None, videos=None, *args, **kwargs):
        passes.append(getattr(md._local, "current", None) is not None)
        return "inputs"

    monkeypatch.setattr(utils, "process_inputs", utils.process_inputs)
    monkeypatch.setattr(utils, "prepare_inputs", stock)
    names = single_bos_fix._BINDINGS + single_bos_fix._COUNT_BINDINGS
    bound = [sys.modules[n] for n in names if sys.modules.get(n) is not None]
    for module in bound:
        monkeypatch.setattr(module, "prepare_inputs", stock)
    monkeypatch.setattr(mg, "_allow_urls", False)
    single_bos_fix.install_single_bos_fix()
    media_sinks.install()
    try:
        processor = types.SimpleNamespace()
        for module in bound:
            passes.clear()
            assert module.prepare_inputs(processor, images=["x"]) == "inputs"
            assert passes == [True], module.__name__
    finally:
        media_sinks.uninstall()


def test_video_without_a_decoder_names_both_installs(monkeypatch, opencv_reader):
    """OpenCV comes with the video extra. A server with neither ffmpeg nor
    OpenCV refuses a video with both installs, before it opens the file."""
    from gmlx.commands import extras

    monkeypatch.setitem(sys.modules, "cv2", None)
    monkeypatch.setattr(extras, "install_route", lambda: extras.ROUTE_PIP)
    with pytest.raises(MediaRefused, match=r"needs ffmpeg or OpenCV: .*brew install ffmpeg"
                                           r".*gmlx\[video\]"):
        md.read_video("/nonexistent.mp4")


# The stop limit: an embeddings audio clip decodes only to its cut.

def test_flac_silence_stops_at_the_cut_without_a_refusal(installed, monkeypatch):
    monkeypatch.setattr(mg, "AUDIO_MAX_SAMPLES", 1 << 20)
    # 6.5 million samples past the limit, cut at 30 s of 8 kHz.
    data = flac_silence(100)
    audio = md.load_audio(io.BytesIO(data), 8000, max_seconds=30)
    assert len(audio) == 30 * 8000
    # A 16 kHz clip that needs no resample is still a copy of the cut.
    data = flac_silence(20, rate=16000)
    audio = md.load_audio(io.BytesIO(data), 16000, max_seconds=2)
    assert len(audio) == 32000


def test_a_cut_past_the_sample_limit_keeps_the_limit(installed, monkeypatch):
    monkeypatch.setattr(mg, "AUDIO_MAX_SAMPLES", 1 << 20)
    with pytest.raises(MediaRefused, match="the limit for one audio clip"):
        md.load_audio(io.BytesIO(flac_silence(100)), 8000, max_seconds=10_000)


def test_ffmpeg_stops_at_the_cut(endless_ffmpeg):
    samples, rate, channels = media_programs.decode(b"OggS" + b"\0" * 64,
                                                    max_seconds=1.5)
    assert (rate, channels) == (48000, 2)
    assert len(samples) == 72000 * 2
    assert _gone(int((endless_ffmpeg / "ffmpeg.pid").read_text()))


def test_ffmpeg_gets_the_cut_as_its_time_limit(monkeypatch):
    seen = []

    def run(argv, data, limit, keep=False):
        seen.append((argv, limit))
        return 0, bytearray(b"\0\0" * 10), b""
    monkeypatch.setattr(media_programs, "_run_bounded", run)
    monkeypatch.setattr(media_programs, "program", lambda name: name)
    probe = b'{"streams": [{"sample_rate": "16000", "channels": 1, "duration": "9000"}]}'
    monkeypatch.setattr(media_programs, "_run", lambda argv, data: type(
        "P", (), {"returncode": 0, "stderr": b"", "stdout": probe})())
    # A header that names a long clip is no refusal under a cut.
    media_programs.decode(b"x", max_seconds=30.25)
    argv, limit = seen[0]
    assert argv[argv.index("-t") + 1] == "30.25"
    assert limit == 2 * (16000 * 30 + 4000)


def test_ffmpeg_cuts_a_duration_at_its_rounded_frame_count(monkeypatch):
    """mlx-audio's duration: round(duration * rate) frames, with timestamps
    numbered by sample and one frame more in the time limit."""
    seen = []

    def run(argv, data, limit, keep=False):
        seen.append((argv, limit, keep))
        return 0, bytearray(b"\1\0" * 5000), b""
    monkeypatch.setattr(media_programs, "_run_bounded", run)
    monkeypatch.setattr(media_programs, "program", lambda name: name)
    probe = b'{"streams": [{"sample_rate": "8000", "channels": 1, "duration": "9000"}]}'
    monkeypatch.setattr(media_programs, "_run", lambda argv, data: type(
        "P", (), {"returncode": 0, "stderr": b"", "stdout": probe})())
    monkeypatch.setattr(mg, "AUDIO_MAX_SAMPLES", 16000 * 60)
    samples, rate, channels = media_programs.decode(b"x", duration=0.49995)
    assert (rate, channels, len(samples)) == (8000, 1, 4000)
    (argv, limit, keep), = seen
    assert argv[argv.index("-af") + 1] == "asetpts=N/SR/TB"
    assert argv[argv.index("-t") + 1] == "0.500125" and limit == 2 * 4000 and keep
    # A duration under half a frame reads nothing, and runs no decode.
    samples, _, _ = media_programs.decode(b"x", duration=1e-6)
    assert len(samples) == 0 and len(seen) == 1


def test_ffmpeg_stops_at_a_duration(endless_ffmpeg):
    samples, rate, channels = media_programs.decode(b"OggS" + b"\0" * 64, duration=1.5)
    assert (rate, channels, len(samples)) == (48000, 2, 72000 * 2)
    assert _gone(int((endless_ffmpeg / "ffmpeg.pid").read_text()))


def _ffmpeg_writes(path, *args) -> bytes:
    """Write ``path`` with ffmpeg from the inputs and options ``args``, and
    give its bytes."""
    subprocess.run([media_programs.find("ffmpeg"), "-v", "error", "-y", *args, str(path)],
                   check=True, capture_output=True)
    return path.read_bytes()


def _top_level_boxes(data: bytes) -> list[str]:
    boxes, at = [], 0
    while at + 8 <= len(data):
        size = int.from_bytes(data[at:at + 4], "big")
        boxes.append(data[at + 4:at + 8].decode("latin-1"))
        if size < 8:
            break
        at += size
    return boxes


def test_an_m4a_with_its_index_after_the_audio_decodes_from_bytes(tmp_path, ffmpeg_reader):
    """ffmpeg cannot seek in a pipe, and from one an M4A whose moov box
    follows the audio decodes to no samples, past the few seconds that
    ffmpeg can seek back over. ffmpeg writes the box last unless told
    otherwise."""
    path = tmp_path / "clip.m4a"
    data = _ffmpeg_writes(path, "-f", "lavfi", "-i",
                          "sine=frequency=500:sample_rate=44100:duration=10", "-ac", "2",
                          "-c:a", "aac")
    boxes = _top_level_boxes(data)
    assert boxes.index("moov") > boxes.index("mdat")
    inline, rate = md.read_audio(io.BytesIO(data), dtype="int16")
    from_file, _ = md.read_audio(str(path), dtype="int16")
    assert rate == 44100 and inline.shape == (441000, 2)
    assert np.array_equal(inline, from_file)


@pytest.mark.parametrize("inline", [False, True], ids=["file", "bytes"])
def test_the_first_audio_track_that_holds_samples_is_decoded(tmp_path, ffmpeg_reader,
                                                             inline):
    """The first track holds no samples, at 16 kHz mono; the second, the
    default, a second of 800 Hz at 48 kHz stereo. The second decodes at its
    own rate and channels."""
    path = tmp_path / "tracks.mka"
    data = _ffmpeg_writes(
        path, "-f", "lavfi", "-i", "sine=frequency=400:sample_rate=16000:duration=1",
        "-f", "lavfi", "-i", "aevalsrc=sin(800*2*PI*t)|sin(800*2*PI*t):s=48000:d=1",
        "-filter_complex", "[0:a]atrim=end_sample=0[empty]", "-map", "[empty]",
        "-map", "1:a", "-c:a", "pcm_s16le", "-disposition:a:0", "0",
        "-disposition:a:1", "default")
    got, rate = md.read_audio(io.BytesIO(data) if inline else str(path), dtype="float32")
    assert rate == 48000 and got.shape == (48000, 2)
    spectrum = np.abs(np.fft.rfft(got[:, 0]))
    assert np.fft.rfftfreq(len(got), 1 / rate)[np.argmax(spectrum)] == pytest.approx(800)


def test_audio_tracks_that_hold_no_packets_are_passed_over(tmp_path, ffmpeg_reader,
                                                          monkeypatch):
    """Eight tracks of no samples, then a second of 800 Hz: ffmpeg decodes
    the first track and the last, and passes over the six between, which
    ffprobe counts no packets in."""
    fc = "[0:a]atrim=end_sample=0,asplit=8" + "".join(f"[e{i}]" for i in range(8))
    maps = [a for i in range(8) for a in ("-map", f"[e{i}]")]
    path = tmp_path / "tracks.mka"
    _ffmpeg_writes(path, "-f", "lavfi", "-i", "sine=frequency=400:sample_rate=16000:duration=1",
                   "-f", "lavfi", "-i", "sine=frequency=800:sample_rate=16000:duration=1",
                   "-filter_complex", fc, *maps, "-map", "1:a", "-c:a", "pcm_s16le")
    decodes = []
    run = media_programs._run_bounded

    def counted(argv, *args, **kwargs):
        decodes.append(argv[argv.index("-map") + 1])
        return run(argv, *args, **kwargs)
    monkeypatch.setattr(media_programs, "_run_bounded", counted)
    got, rate = md.read_audio(str(path), dtype="float32")
    assert decodes == ["0:a:0", "0:a:8"]
    assert rate == 16000 and got.shape == (16000,)
    spectrum = np.abs(np.fft.rfft(got))
    assert np.fft.rfftfreq(len(got), 1 / rate)[np.argmax(spectrum)] == pytest.approx(800)


def test_an_audio_track_of_a_codec_ffmpeg_lacks_is_passed_over(tmp_path, ffmpeg_reader):
    """An M4A whose first track names a codec no ffmpeg has, which ffprobe
    reads 0 channels in, then an AAC track of 800 Hz: the AAC track
    decodes, where the read failed on the first."""
    path = tmp_path / "two.m4a"
    data = bytearray(_ffmpeg_writes(
        path, "-f", "lavfi", "-i", "sine=frequency=400:sample_rate=16000:duration=1",
        "-f", "lavfi", "-i", "sine=frequency=800:sample_rate=16000:duration=1",
        "-map", "0:a", "-map", "1:a", "-c:a", "aac"))
    # The first track's sample entry: its codec, its channel count and its
    # rate, and the AAC config after it.
    at = data.index(b"mp4a")
    data[at:at + 4] = b"zzzz"
    data[at + 20:at + 22] = b"\0\0"
    data[at + 28:at + 32] = b"\0\0\0\0"
    esds = data.index(b"esds", at)
    data[esds:esds + 4] = b"zzzz"
    got, rate = md.read_audio(io.BytesIO(bytes(data)), dtype="float32")
    assert rate == 16000 and got.ndim == 1 and abs(len(got) - 16000) <= 1024
    spectrum = np.abs(np.fft.rfft(got))
    assert np.fft.rfftfreq(len(got), 1 / rate)[np.argmax(spectrum)] == pytest.approx(
        800, abs=2)


def test_audio_that_decodes_to_no_samples_is_refused(installed, tmp_path, ffmpeg_reader):
    """An AIFF of a header and no frames: ffmpeg ends with status 0 and no
    samples. Chat ran the model on the empty clip, and embeddings refused
    it as too short to embed."""
    from gmlx._vendor.mlx_vlm.server.generation import PromptTooLongError

    data = _ffmpeg_writes(tmp_path / "empty.aiff", "-f", "lavfi", "-i",
                          "anullsrc=r=16000:cl=mono", "-t", "0", "-c:a", "pcm_s16be")
    with pytest.raises(MediaRefused, match=r"^input_audio decodes to no audio samples\. "
                                           r"Check that the clip plays, and send it again\.$"):
        md.read_audio(io.BytesIO(data), field="input_audio")

    class Processor:
        def __call__(self, **kwargs):
            raise AssertionError("the processor ran on an empty clip")
    with pytest.raises(PromptTooLongError, match="decodes to no audio samples"):
        _UTILS.prepare_inputs(Processor(), audio=[io.BytesIO(data)], prompts="hi")


def test_ffmpeg_errors_name_inline_audio_by_its_field(monkeypatch):
    """ffmpeg's errors name its input, and the input of inline audio is a
    private file of the server, so the error names the field instead."""
    def run(argv, data, limit, keep=False):
        return 1, bytearray(), f"Error opening input file {argv[argv.index('-i') + 1]}.".encode()
    monkeypatch.setattr(media_programs, "_run_bounded", run)
    monkeypatch.setattr(media_programs, "program", lambda name: name)
    probe = b'{"streams": [{"sample_rate": "16000", "channels": 1}]}'
    monkeypatch.setattr(media_programs, "_run", lambda argv, data: type(
        "P", (), {"returncode": 0, "stderr": b"", "stdout": probe})())
    with pytest.raises(RuntimeError, match=r"^ffmpeg decoding failed: Error opening input "
                                           r"file input_audio\.$"):
        media_programs.decode(b"x", "input_audio")


@pytest.mark.parametrize("second, error, match", [
    ((0, b""), MediaRefused,
     r"^input_audio decodes to no audio samples\. .* ffmpeg said: track 0 broke$"),
    ((1, b"track 1 broke"), RuntimeError, r"^ffmpeg decoding failed: track 0 broke$"),
], ids=["then-no-samples", "then-another-error"])
def test_the_first_audio_track_that_fails_says_why(monkeypatch, second, error, match):
    """Two audio tracks and no samples from either. When each fails, the
    error is the first track's ffmpeg error. When one ends clean, the clip
    is refused, with the first track's ffmpeg error in the refusal."""
    def run(argv, data, limit, keep=False):
        track = argv[argv.index("-map") + 1]
        return (1, bytearray(), b"track 0 broke") if track == "0:a:0" else (
            second[0], bytearray(), second[1])
    monkeypatch.setattr(media_programs, "_run_bounded", run)
    monkeypatch.setattr(media_programs, "program", lambda name: name)
    stream = {"sample_rate": "16000", "channels": 1, "nb_read_packets": "4"}
    probe = json.dumps({"streams": [stream, stream]}).encode()
    monkeypatch.setattr(media_programs, "_run", lambda argv, data: type(
        "P", (), {"returncode": 0, "stderr": b"", "stdout": probe})())
    with pytest.raises(error, match=match) as got:
        media_programs.decode(b"x", "input_audio")
    assert type(got.value) is error


def test_ffmpeg_mode_mixes_stereo_down_as_ffmpeg_does():
    left = np.arange(-4000, 4000, 8, dtype=np.int64)
    clip = wav(np.stack([left, left // 2], axis=1).reshape(-1), 8000, channels=2)
    want = (left + left // 2) / 32768.0
    mean = md.load_audio(io.BytesIO(clip), 8000)
    np.testing.assert_allclose(mean, want * 0.5, atol=1e-6)
    # FFmpeg's default stereo-to-mono matrix, as torchcodec decodes for
    # transformers' load_audio.
    ffmpeg = md.load_audio(io.BytesIO(clip), 8000, ffmpeg=True)
    np.testing.assert_allclose(ffmpeg, want * 0.5 ** 0.5, atol=1e-6)


@pytest.mark.parametrize("data", [b"RIFF\x24\x7d\x00\x00WAVEfmt ", b"fLaC" + b"\0" * 200,
                                  b"ID3" + b"\0" * 200])
@pytest.mark.parametrize("ffmpeg", [False, True])
def test_audio_miniaudio_cannot_decode_is_refused(data, ffmpeg):
    # A WAV cut short, a FLAC or an MP3 with nothing after its header: a
    # refusal, the 400 of chat and embeddings, not miniaudio's own error.
    with md.decode_pass(), pytest.raises(MediaRefused, match="cannot be decoded as audio"):
        md.load_audio(io.BytesIO(data), 16000, "input_audio", ffmpeg=ffmpeg)


@pytest.mark.parametrize("rate", [8000, 11025, 22050, 44100, 48000])
def test_ffmpeg_resample_matches_torchcodec(rate):
    # Recorded by scripts/embedder_oracle/ffmpeg_resample_reference.py.
    # 8 and 11.025 kHz upsample, where FFmpeg widens the band to the input's
    # Nyquist; the clip edges check its mirrored ends.
    path = os.path.join(os.path.dirname(__file__), "..", "fixtures", "ffmpeg_resample",
                        "reference.npz")
    with np.load(path) as z:
        x, ref = z[f"in.{rate}"].astype(np.float32) / 32768, z[f"out.{rate}"]
    y = md.ffmpeg_resample(x, rate, 16000)
    # torchcodec's length moves by a sample with how the decoder splits the
    # clip into packets.
    assert abs(len(y) - len(ref)) <= 1
    n = min(len(y), len(ref))
    y, ref = y[:n], ref[:n].astype(np.float64)
    snr = 10 * np.log10(np.sum(ref ** 2) / np.sum((y - ref) ** 2))
    assert snr > 90, snr


def test_ffmpeg_resample_keeps_the_passband_and_cuts_above_nyquist():
    # A 1 kHz tone passes; a 9 kHz tone, above the new Nyquist, does not
    # fold back into the band.
    rate, t = 44100, np.arange(44100) / 44100
    for f, lo, hi in ((1000, 0.99, 1.01), (9000, 0.0, 0.01)):
        y = md.ffmpeg_resample(np.sin(2 * np.pi * f * t), rate, 16000)
        assert len(y) == 16000
        gain = np.sqrt(2) * np.sqrt(np.mean(y[1000:-1000] ** 2))
        assert lo <= gain <= hi, (f, gain)
