"""MiniMax-H3's float64 work names the CPU stream on each op.

The packed layouts, the audio filters, the resampling kernel and the rope's
position cast run in float64, which only the CPU runs. A ``with
mx.stream(mx.cpu)`` scope around them set MLX's default device, which is
one for the whole process, so a GPU engine served beside a video job built
its ops on the CPU while the scope was held. The digests are of what the
scoped forms gave, at shipped shapes; the rope's, whose own ops run on the
default device, is compared with the scoped cast on that device.
"""
from __future__ import annotations

import hashlib
import platform
import sys

import mlx.core as mx
import pytest

from helpers import _real_apple_gpu
from helpers import device_beside

from gmlx._vendor.mlx_vlm.models.minimax_h3 import (
    audio_vae,
    packing,
    processing,
    transformer,
)
from gmlx._vendor.mlx_vlm.models.minimax_h3 import references as refs

gpu_only = pytest.mark.skipif(
    not _real_apple_gpu(), reason="a GPU default device to keep")
# The filters take sin, cos and sqrt in float64, whose last bits are the
# platform's.
apple_math = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64",
    reason="float64 transcendentals of Apple silicon")

_FIELDS = ("position_ids", "token_tags", "video_indices", "audio_indices",
           "text_indices")


def _digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(f"{a.dtype}{tuple(a.shape)}".encode())
        h.update(memoryview(a).tobytes())
    return h.hexdigest()[:16]


def _layout_digest(layout) -> str:
    return _digest(*(getattr(layout, f) for f in _FIELDS))


def _tags(n):
    return mx.zeros((n,), dtype=mx.int32)


def _references():
    r = refs.MiniMaxH3PreparedReference
    return [r("image", latent_height=32, latent_width=48),
            r("audio", has_audio=True, num_audio_latents=25),
            r("video", has_audio=True, num_latent_frames=3, latent_height=24,
              latent_width=40, num_audio_latents=30),
            r("video", num_latent_frames=7, latent_height=32, latent_width=32)]


def _t2va():
    """A 512 by 512 clip of 22 frames: 7 latent frames, 32 by 32."""
    return packing.build_packed_sequence(
        _tags(300), packing.video_latent_num_frames(22), 32, 32,
        packing.audio_latent_num_frames(22), (1, 2, 2))


LAYOUTS = {
    "t2va": (_t2va, "ddf643a6ea1c37e6"),
    "fl2va": (lambda: packing.build_packed_sequence(
        _tags(64), 12, 44, 80, 160, (1, 2, 2), ("first", "last")), "16c35eb20713aa04"),
    "ref2va": (lambda: refs.build_ref2va_packed_sequence(
        _tags(300), _references(), 7, 32, 32, packing.audio_latent_num_frames(22),
        (1, 2, 2)), "723c209f9fce7849"),
}


@pytest.mark.parametrize("name", LAYOUTS)
def test_a_packed_layout_has_the_bits_of_the_scoped_form(name):
    build, want = LAYOUTS[name]
    assert _layout_digest(build()) == want


@apple_math
def test_the_audio_filters_have_the_bits_of_the_scoped_form():
    """The anti-alias filters of the shipped activations (ratio 2, 12 taps)
    and an odd tap count."""
    got = [_digest(audio_vae.kaiser_sinc_filter1d(c, w, k))
           for c, w, k in ((0.25, 0.3, 12), (0.25, 0.3, 7))]
    assert got == ["614fd7c7e6a1bb2b", "74f66a2c5c70e4d2"]


@apple_math
def test_the_resampling_kernels_have_the_bits_of_the_scoped_form():
    """Reference audio at common rates, to the audio VAE's 32 kHz."""
    got = {rate: _digest(processing._sinc_resample_kernel(rate, 32000)[0])
           for rate in (44100, 48000, 16000)}
    assert got == {44100: "c96b10668463b4be", 48000: "1a54f8b2edfe52a2",
                   16000: "01e39bc056780e81"}


def test_the_rope_has_the_bits_of_the_scoped_cast():
    """Only the float64 cast is the CPU's: the rope's own ops run on the
    default device, in both forms."""
    rope = transformer.MiniMaxH3RotaryPosEmbed(16, 10000.0)
    positions = _t2va().position_ids
    assert positions.dtype == mx.float64
    with mx.stream(mx.cpu):
        cast = positions.astype(mx.float32)
        mx.eval(cast)
    want = rope(cast)
    got = rope(positions)
    assert all(g.dtype == w.dtype and mx.array_equal(g, w)
               for g, w in zip(got, want))


SITES = {
    "t2va": _t2va,
    "ref2va": LAYOUTS["ref2va"][0],
    "audio filter": lambda: audio_vae.kaiser_sinc_filter1d(0.25, 0.3, 12),
    "resampling kernel": lambda: processing._sinc_resample_kernel(44100, 32000),
    "rope": lambda: transformer.MiniMaxH3RotaryPosEmbed(16, 10000.0)(
        _POSITIONS[0]),
}
_POSITIONS: list = []


@gpu_only
@pytest.mark.parametrize("site", SITES)
def test_a_gpu_thread_beside_the_float64_work_keeps_the_gpu(monkeypatch, site):
    """Each site evaluates its float64 arrays on the CPU before it hands
    them on: the other thread reads the default device there."""
    if not _POSITIONS:
        layout = _t2va()
        _POSITIONS.append(layout.position_ids)
    seen = device_beside(monkeypatch, mx, "eval", SITES[site], times=2)
    assert all(d == mx.gpu for d in seen), seen
