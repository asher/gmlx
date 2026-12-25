"""A video run on a loaded DiT: its adapters, the noise and the denoise
loop, from text features to the final latents.

``VideoPipeline`` is the image pipeline's adapter state over a video DiT,
so a LoRA file loads, stacks and runs live as an image LoRA does
(``gmlx.image.lora``), and the ComfyUI pack's patch tables reach it the
same way. ``adapter_table`` reads LoRA files into a patch table and
``generate`` samples a clip under it.
"""

from __future__ import annotations

import dataclasses
import os
from typing import TYPE_CHECKING, Callable, cast

import mlx.core as mx

from gmlx.image.api import ImagePipeline, define_patch_table
from gmlx.image.lora import (AdapterError, UnsupportedAdapterError,
                             fit_cache, load_adapter, table_entries)
from gmlx.image.lora import install as lora_install
from gmlx.image.lora.install import linear_leaves

from . import api, layout, schedule
from .anchors import layout_rows as anchor_rows
from . import loader as video_loader

if TYPE_CHECKING:
    from gmlx.image.registry import Family

    from .registry import VideoFamily


class VideoPipeline(ImagePipeline):
    """An image pipeline whose DiT is a video DiT: ``family`` holds its
    ``VideoFamily`` and ``identified`` its ``VideoIdentified``."""

    @property
    def video_family(self) -> "VideoFamily":
        return cast("VideoFamily", self.family)


def load(path: str, *, variant: str | None = None,
         act_dtype: mx.Dtype | None = None, attention: str = "dense",
         linears: str = "file", log=print) -> VideoPipeline:
    """A pipeline over the video DiT GGUF at ``path``, as ``variant`` when
    given and the weights allow it, with the DiT's ``attention`` and
    ``linears``."""
    model, vid = video_loader.load_dit(path, variant=variant,
                                       act_dtype=act_dtype,
                                       attention=attention, linears=linears,
                                       log=log)
    return VideoPipeline(dit=model, family=cast("Family", vid.family),
                         variant=vid.variant, log=log, identified=vid)


def vet_adapter(family, config: dict, path, *, modules=None) -> None:
    """Refuse a LoRA file for ``family`` from its header alone, before any
    file of a stack loads: a file that is not a safetensors LoRA, a kind
    the family does not run, keys for another family, and with
    ``modules`` a stem on a module the DiT does not hold."""
    from gmlx.image.lora import vet_header
    from gmlx.image.lora.reader import _header_names
    from gmlx.image.vae.reader import safetensors_header

    if family.lora_map is None:
        raise AdapterError(f"{family.title} has no LoRA key map in gmlx")
    path = os.path.expanduser(str(path))
    # Raises AdapterError for a file that is not a safetensors LoRA.
    _header_names(path)
    rule = family.lora_refusal
    if rule is not None:
        header, _ = safetensors_header(path)
        why = rule(header, config)
        if why is not None:
            raise UnsupportedAdapterError(
                f"{path}: gmlx video does not run this LoRA on "
                f"{family.title}: {why[0]}", why[1])
    vet_header(path, keymap=family.lora_map(config), modules=modules)


def _vet(pipe: VideoPipeline, path) -> None:
    vet_adapter(pipe.video_family, dataclasses.asdict(pipe.dit.cfg), path,
                modules=set(linear_leaves(pipe.dit)))


def adapter_table(pipe: VideoPipeline, adapters) -> str:
    """The patch table id of LoRA files at their strengths, ``adapters``
    as (path, strength) pairs; the empty table for none. Each file's
    warnings go to the pipeline's log."""
    adapters = [(path, float(strength)) for path, strength in adapters]
    for path, _ in adapters:
        _vet(pipe, path)
    fit_cache(pipe, [path for path, _ in adapters])
    loaded = []
    for path, strength in adapters:
        ad = load_adapter(pipe, path, hold=loaded)
        for w in ad.warnings:
            pipe.log(f"warning: {w}")
        loaded.append((ad, strength))
    return define_patch_table(pipe, table_entries(loaded))


def noise(pipe: VideoPipeline, frames: int, width: int, height: int,
          seed: int) -> tuple[mx.array, mx.array]:
    """Normal video and audio noise of a clip, from ``seed``."""
    vshape, ashape = pipe.video_family.latent_shapes(frames, width, height)
    kv, ka = mx.random.split(mx.random.key(seed))
    return (mx.random.normal(vshape, key=kv),
            mx.random.normal(ashape, key=ka))


def generate(pipe: VideoPipeline, features: mx.array, *, frames: int,
             width: int, height: int, steps: int, shifts: dict,
             seed: int | None = None, start: tuple | None = None,
             table: str | None = None, sigmas: dict | None = None,
             on_step: Callable | None = None, anchors: tuple = (),
             spans: tuple = (), anchor_noise=None,
             pacer: Callable | None = None,
             est_bytes: float | None = None,
             check_memory: bool = True,
             ) -> tuple[mx.array, mx.array]:
    """The video (1, C, T, H, W) and audio (1, C, 2, T) latents of a clip
    from encoder ``features`` (1, L, text dim), sampled under patch table
    ``table`` from the noise of ``seed``, or from ``start`` as (video,
    audio) noise, on ``sigmas`` per stream when given (``api.sample``),
    else on the variant's trained timesteps when ``steps`` is their count.
    The text rows run once, under the same table. ``anchors`` are placed
    anchors, whose rows take their noise from ``seed`` or from
    ``anchor_noise`` (``anchors.augment``), and ``spans`` the vision spans
    of the features' prompt. ``pacer`` runs at each pause point inside a
    forward (``api.sample``). The default evaluates on the clip's rows, at
    every point from ``api.EVAL_ROWS`` rows, and an ``api.Budget`` keeps
    that rule with its ``on_point`` at every point, as a server's job
    stops and gives chat its share."""
    fam = pipe.video_family
    if check_memory:
        from gmlx.memory.policy import check_stage

        check_stage(float(est_bytes or 0.0), "video.denoise")
    dim = int(pipe.dit.cfg.text_dim)
    if features.ndim != 3 or features.shape[0] != 1 \
            or features.shape[1] == 0 or features.shape[2] != dim:
        raise ValueError(f"features {tuple(features.shape)} are not one "
                         f"prompt's encoder rows (1, L, {dim})")
    vshape, ashape = fam.latent_shapes(frames, width, height)
    if start is None:
        if seed is None:
            raise ValueError("generate takes a seed or start latents")
        start = noise(pipe, frames, width, height, seed)
    xv, xa = start
    if tuple(xv.shape) != vshape or tuple(xa.shape) != ashape:
        raise ValueError(f"start latents {tuple(xv.shape)} and "
                         f"{tuple(xa.shape)} are not the {frames}-frame "
                         f"{width}x{height} shapes {vshape} and {ashape}")
    lay = layout.pack(fam.timeline, int(features.shape[1]), vshape[2],
                      vshape[3], vshape[4], ashape[3],
                      anchor_rows(anchors), spans)
    model = pipe.dit
    cond_video, cond_audio = (), ()
    if anchors:
        if seed is None and anchor_noise is None:
            raise ValueError("anchors take a seed or their noise")
        cond_video, cond_audio = model.cond_rows(
            anchors, 0 if seed is None else seed, noise=anchor_noise)
    rungs = fam.rungs(pipe.variant, steps)
    if sigmas is None and rungs:
        sigmas = schedule.stream_sigmas(steps, shifts, rungs)
    tid = pipe.default_table if table is None else table
    if tid not in pipe.patch_tables:
        raise ValueError(f"unknown patch table {table!r}")
    prev = lora_install.activate(pipe, tid)
    try:
        text = model.caption(features)
        mx.eval(text)
        paced = {} if pacer is None else {"pacer": pacer}
        return api.sample(model, xv, xa, text, lay, steps=steps,
                          shifts=shifts, sigmas=sigmas, on_step=on_step,
                          cond_video=cond_video, cond_audio=cond_audio,
                          **paced)
    finally:
        lora_install.restore(pipe, prev)
