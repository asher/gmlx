"""Image models in the serve residency pool.

An image entry holds a ``ServedImage``: the pipeline that the image
``load`` built, with the plan it was priced by and its configured
adapters. Every load, forward and release of an image model runs on one
worker thread, ``image-worker``, since MLX streams are per thread and
the arrays of a pipeline belong to the thread that made them. Jobs run
one at a time in the order they come, and interleave with chat decode.

The pool counts an entry at its weights plus an activation reserve: the
peak of one image at the entry's default size, from the image memory
plan. With the text encoder released after each encode, that is the
larger of the encode phase and the denoise phase, not their sum. An
entry whose encoder does not fit beside its DiT is staged as the image
command stages a load: each encode that the cache does not hold lets
the DiT and the VAE go and loads the encoder alone, and the next call
that reads them loads them again, so encodes back to back load them
once. The routes read what they check of the DiT and the VAE before any
work from the entry, which keeps it from the load. Its caches take the
room its image leaves, up to their bounds, and the step routes' tensor
cache keeps room for one uploaded cond of the family's priced text rows
at any share.
"""

from __future__ import annotations

import contextlib
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any

# The largest image a request makes: its pixels and its longer side.
from gmlx.image.registry import MAX_PIXELS, MAX_SIDE

from .subservice import SingleWorker, media_job

_log = logging.getLogger(__name__)

# Each job runs on the fine caps with the wired limit at 0, whatever a chat
# turn left (subservice.media_job).
WORKER = SingleWorker("image-worker", scope=media_job)

# encoder_release auto keeps the encoder while the whole entry fits in
# this share of the working budget.
_KEEP_SHARE = 0.8
_DEFAULT_SIZE = (1024, 1024)        # width, height


@dataclass(frozen=True)
class EntryPlan:
    footprint: int                  # weights and the activation reserve
    keep_encoder: bool              # the encoder stays loaded between encodes
    family: str
    variant: str
    size: tuple                     # default (width, height)
    cfg: float
    # Each encode runs with the DiT and the VAE out of memory: the owned
    # encoder loads, encodes and goes, and the next reader of the DiT and
    # the VAE loads them again.
    staged: bool = False
    cache_share: float = 1.0        # of each cache's configured bound
    tensor_floor: int = 0           # step tensor cache bytes kept for a cond
    encoder_bytes: int = 0          # an owned encoder's, from its header
    mmproj_bytes: int = 0
    load_parts: tuple | None = None   # see memfit.plan_memory, no tower
    tower_parts: tuple | None = None  # the same with the vision tower
    int8: str = "off"               # the entry's defaults.int8


def entry_int8(spec) -> str:
    """An entry's int8 setting: its ``defaults.int8``, else off."""
    return (spec.defaults or {}).get("int8") or "off"


def parse_int8(value) -> str | None:
    """A request's ``int8`` field: None when it is not sent, else one of
    ``int8.INT8``. Raises ValueError for any other value."""
    from gmlx.image.int8 import int8_parts

    if value is not None:
        int8_parts(value)
    return value


def request_int8(served, sent: str | None) -> str:
    """The int8 setting a request or a step on ``served`` runs: ``sent``,
    else the entry's. Raises ValueError for a value whose linears differ
    from the entry's, or that the family, this install or Mac does not
    run."""
    from gmlx.image.int8 import int8_request_refusal
    from gmlx.image.registry import int8_refusal

    entry = getattr(getattr(served, "plan", None), "int8", "off")
    if sent is None:
        return entry
    pipe = served.pipe
    why = (int8_request_refusal(entry, sent)
           or int8_refusal(pipe.family, pipe.variant, sent))
    if why:
        raise ValueError(why)
    return sent


def set_int8(served, int8: str | None) -> None:
    """Set the loaded DiT's attention for one request or step from
    ``int8``, else the entry's setting, on a family with int8 attention.
    Each request and step sets it, so none runs at the attention the last
    one left."""
    from gmlx.image.int8 import int8_parts

    if getattr(served.pipe.family, "int8_attention", False):
        served.pipe.dit.attention = int8_parts(
            int8 or getattr(served.plan, "int8", "off"))[0]


@dataclass(frozen=True)
class DitFacts:
    """What the routes read of the DiT and the VAE before their work runs
    on the worker, kept from the load. A staged entry's DiT and VAE are
    out from an encode until the next call on the worker that reads them,
    and the handlers run beside the worker, so they read these."""
    act_dtype: Any                  # the DiT's activation dtype
    vae_dtype: Any                  # the VAE's
    size_multiple: int              # of an image's width and height
    flow_map: bool                  # the DiT is a flow map
    ref_cache: bool                 # the DiT keeps a cache of reference K and V
    blocks: int | None              # the blocks a step may skip, None for none
    reads_target: bool = False      # the DiT reads the sigma a step goes to
    head_bank: int = 0              # the step heads a step may name, 0 for none


def dit_facts(pipe) -> DitFacts:
    """The DitFacts of a pipeline with its DiT and VAE loaded."""
    dit = pipe.dit
    return DitFacts(act_dtype=dit.act_dtype,
                    vae_dtype=getattr(pipe.vae, "dtype", None),
                    size_multiple=int(pipe.size_multiple),
                    flow_map=bool(getattr(dit.cfg, "flow_map", False)),
                    ref_cache=hasattr(dit, "extract"),
                    blocks=(len(dit.layers)
                            if getattr(dit, "skips_blocks", False) else None),
                    reads_target=bool(getattr(dit, "reads_target", False)),
                    head_bank=int(getattr(dit, "head_bank", 0) or 0))


@dataclass(eq=False)
class ServedImage:
    """What an image entry holds: the pipeline, the resolved config entry,
    the plan it was priced by, the facts of its DiT and VAE and its
    configured adapters as (adapter, strength) rows."""
    pipe: Any
    spec: Any
    plan: EntryPlan
    facts: DitFacts
    adapters: list = field(default_factory=list)
    # The footprint's term for the own LoRAs: 2x the files, the pairs and
    # the default table's built factors, beyond which the pool books
    # their excess.
    lora_own_term: int = 0

    def cache_figures(self) -> tuple:
        """(adapter bytes, cache bytes, cache room) beside weights."""
        return cache_figures(self.pipe)


def family_matches(name: str, family, variant: str) -> bool:
    """Whether a configured ``family`` value names this family, as
    ``registry.names_family`` reads it."""
    from gmlx.image.registry import names_family
    return names_family(name, family, variant)


def default_size(spec, defaults) -> tuple:
    """(width, height) of a request that names no size."""
    size = (spec.defaults or {}).get("size")
    if size:
        w, _, h = str(size).partition("x")
        return int(w), int(h)
    return tuple(defaults.size) if defaults is not None else _DEFAULT_SIZE


# The bytes each cache of an image model may hold: conditionings and
# reference latents (tensor), and the optional cap on request adapter
# pairs and built patch tables (adapter), None when unset. server.image
# sets them; an entry books each tensor cache at its bound, and the pool
# books LoRA bytes at the turn of the job that reads or builds them. The
# step routes keep one cache of uploaded tensors for the server (steps),
# which each image entry books too; their uploaded adapter matrices are
# admitted before their bodies are read.
_CACHE_BYTES: dict = {"tensor": 64 << 20, "adapter": None,
                      "steps": 64 << 20}


def configure_caches(settings) -> None:
    """Take the cache bounds of ``server.image``, and log the cap on
    request LoRAs when one is set."""
    _CACHE_BYTES["tensor"] = int(settings.tensor_cache_mb) << 20
    amb = settings.adapter_cache_mb
    _CACHE_BYTES["adapter"] = None if amb is None else int(amb) << 20
    if amb is not None:
        _log.info("server.image.adapter_cache_mb: %d caps each image "
                  "model's request LoRAs at %d MiB; remove the key to let "
                  "LoRAs use free memory", int(amb), int(amb))
    _CACHE_BYTES["steps"] = (_CACHE_BYTES["tensor"]
                             if getattr(settings, "steps_api", True) else 0)


def run_state_bytes() -> int:
    """Reference K and V bytes held by active step-route runs."""
    from .image_steps import STATE

    with STATE.lock:
        runs = list(STATE.runs.values())
    return sum(c.nbytes for r in runs for c in list(r.ref_cache.values()))


def _steps_cache_bytes() -> int:
    """What the step routes' caches hold now, the reference K and V of
    their runs too."""
    from .image_steps import STATE

    return STATE.tensors.bytes + STATE.adapters.bytes + run_state_bytes()


def cache_figures(pipe) -> tuple:
    """(adapter bytes, cache bytes, cache room) of a served pipeline."""
    caches = (
        pipe.conditionings,
        pipe.captions,
        pipe.modulations,
        pipe.reference_latents,
    )
    return (
        pipe.adapters.bytes + pipe.tables.bytes,
        sum(c.bytes for c in caches),
        sum(c.max_bytes for c in caches),
    )


def held_bytes(pipe) -> tuple:
    """(adapters, caches) a served pipeline holds beside its weights, as a
    request's plan counts them: its LoRA pairs and patch tables, and its
    conditioning and modulation caches with the step routes' caches."""
    return (pipe.adapters.bytes + pipe.tables.bytes,
            pipe.conditionings.bytes + pipe.modulations.bytes
            + _steps_cache_bytes())


def _live_conds() -> set:
    """The keys of the conditionings of the step routes' runs, whose
    states a shed takes after those of finished work."""
    from .image_steps import STATE

    with STATE.lock:
        runs = list(STATE.runs.values())
    return {k for r in runs for k in r.conds}


def cache_bytes() -> tuple:
    """(tensor, adapter) bytes each cache of an image model may hold."""
    return _CACHE_BYTES["tensor"], _CACHE_BYTES["adapter"]


def bound_caches(pipe, configured: int = 0, share: float = 1.0) -> None:
    """Bound the tensor caches of a served pipeline at ``share`` of their
    configured bounds, and its pair and tables caches at the
    ``configured`` bytes of the entry's own adapters plus the optional
    cap, or no bound with none. The pool's ledger counts each request
    LoRA byte, and each turn bounds those two at what it booked
    (``bound_lora``)."""
    from gmlx.image.lora import install

    from .image_steps import UNBOUNDED

    tensor, cap = cache_bytes()
    tensor = int(tensor * share)
    pipe.conditionings.max_bytes = tensor
    pipe.reference_latents.max_bytes = tensor
    room = UNBOUNDED if cap is None else cap
    pipe.adapters.max_bytes = room + int(configured)
    pipe.tables.max_bytes = room + int(configured)
    install.shed_to_bounds(pipe)


# The (cache share, tensor floor) of each loaded entry, by id of its
# ServedImage or ServedVideo. The step routes' caches serve every entry
# and take the smallest share, and their tensor cache the largest floor.
# The image and video workers both load and release entries: the table
# and the scale it sets change together under _SHARES_LOCK.
_SHARES: dict = {}
_SHARES_LOCK = threading.Lock()


def _scale_step_caches() -> None:
    """Scale the step routes' caches to the table; under _SHARES_LOCK."""
    from .image_steps import STATE

    shares = list(_SHARES.values())
    STATE.floor_tensors(max((f for _s, f in shares), default=0))
    STATE.scale_caches(min((s for s, _f in shares), default=1.0))


def set_share(served, share: float, floor: int) -> None:
    """Enter a loaded entry's cache share and tensor floor, and scale the
    step routes' caches to the table."""
    with _SHARES_LOCK:
        _SHARES[id(served)] = (share, floor)
        _scale_step_caches()


def drop_share(served) -> None:
    """Take a released entry out of the table, and scale the step routes'
    caches to what is left."""
    with _SHARES_LOCK:
        if _SHARES.pop(id(served), None) is not None:
            _scale_step_caches()


# The grid of cache shares an entry is fitted on.
SHARE_STEPS = 64


def fit_share(price, budget):
    """(footprint, cache share) of an entry whose peak with each tensor
    cache at ``share`` of its bound is ``price(share)``, or None when it
    does not fit with them empty. Each takes the room the work leaves, up
    to its bound. LoRA bytes are booked at the job's turns, outside it."""
    full = price(1.0)
    if budget is None or full <= budget:
        return full, 1.0
    bare = price(0.0)
    if bare > budget:
        return None
    steps = SHARE_STEPS
    k = min(steps - 1, int(steps * (budget - bare) / max(1, full - bare)))
    while k > 0 and price(k / steps) > budget:
        k -= 1
    return price(k / steps), k / steps


def fit_floored(price, budget):
    """``fit_share`` of an entry whose ``price(share, kept)`` books the
    step routes' tensor cache at no less than ``kept`` bytes, and
    ``price(share)`` at its cond floor: the share the work leaves the
    caches with no floor, then the largest one under it that leaves the
    tensor cache its floor too."""
    got = fit_share(lambda share: price(share, 0), budget)
    if got is None or budget is None:
        return got
    k = round(got[1] * SHARE_STEPS)
    while k >= 0 and price(k / SHARE_STEPS) > budget:
        k -= 1
    return (price(k / SHARE_STEPS), k / SHARE_STEPS) if k >= 0 else None


def _load_figures(spec, act) -> dict:
    """What the loads of an entry's parts hold over what stays resident,
    from their headers, as the image command counts them: the 16-bit
    cast of the DiT or its int8 conversion at the entry's int8 setting,
    and each part loaded with the others or alone."""
    from gmlx.commands.image_preflight import (dit_transient, int8_transient,
                                               load_transient)

    enc, vae, tower = spec.encoder, spec.vae, None
    if enc is not None:
        tower = spec.encoder_mmproj
    cast = max(dit_transient(str(spec.path), act.dit),
               int8_transient(str(spec.path), entry_int8(spec)))
    later = max(load_transient(None, vae, None), cast)
    return {"peak": max(load_transient(enc, vae, tower), cast),
            "text_peak": max(load_transient(enc, vae, None), cast),
            "parts": (load_transient(enc, None, None), later),
            "tower_parts": (load_transient(enc, None, tower), later)}


def entry_plan(spec) -> EntryPlan:
    """The footprint of an image entry and whether it keeps its encoder,
    from the headers of its files. Raises for a file that is no image
    model, a family the config does not name, and an entry that cannot
    hold one image of its default size in the working budget."""
    from gmlx.image import memfit
    from gmlx.image.api import (_header_bytes, _int8_bytes, check_sampling,
                                check_steps, sampler_defaults)
    from gmlx.image.dtypes import image_activation
    from gmlx.image.loader import identify_dit
    from gmlx.memory.ceiling import overcommit, working_budget_bytes
    from gmlx.video.memfit import gib

    from gmlx.image.fingerprint import ImageModelError

    try:
        ident = identify_dit(spec.path, variant=spec.variant)
    except ImageModelError as e:
        raise ImageModelError(f"image model {spec.id!r}: {e}") from None
    fam = ident.family
    if spec.family and not family_matches(spec.family, fam, ident.variant):
        raise ImageModelError(
            f"image model {spec.id!r}: {os.path.basename(spec.path)} is a "
            f"{fam.title} DiT, not the configured family {spec.family!r}")
    why = fam.variant_needed(ident.variant)
    if why:
        raise ImageModelError(f"image model {spec.id!r}: {why}")
    from gmlx.image.int8 import int8_parts
    from gmlx.image.registry import int8_fallback, int8_refusal

    int8 = entry_int8(spec)
    why = int8_refusal(fam, ident.variant, int8)
    if why:
        raise ImageModelError(f"image model {spec.id!r}: defaults.int8: "
                              f"{why}")
    attention, linears = int8_parts(int8)
    check_parts(spec, fam)
    steps = (spec.defaults or {}).get("steps")
    if steps is not None:
        try:
            check_steps(fam, ident.variant, steps)
        except ValueError as e:
            raise ImageModelError(
                f"image model {spec.id!r}: defaults.steps: {e}") from None
    defaults = sampler_defaults(fam.name, ident.variant)
    width, height = default_size(spec, defaults)
    from gmlx.image.registry import size_refusal

    why = size_refusal(fam, width, height)
    if why:
        raise ImageModelError(f"image model {spec.id!r}: defaults.size {why}")
    cfg = (spec.defaults or {}).get("guidance")
    if cfg is None:
        cfg = defaults.cfg if defaults is not None else 1.0
    flow_map = bool(ident.config.get("flow_map"))
    sampler = (spec.defaults or {}).get("sampler") or "euler"
    for name, args in (("guidance", (float(cfg),)),
                       ("sampler", (1.0, sampler))):
        try:
            check_sampling(fam, ident.variant, flow_map, *args)
        except ValueError as e:
            raise ImageModelError(
                f"image model {spec.id!r}: defaults.{name}: {e}") from None
    act = image_activation(fam.name)
    tensor_cache, _cap = cache_bytes()
    own = [2 * os.path.getsize(p) for p, _ in spec.adapters]
    caches = 2 * tensor_cache + _CACHE_BYTES["steps"]
    dit = _header_bytes(spec.path, "dit") + _int8_bytes(spec.path, int8)
    vae = _header_bytes(spec.vae, "vae")
    enc = mmproj = 0
    if spec.encoder is not None:
        enc = _header_bytes(spec.encoder, "encoder")
        mmproj = _header_bytes(spec.encoder_mmproj, "mmproj")
    load = _load_figures(spec, act)
    budget = working_budget_bytes()
    # The step routes' tensor cache keeps room for one cond of the priced
    # rows, the f32 encoder features a client uploads, at any share.
    floor = (min(memfit.cond_bytes(fam.name, ident.config), tensor_cache)
             if _CACHE_BYTES["steps"] else 0)

    def common(share: float, cond: int) -> dict:
        return dict(adapters=own, attention=attention, linears=linears,
                    family=fam.name, height=height, width=width, cfg=cfg,
                    dtype=act.dit, vae_dtype=act.vae, overcommit=True,
                    cache_bytes=int(caches * share)
                    + max(0, cond - int(tensor_cache * share)))

    def kept(share: float, cond: int = floor):
        return memfit.plan_memory(dit, enc, vae, mmproj,
                                  encoder_owned=False,
                                  load_peak=load["peak"],
                                  **common(share, cond))

    def price(mode: str, share: float, cond: int = floor) -> int:
        """The peak of an image at the default size, as serve runs it in
        ``mode``, with each cache at ``share`` of its bound and the step
        routes' tensor cache with room for ``cond`` bytes."""
        if mode == "keep":
            return kept(share, cond).peak
        if mode == "release":
            # The encoder loads for each encode beside the DiT and the VAE,
            # and is gone before the first step.
            keep = kept(share, cond)
            alone = memfit.plan_memory(dit, 0, vae, **common(share, cond))
            return max(keep.phases["encode"], keep.phases.get("load", 0),
                       alone.peak)
        # The encoder loads alone for each encode, without its vision
        # tower unless the request has reference images, and the DiT and
        # the VAE load again after it.
        return memfit.plan_memory(dit, enc, vae, 0, encoder_owned=True,
                                  load_peak=load["text_peak"],
                                  load_parts=load["parts"],
                                  **common(share, cond)).peak

    def mode_of(release: str) -> str:
        if not enc or release == "never":
            return "keep"
        if release == "auto" and (budget is None
                                  or kept(1.0).peak <= _KEEP_SHARE * budget):
            return "keep"
        if budget is None or price("release", 1.0) <= budget:
            return "release"
        return "staged"

    def fitted(mode: str):
        return fit_floored(lambda share, cond=floor: price(mode, share, cond),
                           budget)

    mode = mode_of(spec.encoder_release)
    got = fitted(mode)
    if got is None and overcommit():
        got = price(mode, 1.0), 1.0
    if got is None:
        # An entry is refused only against known simultaneous phase weights.
        assert budget is not None
        need = price(mode, 0.0)
        adp = sum(own)
        if mode == "staged":
            known_weights = max(enc + mmproj + adp, dit + vae + adp)
        else:
            known_weights = dit + vae + enc + mmproj + adp
        hint = "use a smaller quant of the DiT or of the text encoder"
        if linears == "int8":
            hint += f", or defaults.int8 {int8_fallback(fam)}"
        if spec.encoder_release == "never" and enc and fitted(
                mode_of("auto")) is not None:
            hint = "set encoder_release: auto"
        msg = (
            f"image model {spec.id!r} needs {gib(need, True)} GiB "
            f"for one {width}x{height} image, over the working budget of "
            f"{gib(budget, False)} GiB. Set a smaller defaults.size, or "
            f"{hint}. GMLX_OVERCOMMIT=1 overrides."
        )
        if known_weights > budget:
            raise memfit.ImageMemoryError(msg)
        _log.warning("[memory] image entry estimate exceeds budget; proceeding: %s", msg)
        got = min(need, int(known_weights)), 0.0
    footprint, share = got
    return EntryPlan(footprint=int(footprint), keep_encoder=mode == "keep",
                     family=fam.name, variant=ident.variant,
                     size=(width, height), cfg=float(cfg),
                     staged=mode == "staged", cache_share=share,
                     tensor_floor=floor,
                     encoder_bytes=int(enc), mmproj_bytes=int(mmproj),
                     load_parts=load["parts"],
                     tower_parts=load["tower_parts"], int8=int8)


def check_parts(spec, fam) -> None:
    """Refuse a VAE of another family, and an owned encoder or mmproj that
    is not the family's, from their headers. The pool prices an entry
    before it evicts anything, so a part that would fail at load is
    refused while the residents stay."""
    from gmlx.image.text_encoder import (
        _header_view,
        check_encoder_file,
        check_mmproj_file,
        encoder_spec,
    )
    from gmlx.image.vae import reader

    own = reader.vae_row(fam.name).own_names
    reader.identify(reader.read_header(str(spec.vae), own_names=own),
                    fam.name)
    if spec.encoder is not None:
        enc = encoder_spec(fam)
        check_encoder_file(_header_view(str(spec.encoder)), enc)
        if spec.encoder_mmproj is not None:
            check_mmproj_file(_header_view(str(spec.encoder_mmproj)), enc)


def entry_footprint(spec) -> int:
    return entry_plan(spec).footprint


def _log_line(*parts) -> None:
    _log.info(" ".join(str(p) for p in parts))


def _load(spec) -> ServedImage:
    from gmlx.image import api, lora

    plan = entry_plan(spec)
    # A shared encoder is a chat model of the pool, which this entry does
    # not load; its footprint is counted there. An owned encoder loads
    # here, and one the plan does not keep is released after each encode
    # and loaded again for the next. A staged entry loads its encoder at
    # its first encode.
    owned = spec.encoder if not plan.staged else None
    pipe = api.load(spec.path, text_encoder=owned, vae=spec.vae,
                    mmproj=spec.encoder_mmproj if owned else None,
                    memory="off", variant=spec.variant, int8=plan.int8,
                    log=_log_line)
    served = ServedImage(pipe=pipe, spec=spec, plan=plan,
                         facts=dit_facts(pipe))
    try:
        rows = []
        if spec.adapters:
            lora.fit_cache(pipe, [path for path, _ in spec.adapters])
            for path, strength in spec.adapters:
                ad = lora.load_adapter(pipe, path, hold=rows)
                for w in ad.warnings:
                    _log.warning("image model %s: %s", spec.id, w)
                rows.append((ad, strength))
            if pipe.encoder is not None:
                lora.apply_text_adapters(pipe, rows)
            pipe.default_table = api.define_patch_table(
                pipe, lora.table_entries(rows))
            # A request's pairs never shed the entry's own.
            pipe.adapters.keep(_pair_keys(rows))
        served.lora_own_term = sum(2 * os.path.getsize(p)
                                   for p, _ in spec.adapters)
        bound_caches(pipe, served.lora_own_term, plan.cache_share)
        set_share(served, plan.cache_share, plan.tensor_floor)
    except BaseException:
        # The pipeline loaded and an adapter failed: free it here, as the
        # pool never holds it.
        del pipe
        _release([served])
        raise
    served.adapters = rows
    return served


def reserved_worker():
    """Hold the image worker for the calling thread, as
    :meth:`SingleWorker.reserved` does."""
    return WORKER.reserved()


def worker_reserved() -> bool:
    """True when the calling thread holds the image worker or is the
    worker itself, so a release from it runs at once instead of
    queueing."""
    return WORKER.held()


def _on_worker(fn, *args):
    """``fn`` on the image worker: inline on the worker itself, where a
    turn's eviction releases a pipeline, or in the caller's hold."""
    return WORKER.run(fn, *args)


def load_on_worker(spec) -> ServedImage:
    """Load an image entry on the image worker and wait for it."""
    return _on_worker(_load, spec)


def _release(box: list) -> None:
    served = box.pop() if box else None
    if served is None:
        return
    drop_share(served)
    pipe, served.pipe = served.pipe, None
    if pipe is not None:
        from gmlx.image.lora import install

        # The patch state outlives the pipeline when another one shares
        # its DiT: the built tables it holds go with the caches.
        install.drop_built(pipe)
        enc = pipe.encoder
        if enc is not None:
            enc.release()           # an owned encoder; a borrowed one stays
        for cache in (pipe.conditionings, pipe.captions, pipe.modulations,
                      pipe.adapters, pipe.tables, pipe.reference_latents):
            cache.clear()
    del pipe, served
    import gc

    gc.collect()
    import mlx.core as mx

    mx.clear_cache()


def release_on_worker(box: list) -> None:
    """Drop the pipeline in ``box``, a one-item list, on the image worker,
    after the jobs queued before it, and return its memory."""
    _on_worker(_release, box)


# Requests: the OpenAI image fields mapped onto the image primitives.

OUTPUT_FORMATS = ("png", "jpeg", "webp")
QUALITIES = ("low", "medium", "high", "auto")
_QUALITY_ALIASES = {"standard": "medium", "hd": "high"}
BACKGROUNDS = ("transparent", "opaque", "auto")
RESPONSE_FORMATS = ("b64_json", "url")
MAX_N = 10
MAX_PARTIALS = 3
MAX_REFS = 16
# The most steps a request runs, by steps or by sigmas.
MAX_STEPS = 200
# Model names an OpenAI client sends that mean the default image model.
_ALIAS_PREFIXES = ("gpt-image-", "dall-e-", "chatgpt-image")
# Accepted and ignored, with one warning line.
IGNORED_FIELDS = frozenset({"moderation", "style", "input_fidelity", "user"})
# Fields that name a file to write; refused.
REFUSED_FIELDS = ("output_path", "output_dir")
# The instruction of a variation on a family that edits by reference.
VARIATION_PROMPT = "Make a variation of this image."
_MIME = {"png": "image/png", "jpeg": "image/jpeg", "webp": "image/webp"}


class ImageRequestError(Exception):
    """A request the image routes refuse, with its HTTP status and the
    OpenAI error fields."""

    def __init__(self, status: int, message: str, *, param: str | None = None,
                 code: str | None = None,
                 err_type: str = "invalid_request_error",
                 headers: dict | None = None):
        super().__init__(message)
        self.status = status
        self.param = param
        self.code = code
        self.err_type = err_type
        self.headers = headers or {}


def _bad(message: str, param: str | None = None, **kw) -> ImageRequestError:
    return ImageRequestError(400, message, param=param, **kw)


@dataclass
class ImageRequest:
    """One parsed request of the generations, edits or variations route."""
    route: str
    model: str = ""
    prompt: str = ""
    n: int = 1
    size: tuple | None = None          # (width, height), None for auto
    quality: str = "auto"
    steps: int | None = None
    seed: int | None = None
    guidance: float | None = None
    sampler: str | None = None
    negative_prompt: str | None = None
    strength: float | None = None
    background: str = "auto"
    output_format: str = "png"
    compression: int | None = None
    response_format: str = "b64_json"
    stream: bool = False
    partial_images: int = 0
    adapters: list = field(default_factory=list)   # (id, strength)
    images: list = field(default_factory=list)     # uint8 (H, W, 3 or 4)
    mask: Any = None                               # uint8 (H, W, 4)
    ignored: set = field(default_factory=set)
    # The references of a family that prepares them together, with crop.
    refs: Any = None
    # The request's prompt_upsampling, None when it gives none, and the
    # caption the upsampler wrote for the prompt, None when it runs as
    # typed.
    prompt_upsampling: bool | None = None
    revised_prompt: str | None = None
    # The request's int8 setting, None for the entry's.
    int8: str | None = None
    # The request's sigmas, None when it gives none, and the schedule the
    # job runs (gmlx.image.lora.schedule.Resolved), set by
    # request_schedule.
    sigmas: tuple | None = None
    schedule: Any = None


def default_model_field(model) -> str:
    """The model field with the OpenAI model names that mean the default
    image model turned into an empty field."""
    name = str(model or "").strip()
    if name in ("", "default") or name.startswith(_ALIAS_PREFIXES):
        return ""
    return name


def _int(fields: dict, name: str, lo: int, hi: int) -> int | None:
    v = fields.get(name)
    if v is None or v == "":
        return None
    try:
        if isinstance(v, bool) or (isinstance(v, float) and not v.is_integer()):
            raise ValueError
        i = int(v)
    except (TypeError, ValueError):
        raise _bad(f"{name} must be an integer", name) from None
    if not lo <= i <= hi:
        raise _bad(f"{name} must be from {lo} to {hi}, not {i}", name)
    return i


def _float(fields: dict, name: str, lo: float, hi: float) -> float | None:
    v = fields.get(name)
    if v is None or v == "":
        return None
    try:
        if isinstance(v, bool):
            raise ValueError
        x = float(v)
    except (TypeError, ValueError):
        raise _bad(f"{name} must be a number", name) from None
    if not (lo <= x <= hi):
        raise _bad(f"{name} must be from {lo:g} to {hi:g}, not {x:g}", name)
    return x


def _bool(fields: dict, name: str) -> bool:
    v = fields.get(name)
    if isinstance(v, bool):
        return v
    if v is None or v == "":
        return False
    text = str(v).strip().lower()
    if text in ("true", "1"):
        return True
    if text in ("false", "0"):
        return False
    raise _bad(f"{name} must be true or false", name)


def _opt_bool(fields: dict, name: str) -> bool | None:
    v = fields.get(name)
    return None if v is None or v == "" else _bool(fields, name)


def _choice(fields: dict, name: str, allowed, default: str) -> str:
    v = fields.get(name)
    if v is None or v == "":
        return default
    text = str(v).strip().lower()
    if text not in allowed:
        raise _bad(f"{name} must be one of {', '.join(allowed)}, not {v!r}",
                   name)
    return text


def parse_size(value, family=None) -> tuple | None:
    """``WxH`` as (width, height), or None for ``auto`` and no value. A
    size is held to the limits of ``family``, the entry's, where it sets
    its own, else to the image limits."""
    if value is None or value == "" or str(value).strip().lower() == "auto":
        return None
    w, sep, h = str(value).strip().lower().partition("x")
    try:
        if not sep:
            raise ValueError
        size = int(w), int(h)
    except ValueError:
        raise _bad(f"size must be WxH or auto, not {value!r}", "size") from None
    if min(size) <= 0:
        raise _bad(f"size {value!r} is not a positive width and height", "size")
    from gmlx.image.registry import limited, limits_text, size_refusal

    if limited(family):
        why = size_refusal(family, *size)
        if why:
            raise _bad(f"size {why}", "size")
    elif not _in_limits(size):
        raise _bad(f"size {size[0]}x{size[1]} is over {limits_text(None)}",
                   "size")
    return size


def _in_limits(size) -> bool:
    return size[0] * size[1] <= MAX_PIXELS and max(size) <= MAX_SIDE


# The family of each configured entry a request names, by (id, load
# signature), for its size limits at parse time; a reload clears it.
_FAMILIES: dict = {}
_FAMILIES_LOCK = threading.Lock()


def clear_request_families() -> None:
    with _FAMILIES_LOCK:
        _FAMILIES.clear()


def request_family(model_field):
    """The family of the entry a request's ``model`` field names: its
    configured ``family``, else its DiT header's. None with no config, or
    when the entry does not resolve or its DiT does not identify, which
    acquire then refuses as it does."""
    from gmlx.image.loader import identify_dit
    from gmlx.image.registry import family_named

    from . import bridge_vlm

    try:
        _path, spec = bridge_vlm.resolve_image_request(model_field)
        key = (spec.id, spec.load_signature())
    except Exception:  # noqa: BLE001 - acquire answers every resolve failure
        return None
    with _FAMILIES_LOCK:
        if key in _FAMILIES:
            return _FAMILIES[key]
    try:
        fam = family_named(spec.family) if spec.family else None
        if fam is None:
            fam = identify_dit(spec.path, variant=spec.variant).family
    except Exception:  # noqa: BLE001 - acquire answers every identify failure
        return None
    with _FAMILIES_LOCK:
        _FAMILIES[key] = fam
    return fam


def _adapters(value) -> list:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        import json

        try:
            value = json.loads(value)
        except ValueError:
            raise _bad("adapters must be a list of {id, strength}",
                       "adapters") from None
    if not isinstance(value, list):
        raise _bad("adapters must be a list of {id, strength}", "adapters")
    rows = []
    for item in value:
        if isinstance(item, str):
            item = {"id": item}
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) \
                or not item["id"].strip():
            raise _bad("each adapter is {id, strength}, with id a string",
                       "adapters")
        unknown = set(item) - {"id", "strength"}
        if unknown:
            raise _bad(f"adapter fields {sorted(unknown)} are unknown; an "
                       "adapter is {id, strength}", "adapters")
        st = _float(item, "strength", -100.0, 100.0)
        rows.append((item["id"].strip(), 1.0 if st is None else st))
    return rows


def _sigmas(value) -> tuple | None:
    """A request's ``sigmas``: a list of numbers, or in a form its JSON
    text or the numbers separated by commas."""
    from gmlx.image.lora.schedule import ScheduleError, check_sigmas

    if value is None or value == "":
        return None
    if isinstance(value, str):
        import json

        try:
            value = json.loads(value if value.lstrip().startswith("[")
                               else f"[{value}]")
        except ValueError:
            raise _bad("sigmas must be a list of numbers", "sigmas") from None
    try:
        sigmas = check_sigmas(value, "sigmas")
    except ScheduleError as e:
        raise _bad(str(e), "sigmas") from None
    if len(sigmas) > MAX_STEPS + 1:
        raise _bad(f"sigmas holds {len(sigmas)} values, {len(sigmas) - 1} "
                   f"steps, and a request runs at most {MAX_STEPS} steps",
                   "sigmas")
    return sigmas


def parse_request(route: str, fields: dict) -> ImageRequest:
    """An :class:`ImageRequest` from the fields of a JSON body or of a
    multipart form, whose values are strings. Images are set by the
    caller. Raises :class:`ImageRequestError` for a field it refuses."""
    for name in REFUSED_FIELDS:
        if fields.get(name) is not None:
            raise _bad(f"{name} is not accepted by this server; use "
                       "response_format b64_json or url", name)
    rf = fields.get("response_format")
    if rf == "path":
        raise _bad("response_format 'path' is not accepted by this server; "
                   "use b64_json or url", "response_format")
    prompt = fields.get("prompt")
    if prompt is not None and not isinstance(prompt, str):
        raise _bad("prompt must be a string", "prompt")
    prompt = (prompt or "").strip()
    if route != "variations" and not prompt:
        raise _bad("prompt is required", "prompt")
    neg = fields.get("negative_prompt")
    if neg is not None and not isinstance(neg, str):
        raise _bad("negative_prompt must be a string", "negative_prompt")
    sampler = fields.get("sampler")
    if sampler not in (None, ""):
        from gmlx.config import IMAGE_SAMPLERS

        if sampler not in IMAGE_SAMPLERS:
            raise _bad(f"sampler must be one of {', '.join(IMAGE_SAMPLERS)}, "
                       f"not {sampler!r}", "sampler")
    else:
        sampler = None
    scheduler = fields.get("scheduler")
    if scheduler not in (None, "", "default"):
        raise _bad("scheduler takes only default, the variant's own "
                   "schedule", "scheduler")
    from .patches._common import body_surrogate, surrogate_message

    field = body_surrogate(fields)
    if field is not None:
        raise _bad(surrogate_message(field), field)
    try:
        int8 = parse_int8(fields.get("int8"))
    except ValueError as e:
        raise _bad(str(e), "int8") from None
    q = fields.get("quality")
    q = _QUALITY_ALIASES.get(str(q).strip().lower(), q) if q else q
    model = default_model_field(fields.get("model"))
    size = fields.get("size")
    family = None if size in (None, "") else request_family(model)
    req = ImageRequest(
        route=route,
        model=model,
        prompt=prompt,
        n=_int(fields, "n", 1, MAX_N) or 1,
        size=parse_size(size, family),
        quality=_choice({"quality": q}, "quality", QUALITIES, "auto"),
        steps=_int(fields, "steps", 1, MAX_STEPS),
        seed=_int(fields, "seed", 0, (1 << 63) - 1),
        guidance=_float(fields, "guidance", 1.0, 30.0),
        sampler=sampler,
        negative_prompt=neg,
        strength=_float(fields, "strength", 0.01, 1.0),
        background=_choice(fields, "background", BACKGROUNDS, "auto"),
        output_format=_choice(fields, "output_format", OUTPUT_FORMATS, "png"),
        compression=_int(fields, "output_compression", 0, 100),
        response_format=_choice(fields, "response_format", RESPONSE_FORMATS,
                                "b64_json"),
        stream=_bool(fields, "stream"),
        partial_images=_int(fields, "partial_images", 0, MAX_PARTIALS) or 0,
        adapters=_adapters(fields.get("adapters")),
        prompt_upsampling=_opt_bool(fields, "prompt_upsampling"),
        int8=int8,
        sigmas=_sigmas(fields.get("sigmas")),
    )
    if req.sigmas is not None and req.steps is not None \
            and req.steps != len(req.sigmas) - 1:
        raise _bad(f"steps {req.steps} disagrees with the "
                   f"{len(req.sigmas) - 1} steps of sigmas", "steps")
    if req.stream and req.n > 1:
        raise _bad("stream with n above 1 is not supported; the stream "
                   "events carry no image index", "n")
    if req.background == "transparent" and req.output_format == "jpeg":
        raise _bad("background transparent needs png or webp; jpeg holds no "
                   "alpha channel", "background")
    req.ignored = {k for k in fields if k in IGNORED_FIELDS
                   and fields[k] not in (None, "")}
    if req.compression is not None and req.output_format == "png":
        req.ignored.add("output_compression")
    return req


# What decode_image holds at its peak, by the image's header, measured on
# PNG, JPEG, GIF and WebP from 2048 to 8192 pixels square: Pillow holds
# the image loaded at the bytes it stores a pixel in, its upright copy and
# its convert at 4 bytes a pixel, and the array, the bytes it is read from
# and their copy at 3 bytes a pixel, or 4 with alpha. The decoder holds a
# byte a pixel more, a WebP 10, and each decode up to 4 MiB besides,
# priced at twice that.
_DECODER_PIXEL_BYTES = 1
_WEBP_PIXEL_BYTES = 10
_DECODE_FIXED_BYTES = 8 << 20


def decode_price(data: bytes) -> tuple[int, int, int] | None:
    """``(price, width, height)`` of image bytes: what :func:`decode_image`
    holds at its peak past them, read from the header with no decode. None
    for bytes it refuses before a decode: not an image it reads, or past
    the media pixel limit."""
    import io

    from PIL import Image

    from .patches.media_gate import MEDIA_MAX_PIXELS

    try:
        with Image.open(io.BytesIO(data),
                        formats=["PNG", "JPEG", "WEBP", "GIF"]) as im:
            w, h, mode, fmt = im.width, im.height, im.mode, im.format
            alpha = mode in ("RGBA", "LA", "PA") or (
                mode == "P" and "transparency" in im.info)
    except Exception:  # noqa: BLE001 - decode_image refuses it
        return None
    if w * h > MEDIA_MAX_PIXELS:
        return None
    stored = 1 if mode in ("1", "L", "P") else (
        2 if mode.startswith("I;16") else 4)
    per = 2 * stored + 4 + 3 * (4 if alpha else 3) + _DECODER_PIXEL_BYTES + (
        _WEBP_PIXEL_BYTES if fmt == "WEBP" else 0)
    return w * h * per + _DECODE_FIXED_BYTES, w, h


def decode_image(data: bytes, param: str):
    """Image bytes as uint8 (H, W, 3), or (H, W, 4) for an image with
    alpha, upright by its EXIF orientation. PNG, JPEG, WebP and GIF only,
    within the media pixel limit."""
    import io

    import numpy as np
    from PIL import Image, ImageOps

    from .patches.media_gate import MEDIA_MAX_PIXELS

    try:
        with Image.open(io.BytesIO(data),
                        formats=["PNG", "JPEG", "WEBP", "GIF"]) as im:
            if im.width * im.height > MEDIA_MAX_PIXELS:
                raise _bad(f"{param} is {im.width}x{im.height} pixels, over "
                           f"the limit of {MEDIA_MAX_PIXELS} pixels", param)
            im.load()
            im = ImageOps.exif_transpose(im)
            alpha = im.mode in ("RGBA", "LA", "PA") or (
                im.mode == "P" and "transparency" in im.info)
            im = im.convert("RGBA" if alpha else "RGB")
            return np.asarray(im, np.uint8).copy()
    except ImageRequestError:
        raise
    except Image.DecompressionBombError:
        raise _bad(f"{param} has too many pixels", param) from None
    except Exception:  # noqa: BLE001 - Pillow raises many types for bad data
        raise _bad(f"{param} is not a readable PNG, JPEG, WebP or GIF "
                   "image", param) from None


def resized(pixels, size: tuple, *, resample: str = "lanczos"):
    """uint8 (H, W, C) pixels at ``size`` (width, height)."""
    import numpy as np
    from PIL import Image

    if (pixels.shape[1], pixels.shape[0]) == tuple(size):
        return pixels
    mode = "RGBA" if pixels.shape[-1] == 4 else "RGB"
    how = (Image.Resampling.LANCZOS if resample == "lanczos"
           else Image.Resampling.BILINEAR)
    return np.asarray(Image.fromarray(pixels, mode).resize(tuple(size), how))


def mask_from_image(pixels, size: tuple):
    """An edit mask as (H, W) float32, 1 where the image changes: the
    pixels of the mask image with alpha below 128."""
    import numpy as np

    if pixels.shape[-1] != 4:
        raise _bad("mask must be an image with an alpha channel; its pixels "
                   "with alpha below 128 mark the region to edit", "mask")
    a = resized(pixels, size, resample="bilinear")[..., 3]
    return (a < 128).astype(np.float32)


def encode_output(pixels, fmt: str, compression: int | None = None,
                  metadata: dict | None = None) -> bytes:
    """uint8 (H, W, 3 or 4) pixels as png, jpeg or webp bytes.
    ``compression`` 0 to 100 is the jpeg and webp quality, as OpenAI's
    ``output_compression`` is, and None is 100."""
    import io
    import json

    from PIL import Image, PngImagePlugin

    im = Image.fromarray(pixels, "RGBA" if pixels.shape[-1] == 4 else "RGB")
    buf = io.BytesIO()
    if fmt == "png":
        info = None
        if metadata is not None:
            info = PngImagePlugin.PngInfo()
            info.add_text("gmlx", json.dumps(metadata, sort_keys=True))
        im.save(buf, format="PNG", pnginfo=info)
    else:
        quality = 100 if compression is None else int(compression)
        quality = max(1, min(100, quality))
        if fmt == "jpeg":
            im.convert("RGB").save(buf, format="JPEG", quality=quality)
        else:
            im.save(buf, format="WEBP", quality=quality)
    return buf.getvalue()


def mime_type(fmt: str) -> str:
    return _MIME[fmt]


# URL responses: files under a server folder, named by a 32 byte token.

class FileStore:
    """Image files for ``response_format: url``. Each file is named by a
    random 32 byte token, which is the capability to read it. Files expire
    after ``ttl_s`` seconds, and past ``max_bytes`` the oldest go first."""

    TOKEN_CHARS = 43                    # 32 bytes, url-safe base64

    def __init__(self, root: str, ttl_s: float, max_bytes: int,
                 time_fn=None):
        import threading
        import time

        self.root = root
        self.ttl_s = float(ttl_s)
        self.max_bytes = int(max_bytes)
        self._time = time_fn or time.time
        self._lock = threading.Lock()

    def _ensure(self) -> None:
        os.makedirs(self.root, mode=0o700, exist_ok=True)

    @classmethod
    def valid_name(cls, token: str, ext: str) -> bool:
        import re

        return (ext in OUTPUT_FORMATS and len(token) == cls.TOKEN_CHARS
                and re.fullmatch(r"[A-Za-z0-9_-]+", token) is not None)

    def put(self, data: bytes, ext: str) -> str:
        """Write ``data`` and return its token."""
        import secrets

        self._ensure()
        token = secrets.token_urlsafe(32)
        path = os.path.join(self.root, f"{token}.{ext}")
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL
                     | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        # The new file stays even when it alone is over the byte cap: its
        # link is the answer of the request that wrote it.
        self.sweep(keep=path)
        return token

    def path(self, token: str, ext: str) -> str | None:
        """The file of ``token``, or None when it is unknown or expired."""
        if not self.valid_name(token, ext):
            return None
        path = os.path.join(self.root, f"{token}.{ext}")
        try:
            st = os.stat(path)
        except OSError:
            return None
        if self._time() - st.st_mtime > self.ttl_s:
            return None
        return path

    def sweep(self, keep: str | None = None) -> int:
        """Remove expired files, then the oldest past the byte cap, never
        the file ``keep``. Returns how many it removed."""
        with self._lock:
            try:
                names = os.listdir(self.root)
            except OSError:
                return 0
            now = self._time()
            files = []
            for name in names:
                p = os.path.join(self.root, name)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                files.append((st.st_mtime, st.st_size, p))
            files.sort()
            removed = 0
            total = sum(size for _, size, _ in files)
            for mtime, size, p in files:
                if p == keep:
                    continue
                if now - mtime > self.ttl_s or total > self.max_bytes:
                    try:
                        os.unlink(p)
                    except OSError:
                        continue
                    removed += 1
                    total -= size
            return removed


def default_store_root(port=None, kind: str = "images") -> str:
    """The folder of the server on ``port`` for its ``kind`` of files, the
    images API's URL files or the video jobs: each server keeps its own,
    so one server's sweep never takes another's files."""
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    root = os.path.join(base, "gmlx", kind)
    return root if port is None else os.path.join(root, str(int(port)))


# The job: encode, plan, sample, decode, on the image worker.

@dataclass
class ImageJobResult:
    images: list                    # encoded bytes per image
    size: tuple                     # (width, height)
    quality: str
    usage: dict
    seeds: list
    steps: int
    run_steps: int = 0              # denoise steps per image
    image_s: float = 0.0            # sampling and decode, all images
    step_s: float = 0.0             # sampling alone, all images


class JobStopped(Exception):
    """The request's stop event or its deadline ended the job."""

    def __init__(self, timed_out: bool):
        super().__init__("timed out" if timed_out else "cancelled")
        self.timed_out = timed_out


def quality_steps(family, variant: str, quality: str) -> int | None:
    """The steps of a quality level from the family table, or None for
    auto and a variant without a table."""
    row = family.sampling_row(variant)
    if row is None or quality == "auto":
        return None
    return dict(row.quality).get(quality)


def _stride(served: ServedImage) -> int:
    return served.facts.size_multiple


def target_size(req: ImageRequest, served: ServedImage) -> tuple:
    """(width, height) of the request: its size, else the size the family
    gives its prepared references, else the first image's for an edit or
    a variation, else the entry's default. A size the request does not
    give is scaled into the family's limits, and one a limited family
    refuses is refused; the request's own size was held at parse time."""
    from gmlx.image.registry import edit_size, fit_size, size_refusal

    pipe = served.pipe
    unit = _stride(served)
    if req.size is not None:
        w, h = req.size
        if w % unit or h % unit:
            raise _bad(f"size {w}x{h}: width and height must be multiples "
                       f"of {unit}", "size")
        return w, h
    if req.refs and req.mask is None and pipe.family.edit.size is not None:
        # Each reference of a request can keep its own shape, so a thin
        # first one gives a size that is scaled into the limits.
        try:
            return edit_size(pipe.family, req.refs, unit)
        except ValueError as e:
            raise _bad(str(e), "size") from None
    if req.images:
        h, w = req.images[0].shape[:2]
        # A large image gives the largest size of its shape in the limits.
        w, h = fit_size(w, h, unit, pipe.family)
        if min(w, h) <= 0:
            raise _bad(f"image is smaller than {unit} pixels", "image")
        why = size_refusal(pipe.family, w, h)
        if why:
            raise _bad(f"the first image sizes the result: {why}; give "
                       "the request a size", "size")
        return w, h
    sched = req.schedule
    if sched is not None and sched.size is not None:
        return tuple(sched.size)
    return tuple(served.plan.size)


def _guided(req: ImageRequest, served: ServedImage) -> float:
    if req.guidance is not None:
        return float(req.guidance)
    return float(served.plan.cfg)


def _texts(req: ImageRequest, served: ServedImage) -> tuple:
    """(prompt, text, negative) of ``req`` on ``served``: the prompt, the
    variation prompt for a variation without one, the text the encoder
    reads for it, the upsampler's rewrite when there is one, and the
    negative prompt it reads, the request's or else the entry's default,
    None when guidance is off."""
    prompt = req.prompt
    if (req.route == "variations" and not prompt
            and served.pipe.family.edit is not None):
        prompt = VARIATION_PROMPT
    neg = None
    if _guided(req, served) != 1.0:
        neg = req.negative_prompt
        if neg is None:
            neg = (served.spec.defaults or {}).get("negative_prompt") or ""
    return prompt, req.revised_prompt or prompt, neg


def request_schedule(req: ImageRequest, served: ServedImage,
                     model_dirs) -> None:
    """Set ``req.schedule``: the request's sigmas, steps and size over the
    schedules its adapters declare, each run at a strength other than 0
    (``schedule.resolve``). Each field of an adapter's schedule is its
    config entry's, else its sidecar's, else gmlx's table's. The
    request's images and the entry's defaults.size are a size of the
    request's own. Logs the line that names the adapters, and refuses
    with 400 adapters that disagree, a bad sidecar, a size from an
    adapter that a request could not give, and heads in order past the
    DiT's bank."""
    from gmlx.image.lora import schedule

    table_rows, extra, _ = _request_rows(served, req.adapters, model_dirs)
    rows = [(ad.path, st) for ad, st in table_rows] + [
        (path, st) for _aid, path, st in extra]
    entries = dict(getattr(served.spec, "adapter_schedules", ()) or ())
    steps = req.steps or quality_steps(served.pipe.family,
                                       served.pipe.variant, req.quality)
    # A step count from quality is named as the request gave it.
    names = {"steps": "quality"} if req.steps is None else None
    own = req.size is not None or bool(req.images) or bool(
        (served.spec.defaults or {}).get("size"))
    try:
        decls = [schedule.declared(path, entries.get(path))
                 for path, st in rows if st != 0]
        sched = schedule.resolve(
            decls, sigmas=req.sigmas, steps=steps, names=names,
            size=target_size(req, served) if own else None,
            size_from=None if req.size is not None else
            "the request's images or the entry's defaults.size")
    except schedule.ScheduleError as e:
        raise _bad(str(e), "adapters" if req.sigmas is None else "sigmas"
                   ) from None
    if sched.size_from is not None:
        from gmlx.image.registry import schedule_size_refusal

        why = schedule_size_refusal(served.pipe.family, _stride(served),
                                    sched, image_limits=True)
        if why:
            raise _bad(f"{why}; give the request a size", "adapters")
    bank = served.facts.head_bank
    if sched.heads == "in_order" and bank and sched.sigmas is not None \
            and len(sched.sigmas) - 1 > bank:
        raise _bad(f"heads in order read head i at step i, and the "
                   f"{served.pipe.family.title} bank holds {bank} heads, "
                   f"not the {len(sched.sigmas) - 1} steps of the schedule",
                   "sigmas")
    if sched.line:
        _log.info("image model %s: %s", served.spec.id, sched.line)
    req.schedule = sched


def serves_edits(fam, tower: bool) -> bool:
    """Whether the edits routes take the reference images of ``fam`` on an
    entry with its vision tower, or without it when ``tower`` is false. A
    family whose encoder reads the prompt alone needs no tower."""
    return fam.edit is not None and (tower or fam.edit.text_only)


def _tower(pipe, refs) -> bool:
    """Whether the encoder of a request with ``refs`` loads its tower."""
    return bool(refs) and not pipe.family.edit.text_only


def check_family(req: ImageRequest, served: ServedImage) -> None:
    """Refuse what the family cannot do: transparency without an alpha
    VAE, a step count other than the one a variant with a fixed schedule
    runs, more images than an edit takes, and edits without a vision
    tower, and guidance on a variant distilled to sample without it or on
    a flow map DiT, and a flow map's sampler other than euler, the rules
    of ``api.check_sampling``, which ``api.sample`` holds too. The
    references of an edit are prepared here into ``req.refs``, by
    ``_prepare_refs``, so the fit check prices them at the size the job
    runs them, and an image its rules refuse gets a 400 that names it."""
    from gmlx.image.api import check_sampling, fixed_steps

    pipe = served.pipe
    fam = pipe.family
    n = fixed_steps(fam, pipe.variant)
    if n is not None and req.steps is not None and req.steps != n \
            and req.sigmas is None:
        raise _bad(f"steps: {fam.title} {pipe.variant} runs {n} steps, the "
                   f"schedule it was distilled to, not {req.steps}", "steps")
    try:
        request_int8(served, req.int8)
    except ValueError as e:
        raise _bad(f"int8: {e}", "int8") from None
    flow_map = served.facts.flow_map
    if flow_map or pipe.variant in fam.unguided:
        try:
            check_sampling(fam, pipe.variant, flow_map, _guided(req, served))
        except ValueError as e:
            raise _bad(f"guidance: {e}", "guidance") from None
        defaults = getattr(served.spec, "defaults", None) or {}
        sampler = req.sampler or defaults.get("sampler") or "euler"
        try:
            check_sampling(fam, pipe.variant, flow_map, 1.0, sampler)
        except ValueError as e:
            raise _bad(f"sampler: {e}", "sampler") from None
    if req.background == "transparent":
        from gmlx.image.vae.reader import VAES

        row = VAES.get(fam.name)
        if row is None or row.image_channels != 4:
            raise _bad(f"background transparent: {fam.title} decodes no alpha "
                       "channel", "background")
    if req.route == "generations":
        return
    if not req.images:
        raise _bad("image is required", "image")
    edit = fam.edit
    if edit is None:
        if len(req.images) > 1:
            raise _bad(f"{fam.title} edits one image at a time, and the "
                       f"request has {len(req.images)}", "image")
        return
    cap = min(edit.max_refs, MAX_REFS)
    if len(req.images) > cap:
        raise _bad(f"{fam.title} takes at most {cap} images, and the request "
                   f"has {len(req.images)}", "image")
    # A shared chat model brings its mmproj as the entry's tower.
    if not serves_edits(fam, bool(served.spec.encoder_mmproj)):
        shared = served.spec.encoder_model
        fix = ("set encoder_mmproj on the image model" if shared is None
               else f"give the chat model {shared!r} its mmproj")
        raise _bad(f"edits on {served.spec.id!r} need the encoder's vision "
                   f"tower: {fix}", "image")
    _prepare_refs(req, served)


def _prepare_refs(req: ImageRequest, served: ServedImage) -> tuple:
    """``req.refs``, prepared once: the reference images of an edit as its
    family runs them. A family that prepares the references of a request
    together prepares them so, and any other prepares each at its area,
    as ``api.references`` does. An image its rules refuse gets a 400 that
    names it."""
    if req.refs is not None:
        return req.refs
    from gmlx.image import api

    images = [i[..., :3] for i in req.images]

    def where(i) -> str:
        return ("image" if i is None or len(images) == 1
                else f"image {i + 1}")

    pipe = served.pipe
    if pipe.family.edit.prepare_all is not None:
        try:
            req.refs = pipe.family.edit.prepare_all(images)
        except ValueError as e:
            raise _bad(f"{where(getattr(e, 'index', None))}: {e}",
                       "image") from None
        return req.refs
    refs: list = []
    for i, image in enumerate(images):
        try:
            refs += api.references(pipe, [image])
        except ValueError as e:
            raise _bad(f"{where(i)}: {e}", "image") from None
    req.refs = tuple(refs)
    return req.refs


def _fit_args(pipe, served: ServedImage, budget, cfg: float,
              tower: bool = False, int8: str | None = None) -> dict:
    """The plan_memory arguments of a request on ``served``. A staged
    entry's request loads its encoder alone, with the vision tower when
    ``tower`` says it has reference images. The conditioning states the
    pipeline holds are other conditionings' until the request names its
    own. ``int8`` is the request's int8 setting, else the entry's."""
    from gmlx.image.int8 import int8_parts

    attention, linears = int8_parts(
        int8 or getattr(served.plan, "int8", "off"))
    enc = pipe.encoder
    resident = enc is not None and not enc.released
    act = served.facts.act_dtype
    adapters, caches = held_bytes(pipe)
    staged, states = {}, {}
    if pipe.family.step is not None:
        held = pipe.captions.bytes
        states = dict(prefix_other=held, prefix_held=held,
                      prefix_bound=pipe.family.step.state_bytes)
    if getattr(served.plan, "staged", False):
        plan = served.plan
        staged = dict(
            encoder=plan.encoder_bytes,
            mmproj=plan.mmproj_bytes if tower else 0, encoder_owned=True,
            load_parts=plan.tower_parts if tower else plan.load_parts)
    return dict(
        dit=pipe.weights.get("dit", 0),
        encoder=pipe.weights.get("encoder", 0) if resident else 0,
        vae=pipe.weights.get("vae", 0),
        mmproj=pipe.weights.get("mmproj", 0) if resident else 0,
        adapters=adapters, family=pipe.family.name, cfg=cfg, dtype=act,
        vae_dtype=served.facts.vae_dtype,
        encoder_owned=bool(resident and enc.owned
                           and not served.plan.keep_encoder),
        attention=attention, linears=linears,
        cache_bytes=caches, budget=budget, overcommit=False) | staged | states


def _make_room(served: ServedImage, cfg: float, size: tuple, refs,
               init: bool, budget, prompts=(), int8: str | None = None
               ) -> None:
    """Shed the conditioning states a request does not fit beside before
    its encode, as few as its plan names: those of finished work first,
    then those of the step routes' runs, and those of its own
    conditionings, of ``prompts`` with ``refs``, last. The request's own
    plan counts what stays, with ``prompts`` priced as ``fit_check``
    prices them."""
    from gmlx.commands.image_preflight import prompt_terms
    from gmlx.image import api, memfit

    pipe = served.pipe
    if budget is None or pipe.family.step is None or not pipe.captions.bytes:
        return
    own = set()
    enc = pipe.encoder or pipe.keys_encoder
    if enc is not None:
        # The keys read the tokenizer alone, which a released encoder and
        # a borrowed one's last handle keep.
        own = {api._cond_key(pipe, p, refs, enc) for p in prompts}
    sizes = [(r.height, r.width) for r in refs]
    args = _fit_args(pipe, served, budget, cfg, tower=_tower(pipe, sizes),
                     int8=int8)
    args.update(prompt_terms(pipe.family, prompts, sizes))
    args["prefix_other"] -= sum(pipe.captions.nbytes(k) for k in
                                pipe.captions.keys(lambda k: k[0] in own))
    try:
        plan = memfit.plan_memory(height=size[1], width=size[0],
                                  init_image=init, ref_sizes=sizes,
                                  _hint=False, **args)
    except memfit.ImageMemoryError as e:
        plan = e.plan
        if plan is None:
            return
    if plan.shed_bytes:
        api.shed_states(pipe, plan.shed_bytes, own, _live_conds())


def fit_check(req: ImageRequest, served: ServedImage, size: tuple,
              budget) -> None:
    """Refuse a request whose memory plan does not fit ``budget`` with a
    400 that names the cause. A family whose plan prices the prompt prices
    every size at the most text rows the texts its encoder reads can give,
    and the prefix of each conditioning at the rows of its own text, by
    ``prompt_terms``, as the image command's preflight and ``_make_room``
    price them. The prompt is the cause when no size of the request's
    shape fits at those rows and some size of it fits at the family's
    default rows: the prompt must get shorter whatever the size, so the
    400 names the prompt, or the negative prompt when it has more rows.
    Otherwise, when a smaller size fits at the prompt's rows or no size
    fits even at the default rows, an edit gets the plan's message, which
    names the references that fit, and any other request the largest size
    of its shape that fits at those rows, or that none does. A family
    with a least size of its own takes its sizes alone: under its least
    pixels none fits, and the 400 names its smallest size of the shape.
    An edit's references are priced at the size the job runs them, by
    ``_prepare_refs``."""
    from gmlx.commands.image_preflight import prompt_rows, prompt_terms
    from gmlx.image import memfit
    from gmlx.image.registry import shape_sizes, smallest_size, takes

    pipe = served.pipe
    cfg = _guided(req, served)
    refs = []
    if pipe.family.edit is not None and req.images:
        # At the size the job runs them, which may be far from the raw
        # image's.
        refs = [(r.height, r.width) for r in _prepare_refs(req, served)]
    args = _fit_args(pipe, served, budget, cfg, tower=_tower(pipe, refs),
                     int8=req.int8)
    plan_memory = memfit.plan_memory
    init = bool(req.images) and (pipe.family.edit is None
                                 or req.mask is not None)

    # The rows of a family whose plan prices the prompt come from the
    # texts run_job encodes, before a tokenizer loads.
    _, text, neg = _texts(req, served)
    terms = prompt_terms(pipe.family, [text] + ([] if neg is None else [neg]),
                         refs)
    args.update(terms)
    caption = terms.get("caption_tokens")
    cause = "prompt"
    if caption is not None and prompt_rows(pipe.family, text,
                                           len(refs)) < caption:
        cause = "negative_prompt"

    def fits(w: int, h: int, ref_sizes, a=args) -> bool:
        try:
            return plan_memory(height=h, width=w, init_image=init,
                               ref_sizes=ref_sizes, _hint=False,
                               **a).fits
        except memfit.ImageMemoryError:
            return False

    w, h = size
    if budget is None:
        return
    try:
        if plan_memory(height=h, width=w, init_image=init,
                       ref_sizes=refs, _hint=False, **args).fits:
            return
    except memfit.ImageMemoryError as e:
        if e.plan is not None:
            from gmlx.memory.policy import check_image_fit

            try:
                check_image_fit(e.plan, e)
                return
            except memfit.ImageMemoryError as ref:
                raise _bad(str(ref), "model") from None
    unit = _stride(served)
    fam = pipe.family
    # The smaller sizes of the shape (shape_sizes) that the family takes,
    # fewest pixels first and, of as many pixels, the nearest the shape
    # last. A size with more pixels never needs less memory, so a
    # bisection over them finds the largest that fits in a few plans. A
    # family with a least size of its own names its smallest size of the
    # shape when none fits.
    sizes = sorted({s for s in shape_sizes(w, h, unit, max(w, h))
                    if s[0] <= w and s[1] <= h and s != (w, h)
                    and takes(fam, *s)},
                   key=lambda s: (s[0] * s[1],
                                  -abs(s[0] * h - s[1] * w) / s[1], s))
    least = (smallest_size(fam, w, h) if getattr(fam, "min_pixels", None)
             else None)
    best = None
    if not refs or caption is not None:
        lo, hi = 0, len(sizes) - 1
        while lo <= hi:
            k = (lo + hi) // 2
            if fits(*sizes[k], refs):
                best, lo = sizes[k], k + 1
            else:
                hi = k - 1
    # The prompt is the cause when no size of the shape fits at its rows
    # and some size of it fits at the family's default rows. The smallest
    # size needs the least memory, so it stands for every size.
    if caption is not None and best is None:
        base = {k: v for k, v in args.items() if k not in terms}
        if fits(*(least or (sizes[0] if sizes else size)), refs, base):
            what, fix = "the prompt", "shorten the prompt"
            if cause == "negative_prompt":
                what, fix = "the negative prompt", "shorten it"
                if req.negative_prompt is None:
                    what = (f"the default negative prompt of "
                            f"{served.spec.id!r}")
                    fix = "pass a shorter negative_prompt"
            elif req.revised_prompt:
                what = "the upsampled prompt"
                fix = "shorten the prompt or turn prompt_upsampling off"
            raise _bad(f"{what} is too long for {pipe.family.title}: up to "
                       f"{caption} text rows do not fit in memory beside "
                       f"the model; {fix}", cause)
    if refs:
        # The plan's own message names the references that fit.
        try:
            plan_memory(height=h, width=w, init_image=init, ref_sizes=refs,
                        **args)
        except memfit.ImageMemoryError as e:
            raise _bad(str(e), "image") from None
    if best is None and least is not None:
        raise _bad(f"size {w}x{h} does not fit in memory beside the models "
                   f"now loaded, and no size of its shape that {fam.title} "
                   f"takes does; the smallest it takes is "
                   f"{least[0]}x{least[1]}", "size")
    if best is None:
        raise _bad(f"size {w}x{h} does not fit in memory beside the models "
                   "now loaded, and no smaller size of its shape does",
                   "size")
    raise _bad(f"size {w}x{h} does not fit in memory beside the models now "
               f"loaded; the largest size of its shape that fits is "
               f"{best[0]}x{best[1]}", "size")


def size_fits(served: ServedImage, width: int, height: int, budget, *,
              cfg: float = 1.0, init: bool = False, conds=None,
              patch_table=None, joined: bool = False, ref_cache=None,
              building: int = 0, held_in=None, hint: bool = False,
              int8: str | None = None) -> bool:
    """Whether the memory plan of an image of ``width`` x ``height`` on
    ``served`` fits ``budget``, as the image routes plan a request. The
    step routes ask it before a step, a VAE decode and a VAE encode, and
    ``held_in`` names the phase each runs, which alone counts the held
    conditioning states. The conditionings of a step, ``conds``, are
    priced as ``plan_request`` prices them: their text rows, a prefix and
    the reference latents, or by ``plan_terms``'s ``joined`` and
    ``ref_cache`` rules. ``building`` is the bytes of reference K and V
    the step keeps, on a family whose row does not count them itself. A
    plan that does not fit with the held states sheds the bytes it names,
    the states of the step's own conditionings last. With ``hint`` a plan
    that does not fit raises its ImageMemoryError, which names what fits.
    ``int8`` is the step's int8 setting, else the entry's."""
    from gmlx.image import api, memfit
    from gmlx.memory import policy as _mem_policy

    if budget is None:
        return True
    args = _fit_args(served.pipe, served, budget, cfg, int8=int8)
    if conds:
        args.update(api.plan_terms(served.pipe, conds, height=int(height),
                                   width=int(width), patch_table=patch_table,
                                   joined=joined, ref_cache=ref_cache))
    if args.get("ref_cache") != "build":
        args["cache_bytes"] += int(building)
    try:
        plan = memfit.plan_memory(height=int(height), width=int(width),
                                  init_image=init, held_in=held_in,
                                  _hint=hint, **args)
    except memfit.ImageMemoryError as e:
        plan = e.plan
        if plan is not None and plan.shed_bytes:
            api.shed_states(served.pipe, plan.shed_bytes, conds or (),
                            _live_conds())
        try:
            _mem_policy.check_image_fit(plan, e)
        except memfit.ImageMemoryError:
            if hint:
                raise
            return False
        return True
    if plan.shed_bytes:
        api.shed_states(served.pipe, plan.shed_bytes, conds or (),
                        _live_conds())
    return plan.fits


def _ensure_encoder(served: ServedImage, tower: bool = True) -> None:
    """Load an owned encoder again after its release, with the text
    halves of the configured adapters, and its vision tower when
    ``tower`` says so."""
    pipe = served.pipe
    enc = pipe.encoder
    if served.spec.encoder is None or (enc is not None and not enc.released):
        return
    from gmlx.image import lora
    from gmlx.image.text_encoder import encoder_spec, load_encoder

    pipe.encoder = load_encoder(
        served.spec.encoder, encoder_spec(pipe.family), log=_log_line,
        mmproj=served.spec.encoder_mmproj if tower else None)
    if served.adapters:
        lora.apply_text_adapters(pipe, served.adapters)


def _drop_dit(served: ServedImage) -> None:
    """Let the DiT and the VAE of a staged entry go before its encoder
    loads."""
    import gc

    import mlx.core as mx

    from gmlx.image.lora import install

    pipe = served.pipe
    install.drop_built(pipe)
    pipe.dit = pipe.vae = None
    gc.collect()
    mx.clear_cache()


def ensure_vae(served: ServedImage) -> None:
    """Load the VAE of a staged entry again after an encode let it go.
    Every call on the worker that reads the VAE alone calls it first: a
    reference's latents and the VAE routes."""
    pipe = served.pipe
    if not getattr(served.plan, "staged", False) or pipe.vae is not None:
        return
    from gmlx.image.dtypes import image_activation
    from gmlx.image.vae import load_vae

    pipe.vae = load_vae(str(served.spec.vae), family=pipe.family.name,
                        dtype=image_activation(pipe.family.name).vae)


def ensure_dit(served: ServedImage) -> None:
    """Load the DiT and the VAE of a staged entry again after an encode let
    them go, with the DiT's leaves wrapped for the patch tables the
    pipeline holds. Every call on the worker that reads the DiT calls it
    first: a step, a table's define and an image of the images API."""
    pipe = served.pipe
    if not getattr(served.plan, "staged", False):
        return
    if pipe.dit is None:
        from gmlx.image.dtypes import image_activation
        from gmlx.image.loader import load_dit
        from gmlx.image.lora import install

        act = image_activation(pipe.family.name)
        pipe.dit, _ = load_dit(str(served.spec.path), act_dtype=act.dit,
                               variant=served.spec.variant, log=_log_line,
                               int8=getattr(served.plan, "int8", "off"))
        install.rewrap(pipe)
    ensure_vae(served)


def _staged_encode(served: ServedImage, run, prompts: list, refs):
    """``run()`` on a staged entry. A request whose conditionings are all
    in the cache runs on the released encoder's tokenizer. Any other
    lets the DiT and the VAE go, loads the encoder, encodes and releases
    it, so the encoder is never resident beside them. The DiT and the VAE
    stay out after it: the next call that reads them loads them, so the
    two encodes of a guided ComfyUI run load them once."""
    from gmlx.image import api

    pipe = served.pipe
    if all(api.conditioning_cached(pipe, p, images=refs) for p in prompts):
        return run()
    _drop_dit(served)
    _ensure_encoder(served, tower=_tower(pipe, refs))
    try:
        return run()
    finally:
        pipe.encoder.release()


def _encode(served: ServedImage, prompt: str, neg: str | None, refs,
            borrow=None) -> tuple:
    """The positive conditioning and the negative one, or None, without
    the VAE latents of reference images. ``borrow`` runs ``fn(handle)``
    with the borrowed encoder of a shared chat model on its engine."""
    from gmlx.image import api

    pipe = served.pipe

    def run():
        cond = api.encode_text(pipe, prompt, images=refs, ref_latents=False)
        other = None if neg is None else api.encode_text(
            pipe, neg, images=refs, ref_latents=False)
        import mlx.core as mx

        mx.eval([c.features for c in (cond, other) if c is not None])
        return cond, other

    if served.spec.encoder_model is not None:
        if borrow is None:
            raise _bad(f"image model {served.spec.id!r} shares the encoder of "
                       f"{served.spec.encoder_model!r}, which is not loaded",
                       "model", err_type="server_error")
        return borrow(run)
    if getattr(served.plan, "staged", False):
        return _staged_encode(served, run,
                              [prompt] + ([] if neg is None else [neg]), refs)
    _ensure_encoder(served)
    return run()


def _request_rows(served: ServedImage, rows: list, model_dirs) -> tuple:
    """(table rows, extra, shown) of a request's adapters, each found by
    id: the file name of a configured adapter, or a path relative to a
    model folder. A configured adapter the request names takes its
    strength in the table rows; any other is an (id, path, strength) of
    ``extra``, read into the table by ``_adapter_table``."""
    named: dict = {}
    for i, (ad, _st) in enumerate(served.adapters):
        for name in (os.path.basename(ad.path),
                     os.path.splitext(os.path.basename(ad.path))[0]):
            named.setdefault(name, {}).setdefault(os.path.realpath(ad.path),
                                                  (i, ad.path))
    table_rows = list(served.adapters)
    # A request that names a configured adapter sets its strength on the
    # DiT for the request, in place of the entry's, and never adds it twice.
    configured = {os.path.realpath(ad.path): i
                  for i, (ad, _st) in enumerate(served.adapters)}
    shown, extra = [], []
    for aid, strength in rows:
        hits = sorted((named.get(aid) or {}).values())
        if len(hits) > 1:
            raise _bad(f"adapter {aid!r} matches adapters {hits[0][0]} and "
                       f"{hits[1][0]} of model {served.spec.id!r}; name it by "
                       "its path in a model folder", "adapters")
        path = hits[0][1] if hits else _adapter_under_roots(aid, model_dirs)
        at = configured.get(os.path.realpath(path))
        if at is not None:
            table_rows[at] = (table_rows[at][0], strength)
        else:
            extra.append((aid, path, strength))
        shown.append({"id": aid, "strength": strength})
    return table_rows, extra, shown


def _adapter_table(served: ServedImage, rows: list, model_dirs,
                   turn=None) -> tuple:
    """The patch table of the configured adapters with the request's, and
    the rows the image's metadata shows. ``turn(paths)`` books the pairs
    of the request's files before any is read, and returns the context
    they load in."""
    from gmlx.image import api, lora

    pipe = served.pipe
    if not rows:
        return None, []
    table_rows, extra, shown = _request_rows(served, rows, model_dirs)
    paths = [path for _aid, path, _st in extra]
    _room_for(served, paths)
    loads = turn(paths) if turn is not None else contextlib.nullcontext()
    # The adapters are read against the DiT, and the table is defined on it.
    ensure_dit(served)
    with loads:
        for aid, path, strength in extra:
            ad = lora.load_adapter(pipe, path, hold=table_rows)
            if ad.text:
                raise _bad(f"adapter {aid!r} has text encoder layers; set "
                           "it on the image model's adapters instead",
                           "adapters")
            table_rows.append((ad, strength))
    return api.define_patch_table(pipe, lora.table_entries(table_rows)), shown


def shed_lora(entry, nbytes: int, hold=(), own: bool = False) -> int:
    """Shed ``nbytes`` of a pool entry's request LoRA bytes for a turn,
    on the image worker, where no forward runs: its built tables and
    kernel pairs first, then its pairs. ``hold`` names what the turn's
    job keeps on its own entry (``own``): its pair keys and its table
    ids. The tables of a step that ended let go first, except on the
    turn's own entry while they are its table's. Returns the bytes
    dropped."""
    from gmlx.image.lora import install

    pipe = getattr(entry.pipeline, "pipe", None)
    if pipe is None or not hasattr(pipe, "adapters"):
        return 0
    hold = set(hold)
    start = pipe.adapters.bytes + pipe.tables.bytes
    state = pipe.lora
    if state is not None and state._held() is pipe and (
            not own or any(k[0] not in hold for k in state._cur)):
        install._release_cur(state)
    # The built tables of the held table ids, and the kernel pairs built
    # over held pairs alone.
    tables_hold = {k for k in pipe.tables.keys(bool)
                   if k[0] in hold or (k[0] == install.KERNEL
                                       and all(n[0] in hold for n in k[2]))}
    left = int(nbytes)
    for cache in (pipe.tables, pipe.adapters):
        if left <= 0:
            break
        bound, before = cache.max_bytes, cache.bytes
        cache.max_bytes = max(0, before - left)
        try:
            install.make_room(pipe, cache, 0,
                              hold if cache is pipe.adapters else tables_hold)
        finally:
            cache.max_bytes = bound
        left -= before - cache.bytes
    return max(0, start - pipe.adapters.bytes - pipe.tables.bytes)


def lora_figures(entry) -> tuple | None:
    """({request key: bytes}, own bytes) the LoRA caches of a pool entry
    hold now. Own keys are the keep set's pairs, the built tables of the
    default table and the kernel pairs built over kept pairs alone; the
    footprint counts them up to its own term. Each read takes its cache's
    lock: call with no pool lock."""
    from gmlx.image.lora import install

    pipe = getattr(entry.pipeline, "pipe", None)
    if pipe is None or not hasattr(pipe, "adapters"):
        return None
    kept = pipe.adapters.kept
    default = getattr(pipe, "default_table", None)
    keys: dict = {}
    own = 0
    for cache in (pipe.adapters, pipe.tables):
        for k, n in cache.sizes().items():
            if k in kept or (isinstance(k, tuple) and (
                    (k[0] == install.KERNEL
                     and all(p[0] in kept for p in k[2]))
                    or (default is not None and k[0] == default))):
                own += n
            else:
                keys[k] = n
    return keys, own


def bound_lora(pool, entry, pipe) -> None:
    """Bound the pipeline's pair and tables caches at what the entry's
    ledger counts in each plus its pending bytes, within the optional
    cap. On the worker, after a turn and a settle."""
    pending, ledger = pool.lora_ledger(entry)
    cap = cache_bytes()[1]
    for cache in (pipe.adapters, pipe.tables):
        sizes = cache.sizes()
        booked = sum(n for k, n in ledger.items() if k in sizes)
        room = booked + pending
        if cap is not None:
            room = min(cap, room)
        cache.max_bytes = max(0, cache.bytes - booked) + room


def lora_turn(pool, entry, need: int, *, subject: str, held: int = 0,
              hold=(), store=(), beside=()) -> None:
    """A job's turn on the worker: room for ``need`` bytes its dry run
    allocates next. The shed keeps the entry's keys in ``hold``, ``held``
    bytes of them held now, and the uploads in ``store``; ``beside`` are
    the other entries the job holds, such as its borrowed encoder. The
    entry's caches are then bound to what it booked, before it
    allocates."""
    pool.lora_turn(entry, need, subject=subject, hold=tuple(hold),
                   held=held, store=tuple(store), beside=tuple(beside))
    bound_lora(pool, entry, entry.pipeline.pipe)


def lora_settle(pool, entry, subject: str) -> None:
    """A job's settle on the worker, in its finally: the ledger set to the
    caches, the booking ended and the caches bound to it."""
    pool.lora_settle(entry, subject)
    pipe = getattr(entry.pipeline, "pipe", None)
    if pipe is not None and hasattr(pipe, "adapters"):
        bound_lora(pool, entry, pipe)


def store_turn(pool, n: int, subject: str, hold=()) -> None:
    """An upload's store turn: the image worker sheds idle uploads, then
    the entries' idle LoRA bytes, evicts idle models as a cold load does
    and admits ``n`` bytes into the store. The upload waits for the worker
    up to the retry: a turn that has not started by then is cancelled and
    raises the turn's own 503, and one that started runs to its end,
    which its own deadline bounds, so no upload leaves with bytes admitted
    for it. The turn runs in its caller's context, so its cluster waits
    share the deadline of the scope the upload's admission opened."""
    import concurrent.futures
    import contextvars

    from .residency import STORE

    fut = WORKER.submit(contextvars.copy_context().run, pool.lora_turn,
                        STORE, n, subject=subject, store=tuple(hold))
    try:
        fut.result(timeout=pool._retry())
        return
    except concurrent.futures.TimeoutError:
        if fut.cancel():
            pool.lora_late(STORE, n, subject)
    fut.result()


def turn_figures(entry, pipe, tid) -> tuple:
    """(need, held) of a forward on table ``tid``, the pipeline's default
    for None, by the dry run against what is built: the factors and
    kernel pairs it builds yet at the dtypes its leaves run at, and the
    bytes of them held now. For the default table, the growth of its own
    bytes past the footprint's own term. On the worker after the job's
    last drop."""
    from gmlx.image.lora import install

    if tid is None:
        tid = getattr(pipe, "default_table", None)
    table = pipe.patch_tables.get(tid) if tid is not None else None
    if tid is None or not table or not table["entries"]:
        return 0, 0
    figs = install.dry_run(pipe, tid)
    need = sum(max(0, f - h) for f, h in figs.values())
    if install._is_default(pipe, tid):
        got = lora_figures(entry)
        own = 0 if got is None else got[1]
        term = int(getattr(entry.pipeline, "lora_own_term", 0) or 0)
        return max(0, own + need - term) - max(0, own - term), 0
    return need, sum(h for _f, h in figs.values())


def _pair_keys(rows) -> set:
    """The pair keys of (LoadedAdapter, strength) rows."""
    return {r[-1] for ad, _st in rows for r in (*ad.dit, *ad.text)}


def _room_for(served: ServedImage, paths: list) -> None:
    """Refuse request adapters whose files take more than the optional cap
    server.image.adapter_cache_mb, with a 400 that names it. With no cap
    the pool books their pairs, and refuses them there."""
    from .image_steps import _mib

    cap = cache_bytes()[1]
    if cap is None:
        return
    need = 0
    for p in {os.path.realpath(p) for p in paths}:
        try:
            need += os.path.getsize(p)
        except OSError:
            continue
    if need > cap:
        raise _bad(f"the request's adapters take {_mib(need, True)}, more "
                   f"than the {_mib(cap, False)} this image model keeps "
                   "for request adapters; raise "
                   "server.image.adapter_cache_mb", "adapters")


def own_bytes(pipe, keys) -> int:
    """Bytes the pair cache holds of ``keys``, the entry's own left out:
    a job's own keys, which its turn's shed keeps."""
    return sum(pipe.adapters.nbytes(k) or 0 for k in keys
               if k not in pipe.adapters.kept)


def file_pairs(pipe, path: str) -> tuple:
    """(bytes not held, bytes, held keys, memo) of the LoRA pairs of the
    file at ``path``, by a dry run that reads no tensor. A file the
    pipeline read before is priced from its memo: none when the pair
    cache holds all its pairs, else its pairs less those held. Any other
    is priced at the bytes of its tensors, from its header. A file that
    cannot be read is priced at nothing, for its load to name."""
    from gmlx.image.lora.patch_table import _file_key
    from gmlx.image.vae.reader import VAEError, safetensors_header

    try:
        hit = pipe.adapter_files.get(_file_key(path) + (False,))
        if hit is None:
            _header, start = safetensors_header(path)
            size = max(0, os.path.getsize(path) - start)
            return size, size, set(), None
    except (OSError, VAEError):
        return 0, 0, set(), None
    keys = {r[-1] for r in (*hit.dit, *hit.text)}
    held = {k for k in keys if pipe.adapters.peek(k) is not None}
    got = sum(pipe.adapters.nbytes(k) or 0 for k in held)
    return (0 if held == keys else max(0, hit.nbytes - got)), hit.nbytes, \
        held, hit


def request_estimate(served: ServedImage, rows: list, model_dirs) -> int:
    """The LoRA bytes an images API request's files hold at its forward,
    from their headers alone, for the route's 413: no memo, cache or
    pipeline is read. A file that cannot be read counts nothing, for its
    load to name."""
    from gmlx.image.vae.reader import VAEError, safetensors_header

    _rows, extra, _shown = _request_rows(served, rows, model_dirs)
    n = 0
    for _aid, path, _strength in extra:
        try:
            _header, start = safetensors_header(path)
            n += max(0, os.path.getsize(path) - start)
        except (OSError, VAEError):
            continue
    return n


ADAPTERS = "the request's adapters"


def lora_refusal(e) -> "ImageRequestError":
    """The ImageRequestError of a LoraRefused: a 413 that stays until the
    setup changes, or a 503 with Retry-After as a deferred load has it."""
    if e.status == 503:
        retry = e.retry_after
        if retry is None:
            from .patches.request_flow import deferred_retry_after

            retry = deferred_retry_after()
        return ImageRequestError(503, e.message, param="adapters",
                                 err_type="server_overloaded",
                                 headers={"Retry-After": str(retry)})
    return ImageRequestError(e.status, e.message, param="adapters")


def pair_turn(pool, entry, served: ServedImage, paths: list,
              beside=()) -> None:
    """The images API job's first turn, on the worker before a file is
    read: the pairs of the request's files not held. ``beside`` are the
    entries the job holds besides ``entry``. Raises the ImageRequestError
    of a refusal."""
    from .residency import LoraRefused

    pipe = served.pipe
    need, held = 0, set()
    for p in paths:
        n, _size, keys, _hit = file_pairs(pipe, p)
        need += n
        held |= keys
    try:
        lora_turn(pool, entry, need, subject=ADAPTERS,
                  held=own_bytes(pipe, held), hold=tuple(held),
                  beside=beside)
    except LoraRefused as e:
        raise lora_refusal(e) from None


def table_turn(pool, entry, served: ServedImage, tid,
               subject: str = ADAPTERS, beside=()) -> None:
    """The turn of a forward on table ``tid``, the default for None, on
    the worker after the job's last drop: the factors and kernel pairs it
    builds yet, or the growth of the default table's own bytes. The
    table's pairs and built tables are the job's own keys. Raises the
    ImageRequestError of a refusal."""
    from .residency import LoraRefused

    pipe = served.pipe
    need, held = turn_figures(entry, pipe, tid)
    if tid is None:
        tid = getattr(pipe, "default_table", None)
    table = pipe.patch_tables.get(tid) if tid is not None else None
    hold = [tid] if tid is not None else []
    if table:
        pairs = {k for _p, _b, patches in table["entries"]
                 for k, _s, _a in patches}
        hold += list(pairs)
        held += own_bytes(pipe, pairs)
    try:
        lora_turn(pool, entry, need, subject=subject, held=held, hold=hold,
                  beside=beside)
    except LoraRefused as e:
        raise lora_refusal(e) from None


def _adapter_under_roots(aid: str, model_dirs) -> str:
    if os.path.isabs(aid) or aid.startswith("~") or ".." in aid.split("/") \
            or "\\" in aid:
        raise _bad(f"adapter {aid!r}: an id is a configured adapter or a path "
                   "inside a model folder, never an absolute path", "adapters")
    for root in model_dirs or ():
        root = os.path.realpath(os.path.expanduser(root))
        cand = os.path.realpath(os.path.join(root, aid))
        if cand.startswith(root + os.sep) and os.path.isfile(cand):
            return cand
    raise ImageRequestError(404, f"adapter {aid!r} is not a configured "
                            "adapter or a file in a model folder",
                            param="adapters", code="adapter_not_found")


def partial_steps(steps: int, count: int) -> list:
    """The step indexes after which a stream sends its partial images:
    evenly spaced, after the first step and before the last."""
    if count <= 0 or steps < 3:
        return []
    picks = sorted({min(steps - 2, max(1, round(k * steps / (count + 1)) - 1))
                    for k in range(1, count + 1)})
    return picks[:count]


class _JobTurns:
    """The LoRA turns of an images API job on pool entry ``entry``: the
    pairs before a file is read, the table after the encode, and the
    settle in the job's finally. ``beside`` are the other entries the job
    holds, its borrowed encoder. With no pool there is none."""

    def __init__(self, pool, entry, beside=()):
        self.pool, self.entry, self.beside = pool, entry, tuple(beside)

    def pairs(self, paths: list):
        """The first turn. Returns the context the files load in."""
        pair_turn(self.pool, self.entry, self.entry.pipeline, paths,
                  self.beside)
        return contextlib.nullcontext()

    def table(self, tid) -> None:
        """The second turn, after the encode and ``ensure_dit``."""
        if self.pool is not None:
            table_turn(self.pool, self.entry, self.entry.pipeline, tid,
                       beside=self.beside)

    def settle(self) -> None:
        if self.pool is not None:
            lora_settle(self.pool, self.entry, ADAPTERS)


def run_job(served: ServedImage, req: ImageRequest, *, size: tuple,
            budget, stop, timeout_s: float | None = None,
            submitted: float | None = None, borrow=None, emit=None,
            model_dirs=(), embed_metadata: bool = False, pool=None,
            entry=None, beside=()) -> ImageJobResult:
    """Run one request on the image worker's thread. ``stop`` is a
    threading.Event a disconnect sets; ``emit(index, bytes)`` takes the
    partial images of a stream. Raises :class:`JobStopped` when ``stop``
    ends the job between steps, or when it waits ``timeout_s`` for its
    turn after ``submitted`` or for one step. With ``pool``, the job books
    the LoRA bytes of pool entry ``entry`` at two turns, the pairs before
    a file is read and the table after the encode, and settles them in
    its finally. ``beside`` are the other pool entries the job holds,
    which its turns count as its own."""
    book = _JobTurns(pool, entry, beside)
    try:
        return _run_job(served, req, book, size=size, budget=budget,
                        stop=stop, timeout_s=timeout_s, submitted=submitted,
                        borrow=borrow, emit=emit, model_dirs=model_dirs,
                        embed_metadata=embed_metadata)
    finally:
        book.settle()


def _run_job(served: ServedImage, req: ImageRequest, book: _JobTurns, *,
             size: tuple, budget, stop, timeout_s, submitted, borrow, emit,
             model_dirs, embed_metadata) -> ImageJobResult:
    import secrets
    import time

    last = [time.monotonic() if submitted is None else submitted]
    if stop.is_set():
        raise JobStopped(timed_out=False)
    if timeout_s and time.monotonic() - last[0] > timeout_s:
        raise JobStopped(timed_out=True)
    last[0] = time.monotonic()

    import mlx.core as mx
    import numpy as np

    from gmlx.image import api
    from gmlx.image.samplers import img2img_start

    pipe = served.pipe
    fam = pipe.family
    spec_defaults = served.spec.defaults or {}
    width, height = size
    cfg = _guided(req, served)
    steps = (req.steps or quality_steps(fam, pipe.variant, req.quality)
             or spec_defaults.get("steps") or pipe.defaults.steps)
    sampler = req.sampler or spec_defaults.get("sampler") or "euler"
    # The fit check priced these texts.
    prompt, text, neg_text = _texts(req, served)
    alpha = req.background == "transparent"

    refs: tuple = ()
    init = mask = crop = None
    strength = None
    if req.route != "generations":
        first = req.images[0]
        if fam.edit is not None:
            refs = api.references(pipe, req.refs or [
                i[..., :3] for i in req.images])
            # The output of a padded reference is cropped back to its box
            # when the request takes its size from the reference.
            if req.size is None and req.mask is None:
                crop = getattr(req.refs, "crop", None)
        if fam.edit is None or req.mask is not None:
            init = resized(first[..., :3], (width, height))
            strength = req.strength
            if strength is None:
                strength = 1.0 if req.mask is not None else (
                    pipe.defaults.strength)
        if req.mask is not None:
            mask = mask_from_image(req.mask, (width, height))

    table, adapters = _adapter_table(
        served, req.adapters, model_dirs,
        turn=book.pairs if book.pool is not None else None)
    _make_room(served, cfg, size, refs, init is not None, budget,
               [text] + ([] if neg_text is None else [neg_text]),
               int8=req.int8)
    t0 = time.perf_counter()
    cond, neg = _encode(served, text, neg_text, refs, borrow)
    # A staged entry's encode let the DiT and the VAE go.
    ensure_dit(served)
    set_int8(served, req.int8)
    # The factors the forward builds, after the encode's drop.
    book.table(table)
    plan = api.plan_request(
        pipe, height=height, width=width, cfg=cfg,
        conds=[cond] if neg is None else [cond, neg], patch_table=table,
        init_image=init is not None,
        keep_encoder=served.plan.keep_encoder, budget=budget,
        overcommit=budget is None, live=_live_conds())
    enc = pipe.encoder
    if enc is not None and enc.owned and not enc.released and (
            not served.plan.keep_encoder or plan.release_encoder):
        enc.release()
    init_latents = None
    if init is not None:
        img = np.asarray(init, np.float32)[None] / 255.0
        init_latents = api.vae_encode(pipe, img, plan=plan)
    if refs:
        cond = api.encode_references(pipe, cond, plan=plan)
        if neg is not None:
            neg = api.encode_references(pipe, neg, plan=plan)
    encode_s = time.perf_counter() - t0

    def should_stop() -> bool:
        return stop.is_set() or bool(
            timeout_s and time.monotonic() - last[0] > timeout_s)

    denoise = 1.0 if strength is None else float(strength)
    sched = req.schedule
    given = None if sched is None else sched.sigmas
    heads = (sched.heads if sched is not None and served.facts.head_bank
             else None)
    if given is not None:
        steps = len(given) - 1
        sigmas = api.check_sigmas(given)
    else:
        sigmas = api.image_sigmas(pipe, steps, height, width)
    if init_latents is not None:
        sigmas = sigmas[img2img_start(len(sigmas) - 1, denoise):]
    run_steps = len(sigmas) - 1
    picks = set(partial_steps(run_steps, req.partial_images)) \
        if emit is not None else set()
    seed = req.seed if req.seed is not None else secrets.randbelow(1 << 32)
    seeds = [seed + i for i in range(req.n)]
    out = []
    image_s = step_s = 0.0
    # The size written: the output of a padded reference is cropped.
    shown = (width, height) if crop is None else (crop[2] - crop[0],
                                                  crop[3] - crop[1])
    meta = None
    if embed_metadata and req.output_format == "png":
        meta = {"prompt": prompt, "steps": steps,
                "size": f"{shown[0]}x{shown[1]}",
                "sampler": sampler, "guidance": cfg,
                "model": os.path.basename(served.spec.path),
                "adapters": adapters}
        if req.revised_prompt:
            meta["revised_prompt"] = req.revised_prompt
        if given is not None:
            meta["sigmas"] = list(given)
        if heads is not None:
            meta["heads"] = heads
        int8 = req.int8 or getattr(served.plan, "int8", "off")
        if int8 != "off":
            meta["int8"] = int8

    def finish(x) -> np.ndarray:
        from gmlx.commands.image import to_uint8

        pixels = to_uint8(api.vae_decode(pipe, x, alpha=alpha, plan=plan))
        if mask is not None:
            keep = resized(req.images[0], (width, height))
            if keep.shape[-1] != pixels.shape[-1]:
                keep = (keep[..., :3] if pixels.shape[-1] == 3 else
                        np.concatenate([keep, np.full(keep.shape[:2] + (1,),
                                                      255, np.uint8)], -1))
            m = mask[..., None]
            pixels = np.round(m * pixels + (1 - m) * keep).astype(np.uint8)
        if crop is not None:
            left, top, right, bottom = crop
            pixels = np.ascontiguousarray(pixels[top:bottom, left:right])
        return pixels

    for s in seeds:
        prev = {}
        partial_index = [0]

        def on_step(i, x, _prev=prev, _pi=partial_index):
            last[0] = time.monotonic()
            if i in picks and "x" in _prev:
                v = (x - _prev["x"]) / float(sigmas[i + 1] - sigmas[i])
                x0 = x - float(sigmas[i + 1]) * v
                emit(_pi[0], encode_output(finish(x0), req.output_format,
                                           req.compression))
                _pi[0] += 1
            _prev["x"] = x

        t_img = time.perf_counter()
        try:
            x = api.sample(pipe, cond, neg=neg, cfg=cfg, height=height,
                           width=width, steps=steps, seed=s,
                           sigmas=given, heads=heads,
                           sampler=sampler, init_latents=init_latents,
                           denoise=denoise, mask=mask, patch_table=table,
                           plan=plan, on_step=on_step,
                           should_stop=should_stop)
        except api.SampleStopped:
            raise JobStopped(timed_out=not stop.is_set()) from None
        step_s += time.perf_counter() - t_img   # sample evaluates each step
        data = encode_output(finish(x), req.output_format, req.compression,
                             None if meta is None else {**meta, "seed": s})
        out.append(data)
        image_s += time.perf_counter() - t_img
        del x
        mx.clear_cache()

    tokens = api.image_tokens(pipe, height, width)
    text_tokens = int(cond.features.shape[0]) - len(cond.image_slots) + (
        0 if neg is None else int(neg.features.shape[0]) - len(neg.image_slots))
    image_tokens = 0
    for c in (cond, neg):
        if c is not None and c.refs:
            image_tokens += len(c.image_slots) + sum(
                (int(r.shape[-2]) // pipe.dit.cfg.patch)
                * (int(r.shape[-1]) // pipe.dit.cfg.patch)
                for r in c.ref_latents)
    usage = {"input_tokens": text_tokens + image_tokens,
             "input_tokens_details": {"text_tokens": text_tokens,
                                      "image_tokens": image_tokens},
             "output_tokens": tokens * req.n,
             "total_tokens": text_tokens + image_tokens + tokens * req.n}
    _log.info("image job: %d image(s) %dx%d, %d steps, encode %.2fs",
              req.n, width, height, run_steps, encode_s)
    return ImageJobResult(images=out, size=shown,
                          quality=req.quality, usage=usage, seeds=seeds,
                          steps=steps, run_steps=run_steps, image_s=image_s,
                          step_s=step_s)
