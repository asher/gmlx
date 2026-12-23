"""Depth-decay prefill chunk scaling.

Chunked prefill on head dims stock MLX has no fused prefill kernel for
(256, 512) materializes a [heads, step, S] score tensor per full-attention
layer, so the transient grows linearly in step x depth and crests on the
last chunk. The blunt lever (PREFILL_STEP_SIZE) shrinks the chunk globally,
which taxes MoE prefill at every depth: lost weight amortization prefills a
122B A10B at roughly 100/91/71/50% of full throughput at step
2048/1024/512/256. Decay instead halves the step only once the current
depth would push the transient past a cap:

    step(S) = largest tier in {base, base/2, ..., min_step} with
              heads * step * (S + step) * 2 bytes <= cap

Shallow prefill keeps the full step; only the deep tail (where attention
dominates the chunk anyway) pays the small-step tax. Applied to the serve
prefill loop, the MTP prefill override, and the MTP teacher-force head
seed. The loop runs prompt_step until one prompt column remains and hands
that column to generate(). For a model that keeps only the last logits it
stops once the columns left fit one step and hands those to generate().
prompt_step and that test both read the decayed step, so the cresting
forward never outgrows it.

A chunk that stock MLX runs through its fused attention kernel never
materializes the score tensor. An arch whose prefill attention is stock
SDPA with a causal or array mask registers fused_attention_profile,
which prices such a chunk at zero: on the GPU, on plain float KV caches,
a chunk at least fused_min_rows(head_dim) wide stays whole at any depth.
Shrinking it below that width would create the transient it means to
cap. At head dim 256, MLX 0.32.x fuses chunks of 1024 rows or more only
on NAX GPUs, for 16-bit activations or with TF32 on. MLX 0.32.5 also
fuses 512 rows or more of 16-bit activations at 8 query heads or more
across the batch, which the table prices dense: its width holds for
every head count. A chunk a caller cuts under the fused width (the
prompt's tail, a row end, a prefix-cache checkpoint, a media block)
takes the dense fit, and a batch cache's bool mask, (B + 1) bytes per
score element while it is built, still bounds a fused chunk.

The dense [heads, step, S] model is the conservative default. Archs whose
prefill attention runs fused/streaming kernels never materialize it; their
real transient is far smaller (e.g. deepseek_v4's native DSA path peaks at
the indexer's [1, step, S/ratio] fp32 block). Such models register a
ScoreTransientProfile provider keyed by config.model_type; when the provider
arms (kernels present, single sequence), the fit test sizes the true
transient and the chunk stays full until that genuinely nears the cap. An
arch that evaluates its scores per query block sets rows, the live row
count, and the fit prices min(step, rows) rows instead of the chunk. A
profile may also carry an arch-default base step, honored only when no
explicit PREFILL_STEP_SIZE is in force.

A MoE whose routed experts average at most 128 rows of a stock chunk, over
all of a batch's prompts, reads each expert's weights for few rows, so with
no arch base step its default base doubles to 4096 from the M5 on
(GMLX_MOE_WIDE_STEP names a chunk on any chip).
The wider chunk's MoE rows are not in the score fit, so it holds only while
the free working set keeps 20 GiB, read per chunk, and never on a model
that streams its experts.

A second, concurrency-keyed term (prefill ticks) bounds the wall-clock
stall a chunk inflicts on live decode streams. Decode-priority pacing
(batch_sched) bounds the average GPU share between decode and prefill but
never how long one chunk runs, so every live stream hitches by a full
chunk (1-2 s at depth, more over-RAM) whenever one lands. While the
scheduler reports live decode rows, the chunk is halved until its
predicted wall time - last observed chunk cost scaled by the tier - fits
GMLX_PREFILL_TICK_MS. Inert at zero decode rows, outside the batched
serve path and on a model that streams its experts (a chunk reads every
expert once whatever its width), so single-stream TTFT is untouched. The
resolver takes the min of the depth term and the tick term.

A prefill beside another thread's decode runs on larger command buffers
(``gmlx.serve.cb_phase.beside_caps``), and its transient grows with their
size cap. beside_cap_mb prices that transient at BESIDE_TRANSIENT_PER_CAP
times the cap, above the most measured on MoE, dense and hybrid models,
and halves the cap, down to BESIDE_FLOOR_MB, until it fits half this Mac's
free working set less the score transient cap, so two prefills beside a
decode, each with its own score transient, fit the room together. When
none fits, the prefill takes its own prefill caps. It reads this Mac's
headroom, never a split's floor, for the score transient cap too: the
caps size the buffers of a thread here, and the thread of a segment on
a follower prices its own Mac's room. The room leaves out the
held tables and the open build credit the headroom counts: nothing drops
them before a step spends it. Under the wired cap, where the headroom
counts MLX's buffer cache as used, the pricing reads the cache as room: a
step's transient goes back to it, and the next step reuses those buffers.

Knobs:
    GMLX_PREFILL_DECAY=0        kill switch, both terms (default on)
    GMLX_PREFILL_SCORE_CAP_GB   transient cap (default 5% of the GPU
                                    working set, floor 2 GB)
    GMLX_PREFILL_MIN_STEP       decay floor, both terms (default 256)
    GMLX_PREFILL_WAIT_S         seconds to wait at GMLX_PREFILL_MIN_STEP for
                                    other work to free memory when headroom
                                    under the macOS limit is zero or below
                                    (default 2, clamped to 0..60)
    GMLX_PREFILL_TICK_MS        chunk wall-clock budget under live decode
                                    (default 500; 0 disables the tick term)
    GMLX_PREFILL_SCORE_PROFILE=0  ignore arch score profiles (dense model
                                    everywhere, pre-profile behavior)
    GMLX_MOE_WIDE_STEP          base step of a MoE with few rows per expert
                                    (4096 from the M5 on, 2048 before; 2048
                                    or less keeps the stock step)
    GMLX_PREFILL_FUSED_256=0    price head dim 256 as unfused, as on a GPU
                                    without NAX
    GMLX_PREFILL_HEADROOM_CAP=1 raise the body cap to min(half the live
                                    free working set, the configured
                                    GMLX_CACHE_LIMIT_GB); requires a cache
                                    limit (the churn-safe clamp) and is off
                                    by default pending receipts
    GMLX_MTP_SEED_SCORE_CAP_GB  explicit cap for the MTP teacher-force
                                    seed chunks (default: half the estimated
                                    free working set at seed time, floored
                                    at the prefill cap)
"""

from __future__ import annotations

import math
import os
import threading
import time
from typing import Callable, NamedTuple, Optional

import mlx.core as mx

from gmlx.cluster.memory import bound as cluster_bound
from gmlx.cluster.memory import floor as cluster_floor
from gmlx.cluster.memory import split_of as cluster_split_of
from gmlx.device import cpu_default_device, metal_value
from gmlx.envflags import env_bool, env_float, env_int
from gmlx.upstream.patching import link

_WS_CAP_BYTES: float | None = None
_FLAG = "_gmlx_prefill_decay"
# Marks the decay's prompt_step layer, so a later install can tell that the
# decay sits under it.
STEP_LAYER = "_gmlx_prefill_decay_step"

# Prefill-tick state, fed by the batched-serve scheduler (batch_sched).
# Single-threaded tick loop; plain module globals. Outside serve nothing
# calls the hooks, so the tick term stays inert there by construction.
# Known coarseness under max_models > 1: the globals mix signals across
# models (one model's observed per-token cost sizes another's next
# chunk, and the last generator to tick owns the pressure reading).
# Latency-only and self-correcting within a chunk or two of any switch;
# key by generator if a multi-model serve ever shows chunk thrash.
_LIVE_DECODE_ROWS = 0
_CHUNK_COST: tuple[int, float] | None = None  # (step tokens, wall seconds)
_LAST_STEP: int = 0


class ScoreTransientProfile(NamedTuple):
    """Per-arch description of the real prefill score transient."""

    heads: int = 1  # effective head count in the transient
    bytes_per_elem: int = 4  # effective bytes per score element
    depth_divisor: int = 1  # transient key length = (depth + step) / divisor
    base_step: int | None = None  # arch-default chunk (None = stock base)
    rows: int = 0  # live score rows under per-block evaluation (0 = the chunk)
    fused_min_step: int = 0  # chunks this wide or wider run fused (0 = never)
    fused_mask_bytes: int = 0  # mask bytes per score element of a fused chunk
    fixed_bytes: int = 0  # depth-independent streaming transient cap (0 = linear)


# model_type -> provider(model, prompt_cache) -> profile | None. A provider
# returns None whenever the arch would take a materializing path (kernels
# unavailable, batched sequences, quantized KV) so the dense default stays
# authoritative there.
_SCORE_PROFILES: dict[str, Callable] = {}
_PROFILE_LOGGED: set[str] = set()


def register_score_profile(model_type: str, provider: Callable) -> None:
    _SCORE_PROFILES[model_type] = provider


class TransientDeclaration(NamedTuple):
    """What a model type states from its config alone: its prefill
    attention is stock SDPA at this head dim, on plain 16-bit KV, or a
    ``profile`` of what its own kernels hold for one prompt. A reader with
    no model and no cache (the boot table, the fit check, the pull picker,
    an idle engine, the streaming KV room) prices the transient from it."""

    head_dim: int = 0
    profile: ScoreTransientProfile | None = None


# model_type -> from_config(config) -> TransientDeclaration | None. Only a
# declared model type prices below dense with no cache to inspect.
_TRANSIENT_DECLARATIONS: dict[str, Callable] = {}


def register_transient_declaration(model_type: str,
                                   from_config: Callable) -> None:
    _TRANSIENT_DECLARATIONS[model_type] = from_config


def _config_value(cfg, name: str):
    """``name`` from a config dict or object, its text config, or a
    model's args."""
    for c in (cfg, _attr(cfg, "text_config"), _attr(cfg, "args")):
        v = _attr(c, name)
        if v is not None:
            return v
    return None


def _attr(obj, name: str):
    """``name`` from a config dict, a config object or a module. A module
    and an attribute dict are dicts too, so the attribute is read first."""
    if obj is None:
        return None
    if type(obj) is dict:
        return obj.get(name)
    try:
        value = getattr(obj, name, None)
    except Exception:
        value = None
    if value is None and isinstance(obj, dict):
        value = obj.get(name)
    return value


def head_dim_declaration(config) -> TransientDeclaration | None:
    """The declaration of a model type whose every attention layer has the
    config's ``head_dim``."""
    dim = _config_value(config, "head_dim")
    return TransientDeclaration(int(dim)) if dim else None


def transient_declaration(model_or_config) -> TransientDeclaration | None:
    """The declaration of a model or of a synthesized config, or None when
    its model type registers none."""
    own = None if type(model_or_config) is dict \
        else _attr(model_or_config, "config")
    for cfg in (own, model_or_config):
        if cfg is None:
            continue
        mt = _config_value(cfg, "model_type")
        provider = _declaration_provider(mt) if isinstance(mt, str) else None
        if provider is None:
            continue
        try:
            decl = provider(cfg)
        except Exception:
            decl = None
        if decl is not None:
            return decl
    return None


_DECLARATION_IMPORTS: set[str] = set()


def _declaration_provider(model_type: str):
    """A model registers its declaration when its code is imported. A
    header reader runs before any model is built, so import the owned
    model's module once. That runs its package too, so either may
    register."""
    if (model_type not in _TRANSIENT_DECLARATIONS
            and model_type not in _DECLARATION_IMPORTS):
        _DECLARATION_IMPORTS.add(model_type)
        import contextlib
        import importlib

        with contextlib.suppress(Exception):
            from gmlx.models.owned import OWNED_LM_MODELS, OWNED_VLM_MODELS

            module = (OWNED_LM_MODELS.get(model_type)
                      or OWNED_VLM_MODELS.get(model_type))
            if module:
                importlib.import_module(module)
    return _TRANSIENT_DECLARATIONS.get(model_type)


def fused_mask_bytes(rows: int) -> int:
    """Mask bytes per score element of a fused chunk. A batch cache of
    ``rows`` rows masks with a [B, 1, step, S] bool array, built beside
    its [step, S] comparison. A single-row plain cache (``rows`` 0) masks
    with none."""
    return int(rows) + 1 if rows else 0


def declared_transient_bytes(decl: TransientDeclaration | None, heads: int,
                             kv_fp16: bool, ctx: int, rows: int,
                             cap: float | None, base: int, *,
                             hold_at_cap: bool = False,
                             nax: bool | None = None) -> float | None:
    """The fused prefill transient at ``ctx`` tokens for a declared model
    type, or None when the declaration does not apply and the reader's own
    dense price stands: no declaration, a quantized or KVarN cache, a head
    dim MLX does not run fused, or GMLX_PREFILL_SCORE_PROFILE=0.

    ``rows`` is the cache the prompt runs on: 0 for a single-row plain
    cache, else the rows of a batch cache. ``base`` is the chunk step the
    prefill runs from, and ``cap`` the body score cap (None reads this
    Mac's). The price is the runtime's own, so the two cannot differ.

    The runtime price drops by half at each context where the cap halves
    the step. ``hold_at_cap`` keeps the price at the cap from the first
    such context on, so it never falls as ``ctx`` grows. A reader that
    searches for the largest context that fits needs that.

    A ``profile`` declaration prices one prompt at the runtime's price of
    that profile; a batch cache disarms the kernels it describes, so the
    dense price stands for more rows."""
    if decl is None or not kv_fp16 or not heads:
        return None
    if not env_bool("GMLX_PREFILL_SCORE_PROFILE", True):
        return None
    if decl.profile is not None:
        p = decl.profile
        if rows > 1:
            return None
        if cap is None:
            cap = _body_cap_bytes()
        eff_base = int(base)
        if p.base_step and eff_base == _STOCK_BASE and "PREFILL_STEP_SIZE" not in os.environ:
            eff_base = int(p.base_step)
        price = _transient_price(p, int(ctx), int(heads), eff_base, cap)
        undecayed = (float(p.fixed_bytes) if p.fixed_bytes else
                     p.heads * _live_rows(eff_base, p.rows)
                     * (int(ctx) + eff_base) * p.bytes_per_elem
                     / p.depth_divisor)
        if hold_at_cap and undecayed > cap:
            price = max(price, float(cap))
        return price
    fused = fused_min_rows(decl.head_dim, nax=nax)
    if not fused:
        return None
    profile = ScoreTransientProfile(
        heads=int(heads), bytes_per_elem=2, fused_min_step=fused,
        fused_mask_bytes=fused_mask_bytes(rows))
    if cap is None:
        cap = _body_cap_bytes()
    price = _transient_price(profile, int(ctx), int(heads), int(base), cap)
    undecayed = profile.fused_mask_bytes * int(base) * (int(ctx) + int(base))
    if hold_at_cap and undecayed > cap:
        price = max(price, float(cap))
    return price


def runtime_kv_fp16(model) -> bool:
    """Whether the model's caches hold plain 16-bit KV, from the policy
    serve stamps on it. A model with no policy runs fp16. A scheme that
    either the single-row or the batched stack takes prices dense."""
    pol = _attr(model, "_gmlx_kv_policy")
    if pol is None:
        return True
    return not any(
        _attr(_attr(pol, mode), "verdict") in ("full", "partial")
        for mode in ("single", "batched"))


def resolve_score_profile(model, prompt_cache) -> Optional[ScoreTransientProfile]:
    """Look up and invoke the arch's profile provider; None keeps the dense
    model. Re-resolved per chunk so runtime kernel disables take effect on
    the next chunk."""
    if not env_bool("GMLX_PREFILL_SCORE_PROFILE", True):
        return None
    cfg = getattr(model, "config", model)
    mt = getattr(cfg, "model_type", None)
    if mt is None and isinstance(cfg, dict):
        mt = cfg.get("model_type")
    provider = _SCORE_PROFILES.get(mt) if mt else None
    if provider is None:
        return None
    try:
        return provider(model, prompt_cache)
    except Exception:
        return None


def fused_min_rows(head_dim: int, *, nax: bool | None = None) -> int:
    """Narrowest causal or array-masked prefill chunk of 16-bit activations
    that stock MLX runs through its fused attention kernel at this head dim
    on this GPU for any head count, where no [heads, step, S] score tensor
    exists. 0 = never fused.
    tests/gen/test_prefill_fused_rule.py pins the table against the
    installed MLX on the GPU."""
    if head_dim in (64, 72, 80, 96, 128):
        return 9
    if head_dim == 256 and _fused_256(nax=nax):
        return 1024
    return 0


def _fused_256(*, nax: bool | None = None) -> bool:
    # MLX 0.32.x runs head dim 256 fused at 1024+ rows only on NAX GPUs.
    if not env_bool("GMLX_PREFILL_FUSED_256", True):
        return False
    has_nax = _nax_available() if nax is None else bool(nax)
    return (0, 32, 3) <= _mlx_version() < (0, 33) and has_nax


def _nax_available() -> bool:
    try:
        import mlx_kquant as kq

        return bool(kq.nax_available())
    except Exception:
        return False


def _mlx_version() -> tuple[int, ...]:
    try:
        return tuple(
            int(x) for x in getattr(mx, "__version__", "").split(".")[:3])
    except ValueError:
        return (0,)


def _attention_head_dims(model) -> set[int] | None:
    """Head dims of the text model's attention, or None when the config
    describes an attention this rule does not cover (latent or split
    query and value dims). mlx-lm style models carry their config as
    ``args``, the others as ``config``, as kvarn_head_dims reads them."""
    for holder in (model, getattr(model, "language_model", None)):
        for cfg in (getattr(holder, "args", None),
                    getattr(holder, "config", None)):
            for c in (getattr(cfg, "text_config", None), cfg):
                if c is None:
                    continue
                if any(getattr(c, k, None) for k in (
                        "kv_lora_rank", "q_lora_rank", "qk_rope_head_dim",
                        "v_head_dim")):
                    return None
                heads = getattr(c, "num_attention_heads", None)
                dim = getattr(c, "head_dim", None)
                if not dim and heads and getattr(c, "hidden_size", None):
                    dim = int(c.hidden_size) // int(heads)
                if not dim:
                    continue
                dims = {int(dim)}
                if getattr(c, "global_head_dim", None):
                    dims.add(int(c.global_head_dim))
                return dims
    return None


def _plain_kv_types() -> tuple[type, ...]:
    from gmlx.cache import kv_cache as kc

    return (kc.KVCache, kc.RotatingKVCache, kc.BufferedRotatingKVCache,
            kc.ArraysCache, kc.ChunkedKVCache, kc.BatchKVCache,
            kc.BatchRotatingKVCache, kc.ConcatenateKVCache)


def fused_attention_profile(model, prompt_cache):
    """Provider for an arch whose prefill attention is stock SDPA with a
    causal or array mask: a chunk stock MLX runs fused prices no score
    transient. Arms only on the GPU and on a cache of plain float KV
    leaves, since quantized and KVarN caches run their own prefill
    attention, which materializes. With no cache to inspect, the dense
    model stays."""
    from gmlx.cache.kv_cache import ArraysCache

    if cpu_default_device():
        return None
    caches = list(_walk_caches(prompt_cache))
    if not caches:
        return None
    dims = _attention_head_dims(model)
    if not dims:
        return None
    rows = [fused_min_rows(d) for d in dims]
    if not all(rows):
        return None
    plain = _plain_kv_types()
    batch_rows = 0
    local_caches = 0
    for c in caches:
        if getattr(c, "cluster_remote", False):
            continue
        local_caches += 1
        # Recurrent ArraysCache subclasses hold no attention keys.
        if type(c) not in plain and not isinstance(c, ArraysCache):
            return None
        if _cache_is_quantized(c):
            return None
        lp = getattr(c, "left_padding", None)
        if isinstance(lp, mx.array):
            batch_rows = max(batch_rows, int(lp.size))
    if not local_caches:
        return None
    return ScoreTransientProfile(
        heads=score_heads(model), bytes_per_elem=2,
        fused_min_step=max(rows),
        fused_mask_bytes=fused_mask_bytes(batch_rows))


def _walk_caches(prompt_cache):
    """Yield leaf caches, flattening CacheList-shaped entries."""
    for entry in prompt_cache or ():
        for c in getattr(entry, "caches", None) or (entry,):
            yield c


def _cache_is_quantized(c) -> bool:
    # gmlx pooling caches expose is_quantized; mlx-lm/vlm quantized caches
    # carry a bits attribute.
    return (bool(getattr(c, "is_quantized", False))
            or getattr(c, "bits", None) is not None)


def build_score_profile(*, profile,
                        kernels_armed: Callable[[], bool] | None = None,
                        require_cache: type | tuple | None = None,
                        disarm_cache: type | tuple | None = None,
                        allow_quantized_pools: bool = False) -> Callable:
    """Provider factory composing the common opt-out predicates, so a
    per-arch provider is a declarative call instead of a bespoke cache walk.
    Returns closure(model, prompt_cache) -> profile | None:

    - kernels_armed(): live gate, checked first (re-resolved per chunk, so a
      runtime kernel disable reverts to dense decay on the next chunk).
    - disarm_cache: any instance (e.g. a batched cache class) -> None.
    - require_cache: at least one instance must be present; each must have an
      int offset (non-int = batched) and, unless allow_quantized_pools, be
      unquantized. Any OTHER cache with a bits attr (quantized KV) -> None.
    - profile: the ScoreTransientProfile, or a callable returning one
      (callable form re-resolves live state such as arch base-step envs).
    """
    def _provider(model, prompt_cache):
        matched = 0
        if kernels_armed is not None and not kernels_armed():
            return None
        for c in _walk_caches(prompt_cache):
            if disarm_cache is not None and isinstance(c, disarm_cache):
                return None
            if require_cache is not None and isinstance(c, require_cache):
                if not isinstance(getattr(c, "offset", 0), int):
                    return None
                if not allow_quantized_pools and _cache_is_quantized(c):
                    return None
                matched += 1
            elif getattr(c, "bits", None) is not None:
                return None
        if require_cache is not None and not matched:
            return None
        return profile() if callable(profile) else profile

    return _provider


def _enabled() -> bool:
    return env_bool("GMLX_PREFILL_DECAY", True)


def _env_cap_bytes() -> float | None:
    # Re-read per call (bench harnesses flip it); absolute authority.
    env = os.environ.get("GMLX_PREFILL_SCORE_CAP_GB")
    if env:
        try:
            return max(0.1, float(env)) * 1e9
        except ValueError:
            pass
    return None


def cap_bytes_for(ws: float) -> float:
    """The score transient cap on a box with working set ``ws``: the env
    cap when set, else 2 GB or 5 percent of the working set."""
    env = _env_cap_bytes()
    return env if env is not None else max(2e9, 0.05 * float(ws))


def _cap_bytes() -> float:
    # Explicit env wins; the device-derived default is probed once.
    env = _env_cap_bytes()
    if env is not None:
        return env
    global _WS_CAP_BYTES
    if _WS_CAP_BYTES is None:
        try:
            ws = float(metal_value("max_recommended_working_set_size"))
            _WS_CAP_BYTES = cap_bytes_for(ws)
        except Exception:
            _WS_CAP_BYTES = 4e9
    return _WS_CAP_BYTES


# MLX buffer-cache limit as configured by the server (bytes), when one is in
# force. Doubles as the churn-safe certificate for the headroom-raised body
# cap: a held transient above the recyclable cache limit churns the OS
# allocator every chunk, which is exactly why small decayed chunks beat full
# ones on materializing archs -- so the raise clamps to it and never
# activates without it.
_NOTED_CACHE_LIMIT: float | None = None


def note_cache_limit(nbytes: float | None) -> None:
    """Server hook: record the byte value passed to mx.set_cache_limit
    (None clears)."""
    global _NOTED_CACHE_LIMIT
    _NOTED_CACHE_LIMIT = None if nbytes is None else float(nbytes)


def cap_follows_headroom() -> bool:
    """Whether the body cap follows the live headroom, which falls as a
    prefill's KV grows (``_body_cap_bytes``)."""
    return (_env_cap_bytes() is None
            and env_bool("GMLX_PREFILL_HEADROOM_CAP", False)
            and _NOTED_CACHE_LIMIT is not None)


def _body_cap_bytes(room: float | None = None) -> float:
    """Body transient cap. Env keeps absolute authority; with
    GMLX_PREFILL_HEADROOM_CAP=1 AND a noted cache limit, the legacy 5% cap is
    raised to min(half the live free working set, the cache limit) -- big
    boxes stop over-decaying, held transients stay recyclable. Without both
    conditions (or on probe failure) the legacy cap is returned unchanged.
    The free working set is ``room`` when given, else the prefill caps'
    (``_prefill_room``)."""
    env = _env_cap_bytes()
    if env is not None:
        return env
    legacy = _cap_bytes()
    limit = _NOTED_CACHE_LIMIT
    if not cap_follows_headroom() or limit is None:
        return legacy
    if room is None:
        room = _prefill_room()
    if room is None:
        return legacy
    cap = max(legacy, min(_HEADROOM_FRACTION * room, limit))
    if cap > legacy and env_bool("GMLX_PREFILL_DECAY_LOG", False) \
            and "headroom-cap" not in _PROFILE_LOGGED:
        _PROFILE_LOGGED.add("headroom-cap")
        print(f"[prefill-decay] headroom cap active: {cap / 1e9:.2f} GB "
              f"(legacy {legacy / 1e9:.2f})", flush=True)
    return cap


def widest_heads(n):
    """A head count as a config states it: a per-layer list counts its
    widest layer."""
    if isinstance(n, (list, tuple)):
        return max((int(h) for h in n), default=0)
    return n


def score_heads(obj) -> int:
    """Attention head count that sizes the [heads, step, S] score transient.
    Accepts a model or a config; falls back conservatively."""
    cfg = getattr(obj, "config", obj)
    for c in (cfg, getattr(cfg, "text_config", None)):
        n = widest_heads(getattr(c, "num_attention_heads", None))
        if n:
            return int(n)
    return 32


def kv_depth(prompt_cache) -> int:
    """Current KV depth = max cache offset (0 when nothing is cached)."""
    d = 0
    for c in prompt_cache or ():
        off = getattr(c, "offset", None)
        if off is None:
            continue
        try:
            d = max(d, int(off))
        except (TypeError, ValueError):
            continue
    return d


def decayed_step(base: int, depth: int, heads: int,
                 cap: float | None = None,
                 profile: ScoreTransientProfile | None = None) -> int:
    """Largest halving tier of base whose score transient at this depth fits
    the cap. A base at or below the floor passes through untouched (an
    explicit small PREFILL_STEP_SIZE stays authoritative). Idempotent:
    re-decaying a decayed step returns it unchanged. A profile swaps the
    dense (heads, 2 bytes, full depth) transient model for the arch's real
    one; without a profile the fit test is unchanged."""
    if not base or base <= 0:
        return base
    if profile is not None and profile.fixed_bytes:
        return int(base)
    min_step = max(1, env_int("GMLX_PREFILL_MIN_STEP", 256))
    if cap is None:
        cap = _body_cap_bytes()
    if profile is not None:
        h, bpe, div = profile.heads, profile.bytes_per_elem, profile.depth_divisor
        rows, fused = profile.rows, profile.fused_min_step
        mask = profile.fused_mask_bytes
    else:
        h, bpe, div, rows, fused, mask = heads, 2, 1, 0, 0, 0

    def scores(s: int) -> float:
        return h * _live_rows(s, rows) * (depth + s) * bpe / div

    def fit(s: int) -> int:
        while s > min_step and scores(s) > cap:
            s //= 2
        return s

    step = int(base)
    if not (fused and step >= fused):
        return fit(step)
    floor = max(min_step, fused)
    while step > floor and mask * step * (depth + step) > cap:
        step = max(step // 2, floor)
    held = mask * step * (depth + step)
    if held <= cap or step <= min_step:
        return step
    # Over the cap even at the fused width: unfused only if that is smaller.
    sub = fit(step // 2)
    return sub if scores(sub) < held else step


def _live_rows(step: int, rows: int) -> int:
    return min(step, rows) if rows else step


def note_decode_pressure(rows: int) -> None:
    """Scheduler hook: live decode-batch width seen this tick (0 clears).
    Arms the tick term for the next prefill chunk."""
    global _LIVE_DECODE_ROWS
    _LIVE_DECODE_ROWS = max(0, int(rows))


def note_chunk_cost(seconds: float) -> None:
    """Scheduler hook: observed wall cost of the chunk that just ran, paired
    with the step decayed_for_batch last returned. A short final tail chunk
    under-reports per-token cost by up to one tier; the next full chunk
    corrects it."""
    global _CHUNK_COST
    if _LAST_STEP > 0 and seconds > 0.0:
        _CHUNK_COST = (int(_LAST_STEP), float(seconds))


def _tick_step(base: int) -> int | None:
    """Concurrency term: largest halving tier of base whose predicted wall
    time - last observed per-token chunk cost times the tier - fits the
    GMLX_PREFILL_TICK_MS budget. None = inert (no live decode rows, no
    observation yet, or the term is disabled). The first chunk after decode
    goes live runs full-size when nothing has been observed; its cost arms
    the term for the rest of the prefill."""
    if _LIVE_DECODE_ROWS <= 0 or _CHUNK_COST is None:
        return None
    budget_ms = env_float("GMLX_PREFILL_TICK_MS", 500.0)
    if budget_ms <= 0:
        return None
    obs_step, obs_secs = _CHUNK_COST
    per_tok_ms = 1e3 * obs_secs / obs_step
    min_step = max(1, env_int("GMLX_PREFILL_MIN_STEP", 256))
    step = int(base)
    while step > min_step and step * per_tok_ms > budget_ms:
        step //= 2
    return step


# Untracked weight bytes keyed by source (GGUF shard paths). Reloading the
# same file maps the same pages, so only the first registration per key
# counts; a drafter reload used to double the count and hold headroom
# negative, serializing admissions. Keys carry an owner set (the residency
# entries whose builds registered them): a key's bytes leave the estimate
# when its last owner is forgotten at teardown, so an evicted model stops
# taxing headroom while a sibling sharing its shards keeps them counted.
# Keys registered outside any owner window (single-model CLI runs) live
# for the process, which is their actual lifetime.
_UNTRACKED_WEIGHTS: dict[object, float] = {}
_UNTRACKED_OWNERS: dict[object, set] = {}
_UNTRACKED_LOCK = threading.Lock()
_WEIGHTS_OWNER: object | None = None
_THREAD_WEIGHTS_OWNER = threading.local()
_HEADROOM_FRACTION = 0.5


def set_untracked_weights_owner(owner: object | None) -> None:
    """Open (or close, with None) the ownership window: registrations
    attribute their key to ``owner``. A module global rather than a
    ContextVar: the residency pool opens the window on the request thread
    while the model builds on the engine's worker thread, and builds are
    serialized by the pool's build lock, so one window is live at a time."""
    global _WEIGHTS_OWNER
    _WEIGHTS_OWNER = owner


def set_thread_untracked_weights_owner(owner: object | None) -> None:
    """Open (or close, with None) a thread-local untracked-weights owner
    window so loads on their own thread (follower segments, image/video
    encoders) never collide with the global chat-build window."""
    _THREAD_WEIGHTS_OWNER.owner = owner


def thread_untracked_weights_owner() -> object | None:
    """The thread-local untracked-weights owner of the current thread, or None
    (without falling back to the global chat-build window)."""
    return getattr(_THREAD_WEIGHTS_OWNER, "owner", None)


def untracked_weights_owner() -> object | None:
    """The owner of the open ownership window, or None when none is open."""
    own = getattr(_THREAD_WEIGHTS_OWNER, "owner", None)
    return own if own is not None else _WEIGHTS_OWNER


def note_untracked_weights(nbytes: float, key: object = None) -> None:
    """Loader hook: bytes wired at inference but invisible to
    mx.get_active_memory (zero-copy mmap weights). Same-key registrations
    keep the first (the walk that read the file; re-walks see pages already
    counted), distinct keys sum. Every registration attributes ``key`` to
    the current owner whether or not its bytes were freshly counted, so a
    shared key (a drafter reloading the target's shards) stays counted
    until the last owning entry is torn down. ``key=None`` is dropped:
    unkeyed bytes could never be forgotten, which is the eviction leak in
    miniature."""
    if key is None:
        return
    owner = untracked_weights_owner()
    with _UNTRACKED_LOCK:
        _UNTRACKED_WEIGHTS.setdefault(key, float(nbytes))
        if owner is not None:
            _UNTRACKED_OWNERS.setdefault(key, set()).add(owner)


def forget_untracked_weights(owner: object) -> None:
    """Drop ``owner``'s attributions; a key's bytes leave the estimate only
    at zero owners. Called with exactly the keys that owner's build
    registered (recorded in the owner sets, never re-derived from paths)
    by the residency teardown that every eviction and reap funnels
    through, and by a failed build's unwind."""
    with _UNTRACKED_LOCK:
        _BUILD_CREDIT.pop(owner, None)
        for key in [k for k, o in _UNTRACKED_OWNERS.items() if owner in o]:
            owners = _UNTRACKED_OWNERS[key]
            owners.discard(owner)
            if not owners:
                del _UNTRACKED_OWNERS[key]
                _UNTRACKED_WEIGHTS.pop(key, None)
                _STREAMED_TRACKED.pop(key, None)
                _STREAMED_CAP.pop(key, None)


def deduct_untracked_weights(nbytes: float, key: object) -> None:
    """Shrink ``key``'s registration by ``nbytes``, floored at zero:
    streamed-out expert bytes are page cache, not wired weights, and never
    belong in the estimate (see install_expert_streaming). Ends the key's
    build credit even when nothing is left to deduct: the install has
    accounted the streamed bytes by then."""
    if key is None:
        return
    with _UNTRACKED_LOCK:
        _end_build_credit_locked(key)
        _deduct_locked(nbytes, key)


def add_untracked_weights(nbytes: float, key: object) -> None:
    """Grow ``key``'s registration by ``nbytes``: weights its load held as
    tracked copies and has since mapped from the file again (an expert
    store let go). A key with no registration is left alone."""
    if key is None or nbytes <= 0:
        return
    with _UNTRACKED_LOCK:
        if key in _UNTRACKED_WEIGHTS:
            _UNTRACKED_WEIGHTS[key] += float(nbytes)


def _deduct_locked(nbytes: float, key: object) -> None:
    if nbytes > 0 and key in _UNTRACKED_WEIGHTS:
        _UNTRACKED_WEIGHTS[key] = max(
            0.0, _UNTRACKED_WEIGHTS[key] - float(nbytes))


def untracked_weight_bytes() -> float:
    with _UNTRACKED_LOCK:
        return sum(_UNTRACKED_WEIGHTS.values())


def untracked_weight_bytes_excluding(owners) -> float:
    """Total untracked weight bytes excluding keys owned solely by ``owners``,
    computed in one lock hold so a concurrent segment load cannot be credited
    without first being counted in the total."""
    owner_set = set(owners) if owners else set()
    if not owner_set:
        return untracked_weight_bytes()
    with _UNTRACKED_LOCK:
        total = 0.0
        for key, n in _UNTRACKED_WEIGHTS.items():
            ks = _UNTRACKED_OWNERS.get(key)
            if ks and ks <= owner_set:
                continue
            total += n
        return total


def untracked_weight_bytes_for(key: object) -> float:
    with _UNTRACKED_LOCK:
        return _UNTRACKED_WEIGHTS.get(key, 0.0)


def untracked_weight_bytes_of(owner: object) -> tuple[float, float]:
    """``(sole, held)`` for ``owner``: the bytes of the keys it alone
    holds, which its teardown's forget takes out of the estimate, and the
    bytes of every key attributed to it, shared ones included."""
    return untracked_weight_bytes_of_owners((owner,))


def untracked_weight_bytes_of_owners(owners) -> tuple[float, float]:
    """``(sole, held)`` across ``owners``: the bytes of keys whose owners
    are all inside ``owners`` (freed when every one of them tears down),
    and the bytes of every key any of them holds."""
    owner_set = set(owners)
    if not owner_set:
        return 0.0, 0.0
    sole = held = 0.0
    with _UNTRACKED_LOCK:
        for key, ks in _UNTRACKED_OWNERS.items():
            if ks & owner_set:
                n = _UNTRACKED_WEIGHTS.get(key, 0.0)
                held += n
                if ks <= owner_set:
                    sole += n
    return sole, held


def untracked_sheddable_groups(owners) -> list[tuple[frozenset, float]]:
    """Connected owner groups inside ``owners`` that co-own at least one
    untracked weight key whose entire owner set is inside ``owners`` (and
    which has more than one owner). Each tuple is ``(group_owners, shared_bytes)``
    counting only multi-owner keys fully covered by that group."""
    owner_set = set(owners)
    if len(owner_set) < 2:
        return []
    shared_keys: list[tuple[frozenset, float]] = []
    with _UNTRACKED_LOCK:
        for key, ks in _UNTRACKED_OWNERS.items():
            if len(ks) > 1 and ks <= owner_set:
                n = _UNTRACKED_WEIGHTS.get(key, 0.0)
                if n > 0:
                    shared_keys.append((frozenset(ks), float(n)))
    if not shared_keys:
        return []
    # Merge overlapping co-owner sets into connected components so shedding a
    # component frees all of its shared weight keys cleanly.
    groups: list[tuple[set, float]] = []
    for ks, n in shared_keys:
        merged_owners = set(ks)
        merged_bytes = n
        keep: list[tuple[set, float]] = []
        for g_owners, g_bytes in groups:
            if g_owners & merged_owners:
                merged_owners |= g_owners
                merged_bytes += g_bytes
            else:
                keep.append((g_owners, g_bytes))
        keep.append((merged_owners, merged_bytes))
        groups = keep
    return [(frozenset(g), b) for g, b in groups]


# The untracked registry's mirror image: bytes mx.get_active_memory counts
# that are not live working set. A streamed model's expert stacks can load
# as allocator-tracked zero-copy arrays; their pages are file-backed and
# reclaimed under pressure (decode reads them through the disk arena), so
# leaving them in the active term holds headroom ~150 GB negative on an
# over-RAM model and the governor sheds every request from red. Same key,
# owner, and teardown lifecycle as the untracked registry.
_STREAMED_TRACKED: dict[object, dict[str, float]] = {}
_STREAMED_CAP: dict[object, float] = {}


def note_streamed_tracked_bytes(nbytes: float, key: object = None,
                                source: str = "experts",
                                cap: float | None = None) -> None:
    """Credit ``source``'s streamed bytes for ``key``. Idempotent per
    (key, source) so re-installs never double-credit; sources sum (compose
    streams table and experts), clamped at ``cap`` (the key's tracked
    bytes) so the union can never credit more than was tracked. Any
    source's credit ends the key's build credit."""
    if key is None or nbytes <= 0:
        return
    with _UNTRACKED_LOCK:
        _note_streamed_locked(nbytes, key, source, cap)
        _end_build_credit_locked(key)


def _note_streamed_locked(nbytes: float, key: object, source: str,
                          cap: float | None, window: bool = True) -> None:
    _STREAMED_TRACKED.setdefault(key, {}).setdefault(source, float(nbytes))
    if cap is not None:
        _STREAMED_CAP[key] = max(_STREAMED_CAP.get(key, 0.0), float(cap))
    owner = untracked_weights_owner()
    if window and owner is not None:
        _UNTRACKED_OWNERS.setdefault(key, set()).add(owner)


def credit_streamed(key: object, nbytes: float, tracked: float,
                    source: str, prior: float = 0.0,
                    window: bool = True) -> float:
    """Account ``nbytes`` of ``source`` streamed out of a load whose
    allocator-tracked weight bytes are ``tracked``, of which ``prior`` an
    earlier source already credited: credit the share the tracker counts,
    deduct the rest from the untracked registration. Each byte is freed
    once in every regime. The open build credit shrinks by ``nbytes``, so
    the bytes not yet accounted stay covered until
    :func:`end_build_credit` closes it after the install's last step.
    ``window`` False leaves the open window's owner out: a model loaded
    before it streams a table it held (``table_stream.drop_gathered_tables``)
    while another model builds. Returns the credit."""
    credit = min(float(nbytes), max(0.0, float(tracked) - prior))
    with _UNTRACKED_LOCK:
        if key is not None:
            if credit > 0:
                _note_streamed_locked(credit, key, source, tracked, window)
            _deduct_locked(float(nbytes) - credit, key)
        for owner in _build_owners_locked(key, window):
            active0, cap = _BUILD_CREDIT[owner]
            _BUILD_CREDIT[owner] = (active0, max(0.0, cap - float(nbytes)))
    return credit


def end_build_credit(key: object, window: bool = True) -> None:
    """End the build credit of ``key``'s owners and, unless ``window`` is
    False, of the open owner: the install has accounted every streamed
    byte."""
    with _UNTRACKED_LOCK:
        _end_build_credit_locked(key, window)


def release_streamed_tracked_bytes(nbytes: float, key: object,
                                   source: str = "experts") -> None:
    """Take back up to ``nbytes`` of ``source``'s credit for ``key``, and
    lower its cap by all ``nbytes``: bytes the tracker stopped counting
    after the credit, such as expert stacks unmapped once the feeders own
    them. The tracked total falls by every freed byte, whichever source's
    credit covered it.
    Without a key nothing was credited; the build's credit for the open
    owner ends instead, or it would keep crediting the freed bytes."""
    if nbytes <= 0:
        return
    with _UNTRACKED_LOCK:
        if key is None:
            _end_build_credit_locked(None)
            return
        # The cap first: a table credit can cover tracked expert bytes,
        # leaving the experts no credit of their own to take back.
        if key in _STREAMED_CAP:
            _STREAMED_CAP[key] = max(0.0, _STREAMED_CAP[key] - float(nbytes))
        sources = _STREAMED_TRACKED.get(key)
        if sources and source in sources:
            sources[source] -= min(float(nbytes), sources[source])


# A streaming build's window: the walk wraps the routed experts as
# tracked views (or the warm pass registers them untracked) long before
# the install credits or deducts them at the first request. Until then the
# estimate reads the whole file as live. owner -> (active bytes at the
# build's start, streamed bytes). The credit is what the load has added so
# far, up to the streamed bytes. Each streamed share the install accounts
# shrinks it by that share, the end of the install ends it, and so does
# the owner's teardown.
_BUILD_CREDIT: dict[object, tuple[float, float]] = {}


def note_build_credit(owner: object, streamed_bytes: float) -> None:
    if owner is None or streamed_bytes <= 0:
        return
    try:
        active = float(mx.get_active_memory())
    except Exception:
        return
    with _UNTRACKED_LOCK:
        _BUILD_CREDIT[owner] = (active, float(streamed_bytes))


def add_build_credit(owner: object, nbytes: float,
                     active0: float | None = None) -> None:
    """Widen ``owner``'s build credit by ``nbytes`` of streamed bytes its
    load tracks although the build did not expect it to: a table that
    fell back to a tracked buffer. Opens a credit from ``active0``, the
    active bytes before those were added, when the build had none."""
    if owner is None or nbytes <= 0:
        return
    if active0 is None:
        try:
            active0 = float(mx.get_active_memory())
        except Exception:
            return
    with _UNTRACKED_LOCK:
        start, cap = _BUILD_CREDIT.get(owner, (float(active0), 0.0))
        _BUILD_CREDIT[owner] = (start, cap + float(nbytes))


def _build_owners_locked(key: object, window: bool = True) -> list:
    """The owners with an open build credit that ``key``'s install ends:
    the key's owners and, unless ``window`` is False, the open window's
    owner."""
    owners: set[object] = set(_UNTRACKED_OWNERS.get(key, ()))
    owner = untracked_weights_owner()
    if window and owner is not None:
        owners.add(owner)
    return [o for o in owners if o in _BUILD_CREDIT]


def _end_build_credit_locked(key: object, window: bool = True) -> None:
    for owner in _build_owners_locked(key, window):
        _BUILD_CREDIT.pop(owner, None)


def _build_credit_locked(active: float) -> float:
    total = 0.0
    for owner, (active0, cap) in _BUILD_CREDIT.items():
        untracked = sum(_UNTRACKED_WEIGHTS.get(k, 0.0)
                        for k, o in _UNTRACKED_OWNERS.items() if owner in o)
        total += min(cap, max(0.0, active - active0) + untracked)
    return total


def build_credit_bytes() -> float:
    try:
        active = float(mx.get_active_memory())
    except Exception:
        return 0.0
    with _UNTRACKED_LOCK:
        return _build_credit_locked(active)


def streamed_tracked_bytes() -> float:
    with _UNTRACKED_LOCK:
        total = 0.0
        for key, sources in _STREAMED_TRACKED.items():
            s = sum(sources.values())
            cap = _STREAMED_CAP.get(key)
            total += s if cap is None else min(s, cap)
        return total


def headroom_bytes(m: float | None = None) -> float | None:
    """Estimated live free working set: recommended working set minus
    zero-copy weights minus MLX-tracked allocations, plus the streamed
    expert bytes the tracker counts but the pager can reclaim, the tables
    held in memory that a reclaim drops (``stream.table_hold``) and the
    open build credit. The buffer cache counts as free (the allocator
    evicts it under pressure). In a process under the wired cap
    (``capacity.cap_applies``), it is measured under the cap instead
    (``capacity.wired_cap_bytes``, ``m`` its margin), and the buffer
    cache counts as used. Sampled fresh per call, never memoized. The one
    shared accounting: the governor, the prefill caps, the serve memory
    trace, the load gate and the admission gate all read this. It is this
    Mac's alone; the prefill caps and the admission projection read it
    through :func:`split_headroom_bytes`."""
    from gmlx.serve.capacity import cap_applies, wired_cap_bytes

    try:
        if cap_applies():
            base = wired_cap_bytes(m=m)
            # Under a raised wired limit, MLX wires its active bytes plus
            # its buffer cache, so the cache is not free room under the
            # cap.
            cache = float(mx.get_cache_memory())
        else:
            base = float(metal_value("max_recommended_working_set_size"))
            cache = 0.0
        active = float(mx.get_active_memory())
    except Exception:
        return None
    if base is None:
        return None
    with _UNTRACKED_LOCK:
        build = _build_credit_locked(active)
    from gmlx.stream.table_hold import reclaimable_bytes

    return (base - untracked_weight_bytes() + streamed_tracked_bytes()
            + reclaimable_bytes() + build - active - cache)


_headroom_bytes = headroom_bytes


def split_headroom_bytes(m: float | None = None) -> float | None:
    """:func:`headroom_bytes`, or on the engine thread of a split model the
    least of it and each follower's last reported headroom
    (``gmlx.cluster.memory.floor``): a prefill chunk and a join run on every
    Mac of the split. What the prefill caps and the admission projection
    read; the governor sheds and evicts on this Mac and reads its own."""
    return cluster_floor(headroom_bytes() if m is None else headroom_bytes(m))


def _prefill_room() -> float | None:
    """The prefill caps' headroom: :func:`split_headroom_bytes` of the
    ``_headroom_bytes`` hook."""
    return cluster_floor(_headroom_bytes())


# What a prefill beside a decode holds over FINE, per MB of its buffer size
# cap, with a margin over the most measured on MoE, dense and hybrid models
# at deep prompts and served chunk sizes.
BESIDE_TRANSIENT_PER_CAP = 12
# The least size cap a prefill beside a decode steps down to. Under its
# price the prefill takes its prefill caps.
BESIDE_FLOOR_MB = 128


def beside_transient_bytes(mb: int) -> float:
    """The bytes a prefill beside a decode holds over FINE on buffers of
    at most ``mb`` MB."""
    return BESIDE_TRANSIENT_PER_CAP * float(mb) * (1 << 20)


def _beside_room() -> float | None:
    """This Mac's free working set for a prefill beside a decode: its
    headroom less the held tables and the open build credit it counts,
    which no reclaim drops before the step allocates, with MLX's buffer
    cache read as room under the wired cap, where the headroom counts it
    as used. A step's transient goes back to that cache, and the next
    step's reuses those buffers."""
    from gmlx.serve.capacity import cap_applies
    from gmlx.stream.table_hold import reclaimable_bytes

    room = _headroom_bytes()
    if room is None:
        return None
    room -= float(reclaimable_bytes()) + build_credit_bytes()
    if not cap_applies():
        return room
    try:
        return room + float(mx.get_cache_memory())
    except Exception:
        return room


def beside_cap_mb(top: int) -> int | None:
    """The buffer size cap, in MB, of a prefill beside a decode: the
    largest of ``top`` and the powers of two under it, down to
    BESIDE_FLOOR_MB, whose transient fits half this Mac's free working set
    (``_beside_room``) less the score transient cap: two prefills beside a
    decode, each with its score transient, fit that room. None when none fits,
    and the prefill takes its prefill caps; ``top`` when the headroom
    cannot be read. Read at each prefill step, from this Mac's headroom
    alone, the score transient cap too. Under GMLX_PREFILL_HEADROOM_CAP=1
    with a noted cache limit of half the room or more, the score cap is
    half the room, and every prefill beside a decode takes its prefill caps."""
    room = _beside_room()
    if room is None:
        return top
    budget = _HEADROOM_FRACTION * room - _body_cap_bytes(room)
    mb = top
    while beside_transient_bytes(mb) > budget:
        if mb <= BESIDE_FLOOR_MB:
            return None
        mb = max(BESIDE_FLOOR_MB, 1 << ((mb - 1).bit_length() - 1))
    return mb


def own_wired_bytes() -> float | None:
    """The bytes this process holds wired, by the same accounting as
    ``headroom_bytes``: MLX's active bytes and buffer cache, and the
    mapped weights outside MLX's tracker, less the streamed expert bytes
    the tracker counts but the pager can reclaim. Host counters only, no
    device sync. None when MLX's counters cannot be read."""
    try:
        active = float(mx.get_active_memory())
        cache = float(mx.get_cache_memory())
    except Exception:
        return None
    return (active + cache + untracked_weight_bytes()
            - streamed_tracked_bytes())


def score_transient_bytes(model, prompt_cache, depth: int,
                          prefill_rows: int | None = None,
                          base_step: int | None = None) -> float:
    """Projected peak prefill score transient for a request at ``depth``,
    evaluated at the chunk step the decay policy would actually choose
    there. Uses the arch's ScoreTransientProfile when one arms (resolved
    against ``prompt_cache``; a batched cache may disarm the profile, which
    falls back to the dense model, the conservative side). ``prefill_rows``,
    when the caller knows them, size a fused chunk's mask in place of the
    cache's own rows."""
    heads = score_heads(model)
    if not any(True for _ in _walk_caches(prompt_cache)):
        # No cache yet: the prompt's own plain cache may arm a fused
        # profile, whose cut chunks can outgrow the dense price.
        from gmlx.cache.kv_cache import KVCache

        rows = int(prefill_rows or 1)
        if not cpu_default_device():
            # A declared model type runs fused on the batch cache the
            # request will get, so the fused price is the price.
            decl = transient_declaration(model)
            # Keep a streamed model's adopted step instead of overriding it
            # with the config declaration's in-RAM base step.
            adopted = getattr(model, "_gmlx_adopted_prefill_step", None)
            decl_base = _run_base(
                model,
                decl.profile if (decl is not None and not adopted) else None,
                base_step, rows)
            declared = declared_transient_bytes(
                decl, heads, runtime_kv_fp16(model),
                depth, rows, None, decl_base)
            if declared is not None:
                return declared
        dense = _transient_price(
            None, depth, heads, _run_base(model, None, base_step, rows))
        probe = resolve_score_profile(model, [KVCache()])
        if probe is None or not probe.fused_min_step:
            return dense
        probe = probe._replace(fused_mask_bytes=fused_mask_bytes(rows))
        return max(dense, _transient_price(
            probe, depth, heads, _run_base(model, probe, base_step, rows)))
    profile = resolve_score_profile(model, prompt_cache)
    if profile is not None and profile.fused_min_step and prefill_rows:
        profile = profile._replace(
            fused_mask_bytes=fused_mask_bytes(int(prefill_rows)))
    return _transient_price(
        profile, depth, heads,
        _run_base(model, profile, base_step, int(prefill_rows or 1)))


def _default_base(model, base) -> bool:
    """True when ``base`` is a default an arch profile's step replaces: the
    stock step, or the streamed step serve adopted for ``model``, with no
    PREFILL_STEP_SIZE set."""
    if "PREFILL_STEP_SIZE" in os.environ:
        return False
    return base in (_STOCK_BASE,
                    getattr(model, "_gmlx_adopted_prefill_step", None))


def _run_base(model, profile, base: int | None, rows: int = 1) -> int:
    """The base step a prefill of ``rows`` prompts on ``model`` runs
    from: ``base`` (the generator's step) when given, else
    PREFILL_STEP_SIZE, the adopted streamed step or the stock one; then the
    arch profile's step over a default, or else moe_base_step over the
    stock one."""
    step = int(base or env_int("PREFILL_STEP_SIZE", 0)
               or getattr(model, "_gmlx_adopted_prefill_step", None)
               or _STOCK_BASE)
    if (profile is not None and profile.base_step
            and _default_base(model, step)):
        step = int(profile.base_step)
    elif step == _STOCK_BASE and _default_base(model, step):
        step = moe_base_step(model, rows) or step
    return step


def _transient_price(profile: ScoreTransientProfile | None, depth: int,
                     heads: int, base: int,
                     cap: float | None = None,
                     *, hold_at_cap: bool = False) -> float:
    """``cap`` is the body score cap, None for this Mac's.
    ``hold_at_cap`` keeps the price at ``cap`` once the undecayed base
    crosses it, so context binary searches never see a drop."""
    if cap is None:
        cap = _body_cap_bytes()
    if profile is not None and profile.fixed_bytes:
        return float(profile.fixed_bytes)
    step = decayed_step(base, depth, heads, cap=cap, profile=profile)
    if profile is not None:
        h, bpe, div = (profile.heads, profile.bytes_per_elem,
                       profile.depth_divisor)
        rows = profile.rows
    else:
        h, bpe, div, rows = heads, 2, 1, 0

    def scores(s: int) -> float:
        return h * _live_rows(s, rows) * (depth + s) * bpe / div

    if profile is None or not profile.fused_min_step:
        price = scores(step)
        if hold_at_cap and scores(base) > cap:
            price = max(price, float(cap))
        return price
    fused = profile.fused_min_step
    held = (float(profile.fused_mask_bytes * step * (depth + step))
            if step >= fused else scores(step))
    # A chunk cut under the fused width runs unfused: whole while it fits
    # the cap, else at most the floor chunk.
    min_step = max(1, env_int("GMLX_PREFILL_MIN_STEP", 256))
    cut = min(scores(fused - 1), max(cap, scores(min_step)))
    price = max(held, cut)
    if hold_at_cap and float(profile.fused_mask_bytes * base * (depth + base)) > cap:
        price = max(price, float(cap))
    return price


def _seed_cap_bytes() -> float:
    # Explicit env wins; otherwise size the seed cap from live headroom.
    # The seed runs once per request at worst-case residency (post-prefill),
    # so no fixed fraction of the box can both pin a small model's seed at
    # full chunks and stay inside a near-capacity model's remaining
    # gigabytes. Floor at the body cap: the seed never decays harder than
    # the prefill body.
    env = os.environ.get("GMLX_MTP_SEED_SCORE_CAP_GB")
    if env:
        try:
            return max(0.1, float(env)) * 1e9
        except ValueError:
            pass
    room = _prefill_room()
    if room is None:
        return _body_cap_bytes()
    return max(_body_cap_bytes(), _HEADROOM_FRACTION * room)


def decayed_seed_step(base: int, depth: int, heads: int,
                      profile: ScoreTransientProfile | None = None) -> int:
    """Depth-decayed chunk for the MTP teacher-force head seed. The seed is a
    single block (churn cost ~1/n_layers of the prefill body's) and larger
    seed chunks measurably raise draft acceptance and decode throughput, so
    its cap defaults to half the live free working set rather than the body
    cap: full chunks whenever memory allows, decay only near capacity.
    Honors the kill switch, which the body-side wrappers gate at install."""
    if not _enabled():
        return base
    step = decayed_step(base, depth, heads, cap=_seed_cap_bytes(),
                        profile=profile)
    if step != base and env_bool("GMLX_PREFILL_DECAY_LOG", False):
        print(f"[prefill-decay] seed depth {depth}: step {base} -> {step}",
              flush=True)
    return step


# Stock serve base (mlx_vlm DEFAULT_PREFILL_STEP_SIZE); a batch base equal to
# this with no PREFILL_STEP_SIZE env means "defaulted", the only state an
# arch-default base_step may override.
_STOCK_BASE = 2048

# A MoE whose routed experts average at most this many rows of a stock chunk
# takes the wider base step while the free working set keeps the floor, which
# keeps a wider chunk off a model near the wired ceiling.
_MOE_WIDE_MAX_ROWS = 128
# The wide step pays off from this GPU generation on; older chips keep the
# stock chunk unless GMLX_MOE_WIDE_STEP names one.
_MOE_WIDE_MIN_GEN = 17
_MOE_WIDE_FLOOR_BYTES = 20 << 30
_EXPERTS = ("num_experts", "num_local_experts", "n_routed_experts",
            "moe_num_experts")


def _moe_widths(model) -> tuple[int, int]:
    """(routed experts, experts per token) from the model's config or
    args, else (0, 0)."""
    from gmlx.serve.mem_preflight import _get
    from gmlx.stream.budget import _TOP_K, _width

    for root in (getattr(model, "config", None), getattr(model, "args", None)):
        for c in (_get(root, "text_config"), root):
            if c is None:
                continue
            e, k = _width(c, *_EXPERTS), _width(c, *_TOP_K)
            if e and k:
                return e, k
    return 0, 0


def prompt_rows(batch) -> int:
    """The prompts a prompt batch prefills together, at least 1."""
    return len(getattr(batch, "uids", None) or ()) or 1


def _wide_step() -> int:
    """GMLX_MOE_WIDE_STEP when it names a number; else 4096 from
    _MOE_WIDE_MIN_GEN on (an unknown generation counts as new) and the
    stock chunk before."""
    raw = os.environ.get("GMLX_MOE_WIDE_STEP", "").strip()
    if raw:
        try:
            return int(raw)
        except ValueError:
            pass
    from gmlx.load.dtypes import gpu_arch_gen

    gen = gpu_arch_gen()
    return 4096 if gen == 0 or gen >= _MOE_WIDE_MIN_GEN else _STOCK_BASE


def moe_base_step(model, rows: int = 1) -> int | None:
    """The wide step (_wide_step) for a MoE whose experts average at most
    _MOE_WIDE_MAX_ROWS rows of a stock chunk of ``rows`` prompts, keep
    their weights resident, and leave _MOE_WIDE_FLOOR_BYTES of free
    working set; else None, and None with the decay off."""
    wide = _wide_step()
    if wide <= _STOCK_BASE or not _enabled():
        return None
    e, k = _moe_widths(model)
    if not e or max(1, rows) * _STOCK_BASE * k > _MOE_WIDE_MAX_ROWS * e:
        return None
    from gmlx.stream.expert_streaming import experts_streamed

    try:
        if experts_streamed(model):
            return None
    except Exception:
        return None
    room = _prefill_room()
    if room is None or room < _MOE_WIDE_FLOOR_BYTES:
        return None
    return wide


def _folds(batch) -> bool:
    """True when the batch runs its last chunk and its last prompt token in
    one forward: no drafter, and a model that keeps only the last logits."""
    from gmlx._vendor.mlx_vlm.generate.ar import _keeps_last_logits

    return (getattr(batch, "draft_model", None) is None
            and _keeps_last_logits(batch.model))


def _cut_chunk(batch, step: int) -> int:
    """The chunk prompt_step, the folded last forward or the MTP prefill body
    runs from ``step``: cut at the columns left, the next right-padded row
    end and the next prefix-cache checkpoint column."""
    embeds = getattr(batch, "_inputs_embeds", None)
    if embeds is None:
        return step
    n = min(step, int(embeds.shape[1]) - (0 if _folds(batch) else 1))
    start = int(getattr(batch, "_processed_prompt_columns", 0) or 0)
    if getattr(batch, "_right_pad_per_row", None) is not None:
        ends = [e for e in batch._suffix_lens if e > start]
        if ends:
            n = min(n, min(ends) - start)
    nxt = getattr(batch, "_next_apc_checkpoint_column", None)
    col = nxt() if callable(nxt) else None
    if isinstance(col, int):
        n = min(n, col - start)
    return n


def fit_cut(batch, n: int) -> int:
    """``n`` once a caller has cut a chunk from the decayed step: a chunk
    under the fused width runs unfused, so it takes the dense fit, and a
    wider one stays whole, as the step it was cut from does."""
    model = getattr(batch, "model", None)
    cache = getattr(batch, "prompt_cache", None)
    if n <= 0 or model is None or not _enabled():
        return n
    profile = resolve_score_profile(model, cache)
    if profile is None or not profile.fused_min_step:
        return n
    from gmlx.cluster.memory import bound as cluster_bound
    from gmlx.cluster.memory import split_of as cluster_split_of

    with cluster_bound(cluster_split_of(model)):
        return decayed_step(n, kv_depth(cache), score_heads(model),
                            profile=profile)


def size_chunk(model, profile, base: int, depth: int, cols, cut,
               rows: int = 1, request=None) -> tuple[int, int, bool]:
    """``decayed_for_batch`` on explicit state: ``base`` the batch's step,
    ``depth`` the cached columns, ``cols()`` the columns the loop chunks
    (None: no tail merge), ``cut(step)`` the chunk the loop runs from a
    step, ``rows`` the batch's prompts, ``request(base)`` the request step
    of that base. Returns the step, the run base and whether the tick set
    it."""
    base = _run_base(model, profile, base, rows)
    if request is not None:
        base = request(base)
    heads = score_heads(model)
    step = decayed_step(base, depth, heads, profile=profile)
    from gmlx.stream.expert_streaming import experts_streamed

    streamed = experts_streamed(model)
    # A streamed chunk reads every expert once at any width, so a narrower
    # chunk stalls decode as long and adds passes.
    tick = None if streamed else _tick_step(base)
    ticked = False
    if tick is not None and tick < step:
        step, ticked = tick, True
        if profile is not None and step < profile.fused_min_step:
            # Below the fused width the chunk materializes: refit the cap.
            step = decayed_step(step, depth, heads, profile=profile)
    if (profile is not None and profile.fused_min_step
            and step >= profile.fused_min_step):
        n = cut(step)
        if 0 < n < profile.fused_min_step:
            step = decayed_step(n, depth, heads, profile=profile)
    if step == base and cols is not None and streamed:
        from gmlx.stream.expert_streaming import merge_prefill_tail

        step = merge_prefill_tail(step, cols()) or step
    return step, base, ticked


def decayed_for_batch(batch) -> int | None:
    """Depth-decayed prefill step for a PromptProcessingBatch-shaped object
    (None passes through: caller falls back to one-shot)."""
    # A pinned step wins outright: the media-block chunker pins the one
    # chunk it widens to a whole image block (<= 384 tokens on DeepSeek-V4),
    # which decay would otherwise re-cut mid-block from inside its wrap.
    pinned = getattr(batch, "_gmlx_pinned_step", None)
    if pinned:
        return int(pinned)
    base = batch.prefill_step_size
    if not base or not _enabled():
        return base
    profile = resolve_score_profile(batch.model, batch.prompt_cache)
    depth = kv_depth(batch.prompt_cache)
    embeds = getattr(batch, "_inputs_embeds", None)
    # The loop chunks the prompt less its last token, or the whole prompt
    # when the last chunk and the last token run as one.
    cols = None if embeds is None else (
        lambda: embeds.shape[1] - (0 if _folds(batch) else 1))
    # A split model's chunk runs on every Mac of the split: its caps read
    # the followers' headroom too.
    with cluster_bound(cluster_split_of(batch.model)):
        step, run_base, ticked = size_chunk(
            batch.model, profile, base, depth, cols,
            lambda s: _cut_chunk(batch, s), prompt_rows(batch),
            request=lambda b: batch_request_step(batch, b))
    global _LAST_STEP
    _LAST_STEP = int(step or 0)
    if env_bool("GMLX_PREFILL_DECAY_LOG", False):
        if profile is not None and "profile" not in _PROFILE_LOGGED:
            _PROFILE_LOGGED.add("profile")
            print(f"[prefill-decay] score profile active: {profile}",
                  flush=True)
        if run_base != base and "base" not in _PROFILE_LOGGED:
            _PROFILE_LOGGED.add("base")
            print(f"[prefill-decay] base step {base} -> {run_base}",
                  flush=True)
        base = run_base
        if ticked:
            print(f"[prefill-decay] tick: step {base} -> {step} "
                  f"(rows {_LIVE_DECODE_ROWS})", flush=True)
        elif step != base:
            print(f"[prefill-decay] depth {depth}: step {base} -> {step}",
                  flush=True)
    return step


class PrefillMemoryError(RuntimeError):
    """A prompt chunk cannot run within measured free memory even at
    ``GMLX_PREFILL_MIN_STEP``. Carries ``_kq_prefill_fail`` so the tick
    guard fails only that prompt's row(s) without disturbing other work."""

    _kq_prefill_broken: list | None = None
    _kq_prefill_fail: bool = False


_PREFILL_WAIT_S = 2.0
_PREFILL_POLL_S = 0.05
_poll_sleep = time.sleep


def _chunk_est_bytes(batch, step: int) -> float:
    model = getattr(batch, "model", None)
    cache = getattr(batch, "prompt_cache", None)
    if model is None:
        return 0.0
    profile = resolve_score_profile(model, cache)
    heads = score_heads(model)
    depth = kv_depth(cache)
    return float(_transient_price(profile, depth, heads, max(1, int(step))))


def _chunk_peaks(batch) -> dict[int, float]:
    peaks = getattr(batch, "_kq_chunk_peaks", None)
    return peaks if isinstance(peaks, dict) else {}


def _chunk_need_bytes(batch, step: int) -> tuple[float, bool]:
    """``(bytes, measured)`` for a prompt chunk of ``step`` tokens. Uses only
    a peak measured at ``step`` itself (never scaled up from a smaller chunk);
    otherwise returns the score transient estimate."""
    size = max(1, int(step))
    peaks = _chunk_peaks(batch)
    if size in peaks:
        return float(peaks[size]), True
    return _chunk_est_bytes(batch, size), False


def _credit_pending(head: float | None, governor) -> float | None:
    if head is None:
        return None
    try:
        from gmlx.stream.table_hold import dropping

        return head + dropping() + governor._shed_pending()
    except Exception:
        return head


def _remaining_cols(batch, step: int) -> int:
    embeds = getattr(batch, "_inputs_embeds", None)
    if embeds is not None and getattr(embeds, "ndim", 0) >= 2:
        rem = int(embeds.shape[1]) - (0 if _folds(batch) else 1)
        if rem > 0:
            return min(int(step), rem)
    return int(step)


def _evict_want(head: float, need: float, measured: bool) -> float:
    deficit = (need if measured else 0.0) - head
    if deficit > 0:
        return deficit
    # At exact head == 0 with unmeasured need, evict a bounded quantum rather
    # than zero or an unverified multi-GB estimate.
    return min(need, 256e6) if need > 0 else 64e6


def _chunk_tiers(min_step: int, step: int) -> list[int]:
    if step <= min_step:
        return [step]
    tiers: list[int] = []
    t = min_step
    while t < step:
        tiers.append(t)
        t *= 2
    tiers.append(step)
    return tiers


def _choose_chunk_step(batch, head: float, step: int,
                       min_step: int) -> tuple[int, bool]:
    """Return ``(chosen_step, should_evict)``. Never scales a small chunk's
    peak up to a larger size; grows one doubling at a time across unmeasured
    tiers; evicts only when ``head <= 0`` or the smallest chunk is measured
    over ``head``."""
    tiers = _chunk_tiers(min_step, step)
    if head <= 0:
        return tiers[0], True
    peaks = _chunk_peaks(batch)
    if not any(t in peaks for t in tiers):
        for t in reversed(tiers):
            if _chunk_est_bytes(batch, _remaining_cols(batch, t)) <= head:
                return t, False
        return tiers[0], False
    best_fit: int | None = None
    for t in tiers:
        if t in peaks:
            if peaks[t] <= head:
                best_fit = t
            else:
                if best_fit is not None:
                    return best_fit, False
                smaller = [s for s in tiers if s < t and s not in peaks]
                if smaller:
                    return smaller[-1], False
                return tiers[0], True
        elif best_fit is not None:
            # Grow one doubling above the largest fitting measured tier.
            return t, False
    return (best_fit if best_fit is not None else tiers[0]), False


def _prefill_wait_s() -> float:
    raw = os.environ.get("GMLX_PREFILL_WAIT_S")
    if raw is None or raw == "":
        return _PREFILL_WAIT_S
    try:
        val = float(raw)
    except ValueError:
        return _PREFILL_WAIT_S
    if not math.isfinite(val):
        return _PREFILL_WAIT_S
    return min(max(0.0, val), 60.0)


def _wait_for_macos_room(governor, head_macos: float,
                         ws_macos: float) -> tuple[float, float]:
    wait_s = _prefill_wait_s()
    if wait_s <= 0:
        return head_macos, ws_macos
    deadline = time.monotonic() + wait_s
    while head_macos <= 0 and time.monotonic() < deadline:
        _poll_sleep(min(_PREFILL_POLL_S, max(0.0, deadline - time.monotonic())))
        governor._clear_cache()
        head2, ws2 = governor._headroom_and_ws(0.0)
        if head2 is not None:
            credited = _credit_pending(head2, governor)
            if credited is not None:
                head_macos, ws_macos = credited, ws2
    return head_macos, ws_macos


def _prefill_chunk_guard(batch, step: int) -> int:
    """Before running a prompt chunk, choose a chunk size from real free
    memory under the governor's ceiling and peaks measured at each size
    (never scaled up from a smaller chunk). Evict only when headroom is
    non-positive or the smallest chunk is measured over the ceiling. Never
    stop a prompt on a chunk peak: at the smallest chunk, run whenever free
    memory under the macOS limit is above zero, and otherwise wait briefly
    for other in-process work to release memory before stopping."""
    if not step or step <= 0:
        return step
    from gmlx.serve import capacity, governor

    margin = capacity.margin()
    head, ws = governor._headroom_and_ws(margin)
    head = _credit_pending(head, governor)
    if head is None:
        return step
    min_step = max(1, env_int("GMLX_PREFILL_MIN_STEP", 256))
    cur, need_evict = _choose_chunk_step(batch, head, int(step), min_step)
    if not need_evict:
        return cur
    peaks = _chunk_peaks(batch)
    measured = cur in peaks
    need = peaks[cur] if measured else _chunk_est_bytes(
        batch, _remaining_cols(batch, cur))
    want = _evict_want(head, need, measured)
    governor._evict_registered(want=want)
    governor._clear_cache()
    head_macos, ws_macos = governor._headroom_and_ws(0.0)
    head_macos = _credit_pending(head_macos, governor)
    if head_macos is None:
        head_macos, ws_macos = head, ws
    if head_macos is not None and head_macos <= 0:
        head_macos, ws_macos = _wait_for_macos_room(
            governor, head_macos, ws_macos)
    if head_macos is not None and head_macos <= 0:
        limit_b = governor._ceiling_bytes(ws_macos, 0.0) if ws_macos else 0.0
        err = PrefillMemoryError(
            f"prompt stopped mid-prefill: measured free memory "
            f"{head_macos / 1e9:.2f} GB under the {limit_b / 1e9:.2f} GB "
            f"limit cannot run a {cur}-token chunk"
        )
        err._kq_prefill_broken = list(getattr(batch, "uids", ()) or ())
        err._kq_prefill_fail = True
        raise err
    return cur


def _chunk_cache_bytes(batch) -> float | None:
    from gmlx.cache.kv_cache import cache_nbytes

    cache = getattr(batch, "prompt_cache", None)
    if cache is None:
        return None
    try:
        return float(cache_nbytes(cache))
    except Exception:
        return None


def _chunk_mem_before(batch) -> tuple[float | None, float | None, float | None]:
    before_cache = _chunk_cache_bytes(batch)
    try:
        before_active = float(mx.get_active_memory())
        outer_peak = float(mx.get_peak_memory())
        mx.reset_peak_memory()
    except Exception:
        before_active = None
        outer_peak = None
    return before_cache, before_active, outer_peak


def _record_chunk_growth(batch, cols: int, before_cache: float | None,
                         before_active: float | None = None,
                         outer_peak: float | None = None,
                         step_ran: int | None = None) -> None:
    after_peak = None
    if outer_peak is not None:
        try:
            after_peak = float(mx.get_peak_memory())
        except Exception:
            after_peak = None
        try:
            from gmlx.serve import governor

            governor.note_peak_reset(max(outer_peak, after_peak or 0.0))
        except Exception:  # noqa: S110 - peak relay is advisory
            pass
    if cols <= 0:
        return
    kv_delta = 0.0
    if before_cache is not None:
        after_cache = _chunk_cache_bytes(batch)
        if after_cache is not None:
            kv_delta = max(0.0, after_cache - before_cache)
    peak_delta = 0.0
    if before_active is not None and after_peak is not None:
        peak_delta = max(0.0, after_peak - before_active)
    used = max(kv_delta, peak_delta)
    if used <= 0:
        return
    size = int(step_ran if step_ran and step_ran > 0 else cols)
    min_step = max(1, env_int("GMLX_PREFILL_MIN_STEP", 256))
    # Only record full/majority chunks under their own tier so short boundary
    # cuts never overwrite a larger tier's peak.
    if cols < min(64, min_step) or cols * 2 <= size:
        return
    peaks = getattr(batch, "_kq_chunk_peaks", None)
    if not isinstance(peaks, dict):
        peaks = {}
        batch._kq_chunk_peaks = peaks
    peaks[size] = used


def _chunk_cols(res) -> int:
    return res if isinstance(res, int) and not isinstance(res, bool) else 0


def with_decayed_step(batch, fn, *, guard: bool = False):
    """Runs ``fn(batch)`` with the batch's step swapped for the decayed one,
    as the decay's prompt_step layer runs the layers under it."""
    base = batch.prefill_step_size
    step = decayed_for_batch(batch)
    # Honor any retry step cap set after a follower E_NO_ROOM.
    caps = getattr(batch, "_kq_prefill_step_cap", None)
    if not (isinstance(caps, int) and caps > 0):
        from gmlx.serve.tick_guard import prefill_step_cap_for

        caps = prefill_step_cap_for(
            getattr(batch, "model", None), getattr(batch, "uids", None))
    if isinstance(caps, int) and caps > 0 and (step is None or caps < step):
        step = caps
    if guard and step:
        step = _prefill_chunk_guard(batch, int(step))
    before_cache, before_active, outer_peak = (
        _chunk_mem_before(batch) if guard else (None, None, None)
    )
    if step == base:
        cols_ran = 0
        try:
            res = fn(batch)
            cols_ran = _chunk_cols(res)
            return res
        finally:
            if guard:
                _record_chunk_growth(
                    batch, cols_ran, before_cache, before_active, outer_peak,
                    step_ran=int(step) if step else None)
    # A checkpoint schedule armed inside fn (the MTP body) reads the base,
    # not this chunk's width.
    batch._gmlx_base_step = base
    batch.prefill_step_size = step
    cols_ran = 0
    try:
        res = fn(batch)
        cols_ran = _chunk_cols(res)
        return res
    finally:
        if guard:
            _record_chunk_growth(
                batch, cols_ran, before_cache, before_active, outer_peak,
                step_ran=int(step) if step else None)
        batch.prefill_step_size = base
        vars(batch).pop("_gmlx_base_step", None)


# Request step. An arch whose chunk holds a transient per row beyond any
# score tensor (Nemotron-H's Mamba scan and MoE) registers its bytes per
# row. A request runs the largest halving tier of its base whose rows fit
# the room: the ceiling less the resident models' weights, less what the
# request itself holds at its full length. The room changes only when a
# model loads or unloads, never per chunk, so the step depends on the
# request and the Mac alone, and stays fixed for the request's life.
_ROW_COSTS: dict[str, Callable] = {}
_RESIDENT: dict[int, dict[int, int]] = {}
_RESIDENT_LOCK = threading.Lock()
_ROOM: list[float | None] = []      # the room, cleared on a residency change
_RESIDENCY = [0]                    # bumped on each residency change
_ROWS_BYTES = 2                     # embedded prompt rows are 16-bit


def register_row_cost(model_type: str, provider: Callable) -> None:
    """``provider(config)`` returns the arch's prefill bytes per chunk
    row, an upper bound at every step."""
    _ROW_COSTS[model_type] = provider


def _configs(model):
    for holder in (model, getattr(model, "language_model", None)):
        for cfg in (getattr(holder, "config", None),
                    getattr(holder, "args", None)):
            if cfg is not None:
                yield cfg


def row_bytes(model) -> float:
    """The registered prefill bytes per chunk row of ``model``, 0 when its
    arch registers none."""
    for cfg in _configs(model):
        mt = getattr(cfg, "model_type", None)
        if mt is None and isinstance(cfg, dict):
            mt = cfg.get("model_type")
        provider = _ROW_COSTS.get(mt) if mt else None
        if provider is not None:
            return float(provider(cfg))
    return 0.0


def _weight_arrays(model) -> dict[int, int]:
    from mlx.utils import tree_flatten

    return {id(a): int(a.nbytes) for _, a in tree_flatten(model.parameters())
            if isinstance(a, mx.array)}


def model_weight_bytes(model) -> int:
    """The bytes of ``model``'s parameters, each array counted once."""
    return sum(_weight_arrays(model).values())


def note_resident_model(model, nbytes: float | None = None) -> None:
    """Loader hook: ``model`` is resident with ``nbytes`` of weights (its
    parameters by default; an array a drafter shares with its target
    counts once). It leaves the room when it is freed."""
    import weakref

    if nbytes is None and not callable(getattr(model, "parameters", None)):
        return              # no drafter, or a stand-in without weights
    key = id(model)
    arrays = _weight_arrays(model) if nbytes is None else {-key: int(nbytes)}
    with _RESIDENT_LOCK:
        _RESIDENT[key] = arrays
        _ROOM.clear()
        _RESIDENCY[0] += 1
    try:
        weakref.finalize(model, forget_resident_model, key)
    except TypeError:
        pass


def forget_resident_model(key: int) -> None:
    with _RESIDENT_LOCK:
        if _RESIDENT.pop(key, None) is not None:
            _ROOM.clear()
            _RESIDENCY[0] += 1


def resident_model_bytes_of_keys(model_keys) -> int:
    """Array bytes in ``_RESIDENT`` held exclusively by ``model_keys`` (an
    iterable of ``id(model)`` keys): tearing down all of those models returns
    this many bytes to :func:`prefill_room_bytes`."""
    drop = set(model_keys)
    if not drop:
        return 0
    with _RESIDENT_LOCK:
        if not _RESIDENT:
            return 0
        kept_arrays: set[int] = set()
        drop_arrays: dict[int, int] = {}
        for k, arrays in _RESIDENT.items():
            if k in drop:
                drop_arrays.update(arrays)
            else:
                kept_arrays.update(arrays)
        return sum(v for aid, v in drop_arrays.items() if aid not in kept_arrays)


def prefill_room_bytes() -> float | None:
    """The ceiling this process plans under
    (``capacity.wired_cap_bytes``) less the resident models' weights
    (excluding sheddable idle peer segment weights), or None before any
    model registers or without Metal."""
    from gmlx.cluster.memory import idle_segment_model_ids

    drop = set(idle_segment_model_ids())
    room: float | None = None
    hit = False
    resident = 0
    seen = 0
    with _RESIDENT_LOCK:
        if not drop and _ROOM:
            room = _ROOM[0]
            hit = True
        elif not _RESIDENT:
            return None
        else:
            union: dict[int, int] = {}
            for k, arrays in _RESIDENT.items():
                if k in drop:
                    continue
                union.update(arrays)
            resident = sum(union.values())
            seen = _RESIDENCY[0]
    if not hit:
        from gmlx.serve.capacity import wired_cap_bytes

        cap = wired_cap_bytes()
        room = None if cap is None else cap - resident
        if not drop:
            with _RESIDENT_LOCK:
                # A load or unload since the sum makes this room stale: keep it
                # out of the cache.
                if _RESIDENCY[0] == seen and not _ROOM:
                    _ROOM.append(room)
    return room


def note_drafter_held(model, drafter) -> None:
    """Loader hook: requests on ``model`` also hold what ``drafter``
    keeps of the prompt (``capture_held_bytes``) while it drafts."""
    import weakref

    if not callable(getattr(drafter, "capture_held_bytes", None)):
        return
    ref = weakref.ref(drafter)

    def held(prompt_tokens: int) -> int:
        d = ref()
        return 0 if d is None else int(d.capture_held_bytes(prompt_tokens))

    model.drafter_held_bytes = held


def drafter_held_bytes(model, prompt_tokens: int) -> int:
    """What the drafter on ``model`` holds of a prompt of
    ``prompt_tokens``, 0 without one."""
    for holder in (model, getattr(model, "language_model", None)):
        hook: Callable[[int], int] | None = getattr(
            holder, "drafter_held_bytes", None)
        if callable(hook):
            return int(hook(int(prompt_tokens)))
    return 0


# A budget this large is "until EOS" (run's and serve's uncapped defaults).
_UNBOUNDED_TOKENS = 1 << 25


def output_budget(model, prompt_tokens: int, max_tokens) -> int:
    """The output tokens a request may hold: ``max_tokens`` when it is a
    real budget, else none; at most the context a model with a trained
    limit (``context_tokens``) leaves the prompt, and that context's rest
    when no budget is set."""
    mt = int(max_tokens or 0)
    if mt <= 0 or mt >= _UNBOUNDED_TOKENS:
        mt = 0
    ctx = getattr(model, "context_tokens", None)
    if isinstance(ctx, int) and ctx > 0:
        rest = max(0, ctx - int(prompt_tokens))
        mt = min(mt, rest) if mt else rest
    return mt


def request_held_bytes(model, prompt_tokens: int, gen_tokens: int,
                       audio_tokens: int = 0, embedded_rows: int = 0) -> float:
    """What a request holds besides its chunk: the KV and recurrent states
    of the prompt and its output budget (``output_budget`` of
    ``gen_tokens``), the drafter's prompt capture, the embedded prompt rows
    the loop chunks, and the encoder output of its audio."""
    from gmlx.serve.mem_preflight import (
        _get,
        _lm_config,
        kv_layer_costs,
        prompt_kv_bytes,
        stack_geometry,
    )

    geometry = None
    if cluster_split_of(model) is not None:
        # A split coordinator holds only its local layers' caches; probe the
        # stack so remote stand-ins (kv_policy_exempt=True) are not billed here.
        try:
            from gmlx.serve.kv_policy import _probe_stack

            geometry = stack_geometry(model, _probe_stack(model))
        except Exception:  # noqa: BLE001 - fall back to config geometry
            geometry = None
    costs = kv_layer_costs(model, 2.0, geometry=geometry) or []
    gen = output_budget(model, prompt_tokens, gen_tokens)
    held = prompt_kv_bytes(costs, int(prompt_tokens) + gen)
    held += drafter_held_bytes(model, prompt_tokens)
    hidden = _get(_lm_config(model), "hidden_size") or 0
    held += int(embedded_rows) * int(hidden) * _ROWS_BYTES
    hook: Callable[[int], int] | None = getattr(model, "audio_held_bytes", None)
    if audio_tokens and callable(hook):
        held += hook(int(audio_tokens))
    return float(held)


def request_step(model, base: int | None, held: float) -> int | None:
    """The largest halving tier of ``base``, down to the decay floor, whose
    rows fit the room less ``held``. ``base`` itself when the arch
    registers no row cost, the room is unknown or the decay is off; None
    when not even the floor fits."""
    row = row_bytes(model)
    if not base or base <= 0 or not row or not _enabled():
        return base
    room = prefill_room_bytes()
    if room is None:
        return base
    free = room - float(held)
    min_step = max(1, env_int("GMLX_PREFILL_MIN_STEP", 256))
    step = int(base)
    while step > min_step and row * step > free:
        step //= 2
    return step if row * step <= free else None


def audio_tokens_in(model, ids) -> int:
    """The audio placeholder tokens of ``ids``, 0 for a model without
    ``audio_token_id``."""
    tok = None
    for cfg in _configs(model):
        tok = getattr(cfg, "audio_token_id", None)
        if tok is not None:
            break
    if tok is None or ids is None:
        return 0
    try:
        return int(mx.sum(ids == int(tok)).item())  # pyright: ignore[reportArgumentType]
    except Exception:
        return 0


def request_fit(model, prompt_tokens: int, gen_tokens: int,
                audio_tokens: int = 0, base: int | None = None,
                embedded_rows: int | None = None
                ) -> tuple[int | None, float, float] | None:
    """``(step, need, room)`` for a request of ``prompt_tokens``
    (``audio_tokens`` of them audio; ``embedded_rows`` of them held as
    merged rows, by default all) and ``gen_tokens`` of output: its request
    step (None when not even the floor fits), what it holds at that step's
    chunk (the floor's when none fits), and the room. None for an arch
    without a row cost or before the room is known."""
    row = row_bytes(model)
    room = prefill_room_bytes() if row else None
    if room is None:
        return None
    rows = prompt_tokens if embedded_rows is None else embedded_rows
    held = request_held_bytes(model, prompt_tokens, gen_tokens, audio_tokens,
                              rows)
    base = _run_base(model, None, base)
    step = request_step(model, base, held)
    floor = min(base, max(1, env_int("GMLX_PREFILL_MIN_STEP", 256)))
    return step, held + row * (step or floor), room


def run_request_step(model, prompt_cache, prompt_rows: int, max_tokens,
                     step: int, audio_tokens: int = 0,
                     embedded_rows: int = 0) -> int:
    """``request_step`` for one generate call: the cached depth and
    ``prompt_rows`` to prefill, then ``max_tokens`` of output. The floor
    when nothing fits (a run refuses such a request first)."""
    if not step or not row_bytes(model):
        return step
    held = request_held_bytes(
        model, kv_depth(prompt_cache) + int(prompt_rows),
        max(0, int(max_tokens or 0)), audio_tokens, embedded_rows)
    fit = request_step(model, step, held)
    if fit is None:
        fit = min(step, max(1, env_int("GMLX_PREFILL_MIN_STEP", 256)))
    return fit


def batch_request_step(batch, base: int) -> int:
    """``request_step`` for a prompt batch, taken once for the batch's
    life: its prompts, their output budgets, the rows it chunks and the
    audio among them. The floor when nothing fits (the memory preflight
    refuses such a request first)."""
    steps = vars(batch).setdefault("_gmlx_request_steps", {})
    if base in steps:
        return steps[base]
    model = batch.model
    if not row_bytes(model):
        return base
    embeds = getattr(batch, "_inputs_embeds", None)
    width = 0 if embeds is None else int(embeds.shape[1])
    held_rows = width if isinstance(embeds, mx.array) else 0
    ids = getattr(batch, "_input_ids", None)
    prompts = list(getattr(batch, "_prompt_tokens_per_row", None) or ())
    budgets = list(getattr(batch, "max_tokens", None) or ())
    n = max(len(prompts), len(budgets), 0 if embeds is None else int(embeds.shape[0]))
    held = 0.0
    # Each row holds its own prompt and output budget.
    for i in range(n):
        p = prompts[i] if i < len(prompts) else width
        g = budgets[i] if i < len(budgets) else 0
        row_ids = ids[i] if ids is not None and i < ids.shape[0] else None
        held += request_held_bytes(model, p, int(g or 0),
                                   audio_tokens_in(model, row_ids), held_rows)
    step = request_step(model, base, held)
    if step is None:
        step = min(base, max(1, env_int("GMLX_PREFILL_MIN_STEP", 256)))
    steps[base] = step
    return step


def install_prefill_decay() -> bool:
    """Wrap PromptProcessingBatch.prompt_step so each chunk is sized from
    the depth-decayed step, and needs_processing so a batch whose model
    keeps only the last logits hands generate() at most that step's
    columns. Any other batch's needs_processing reads the step only to test
    it for None, so it runs as it is. Idempotent. The MTP body runs inside
    the swapped step in either install order: an MTP install that finds
    this layer under it swaps the step in itself."""
    if not _enabled():
        return False
    from gmlx._vendor.mlx_vlm.generate.ar import PromptProcessingBatch

    if getattr(PromptProcessingBatch, _FLAG, False):
        return True

    orig_step = PromptProcessingBatch.prompt_step
    orig_needs = PromptProcessingBatch.needs_processing

    def _decay_prompt_step(self):
        return with_decayed_step(self, orig_step, guard=True)

    def _decay_needs_processing(self):
        # Inside a swapped prompt_step the step is sized already: sizing it
        # again can merge the tail into one chunk that orig never runs.
        if not _folds(self) or "_gmlx_base_step" in vars(self):
            return orig_needs(self)
        return bool(with_decayed_step(self, orig_needs))

    PromptProcessingBatch.prompt_step = link(_decay_prompt_step, orig_step, STEP_LAYER)
    PromptProcessingBatch.needs_processing = link(
        _decay_needs_processing, orig_needs)
    setattr(PromptProcessingBatch, _FLAG, True)
    return True
