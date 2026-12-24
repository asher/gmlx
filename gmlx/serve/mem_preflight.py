"""Prompt-side memory preflight (GMLX_PREFLIGHT_MEM).

A request whose KV cannot fit dies mid-stream today, or trips the
pressure machinery late. An error before the SSE stream opens is
retryable and reportable by every client; a mid-stream abort is a
half-answer. This preflight estimates the prompt-side peak (prompt KV
at the model's per-token cost plus the prefill score transient) and
rejects with HTTP 400 and the numbers in the body only on prompt-side
impossibility: the prompt alone cannot fit even with the batch drained.

Generation-side risk is deliberately not rejected. ``max_tokens`` is
counted only when the client pinned it explicitly, and even then only
prompt plus pinned-max against the drained budget. Default-max requests
are never rejected on generation length; the pressure machinery owns
the tail. Preflight declines the impossible, not the unlikely.

Every estimate errs on the admit side: quantized KV prices at its bits
without scale overhead, sliding windows cap the token count, MLA prices
the compressed latent, and unprobeable geometry skips the check. Media
requests skip too (image KV and encoder transients are not estimated
in v1). The media limits of :mod:`gmlx.serve.media_decode` bound the
memory that decoding a request's media takes. Errors raise a
PromptTooLongError subclass, so every existing handler mapping to 400
applies unchanged.

Knobs:
    GMLX_PREFLIGHT_MEM=0   kill switch, checked per request
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace


_log = logging.getLogger(__name__)

_INSTALLED_FLAG = "_kq_gguf_mem_preflight"
GB = 1e9


_ERR_CLS = None


def _preflight_error_cls():
    global _ERR_CLS
    if _ERR_CLS is None:
        from gmlx._vendor.mlx_vlm.server.generation import PromptTooLongError

        class MemoryPreflightError(PromptTooLongError):
            """Prompt-side KV cannot fit the drained working set."""

        _ERR_CLS = MemoryPreflightError
    return _ERR_CLS


def _get(cfg, name, default=None):
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(name, default)
    return getattr(cfg, name, default)


def _lm_config(model):
    cfg = getattr(model, "config", None)
    if cfg is None:
        cfg = getattr(model, "args", None)
    if cfg is None:
        lm = getattr(model, "language_model", None)
        cfg = getattr(lm, "config", None) or getattr(lm, "args", None)
    text = _get(cfg, "text_config")
    return text if text is not None else cfg


def _attention_types(c, layers):
    """Per config layer, its attention type: ``layer_types``, or else the
    list a ``sliding_window_pattern`` gives: an int as a Gemma config
    derives it (every pattern-th layer ``full_attention``, the rest
    ``sliding_attention``), or one flag per layer, set where the layer
    slides (hy_v4_flash). None when the config gives neither. The layer
    windows and the layer sizes both read it, so a config of any form
    prices alike. A GGUF's synthesized Gemma config carries layer_types,
    so the int pattern sizes only a hand-written config's layers, at the
    cache its model builds."""
    types = _get(c, "layer_types")
    if isinstance(types, (list, tuple)) and len(types) == layers:
        return [str(t) for t in types]
    pattern = _get(c, "sliding_window_pattern")
    if isinstance(pattern, int) and pattern > 0:
        return ["full_attention" if (i + 1) % pattern == 0 else "sliding_attention"
                for i in range(layers)]
    if isinstance(pattern, (list, tuple)) and len(pattern) == layers:
        return ["sliding_attention" if p else "full_attention" for p in pattern]
    return None


def _layer_windows(c, layers):
    """Per-layer sliding window from the config, None where a layer keeps
    full attention."""
    window = _get(c, "sliding_window")
    window = window if isinstance(window, int) and window > 0 else None
    if window is None:
        return [None] * layers
    types = _attention_types(c, layers)
    if types is None:
        return [window] * layers
    return [window if "sliding" in t else None for t in types]


class FixedRows(int):
    """Cost-entry window for a buffer allocated in full at the first
    token (a recurrent layer's state; kvarn's fp16 sink, horizon and
    tail): every row is charged however short the context."""


class StepTokens(int):
    """Cost-entry window for storage allocated in slabs of this many
    tokens (kvarn record codes): charged at the slab ceiling."""


def span_tokens(window, tokens: int) -> int:
    """Rows a cost entry charges at ``tokens`` of context."""
    if tokens <= 0:
        return 0
    if window is None:
        return tokens
    if isinstance(window, FixedRows):
        return int(window)
    if isinstance(window, StepTokens):
        step = int(window)
        return -(-tokens // step) * step
    return min(tokens, int(window))


def per_token_bytes(costs) -> float:
    """Bytes of KV per token of context; fixed buffers excluded."""
    return sum(bpt for w, bpt in costs if not isinstance(w, FixedRows))


_STATE_BYTES = 4    # recurrent state is held fp32
_CONV_BYTES = 2     # conv tails are held in the activation dtype
_STATE_WORDS = ("linear", "mamba", "recurrent", "ssm", "conv")


def recurrent_state_bytes(c) -> float | None:
    """Fixed bytes one recurrent layer holds per sequence row (the fp32
    recurrent state plus the conv tails), or None when the config carries
    no recurrent geometry this can read. Families: gated DeltaNet
    (qwen3_5, qwen3_next, qwen4_exp), Mamba2 (nemotron_h, falcon_h1,
    granitemoehybrid), KDA (kimi_k3, glm5_next). LFM3's gated short
    convolution holds only its tail."""
    if _get(c, "model_type") in ("nemochonk", "nemochonk_vl") or _get(
            c, "ssm_householder_count"):
        inner = _get(c, "ssm_inner_size")
        state = _get(c, "ssm_state_size")
        groups = _get(c, "ssm_n_group")
        k = _get(c, "ssm_conv_kernel") or 4
        r = _get(c, "ssm_householder_count") or 3
        if not (inner and state and groups):
            return None
        conv_dim = (1 + r) * groups * state + r * inner
        return float((k - 1) * conv_dim * _CONV_BYTES
                     + inner * state * _STATE_BYTES)
    nv = _get(c, "linear_num_value_heads")
    if nv:
        nk = _get(c, "linear_num_key_heads") or nv
        dk = _get(c, "linear_key_head_dim")
        dv = _get(c, "linear_value_head_dim")
        k = _get(c, "linear_conv_kernel_dim") or 4
        if not (dk and dv):
            return None
        conv_dim = 2 * nk * dk + nv * dv
        return float((k - 1) * conv_dim * _CONV_BYTES
                     + nv * dk * dv * _STATE_BYTES)
    kda = _get(c, "kda_head_dim")
    if kda:
        heads = _get(c, "num_attention_heads")
        k = _get(c, "ssm_conv_kernel") or 4
        if not heads:
            return None
        return float(3 * (k - 1) * heads * kda * _CONV_BYTES
                     + heads * kda * kda * _STATE_BYTES)
    heads = _get(c, "mamba_num_heads") or _get(c, "mamba_n_heads")
    head_dim = _get(c, "mamba_head_dim") or _get(c, "mamba_d_head")
    state = _get(c, "ssm_state_size") or _get(c, "mamba_d_state")
    if heads and head_dim and state:
        k = _get(c, "conv_kernel") or _get(c, "mamba_d_conv") or 4
        groups = _get(c, "n_groups") or _get(c, "mamba_n_groups") or 1
        inner = heads * head_dim
        conv_dim = inner + 2 * groups * state
        return float((k - 1) * conv_dim * _CONV_BYTES
                     + inner * state * _STATE_BYTES)
    width = _get(c, "conv_L_cache")
    hidden = _get(c, "hidden_size")
    if _get(c, "model_type") == "inkling2":
        # One convolution state per layer visit: the K, V, attention
        # output and FFN output tails, held float32.
        kv = (_get(c, "num_key_value_heads") or 0) * (_get(c, "head_dim") or 0)
        if not (width and hidden and kv):
            return None
        return float((width - 1) * (2 * kv + 2 * hidden) * _STATE_BYTES)
    if width and hidden:
        return float((width - 1) * hidden * _CONV_BYTES)
    return None


@dataclass(frozen=True)
class LayerGeometry:
    """One cache-stack entry: a growing KV region (capped at ``window``
    rows when it rotates), a fixed recurrent state, and the bytes per
    token of the pools that grow to the full depth beside it. ``elems``
    is the K and V elements per token of a layer sized apart from the
    model's other layers, 0 for the model-wide size."""
    attn: bool = True
    window: int | None = None
    state: float = 0.0
    pool: float = 0.0
    elems: int = 0


_POOL_BYTES = 2     # pooled rows are priced fp16, the unpacked bound


def _int_set(c, name):
    v = _get(c, name)
    return {int(i) for i in v} if isinstance(v, (list, tuple)) else None


def _indexer_layers(c, layers):
    """The layers of a DSA model that own a lightning indexer, read the
    way the model builds them, or None for another family."""
    mt = _get(c, "model_type")
    if mt == "deepseek_v32":
        return set(range(layers))
    if mt == "hy_v4_flash":
        return None
    if mt == "hy_v4":
        if not _get(c, "index_topk"):
            return set()
        full = _get(c, "index_is_full")
        if not isinstance(full, (list, tuple)) or not full:
            return set(range(layers))
        return {i for i in range(min(layers, len(full))) if full[i]}
    if mt != "glm_moe_dsa":
        return None
    types = _get(c, "indexer_types")
    pattern = _get(c, "index_topk_pattern")
    if not isinstance(types, (list, tuple)) and pattern is not None:
        types = ([{"F": "full", "S": "shared"}.get(ch) for ch in pattern]
                 if isinstance(pattern, str) else pattern)
    if isinstance(types, (list, tuple)):
        return {i for i in range(min(layers, len(types)))
                if types[i] != "shared"}
    freq = max(_get(c, "index_topk_freq", 1) or 1, 1)
    offset = _get(c, "index_skip_topk_offset", 2)
    offset = 2 if offset is None else offset
    return {i for i in range(layers) if max(i - offset + 1, 0) % freq == 0}


def pool_bytes_per_token(c, layers):
    """Per config layer, the bytes per token of context its pools hold to
    the full depth: one row per ``compress_ratio`` tokens. DeepSeek V4
    keeps a latent pool ``head_dim`` wide on every compressed layer and an
    indexer key pool ``index_head_dim`` wide on the sparse ones (ratio 4).
    V4.1 keeps both pools only on its ``kv_source_layers``, the indexer
    pool filled only on its ``index_key_layers``; the other layers read
    them. glm5_next keeps an indexer pool on each attention layer, one row
    per ``index_kpool`` tokens. The DSA models (deepseek_v32, glm_moe_dsa,
    hy_v4) keep their indexer keys one row per token on each layer that
    owns an indexer. qwen4_exp keeps, on each layer with a compress
    ratio, its QSA indexer keys ``indexer_head_dim`` wide, one row per
    token, and their finished block keys, one row per ``compress_ratio``
    tokens. Zero for any other layout."""
    out = [0.0] * layers
    mt = _get(c, "model_type")
    width = _get(c, "head_dim") or 0
    index = _get(c, "index_head_dim") or 0
    indexed = _indexer_layers(c, layers)
    if indexed is not None:
        return [index * _POOL_BYTES if i in indexed else 0.0
                for i in range(layers)]
    if mt in ("nemochonk", "nemochonk_vl"):
        dim = _get(c, "indexer_head_dim") or 0
        types = _get(c, "layer_types")
        if not dim or not isinstance(types, (list, tuple)) or len(types) < layers:
            return out
        return [
            0.0 if any(w in str(t) for w in _STATE_WORDS) else dim * _POOL_BYTES
            for t in types[:layers]
        ]
    if mt == "qwen4_exp":
        ratios = _get(c, "compress_ratios")
        dim = _get(c, "indexer_head_dim") or 0
        if not isinstance(ratios, (list, tuple)) or len(ratios) < layers:
            return out
        return [dim * _POOL_BYTES * (1 + 1 / int(r)) if int(r) > 0 else 0.0
                for r in ratios[:layers]]
    if mt == "hy_v4_flash":
        # A value and a gate per token wait in a kpool-row buffer; what
        # grows is one pooled key per index_kpool tokens.
        kpool = _get(c, "index_kpool")
        types = _get(c, "index_types")
        if (isinstance(kpool, int) and kpool > 0 and index
                and isinstance(types, (list, tuple))):
            return [index * _POOL_BYTES / kpool
                    if i < len(types) and types[i] else 0.0
                    for i in range(layers)]
        return out
    if mt == "glm5_next":
        kpool = _get(c, "index_kpool")
        if isinstance(kpool, int) and kpool > 0 and index:
            return [index * _POOL_BYTES / kpool] * layers
        return out
    if mt not in ("deepseek_v4", "deepseek_v41"):
        return out
    ratios = _get(c, "compress_ratios")
    if not isinstance(ratios, (list, tuple)) or len(ratios) < layers:
        return out
    sources = _int_set(c, "kv_source_layers")
    keys = _int_set(c, "index_key_layers")
    for i in range(layers):
        r = int(ratios[i])
        if r <= 0 or (sources is not None and i not in sources):
            continue
        rows = width
        if (i in keys) if keys is not None else r != 128:
            rows += index
        out[i] = rows * _POOL_BYTES / r
    return out


def _first_kv_shared(c, layers):
    """The first layer that reads another layer's KV (gemma3n, gemma4),
    or None. The model builds caches only below it."""
    shared = _get(c, "num_kv_shared_layers")
    if isinstance(shared, int) and 0 < shared < layers:
        return layers - shared
    return None


def _layer_kv_elems(c, layers):
    """Per config layer, the K and V elements one token adds, for a family
    that sizes its full-attention layers apart: gemma4 runs them at
    ``global_head_dim``, with ``num_global_key_value_heads`` under
    ``attention_k_eq_v``, and DiffusionGemma always at both. The layer
    types are :func:`_attention_types`, as the windows read them. None
    when every layer has one size."""
    wide_dim = _get(c, "global_head_dim")
    types = _attention_types(c, layers)
    if not (isinstance(wide_dim, int) and wide_dim > 0 and types is not None):
        return None
    heads = _get(c, "num_key_value_heads") or _get(c, "num_attention_heads")
    dim = _get(c, "head_dim")
    if not (isinstance(heads, int) and heads > 0
            and isinstance(dim, int) and dim > 0):
        return None
    wide_heads = _get(c, "num_global_key_value_heads")
    always = str(_get(c, "model_type") or "").startswith("diffusion_gemma")
    if not ((always or _get(c, "attention_k_eq_v"))
            and isinstance(wide_heads, int) and wide_heads > 0):
        wide_heads = heads
    return [2 * wide_heads * wide_dim if t == "full_attention"
            else 2 * heads * dim for t in types]


def _config_kinds(c, layers):
    """Per config layer: ``kv``, ``state``, ``both``, or None for a block
    that owns no cache (a KV-shared layer among them)."""
    kinds = _layout_kinds(c, layers)
    first = _first_kv_shared(c, layers)
    if first is not None:
        kinds = kinds[:first] + [None] * (layers - first)
    return kinds


def _layout_kinds(c, layers):
    """``_config_kinds`` read from the family's layout key; a layer type
    this cannot name counts as growing KV."""
    types = _get(c, "layer_types")
    if isinstance(types, (list, tuple)) and len(types) == layers:
        return ["state" if any(w in str(t) for w in _STATE_WORDS) else "kv"
                for t in types]
    pattern = _get(c, "hybrid_override_pattern")
    if isinstance(pattern, (list, tuple, str)) and len(pattern) == layers:
        return [{"M": "state", "*": "kv"}.get(str(p)) for p in pattern]
    interval = _get(c, "full_attention_interval")
    if (isinstance(interval, int) and interval > 0
            and _get(c, "linear_num_value_heads")):
        return ["kv" if (i + 1) % interval == 0 else "state"
                for i in range(layers)]
    if _get(c, "model_type") == "falcon_h1":
        return ["both"] * layers
    return ["kv"] * layers


def _executed_layers(c, layers):
    """Layer visits per token: a ``loop`` config (sensenova_loop) runs
    layers [start, end) ``count`` times, each visit with its own cache."""
    loop = _get(c, "loop")
    if isinstance(loop, dict) and int(loop.get("count", 1)) > 1:
        return layers + (int(loop["count"]) - 1) * (
            int(loop["end"]) - int(loop["start"]))
    return layers


def config_geometry(c):
    """The cache-stack geometry a model of this config builds, one entry
    per cache the stack owns, or None when the layer count is unreadable.
    A recurrent family whose state this cannot size is priced as growing
    KV (admit-side)."""
    layers = _get(c, "num_hidden_layers")
    if not isinstance(layers, int) or layers <= 0:
        return None
    visits = _get(c, "layer_visits")
    if isinstance(visits, (list, tuple)) and visits:
        return _visit_geometry(c, layers, visits)
    layers = _executed_layers(c, layers)
    kinds = _config_kinds(c, layers)
    windows = _layer_windows(c, layers)
    state = recurrent_state_bytes(c)
    pools = pool_bytes_per_token(c, layers)
    elems = _layer_kv_elems(c, layers) or [0] * layers
    geo = []
    for i, kind in enumerate(kinds):
        if kind is None:
            continue
        if kind == "kv" or state is None:
            pool = pools[i] if kind != "state" else 0.0
            geo.append(LayerGeometry(True, windows[i], pool=pool,
                                     elems=elems[i]))
        elif kind == "state":
            geo.append(LayerGeometry(False, None, state))
        else:
            geo.append(LayerGeometry(True, windows[i], state, pools[i],
                                     elems[i]))
    return geo


def _visit_geometry(c, layers, visits):
    """The stack of a looped model (inkling2) that runs its layers in the
    order ``visits``: one convolution state per visit, then one attention
    cache per visit."""
    state = recurrent_state_bytes(c)
    windows = _layer_windows(c, layers)
    geo = [LayerGeometry(False, None, state or 0.0) for _ in visits]
    return geo + [LayerGeometry(True, windows[int(v)]) for v in visits]


def stack_geometry(model, stack):
    """Geometry read off a constructed cache stack: kinds from the cache
    classes, rotating windows from the caches, state bytes and pool
    prices from the config. A recurrent cache whose state the config
    cannot size is priced as growing KV."""
    from gmlx.cache.kv_policy import _cache_kind_types, _classify

    types = _cache_kind_types()
    cfg = _lm_config(model)
    state = recurrent_state_bytes(cfg)
    layers = _get(cfg, "num_hidden_layers")
    if isinstance(layers, int):
        layers = _executed_layers(cfg, layers)
    # A kv_policy_exempt side cache (Granite Switch's router lanes) is not
    # a config layer. It grows at the few bytes per token it declares.
    exempt = [bool(getattr(c, "kv_policy_exempt", False)) for c in stack]
    # Pool prices are per config layer, so they apply only to a stack
    # with one entry per layer.
    real = len(stack) - sum(exempt)
    pools = (pool_bytes_per_token(cfg, layers) if layers == real
             else [0.0] * real)
    # Layers sized apart map onto the stack through the layers that own a
    # cache; a stack that does not line up is priced at the widest layer.
    sized = _layer_kv_elems(cfg, layers) if isinstance(layers, int) else None
    elems = [0] * real
    if sized:
        owners = [j for j, k in enumerate(_config_kinds(cfg, layers))
                  if k is not None]
        elems = ([sized[j] for j in owners] if len(owners) == real
                 else [max(sized)] * real)
    geo = []
    i = -1
    for c, side in zip(stack, exempt):
        if side:
            side_bpt = float(getattr(c, "side_bytes_per_token", 0.0))
            geo.append(LayerGeometry(False, None, 0.0, side_bpt))
            continue
        i += 1
        kind = _classify(c, types)
        members = getattr(c, "caches", None)
        members = list(members) if members is not None else [c]
        kinds = [_classify(m, types) for m in members]
        has_state = (state is not None
                     and any(isinstance(m, types["state"]) for m in members))
        # The config prices a layer's pools when the stack holds them: a
        # pooling cache, a cache that keeps its pools beside its KV
        # (``holds_config_pools``), or a second growing cache (a DSA
        # indexer's keys).
        pooled = any(hasattr(m, "quantize_storage")
                     or getattr(m, "holds_config_pools", False)
                     for m in members)
        growing = sum(k in ("kv", "optout") for k in kinds)
        pool = pools[i] if pools[i] and (pooled or growing > 1) else 0.0
        # The rotating window caps the layer whatever rides beside it, as
        # long as nothing else there grows unpriced: a side cache holds no
        # KV, and a recurrent state and a priced pool are priced on their
        # own. A plain KV member or an unpriced pool does grow, so those
        # layers keep the growing price.
        window = None
        if "kv" not in kinds and ("pool" not in kinds or pool):
            for m in members:
                if isinstance(m, types["window"]):
                    window = getattr(m, "max_size", None)
                    break
            window = window if isinstance(window, int) and window > 0 else None
        if kind == "state" and has_state:
            geo.append(LayerGeometry(False, None, state))
        else:
            geo.append(LayerGeometry(True, window, state if has_state else 0.0,
                                     pool, elems[i]))
    return geo


def kv_layer_costs(model, bytes_per_elem: float = 2.0, per_layer_bpe=None,
                   per_layer_regions=None, per_layer_steps=None,
                   geometry=None):
    """Cost entries ``(window_or_None, bytes_per_token)`` for the model's
    cache stack, or None when the geometry cannot be read: one entry per
    growing KV region (a rotating window caps it), one FixedRows(1)
    entry per recurrent state and one growing entry per layer's pools
    (compressed pools, DSA indexer keys), priced fp16. Admit-side
    throughout: MLA prices the compressed latent, a configured sliding
    window caps every layer it could apply to. ``geometry`` (from
    stack_geometry) replaces the config's layer pattern. Per geometry
    entry: ``per_layer_bpe`` (from the KV policy) prices the storage
    exactly; ``per_layer_steps`` marks entries whose storage grows in
    slabs (StepTokens windows); and ``per_layer_regions`` appends the
    fixed-size buffers a scheme holds beside the per-token record
    (kvarn's fp16 sink, horizon and tail), each as a FixedRows entry
    after the stack entries. All three must match the geometry length
    or they are ignored."""
    c = _lm_config(model)
    if geometry is None:
        geometry = config_geometry(c)
    if not geometry:
        return None
    n = len(geometry)
    if per_layer_bpe is not None and len(per_layer_bpe) != n:
        per_layer_bpe = None
    if per_layer_regions is not None and len(per_layer_regions) != n:
        per_layer_regions = None
    if per_layer_steps is not None and len(per_layer_steps) != n:
        per_layer_steps = None

    def bpe(i):
        return per_layer_bpe[i] if per_layer_bpe is not None else bytes_per_elem

    lora = _get(c, "kv_lora_rank")
    if isinstance(lora, int) and lora > 0:
        elems = lora + (_get(c, "qk_rope_head_dim", 0) or 0)
    else:
        heads = _get(c, "num_attention_heads")
        n_kv = _get(c, "num_key_value_heads") or heads
        if isinstance(n_kv, (list, tuple)):
            nz = [int(v) for v in n_kv if isinstance(v, (int, float)) and int(v) > 0]
            n_kv = max(nz) if nz else 0
        head_dim = _get(c, "head_dim")
        hidden = _get(c, "hidden_size")
        if not head_dim and heads and hidden:
            head_dim = hidden // heads
        if not (isinstance(n_kv, int) and n_kv > 0
                and isinstance(head_dim, int) and head_dim > 0):
            return None
        v_dim = _get(c, "v_head_dim")
        v_dim = v_dim if isinstance(v_dim, int) and v_dim > 0 else head_dim
        elems = n_kv * (head_dim + v_dim)

    costs = []
    for i, g in enumerate(geometry):
        if g.attn:
            w = g.window
            step = per_layer_steps[i] if per_layer_steps is not None else 0
            if w is None and step:
                w = StepTokens(step)
            costs.append((w, (g.elems or elems) * bpe(i)))
        if g.state:
            costs.append((FixedRows(1), float(g.state)))
        if g.pool:
            costs.append((None, float(g.pool)))
    for i, regions in enumerate(per_layer_regions or ()):
        for rows, region_bpe in regions:
            costs.append((FixedRows(rows),
                          (geometry[i].elems or elems) * region_bpe))
    return costs


# Model types whose prefix-pool block holds only the k and v of each
# layer: their other streams ride the store's record whole (the QSA
# indexer keys of qwen4_exp, cache.snapshot), so a block costs less per
# token than the live cache.
_BLOCK_KV_ONLY = ("qwen4_exp",)


def block_costs(model):
    """``kv_layer_costs`` for what one prefix-pool block holds per token:
    the live price less the pools a block never stores. The pool's block
    sizing reads this; the boot table and admission price the live cache
    (``kv_layer_costs``)."""
    c = _lm_config(model)
    geometry = config_geometry(c)
    if geometry and _get(c, "model_type") in _BLOCK_KV_ONLY:
        geometry = [replace(g, pool=0.0) for g in geometry]
    return kv_layer_costs(model, geometry=geometry)


def _policy_costs(rg, model):
    """kv_layer_costs priced from rg's resolved KV policy (batched mode)
    over the stack the policy was resolved on. Without a policy, or when
    the stack cannot be probed, pricing stays uniform fp16 over the
    config's geometry."""
    from .kv_policy import (_probe_stack, pricing_vector, region_vector,
                            step_vector)

    geometry = None
    try:
        geometry = stack_geometry(model, _probe_stack(model))
    except Exception:
        _log.debug("cache stack probe failed; pricing from the config",
                   exc_info=True)
    if not geometry:
        geometry = config_geometry(_lm_config(model))
    if not geometry:
        return None
    n = len(geometry)
    return kv_layer_costs(model, 2.0, per_layer_bpe=pricing_vector(rg, n),
                          per_layer_regions=region_vector(rg, n),
                          per_layer_steps=step_vector(rg, n),
                          geometry=geometry)


def prompt_kv_bytes(costs, tokens: int) -> float:
    return sum(bpt * span_tokens(w, tokens) for w, bpt in costs)



from gmlx.memory import policy as _mem_policy  # noqa: E402


def available_drained_bytes():
    return _mem_policy.available_drained_bytes()


def _measured_kv_bytes(*a, **k):
    return _mem_policy._measured_kv_bytes(*a, **k)


def _need_bytes(*a, **k):
    return _mem_policy._need_bytes(*a, **k)


def _audio_cost(*a, **k):
    return _mem_policy._audio_cost(*a, **k)


def _token_ids(*a, **k):
    return _mem_policy._token_ids(*a, **k)


def preflight_prompt_memory(*a, **k) -> None:
    return _mem_policy.preflight_prompt_memory(*a, **k)


def scoring_kv_costs(*a, **k):
    return _mem_policy.scoring_kv_costs(*a, **k)


def preflight_scoring(*a, **k) -> None:
    return _mem_policy.preflight_scoring(*a, **k)


def preflight_decision(*a, **k):
    return _mem_policy.preflight_decision(*a, **k)


def _check_request_fit(*a, **k) -> bool:
    return _mem_policy._check_request_fit(*a, **k)


def _pinned_max_tokens(*a, **k):
    return _mem_policy._pinned_max_tokens(*a, **k)


def _check_media(*a, **k) -> None:
    return _mem_policy._check_media(*a, **k)


def install_memory_preflight() -> None:
    return _mem_policy.install_memory_preflight()
