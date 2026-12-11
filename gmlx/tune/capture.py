"""Residual-stream capture: the output of every decoder block.

A block's output is the residual stream after the block, the tensor that
llama.cpp's ``tools/cvector-generator`` reads as ``l_out``. ``layer_capture``
rewrites the ``__call__`` of every decoder-layer class of a model, in the
pattern of ``checkpoint_layers``, and marks each layer with its index. While
a recorder is active, a marked layer hands its output to it. The rewrite is
undone when the block ends.

The wrapper:

- reads element 0 of a tuple return (a gemma-4 layer returns the hidden
  state with its shared key and value arrays and the rope offset);
- records once per layer index, because a fused layer calls the stock
  ``__call__`` of its base class through ``super()``;
- returns the very object the layer returned, because the next fused
  gemma layer tests ``ho[0] is x`` to reuse the normed input it was
  handed;
- averages the streams of a hyper-connection model, whose wide residual
  is ``[B, T, streams, n_embd]``, as llama.cpp's ``hc_stream_mean`` does;
- applies the pending expand of a hyper-connection layer in carry mode,
  which returns the residual before its last expand and the expand's
  inputs;
- takes the active stream, stream 0, of a gemma-3n AltUp output
  ``[streams, B, T, n_embd]``, the slice that cvector-generator reads
  from llama.cpp's ``[n_embd, n_tokens, n_altup]`` ``l_out``.

Any other layout raises RuntimeError.

``block_outputs`` runs one prompt with a fresh cache and stops after the
trunk, so the vocabulary head never runs. A long prompt runs in chunks
through the cache, as a prefill does, and only the last chunk is
recorded; it holds every averaged position. A trunk that takes
``keep_last`` gets None: every layer runs on every column.
"""
from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Mapping

import mlx.core as mx

from gmlx.tune.checkpoint import layer_list
from gmlx.upstream.patching import link, wrapped_with

_FLAG = "_gmlx_capture"
_IDX = "_gmlx_capture_idx"
_RECORDER: contextvars.ContextVar = contextvars.ContextVar(
    "gmlx_capture_recorder", default=None)
_SITE_FLAG = "_gmlx_site_capture"
_SITE_NAME = "_gmlx_site_name"
_SITE_RECORDER: contextvars.ContextVar = contextvars.ContextVar(
    "gmlx_site_recorder", default=None)


def summarize(h: mx.array, positions: int, tokens: int) -> mx.array:
    """The f32 mean of the last ``positions`` columns of a block output for
    one ``tokens``-column forward, ``[n_embd]``. Raises RuntimeError on a
    layout other than ``[1, T, D]``, ``[1, T, streams, D]`` (the streams
    are averaged) and ``[streams, 1, T, D]`` (stream 0 is taken)."""
    s = tuple(h.shape)
    t0 = max(tokens - positions, 0)
    if h.ndim in (3, 4) and s[:2] == (1, tokens):
        h = h[0, t0:].astype(mx.float32)
        if h.ndim == 3:
            h = h.mean(axis=1)
    elif h.ndim == 4 and s[1:3] == (1, tokens):
        h = h[0, 0, t0:].astype(mx.float32)
    else:
        raise RuntimeError(f"capture cannot read a block output of shape {s} "
                           f"for a {tokens}-token prompt")
    return h.mean(axis=0)


def _block_output(out) -> mx.array:
    """The hidden state a layer returned. A hyper-connection layer in
    carry mode returns ``(h, (x, residual, post, comb))``, where ``h`` is
    the residual before its last expand; the block output is that expand."""
    if not isinstance(out, tuple):
        return out
    h = out[0]
    carry = out[1] if len(out) == 2 else None
    if (h.ndim == 4 and isinstance(carry, tuple) and len(carry) == 4
            and all(isinstance(a, mx.array) for a in carry)):
        from gmlx.models.deepseek_v4 import hyper_connection

        return hyper_connection.hc_expand_m1(*carry)
    return h


class Recorder:
    """The block outputs of one forward, by layer index."""

    def __init__(self, n_layer: int, positions: int):
        self.n_layer = n_layer
        self.positions = positions
        self.active: set[int] = set()
        self.begin()

    def begin(self, tokens: int = 0) -> None:
        """Start a forward of ``tokens`` columns."""
        self.tokens = tokens
        self.rows: list = [None] * self.n_layer
        self.calls = [0] * self.n_layer

    def record(self, idx: int, out) -> None:
        self.calls[idx] += 1
        self.rows[idx] = summarize(_block_output(out), self.positions, self.tokens)

    def finish(self) -> mx.array:
        """``[n_layer, n_embd]`` f32. Raises RuntimeError unless every
        layer ran exactly once."""
        bad = [i for i, n in enumerate(self.calls) if n != 1]
        if bad:
            raise RuntimeError(
                f"capture expected one output from each of {self.n_layer} "
                f"layers; layers {bad[:8]} ran {[self.calls[i] for i in bad[:8]]} times")
        return mx.stack(self.rows)


def _wrap(fn):
    def captured(self, *args, **kwargs):
        rec = _RECORDER.get()
        idx = self.__dict__.get(_IDX)
        if rec is None or idx is None or idx in rec.active:
            return fn(self, *args, **kwargs)
        rec.active.add(idx)
        try:
            out = fn(self, *args, **kwargs)
        finally:
            rec.active.discard(idx)
        rec.record(idx, out)
        return out
    return link(captured, fn, _FLAG)


@contextlib.contextmanager
def layer_capture(layers, positions: int):
    """Mark ``layers`` and wrap their classes for the block. Yields the
    active ``Recorder``."""
    wrapped = []
    for i, layer in enumerate(layers):
        layer.__dict__[_IDX] = i
        cls = type(layer)
        if not wrapped_with(cls.__call__, _FLAG):
            own = "__call__" in cls.__dict__
            orig = cls.__call__
            cls.__call__ = _wrap(orig)
            wrapped.append((cls, orig, own))
    rec = Recorder(len(layers), positions)
    tok = _RECORDER.set(rec)
    try:
        yield rec
    finally:
        _RECORDER.reset(tok)
        for layer in layers:
            layer.__dict__.pop(_IDX, None)
        for cls, orig, own in reversed(wrapped):
            if cls.__dict__.get("__call__", None) is None:
                continue
            if cls.__dict__["__call__"].__dict__.get("_gmlx_orig") is not orig:
                continue                 # another wrap went on top; leave both
            if own:
                cls.__call__ = orig
            else:
                del cls.__call__


def capture_layers(model, n_layer: int | None = None) -> list:
    """The decoder layers to capture: ``layer_list`` cut to ``n_layer``, the
    trunk's count without MTP or nextn blocks, when a model keeps such
    blocks after its trunk layers."""
    layers = list(layer_list(model))
    if n_layer is not None and 0 < n_layer < len(layers):
        layers = layers[:n_layer]
    return layers


class _TrunkDone(Exception):
    pass


class _TrunkOnly:
    """Stands in for a wrapped model's trunk for one forward: runs the trunk
    with ``keep_last=None`` and stops the forward before the head.
    Attribute reads reach the trunk."""

    def __init__(self, trunk):
        self.__dict__["_trunk"] = trunk

    def __getattr__(self, name):
        return getattr(self.__dict__["_trunk"], name)

    def __call__(self, *args, **kwargs):
        from gmlx.models.vlm_text_only import _takes_keep_last

        trunk = self.__dict__["_trunk"]
        if _takes_keep_last(trunk):
            kwargs["keep_last"] = None
        trunk(*args, **kwargs)
        raise _TrunkDone


def _trunk_owner(model):
    """The module whose ``model`` attribute is the trunk that holds the
    layers, found under the text wrapper and any ``language_model`` links
    below it (qwen3.5 nests its text model so), or None."""
    from gmlx.models.vlm_text_only import LanguageModel, trunk_owner

    lm = getattr(model, "language_model", None)
    if not isinstance(lm, LanguageModel):
        return None
    return trunk_owner(lm._model, layers=True)


def _chunks(n: int, positions: int, step: int | None) -> list[int]:
    """Chunk widths for an ``n``-token prompt: pieces of ``step``, with a
    last piece of ``max(positions, step)`` tokens or the whole prompt."""
    if step is None or n <= step:
        return [n]
    last = min(n, max(positions, step))
    head, rest = divmod(n - last, step)
    return [step] * head + ([rest] if rest else []) + [last]


def _forward(model, x, cache) -> None:
    owner = _trunk_owner(model)
    if owner is None:
        model(x, cache=cache)
        return
    attrs = vars(owner)
    attrs["model"] = _TrunkOnly(owner.model)
    try:
        model(x, cache=cache)
    except _TrunkDone:
        pass
    finally:
        attrs.pop("model", None)


def summarize_site(a: mx.array, positions: int, tokens: int) -> mx.array:
    """The f32 mean of the last ``positions`` columns of a linear module's
    input or output for one ``tokens``-column forward, ``[D]``. Handles
    ``[1, tokens, D]`` and flat ``[tokens, D]`` layouts."""
    s = tuple(a.shape)
    t0 = max(tokens - positions, 0)
    if a.ndim == 3 and s[:2] == (1, tokens):
        rows = a[0, t0:].astype(mx.float32)
    elif a.ndim == 2 and s[0] == tokens:
        rows = a[t0:].astype(mx.float32)
    else:
        raise RuntimeError(f"site capture cannot read a tensor of shape {s} "
                           f"for a {tokens}-token chunk")
    return rows.mean(axis=0)


class SiteRecorder:
    """Inputs and outputs of named linear modules for one forward."""

    def __init__(self, names: list[str], positions: int):
        self.names = list(names)
        self.positions = positions
        self.active: set[str] = set()
        self.begin()

    def begin(self, tokens: int = 0) -> None:
        """Start recording the final chunk of ``tokens`` columns."""
        self.tokens = tokens
        self.rows: dict[str, tuple[mx.array, mx.array]] = {}
        self.calls: dict[str, int] = {n: 0 for n in self.names}

    def record(self, name: str, x: mx.array, y: mx.array) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1
        self.rows[name] = (
            summarize_site(x, self.positions, self.tokens),
            summarize_site(y, self.positions, self.tokens),
        )

    def finish(self) -> dict[str, tuple[mx.array, mx.array]]:
        """``{site: (in_row, out_row)}`` f32. Raises RuntimeError unless
        every site ran exactly once."""
        bad = [(n, self.calls.get(n, 0)) for n in self.names
               if self.calls.get(n, 0) != 1]
        if bad:
            sample = ", ".join(f"{n} ({c}x)" for n, c in bad[:8])
            raise RuntimeError(
                f"site capture expected every site to run once per forward; "
                f"got {sample}")
        return self.rows


def _wrap_site(fn):
    def captured(self, x, *args, **kwargs):
        rec = _SITE_RECORDER.get()
        name = self.__dict__.get(_SITE_NAME)
        if rec is None or name is None or name in rec.active:
            return fn(self, x, *args, **kwargs)
        rec.active.add(name)
        try:
            y = fn(self, x, *args, **kwargs)
        finally:
            rec.active.discard(name)
        rec.record(name, x, y)
        return y
    return link(captured, fn, _SITE_FLAG)


_FUSED_CAT_SLOTS = (
    ("_gdn_zba_weight", ("in_proj_z", "in_proj_b", "in_proj_a")),
    ("_gdn_ba_weight", ("in_proj_b", "in_proj_a")),
    ("_gdn_ba_kq", ("in_proj_b", "in_proj_a")),
    ("_qkvz_rows", ("in_proj_qkv", "in_proj_z")),
)
_FUSED_CHILD_SLOTS = (
    ("_qa_kv_fused", ("wq_a", "wkv")),
    ("_kv_gate_fused", ("wkv", "wgate")),
    ("_q_fused", ("q_proj", "gate_proj", "rel_proj", "sink_proj")),
    ("_kv_fused", ("k_proj", "v_proj")),
    ("_kc_fused", ("k_proj", "k_conv_proj")),
    ("_vc_fused", ("v_proj", "v_conv_proj")),
)


def _set_attr_saved(saved: list, obj, attr: str, value) -> None:
    had = attr in obj.__dict__
    prev = obj.__dict__.get(attr)
    object.__setattr__(obj, attr, value)
    saved.append(("attr", obj, attr, had, prev))


def _disable_fused_bypasses(model, mod_ids: set[int]) -> list:
    """Temporarily disable projection-level fusions whose member holds a
    captured site so ``mod.__call__`` executes directly."""
    if model is None:
        return []
    saved: list = []
    for _, m in model.named_modules():
        # Regime 3 MoE shared-expert fold and fused router.
        if hasattr(m, "_kq_fold_projs"):
            se = getattr(m, "shared_expert", None) or getattr(m, "shared_experts", None)
            if se is not None and any(id(c) in mod_ids for _, c in se.named_modules()):
                if getattr(m, "_kq_shexp_fold", True):
                    _set_attr_saved(saved, m, "_kq_shexp_fold", False)
            for r_attr in ("gate", "shared_expert_gate"):
                rm = getattr(m, r_attr, None)
                if rm is not None and id(rm) in mod_ids:
                    if getattr(m, "_kq_router_want", False):
                        _set_attr_saved(saved, m, "_kq_router_want", False)
                    for slot in ("_kq_router_cat", "_kq_router_cat16"):
                        if m.__dict__.get(slot) is not None:
                            _set_attr_saved(saved, m, slot, None)
                    break

        # Regime 3b shared-expert stamp on switch_mlp.
        se_mod = getattr(m, "_kq_shexp_mod", None)
        if se_mod is not None and any(id(c) in mod_ids for _, c in se_mod.named_modules()):
            _set_attr_saved(saved, m, "_kq_shexp_mod", None)

        # Fused QKV single-row attention wire.
        if hasattr(m, "_kq_qkv_off"):
            if any(id(getattr(m, a, None)) in mod_ids for a in ("q_proj", "k_proj", "v_proj")):
                if not getattr(m, "_kq_qkv_off", False):
                    _set_attr_saved(saved, m, "_kq_qkv_off", True)

        # Concatenated GDN input weights.
        for slot, members in _FUSED_CAT_SLOTS:
            if m.__dict__.get(slot) is not None and any(id(getattr(m, a, None)) in mod_ids for a in members):
                _set_attr_saved(saved, m, slot, None)

        # Row-fused child modules stored in the nn.Module dict.
        for slot, members in _FUSED_CHILD_SLOTS:
            if isinstance(m, dict) and m.get(slot) is not None and any(
                id(getattr(m, a, None)) in mod_ids for a in members
            ):
                saved.append(("item", m, slot, True, m[slot]))
                del m[slot]
                _set_attr_saved(saved, m, slot, None)
    return saved


def _restore_fused_bypasses(saved: list) -> None:
    for kind, obj, key, had, prev in reversed(saved):
        if kind == "attr":
            if had:
                object.__setattr__(obj, key, prev)
            else:
                obj.__dict__.pop(key, None)
        elif kind == "item":
            obj[key] = prev


@contextlib.contextmanager
def site_capture(sites: Mapping[str, object], positions: int, model=None):
    """Mark ``sites`` (``{gguf_site_name: module}``) and wrap their classes
    for the block. Yields the active ``SiteRecorder``."""
    names = list(sites)
    seen_ids: dict[int, str] = {}
    for name, mod in sites.items():
        mid = id(mod)
        if mid in seen_ids:
            raise ValueError(
                f"duplicate site module for {seen_ids[mid]!r} and {name!r}")
        seen_ids[mid] = name
    mod_ids = set(seen_ids)
    folds: list = []
    marked: list = []
    wrapped: list = []
    tok = None
    try:
        folds = _disable_fused_bypasses(model, mod_ids)
        for name, mod in sites.items():
            mod.__dict__[_SITE_NAME] = name
            marked.append(mod)
            cls = type(mod)
            if not wrapped_with(cls.__call__, _SITE_FLAG):
                own = "__call__" in cls.__dict__
                orig = cls.__call__
                cls.__call__ = _wrap_site(orig)
                wrapped.append((cls, orig, own))
        rec = SiteRecorder(names, positions)
        tok = _SITE_RECORDER.set(rec)
        yield rec
    finally:
        if tok is not None:
            _SITE_RECORDER.reset(tok)
        for mod in marked:
            mod.__dict__.pop(_SITE_NAME, None)
        for cls, orig, own in reversed(wrapped):
            if cls.__dict__.get("__call__", None) is None:
                continue
            if cls.__dict__["__call__"].__dict__.get("_gmlx_orig") is not orig:
                continue
            if own:
                cls.__call__ = orig
            else:
                del cls.__call__
        _restore_fused_bypasses(folds)


def block_outputs(model, ids, rec: Recorder, step: int | None = None) -> mx.array:
    """Run ``ids`` (one prompt) through ``model`` under ``rec`` and return
    the evaluated ``[n_layer, n_embd]`` f32 block outputs. With ``step``, a
    longer prompt runs in chunks through the cache (see ``_chunks``). An
    active ``site_capture`` recorder runs only on the last chunk."""
    ids = list(ids)
    srec = _SITE_RECORDER.get()
    pos = max(rec.positions, srec.positions) if srec is not None else rec.positions
    cache = model.make_cache() if hasattr(model, "make_cache") else None
    widths = [len(ids)] if cache is None else _chunks(len(ids), pos, step)
    start = 0
    for n in widths[:-1]:
        tok = _RECORDER.set(None)
        stok = _SITE_RECORDER.set(None) if srec is not None else None
        try:
            _forward(model, mx.array([ids[start:start + n]], dtype=mx.int32), cache)
        finally:
            if stok is not None:
                _SITE_RECORDER.reset(stok)
            _RECORDER.reset(tok)
        mx.eval([c.state for c in cache])
        mx.clear_cache()
        start += n
    rec.begin(widths[-1])
    if srec is not None:
        srec.begin(widths[-1])
    _forward(model, mx.array([ids[start:]], dtype=mx.int32), cache)
    out = rec.finish()
    if srec is not None:
        srows = srec.finish()
        mx.eval(out, *(v for pair in srows.values() for v in pair))
    else:
        mx.eval(out)
    return out
