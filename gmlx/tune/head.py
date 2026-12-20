"""Chunked LM head projection and closed-form backward shared by distill and RL.

Running chunked logits inside ``mx.value_and_grad`` keeps every chunk's
intermediates alive until the outer eval. Running the head forward and its
closed-form VJP outside the transform and passing cotangents into the trunk
via :func:`trunk_surrogate` bounds live memory to one chunk at a time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

HEAD_PARITY_TOL = 0.05


def _MX():
    import mlx.core as mx
    return mx


def mx_zeros(*shape):
    import mlx.core as mx
    return mx.zeros(shape)


def _body(inner):
    return (
        getattr(inner, "model", None)
        or getattr(inner, "backbone", None)
        or inner
    )


def _embed(module):
    return (
        getattr(module, "embed_tokens", None)
        or getattr(module, "embeddings", None)
    )


def trunk_hidden(model, inputs):
    """Final-norm hidden states [B, T, d] for an mlx-lm or backbone model."""
    return _body(model)(inputs)


def model_args(model):
    """The model's argument object: ``args`` on mlx-lm models, ``config``
    on mlx-vlm language models."""
    args = getattr(model, "args", None)
    return args if args is not None else getattr(model, "config", None)


def h_dim(inner) -> int:
    emb = _embed(inner) or _embed(_body(inner))
    if emb is not None:
        w = getattr(emb, "weight", None)
        if w is not None:
            return int(w.shape[1])
        dims = getattr(emb, "dims", 0)
        if dims:
            return int(dims)
    args = model_args(inner)
    return int(getattr(args, "hidden_size"))


@dataclass
class HeadSpec:
    """The output projection as a pure function of its parameters.

    ``fn(params, h [C, d]) -> z [C, V]``. ``params`` is kept explicit so the
    head pass can run outside the trunk's gradient transform and detach the
    head at will. ``softcap`` is Gemma's ``final_logit_softcapping`` or None.
    """

    fn: Callable
    params: Any
    softcap: float | None
    V: int
    live: Callable | None = None
    weight: Callable | None = None
    scale: float = 1.0
    pre: Callable | None = None
    module: Any = None

    def dense_weight(self, params=None):
        """W [V, d] for the closed-form backward (dz @ W). Float32 or bfloat16
        weights in ``params`` win; f16 uses the cached bf16 copy when present;
        quantized heads dequantize once and cache. Rows past ``V`` are cut."""
        w = self._dense_weight(params)
        return w[: self.V] if w.shape[0] > self.V else w

    def _dense_weight(self, params):
        mx = _MX()
        if params is not None and isinstance(params, dict) and "weight" in params:
            w = params["weight"]
            if w.dtype in (mx.float32, mx.bfloat16):
                return w
            if w.dtype == mx.float16:
                return self.weight() if self.weight is not None else w.astype(mx.bfloat16)
        if self.weight is not None:
            return self.weight()
        return self.params["weight"]

    def current(self):
        """The parameter tree currently in force (traced under value_and_grad)."""
        return self.live() if self.live is not None else self.params


def head_weight_rows(mod, r0: int, r1: int, dtype=None):
    """Rows ``r0:r1`` of a quantized head's weight, dequantized (to
    ``dtype`` when given), times the module's weight scale."""
    import mlx.core as mx

    from gmlx.load.out_scale import weight_scale

    w = mod.weight
    if getattr(mod, "kquant_type", None) is not None:
        import mlx_kquant as kq

        kw = {} if dtype is None else {"dtype": dtype}
        block = kq.dequantize(w[r0:r1], mod["scales"], mod.kquant_type, **kw)
    else:
        biases = getattr(mod, "biases", None)
        block = mx.dequantize(
            w[r0:r1],
            mod.scales[r0:r1],
            None if biases is None else biases[r0:r1],
            group_size=mod.group_size,
            bits=mod.bits,
            mode=getattr(mod, "mode", "affine"),
        )
        if dtype is not None:
            block = block.astype(dtype)
    s = weight_scale(mod)
    return block if s is None else block * s


def head_weight_fn(mod) -> Callable:
    """() -> the module's [V, d] weight in f32 or bf16, cached: an f16
    float weight is copied to bf16, affine and kquant heads are dequantized
    row-block by row-block."""
    import mlx.core as mx

    cache: dict[str, Any] = {}

    def get():
        w = mod.weight
        if w.dtype in (mx.float32, mx.bfloat16):
            return w
        if w.dtype == mx.float16:
            # bf16 avoids underflow of softmax cotangents in f16.
            if cache.get("src") is not w:
                cache["w"], cache["src"] = w.astype(mx.bfloat16), w
                mx.eval(cache["w"])
            return cache["w"]
        if "w" in cache:
            return cache["w"]
        rows = int(w.shape[0])
        parts = []
        step = 8192
        for r in range(0, rows, step):
            block = head_weight_rows(mod, r, min(r + step, rows))
            parts.append(block.astype(mx.bfloat16))
            mx.eval(parts[-1])
        cache["w"] = mx.concatenate(parts, axis=0)
        mx.eval(cache["w"])
        return cache["w"]

    return get


def _input_transform(mod) -> Callable | None:
    """The rotation a Hadamard-folded head applies before projection, in the
    differentiable MLX-op form, or None."""
    fold = getattr(mod, "_hadamard", None)
    if fold is None:
        return None
    from gmlx.load.hadamard_modules import rotate

    return lambda h: rotate(h, fold, kernel=False)


def head_scale(args) -> float:
    """Post-projection logit scale from model args (Granite, Cohere,
    Muse Glimmer, MiniCPM); 1.0 otherwise."""
    s = 1.0
    ls = getattr(args, "logits_scaling", None)
    if ls:
        s /= float(ls)
    lg = getattr(args, "logit_scale", None)
    if lg is not None:
        s *= float(lg)
    om = getattr(args, "output_multiplier", None)
    if om is not None:
        s *= float(om)
    dmb = getattr(args, "dim_model_base", None)
    hs = getattr(args, "hidden_size", None)
    if dmb and hs and not getattr(args, "tie_word_embeddings", False):
        s /= float(hs) / float(dmb)
    return s


def head_spec_from_model(model) -> HeadSpec:
    """Build a :class:`HeadSpec` from an mlx-lm or backbone model: ``lm_head``
    when present and untied, else the tied embedding's ``as_linear``."""
    args = model_args(model)
    cfg = (
        args
        if isinstance(args, dict)
        else getattr(args, "__dict__", {})
        if args is not None
        else {}
    )
    cfg = cfg.get("text_config", cfg) if isinstance(cfg, dict) else {}
    softcap = cfg.get("final_logit_softcapping") if isinstance(cfg, dict) else None
    if softcap is not None:
        softcap = float(softcap) or None
    scale = head_scale(args)
    cut = cfg.get("unpadded_vocab_size") if isinstance(cfg, dict) else None
    body = _body(model)
    head = getattr(model, "lm_head", None)
    if head is not None and not (
        isinstance(getattr(args, "tie_word_embeddings", None), bool)
        and args.tie_word_embeddings
    ):
        mod = head

        def fn(params, h):
            prev = mod.parameters()
            mod.update(params)
            try:
                out = mod(h) * scale if scale != 1.0 else mod(h)
                return out[..., :cut] if cut else out
            finally:
                mod.update(prev)

        V = (
            int(mod.weight.shape[0])
            if hasattr(mod, "weight")
            else int(mod(mx_zeros(1, h_dim(model))).shape[-1])
        )
        V = min(V, int(cut)) if cut else V
        return HeadSpec(
            fn=fn,
            params=mod.parameters(),
            softcap=softcap,
            V=V,
            live=mod.parameters,
            weight=head_weight_fn(mod),
            scale=scale,
            pre=_input_transform(mod),
            module=mod,
        )
    emb = _embed(body) or _embed(model)
    if emb is None:
        raise AttributeError(
            f"model {type(model).__name__!r} has neither lm_head nor a tied "
            "embedding module (expected embed_tokens or embeddings)"
        )

    def fn2(params, h):
        prev = emb.parameters()
        emb.update(params)
        try:
            out = emb.as_linear(h) * scale if scale != 1.0 else emb.as_linear(h)
            return out[..., :cut] if cut else out
        finally:
            emb.update(prev)

    V2 = (
        int(emb.weight.shape[0])
        if hasattr(emb, "weight")
        else int(emb.as_linear(mx_zeros(1, h_dim(model))).shape[-1])
    )
    return HeadSpec(
        fn=fn2,
        params=emb.parameters(),
        softcap=softcap,
        V=min(V2, int(cut)) if cut else V2,
        live=emb.parameters,
        weight=head_weight_fn(emb),
        scale=scale,
        pre=_input_transform(emb),
        module=emb,
    )


def linear_head(weight, softcap: float | None = None, scale: float = 1.0) -> HeadSpec:
    """A plain [V, d] weight as a :class:`HeadSpec` (tests, sweeps)."""

    def fn(params, h):
        z = h @ params["weight"].T
        return z * scale if scale != 1.0 else z

    return HeadSpec(
        fn=fn,
        params={"weight": weight},
        softcap=softcap,
        V=int(weight.shape[0]),
        scale=scale,
    )


def _head_logits_f32(head: HeadSpec, params, h_c):
    import mlx.core as mx

    z = head.fn(params, h_c).astype(mx.float32)
    if head.softcap:
        z = head.softcap * mx.tanh(z / head.softcap)
    return z


def detached(x):
    """A copy of ``x`` outside any function transformation (host round trip)."""
    import mlx.core as mx

    if x.dtype == mx.bfloat16:
        return mx.array(np.asarray(x.astype(mx.float32))).astype(mx.bfloat16)
    return mx.array(np.asarray(x))


def surrogate(loss_value, pairs):
    """``loss_value + sum_i <x_i, dx_i>`` with inner-product values removed:
    equals ``loss_value`` while exposing detached ``dx_i`` gradients."""
    import mlx.core as mx

    out = mx.stop_gradient(loss_value)
    for x, dx in pairs:
        if dx is None:
            continue
        ip = mx.sum(x.astype(mx.float32) * mx.stop_gradient(dx).astype(mx.float32))
        out = out + ip - mx.stop_gradient(ip)
    return out


def gather_positions(hidden_btd, positions):
    """Hidden states [N, d] from [B, T, d] at flat indices over stride ``T - 1``."""
    import mlx.core as mx

    B, T, d = hidden_btd.shape
    h = hidden_btd[:, :-1, :].reshape(B * (T - 1), d)
    return mx.take(h, positions, axis=0)


def trunk_surrogate(hidden_btd, positions, head: HeadSpec, loss_value, dh, dparams=None):
    """Inside the trunk's transform: scalar equal to ``loss_value`` with
    cotangent ``dh`` at gathered hidden states (and optional ``dparams`` at
    the head's live parameters)."""
    from mlx.utils import tree_flatten

    hg = gather_positions(hidden_btd, positions)
    pairs = [(hg, dh)]
    if dparams is not None:
        lp = dict(tree_flatten(head.current()))
        for k, dpar in tree_flatten(dparams):
            pairs.append((lp[k], dpar))
    return surrogate(loss_value, pairs)


def chunked_token_logprobs(
    hidden,
    head: HeadSpec,
    next_ids,
    *,
    C: int = 512,
    temperature: float = 1.0,
    want_entropy: bool = False,
    params=None,
):
    """Per-token log-probabilities (and optional Shannon entropy) evaluated
    in chunks of ``C`` rows so no ``[C, V]`` array outlives its chunk.

    Returns ``(logp [N], entropy [N] | None)`` in float32.
    """
    import mlx.core as mx

    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    inv_t = 1.0 / temp
    N = int(hidden.shape[0])
    if N == 0:
        empty = mx.zeros((0,), dtype=mx.float32)
        return empty, (mx.zeros((0,), dtype=mx.float32) if want_entropy else None)
    if params is None:
        params = head.current()
    logp_parts = []
    ent_parts = []
    for s in range(0, N, C):
        e = min(s + C, N)
        z_pre = head.fn(params, hidden[s:e]).astype(mx.float32)
        z_cap = head.softcap * mx.tanh(z_pre / head.softcap) if head.softcap else z_pre
        z = z_cap * inv_t if inv_t != 1.0 else z_cap
        logZ = mx.logsumexp(z, axis=-1, keepdims=True)
        nid = next_ids[s:e][:, None]
        logp_c = mx.take_along_axis(z, nid, axis=-1)[:, 0] - logZ[:, 0]
        if want_entropy:
            log_q = z - logZ
            q = mx.exp(log_q)
            ent_c = -mx.sum(mx.where(q > 0, q * log_q, 0.0), axis=-1)
            mx.eval(logp_c, ent_c)
            ent_parts.append(ent_c)
        else:
            mx.eval(logp_c)
        logp_parts.append(logp_c)
    logp = mx.concatenate(logp_parts)
    ent = mx.concatenate(ent_parts) if want_entropy else None
    return logp, ent


def chunked_token_logprobs_vjp(
    hidden,
    head: HeadSpec,
    next_ids,
    *,
    d_logp,
    d_entropy=None,
    C: int = 512,
    temperature: float = 1.0,
    params=None,
):
    """Closed-form input cotangent ``dh [N, d]`` (float32) for
    :func:`chunked_token_logprobs`. Uses pre-temperature ``z_cap`` in the
    softcap derivative so ``temperature != 1.0`` matches autodiff exactly."""
    import mlx.core as mx

    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    inv_t = 1.0 / temp
    N = int(hidden.shape[0])
    if N == 0:
        return mx.zeros(hidden.shape, dtype=mx.float32)
    if params is None:
        params = head.current()
    W = head.dense_weight(params)
    if W.dtype == mx.float16:
        W = W.astype(mx.bfloat16)
    dh_parts = []
    for s in range(0, N, C):
        e = min(s + C, N)
        h_c = hidden[s:e]
        z_pre = head.fn(params, h_c).astype(mx.float32)
        z_cap = head.softcap * mx.tanh(z_pre / head.softcap) if head.softcap else z_pre
        z = z_cap * inv_t if inv_t != 1.0 else z_cap
        logZ = mx.logsumexp(z, axis=-1, keepdims=True)
        log_q = z - logZ
        q = mx.exp(log_q)
        a = d_logp[s:e].astype(mx.float32)
        coef = -a[:, None]
        if d_entropy is not None:
            H = -mx.sum(mx.where(q > 0, q * log_q, 0.0), axis=-1, keepdims=True)
            e_c = d_entropy[s:e].astype(mx.float32)[:, None]
            coef = coef - e_c * mx.where(q > 0, log_q + H, 0.0)
        dz = q * coef
        nid = next_ids[s:e][:, None]
        dz = mx.put_along_axis(
            dz, nid, mx.take_along_axis(dz, nid, axis=1) + a[:, None], axis=1
        )
        if inv_t != 1.0:
            dz = dz * inv_t
        if head.softcap:
            dz = dz * (1.0 - (z_cap / head.softcap) ** 2)
        if head.scale != 1.0:
            dz = dz * head.scale
        dh_c = (dz.astype(W.dtype) @ W).astype(mx.float32)
        if head.pre is not None:
            _, (dh_c,) = mx.vjp(head.pre, [h_c.astype(mx.float32)], [dh_c])
        mx.eval(dh_c)
        dh_parts.append(dh_c)
    return mx.concatenate(dh_parts)


def head_parity_gap(model, head: HeadSpec, ids) -> float:
    """Largest relative difference between the model's own logits on ``ids``
    [1, T] and ``head`` applied to ``trunk_hidden``."""
    import mlx.core as mx

    inner = getattr(model, "language_model", model)
    ref = inner(ids)
    ref = getattr(ref, "logits", ref)[0].astype(mx.float32)
    z = _head_logits_f32(head, head.current(), trunk_hidden(inner, ids)[0])
    gap = mx.abs(z - ref).max() / mx.maximum(mx.abs(ref).max(), 1.0)
    mx.eval(gap)
    return float(gap)


def head_backward_gap(model, head: HeadSpec, ids) -> float:
    """Largest relative difference between the closed-form input cotangent and
    autodiff through ``head.fn`` on ``ids`` [1, T]. Runs in training mode and
    restores each module's original mode on return."""
    import mlx.core as mx

    inner = getattr(model, "language_model", model)
    h = trunk_hidden(inner, ids)[0].astype(mx.float32)
    T = int(h.shape[0])
    params = head.current()
    nxt = mx.arange(T, dtype=mx.int32) % head.V
    a = mx.linspace(-1.0, 1.0, T) + 0.5

    def onpath(hh):
        z = _head_logits_f32(head, params, hh)
        return mx.take_along_axis(
            z - mx.logsumexp(z, axis=-1, keepdims=True), nxt[:, None], axis=1
        )[:, 0]

    modes = [(m, m.training) for _, m in model.named_modules()]
    model.train()
    try:
        _, (ref,) = mx.vjp(onpath, [h], [a])
        dh = chunked_token_logprobs_vjp(
            h, head, nxt, d_logp=a, C=T, temperature=1.0, params=params
        )
        gap = mx.abs(dh - ref).max() / mx.maximum(mx.abs(ref).max(), 1e-12)
    finally:
        for m, t in modes:
            m.train(t)
    mx.eval(gap)
    return float(gap)
