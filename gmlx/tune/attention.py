"""Attention for training with bounded memory.

Where MLX differentiates ``mx.fast.scaled_dot_product_attention`` through
its unfused ops, the backward needs the full ``[B, H, T, T]`` softmax of
every layer, which stays on the gradient tape until the step evaluates.
MLX 0.32.3 takes that path for every training call. MLX 0.32.5 takes it
for a call with an array mask, a shape without a fused kernel or a CPU
stream, and its fused GPU backward, which keeps a log-sum-exp per row,
for the others (see below for the calls that backward raises on).
``blocked_attention``
computes the same attention over blocks of query rows inside an
``mx.custom_function``: the forward keeps the output and one float32
log-sum-exp per row, and the backward recomputes each block's
probabilities from those. The largest transient is one ``[B, H, block, T]``
block and nothing quadratic in T stays on the tape.

Numerics follow the unfused path: scores in the input dtype, softmax in
float32, probabilities cast back to the input dtype before the value
matmul. Grouped-query heads are handled without tiling keys or values.
Masks: ``None``, ``"causal"`` (bottom-right aligned when the key length
exceeds the query length), a boolean array or an additive array whose
last two axes are ``[T_q, T_k]`` with leading axes that broadcast against
``[B, H_q]``. An additive mask is a differentiable input: MLA models pass
positional scores that depend on parameters as the mask.

Attention sinks are not supported by ``blocked_attention``. A training call
with sinks takes ``unfused_attention``, MLX's unfused ops written out, so
its gradient is autodiff of those ops. MLX 0.32.5 picks its fused GPU
backward by dtype alone, and that backward raises on sinks. With
``GMLX_TRAIN_BLOCKED_ATTN=0``, a training call of 8 queries or fewer takes
``unfused_attention`` too: MLX 0.32.5 runs those on its vector kernels,
which give no log-sum-exp, and its backward raises there.
"""
from __future__ import annotations

import mlx.core as mx

from gmlx.envflags import env_bool
from gmlx.upstream.patching import link, wrapped_with

_BLOCK = 256
_FLAG = "_gmlx_training_attention"
# The most queries MLX's vector SDPA kernels take. They give no log-sum-exp,
# so MLX 0.32.5's backward raises on them.
_VECTOR_QUERIES = 8


def vector_queries(queries) -> bool:
    """Whether ``queries`` has ``_VECTOR_QUERIES`` queries or fewer, the
    lengths MLX's vector kernels serve, which give no log-sum-exp. It checks
    the query count only, not the head dim, the mask or the stream, so a
    longer call costs one comparison."""
    return queries.shape[-2] <= _VECTOR_QUERIES


def _prep_mask(mask, Tq: int, Tk: int):
    """Return (causal, mask_array) with the array's last two axes [Tq, Tk]."""
    if mask is None:
        return False, None
    if isinstance(mask, str):
        if mask != "causal":
            raise ValueError(f"blocked_attention: unsupported mask {mask!r}")
        return True, None
    if mask.shape[-2] != Tq or mask.shape[-1] != Tk or mask.ndim > 4:
        raise ValueError(
            f"blocked_attention: mask shape {mask.shape} does not end in [{Tq}, {Tk}]")
    return False, mask.reshape((1,) * (4 - mask.ndim) + mask.shape)


def _scores(qb, kb, scale: float, causal: bool, i0: int, i1: int, kend: int,
            offset: int, mask, dtype):
    """Masked float32 scores of one query block against keys [0, kend)."""
    s = mx.matmul(qb, kb.swapaxes(-1, -2)).astype(mx.float32)
    s = s * scale
    low = mx.finfo(mx.float32).min
    if causal and kend > i0 + offset + 1:
        rows = mx.arange(i0, i1)[:, None] + offset
        cols = mx.arange(kend)[None, :]
        s = mx.where(cols <= rows, s, low)
    if mask is not None:
        mb = mask[..., i0:i1, :kend]
        if qb.ndim == 5:
            # [B, Hq or 1, bq, kend] -> [B, Hkv or 1, rep or 1, bq, kend]
            if mb.shape[1] == 1:
                mb = mb[:, :, None]
            else:
                mb = mb.reshape(mb.shape[0], qb.shape[1], qb.shape[2], *mb.shape[2:])
        if mb.dtype == mx.bool_:
            s = mx.where(mb, s, low)
        else:
            s = s + mb.astype(mx.float32)
    return s


def blocked_attention(queries, keys, values, *, scale: float, mask=None,
                      block: int = _BLOCK):
    """``mx.fast.scaled_dot_product_attention`` for training: same inputs,
    same output, a backward whose transient memory is linear in T."""
    B, Hq, Tq, D = queries.shape
    Hkv, Tk = keys.shape[1], keys.shape[2]
    Dv = values.shape[-1]
    rep = Hq // Hkv
    causal, mask_arr = _prep_mask(mask, Tq, Tk)
    # An additive mask is a primal with its own cotangent. A boolean mask
    # stays a constant.
    extra = [] if mask_arr is None or mask_arr.dtype == mx.bool_ else [mask_arr]
    offset = Tk - Tq
    dtype = queries.dtype
    block = max(1, min(block, Tq))

    def q5(q):
        return q.reshape(B, Hkv, rep, Tq, D)

    def kend_of(i1):
        return min(Tk, i1 + offset) if causal else Tk

    def mask_of(extra):
        return extra[0] if extra else mask_arr

    def reduce_to(dm, shape):
        """Sum a ``[B, Hq, bq, kend]`` block to the mask's broadcast shape."""
        axes = [a for a in (0, 1) if shape[a] == 1 and dm.shape[a] != 1]
        if axes:
            dm = mx.sum(dm, axis=axes, keepdims=True)
        if dm.shape[-1] < Tk:
            dm = mx.pad(dm, [(0, 0), (0, 0), (0, 0), (0, Tk - dm.shape[-1])])
        return dm

    @mx.custom_function
    def attn(q, k, v, extra):
        m = mask_of(extra)
        q = q5(q)
        k = k[:, :, None]
        v = v[:, :, None]
        outs, lses = [], []
        for i0 in range(0, Tq, block):
            i1 = min(Tq, i0 + block)
            kend = kend_of(i1)
            s = _scores(q[:, :, :, i0:i1], k[:, :, :, :kend], scale, causal,
                        i0, i1, kend, offset, m, dtype)
            lse = mx.logsumexp(s, axis=-1, keepdims=True)
            p = mx.exp(s - lse).astype(dtype)
            outs.append(mx.matmul(p, v[:, :, :, :kend]))
            lses.append(lse)
        out = mx.concatenate(outs, axis=3).reshape(B, Hq, Tq, Dv)
        lse = mx.concatenate(lses, axis=3).reshape(B, Hq, Tq, 1)
        return out, lse

    @attn.vjp
    def attn_vjp(primals, cotangents, outputs):
        q, k, v, extra = primals
        m = mask_of(extra)
        dm_blocks = []
        dout = cotangents[0]
        out, lse = outputs
        q = q5(q)
        k = k[:, :, None]
        v = v[:, :, None]
        dout = dout.reshape(B, Hkv, rep, Tq, Dv)
        out = out.reshape(B, Hkv, rep, Tq, Dv)
        lse = lse.reshape(B, Hkv, rep, Tq, 1)
        delta = mx.sum(dout.astype(mx.float32) * out.astype(mx.float32), axis=-1,
                       keepdims=True)
        dq_blocks = []
        dk = mx.zeros((B, Hkv, Tk, D), dtype=mx.float32)
        dv = mx.zeros((B, Hkv, Tk, Dv), dtype=mx.float32)
        for i0 in range(0, Tq, block):
            i1 = min(Tq, i0 + block)
            kend = kend_of(i1)
            qb = q[:, :, :, i0:i1]
            kb = k[:, :, :, :kend]
            vb = v[:, :, :, :kend]
            if dq_blocks:
                # Evaluate the blocks one after another: without this edge
                # the three gradient chains can run block by block out of
                # step and every block's probabilities stay alive until the
                # last chain consumes them.
                qb, kb, vb = mx.depends([qb, kb, vb], [dq_blocks[-1], dk, dv])
            s = _scores(qb, kb, scale, causal, i0, i1, kend, offset, m, dtype)
            p = mx.exp(s - lse[:, :, :, i0:i1])                      # f32
            db = dout[:, :, :, i0:i1]
            dp = mx.matmul(db, vb.swapaxes(-1, -2)).astype(mx.float32)
            dsm = p * (dp - delta[:, :, :, i0:i1])                   # f32
            if extra:
                dm = dsm.reshape(B, Hq, i1 - i0, kend)
                dm_blocks.append(reduce_to(dm, m.shape).astype(m.dtype))
            ds = dsm * scale
            pd = p.astype(dtype)
            dsd = ds.astype(dtype)
            dv_b = mx.sum(mx.matmul(pd.swapaxes(-1, -2), db), axis=2)
            dk_b = mx.sum(mx.matmul(dsd.swapaxes(-1, -2), qb), axis=2)
            dq_blocks.append(mx.matmul(dsd, kb))
            dv = dv.at[:, :, :kend].add(dv_b.astype(mx.float32))
            dk = dk.at[:, :, :kend].add(dk_b.astype(mx.float32))
        dq = mx.concatenate(dq_blocks, axis=3).reshape(B, Hq, Tq, D)
        dextra = [mx.concatenate(dm_blocks, axis=2)] if extra else []
        return dq.astype(dtype), dk.astype(dtype), dv.astype(dtype), dextra

    out, _lse = attn(queries, keys, values, extra)
    return out


def unfused_attention(queries, keys, values, *, scale: float, mask=None,
                      sinks=None):
    """MLX's unfused ``scaled_dot_product_attention`` in ops: the scale on
    the queries, scores in the input dtype, the mask, the sink logit of
    each head as a first column, a precise softmax, the sink column
    dropped before the value matmul. Masks as ``blocked_attention`` takes
    them; ``sinks`` is ``[H_q]``. The whole ``[B, H, T_q, T_k]`` softmax
    stays on the gradient tape, as on MLX's own unfused path."""
    B, Hq, Tq, _ = queries.shape
    Hkv, Tk = keys.shape[1], keys.shape[2]
    rep = Hq // Hkv
    dtype = queries.dtype
    q = mx.array(scale, dtype) * queries
    k = keys.astype(dtype)
    v = values.astype(dtype)
    if rep > 1:
        q = q.reshape(B, Hkv, rep, Tq, q.shape[-1])
        k = k[:, :, None]
        v = v[:, :, None]
    s = mx.matmul(q, k.swapaxes(-1, -2))
    low = mx.array(mx.finfo(s.dtype).min, s.dtype)
    if isinstance(mask, str):
        if mask != "causal":
            raise ValueError(f"unfused_attention: unsupported mask {mask!r}")
        rows = mx.arange(Tk - Tq, Tk)[:, None]
        s = mx.where(rows >= mx.arange(Tk)[None, :], s, low)
    elif mask is not None:
        m = mx.broadcast_to(mask, (B, Hq, Tq, Tk))
        if rep > 1:
            m = m.reshape(B, Hkv, rep, Tq, Tk)
        s = mx.where(m, s, low) if m.dtype == mx.bool_ else s + m.astype(dtype)
    if sinks is not None:
        lead = (1, Hkv, rep, 1, 1) if rep > 1 else (1, Hq, 1, 1)
        col = mx.broadcast_to(sinks.astype(dtype).reshape(lead), s.shape[:-1] + (1,))
        s = mx.concatenate([col, s], axis=-1)
    p = mx.softmax(s, axis=-1, precise=True)
    if sinks is not None:
        p = p[..., 1:]
    out = mx.matmul(p, v)
    return out.reshape(B, Hq, Tq, v.shape[-1]) if rep > 1 else out


def install_training_attention(model, *, block: int = _BLOCK):
    """Route every attention call of ``model`` to ``blocked_attention``
    while ``model.training`` is set. Patches the ``scaled_dot_product_attention``
    global in each module that defines one of the model's layer classes
    (the mlx-lm and mlx-vlm seam every stock attention calls) and returns
    a function that restores them. A training call with attention sinks
    takes ``unfused_attention`` instead, with ``GMLX_TRAIN_BLOCKED_ATTN=0``
    too. With ``GMLX_TRAIN_BLOCKED_ATTN=0``, a training call of 8 queries or
    fewer (``vector_queries``) takes ``unfused_attention`` and a longer one
    without sinks the original path. Calls with a cache or made while the
    model is in eval mode take the original path.

    The restore takes out each layer that is still on top. A layer that
    another installer wrapped since stays under that wrap, spent: it drops
    the model, passes every call through and no longer carries the flag,
    so the wrap on top is kept and a later install adds a live layer."""
    import sys

    patched = []
    seen = set()
    live = {"model": model}
    for m in model.modules():
        mod = sys.modules.get(type(m).__module__)
        if mod is None or id(mod) in seen:
            continue
        seen.add(id(mod))
        orig = getattr(mod, "scaled_dot_product_attention", None)
        if orig is None or wrapped_with(orig, _FLAG):
            continue

        def make(orig):
            def sdpa(queries, keys, values, cache=None, scale=None, mask=None,
                     sinks=None, **kw):
                trained = live.get("model")
                if (trained is not None and trained.training and cache is None
                        and not kw and scale is not None
                        and isinstance(keys, mx.array)):
                    if sinks is not None:
                        return unfused_attention(queries, keys, values, scale=scale,
                                                 mask=mask, sinks=sinks)
                    if env_bool("GMLX_TRAIN_BLOCKED_ATTN", True):
                        return blocked_attention(queries, keys, values, scale=scale,
                                                 mask=mask, block=block)
                    if vector_queries(queries):
                        return unfused_attention(queries, keys, values, scale=scale,
                                                 mask=mask)
                return orig(queries, keys, values, cache, scale, mask,
                            *(() if sinks is None else (sinks,)), **kw)
            return link(sdpa, orig, _FLAG)

        wrapper = make(orig)
        setattr(mod, "scaled_dot_product_attention", wrapper)
        patched.append((mod, orig, wrapper))

    def restore():
        live.clear()
        for mod, orig, wrapper in patched:
            wrapper.__dict__.pop(_FLAG, None)
            if getattr(mod, "scaled_dot_product_attention", None) is wrapper:
                setattr(mod, "scaled_dot_product_attention", orig)
        patched.clear()

    restore.count = len(patched)
    return restore
