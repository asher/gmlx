"""Join prompt cache blocks back into one key and one value array per layer.

A block holds its arrays stacked (KVBlockHandle). The join writes each
group of blocks into per-layer arrays and frees the group before the next,
so a restore holds one group beside its output. Joining a view of every
block per layer would make a graph node of each view, which costs several
times the copy on a long prefix.
"""

from __future__ import annotations

import mlx.core as mx

# Bytes of blocks joined at once. It keeps each group's join far under the
# 2^31 elements past which stock concatenate misplaces its inputs.
GROUP_BYTES = 1 << 30


def block_tokens(blocks) -> int:
    """Tokens the blocks hold, in total."""
    return sum(b.kv_handle().tokens for b in blocks)


def block_layers(block) -> int:
    """Layers a block holds, or 0 for a block without KV."""
    h = block.kv_handle()
    return h.n_layers if h is not None else 0


def _groups(handles):
    out, cur, size = [], [], 0
    for h in handles:
        n = h.resident_bytes()
        if cur and size + n > GROUP_BYTES:
            out.append(cur)
            cur, size = [], 0
        cur.append(h)
        size += n
    if cur:
        out.append(cur)
    return out


def _gather_blocks_float_kv(pool, layer_idx: int, handles) -> tuple[mx.array, mx.array]:
    """Gather a layer's blocks as float (K, V), dequantizing 6-stream uniform
    quantized layers on the fly and handling 1/3/5-stream latent/QSA pools."""
    streams = pool.layer_streams(layer_idx)
    s_idx = (
        (0, 1)
        if (streams is not None and len(streams) == 5 and pool.pool_kind == "qsa")
        else None
    )
    gathered = pool.gather_blocks_layer(layer_idx, handles, stream_indices=s_idx)
    if len(gathered) == 1:
        k0 = gathered[0]
        v0 = mx.zeros(
            (int(k0.shape[0]), int(k0.shape[1]), int(k0.shape[2]), 0),
            dtype=k0.dtype,
        )
        return k0, v0
    if len(gathered) == 2:
        return gathered[0], gathered[1]
    if len(gathered) == 3:
        return gathered[0], gathered[1]
    if len(gathered) == 6:
        qcfg = getattr(pool, "kv_quant_config", None) or {}
        bits = int(qcfg.get("bits", 8))
        group_size = int(qcfg.get("group_size", 64))
        kw, ks, kb, vw, vs, vb = gathered
        fk = mx.dequantize(kw, ks, kb, group_size=group_size, bits=bits)
        fv = mx.dequantize(vw, vs, vb, group_size=group_size, bits=bits)
        return fk, fv
    raise ValueError(
        f"join_blocks: unsupported stream count {len(gathered)} for layer {layer_idx}"
    )


def join_blocks(blocks) -> list[tuple[mx.array, mx.array]]:
    """(keys, values) per layer of the blocks' tokens, in block order.

    Every block must hold the same layers in the same shapes. With more
    than one group the output is evaluated group by group."""
    from gmlx.eval_guard import guard

    handles = [b.kv_handle() for b in blocks]
    first = handles[0]
    any_paged = any(getattr(h, "is_paged", False) for h in handles)
    if any_paged:
        if all(
            getattr(h, "is_paged", False)
            and h.pool is first.pool
            and h.layer_indices == first.layer_indices
            for h in handles
        ):
            pool = first.pool
            return [
                _gather_blocks_float_kv(pool, li, handles)
                for li in first.layer_indices
            ]
        # Mixed paged + dense (or cross-pool paged) blocks: gather each block
        # into per-layer (K, V) slices and concatenate along the sequence axis.
        n_layers = first.n_layers
        if any(h.n_layers != n_layers for h in handles[1:]):
            raise ValueError("join_blocks: blocks of different layer counts")
        per_layer_k: list[list[mx.array]] = [[] for _ in range(n_layers)]
        per_layer_v: list[list[mx.array]] = [[] for _ in range(n_layers)]
        for h in handles:
            if getattr(h, "is_paged", False):
                for j, li in enumerate(h.layer_indices):
                    bk, bv = _gather_blocks_float_kv(h.pool, li, [h])
                    per_layer_k[j].append(bk)
                    per_layer_v[j].append(bv)
            else:
                for j in range(n_layers):
                    ck, rk = h.index[j]
                    cv, rv = h.index[n_layers + j]
                    per_layer_k[j].append(h.parts[ck][rk])
                    per_layer_v[j].append(h.parts[cv][rv])
        return [
            (
                mx.concatenate(per_layer_k[j], axis=-2)
                if len(per_layer_k[j]) > 1
                else per_layer_k[j][0],
                mx.concatenate(per_layer_v[j], axis=-2)
                if len(per_layer_v[j]) > 1
                else per_layer_v[j][0],
            )
            for j in range(n_layers)
        ]
    layout = [p.shape[:-2] + p.shape[-1:] for p in first.parts]
    for h in handles[1:]:
        if h.index != first.index or [
                p.shape[:-2] + p.shape[-1:] for p in h.parts] != layout:
            raise ValueError("join_blocks: blocks of different layouts")
    total = sum(h.tokens for h in handles)
    outs = []
    for c, _row in first.index:
        shape = list(first.parts[c].shape[1:])
        shape[-2] = total
        outs.append(mx.zeros(shape, dtype=first.parts[c].dtype))
    groups = _groups(handles)
    start = 0
    for grp in groups:
        n = sum(h.tokens for h in grp)
        joined = [mx.concatenate([h.parts[c] for h in grp], axis=-2)
                  for c in range(len(first.parts))]
        for i, (c, row) in enumerate(first.index):
            outs[i][..., start:start + n, :] = joined[c][row]
        del joined
        if len(groups) > 1:
            guard.eval(*outs, site="apc-block-join", owner="scratch")
        start += n
    n_layers = first.n_layers
    return [(outs[i], outs[n_layers + i]) for i in range(n_layers)]
