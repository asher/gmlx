# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Recorded layers at decode and verify widths.

A call of 1 to 8 rows whose attention takes the row kernels
(``HyV4FlashAttention.rows_ok``) runs each layer's middle plain and the
rest as kq records. The middle reads the cache offset: the key rows'
append, the indexer's pool and selection, and the sparse kernel
(``HyV4FlashAttention.middle``). A record holds what lies between two
middles: the layer before's attention output, FFN and last expand, then
this layer's mix, projections, key row, query rows and the values and
gates its indexer stores. The rows' positions are an input. At an engram
layer the record splits in two, the layer before's tail with its expand
and this layer's front, with the engram plain between them. The last
layer's tail with its expand is one record; the head's mix and norm run
plain (kq replays their sum only in bound records).

A layout (the row count and type) runs plain on its first use, records
on its second and replays after that. A record kq will not replay as
Metal calls (``kq.fused_direct_info``), at its making or at its first
replay, is built plain from then on. Bits equal the plain call's. A
record keeps the kernels its layout chose when it was made;
``invalidate`` drops them.

At 16 experts a token, a call of 7 or 8 rows reaches the pair count at
which the experts leave kq's fused kernels for the stock route
(``model._fused_pairs``), whose score mix kq does not replay as Metal
calls: those widths build plain.

Off by default; ``GMLX_HY4_RECORDS=1`` turns it on, and
``GMLX_HY4_RECORDS_ROWS``, read at each call, limits it to a comma list of
row counts.
"""

import operator

import mlx.core as mx

from gmlx.envflags import env_bool, env_int, env_value
from gmlx.models.kq_levers import (
    RecordTable,
    has_lora,
    module_leaves,
    record_graph,
    replay_graph,
)
from gmlx.stream.moe_experts import control_dicts, controls_on

# Calls wider than this run plain: a prefill chunk's shapes rarely repeat,
# and the row kernels stop here.
MIN_ROWS, MAX_ROWS = 1, 8

# The switch, None until enabled() reads it.
_ON: list = [None]
# Bumped by invalidate: records of an older epoch are dropped at their
# next use. Blocked for the process once weights are swapped around a
# layer call.
_EPOCH = [0]
_BLOCKED = [False]
# Handles held by the process, and the most it may hold.
_HELD = [0]
_MAX: list = [None]
# Records made, records replayed, records built plain (kq refused one or
# the handles ran out), and calls that ran plain.
STATS = {"recorded": 0, "replayed": 0, "built": 0, "plain": 0}
# A record kq will not replay as Metal calls runs its primitives one by
# one, slower than the plain build: it is built plain. Tests turn this
# off to check the records on any kq.
DIRECT_ONLY = [True]
# Barrier level of the records (kq.fuse_graph): level 2's regrouping took
# more GPU time than the plain call at 3 to 6 rows, level 1 less.
LEVEL = 1
# Handles kq has replayed as Metal calls: checked once after their first
# replay, for a refusal that comes then.
_CHECKED: set = set()


def enabled() -> bool:
    """The switch: calls go to ``run``, which turns them back while
    records are blocked."""
    if _ON[0] is None:
        on = env_bool("GMLX_HY4_RECORDS", False)
        if on:
            import mlx_kquant as kq

            on = hasattr(kq, "fuse_graph") and hasattr(kq, "env_cache")
        _ON[0] = on
    return _ON[0]


# GMLX_HY4_RECORDS_ROWS as last read: its value and the row counts.
_ROWS: list = [None, None]


def rows_on(rows: int) -> bool:
    """Whether a call of ``rows`` rows takes records:
    ``GMLX_HY4_RECORDS_ROWS``, read at each call, a comma list of row
    counts ("none" for none), else every count. A count left out runs
    plain; its records stay held until an invalidate."""
    raw = env_value("GMLX_HY4_RECORDS_ROWS")
    if raw is None or not raw.strip():
        return True
    if _ROWS[0] != raw:
        _ROWS[1] = frozenset(
            int(v) for v in raw.replace(" ", "").split(",") if v.isdigit())
        _ROWS[0] = raw
    return rows in _ROWS[1]


def invalidate(block: bool = False) -> None:
    """Drop every record: a module was replaced or wrapped (a LoRA
    install). ``block`` also turns records off for the process (weights
    swapped around each layer call). A model's records go at its next
    call, on the thread that runs it: a replay in flight on another
    thread keeps its record. A call in progress builds the rest of its
    walk plain."""
    _EPOCH[0] += 1
    if block:
        _BLOCKED[0] = True


def _max_handles() -> int:
    if _MAX[0] is None:
        _MAX[0] = max(1, env_int("GMLX_HY4_RECORDS_MAX", 2048))
    return _MAX[0]


def _release(table: dict) -> None:
    import mlx_kquant as kq

    for segs in table.values():
        if isinstance(segs, dict):
            _release_segs(kq, segs)
    table.clear()


def _release_segs(kq, segs: dict) -> None:
    for rec in segs.values():
        if isinstance(rec, tuple):
            _CHECKED.discard(rec[0])
            kq.fuse_release(rec[0])
            _HELD[0] -= 1
    segs.clear()


def _leaves(layers):
    """What the records freeze, as three tuples (containers, keys,
    values): the layers' arrays and modules but the engrams', which run
    plain. The model is no container here: the table it holds would hold
    it, and only the cycle collector would free a dropped model."""
    import mlx.nn as nn

    out = []
    for i, layer in enumerate(layers):
        out.append((layers, i, layer))
        for k, v in layer.items():
            if k == "engram":
                continue
            if isinstance(v, mx.array):
                out.append((layer, k, v))
            elif isinstance(v, (dict, list, tuple)):
                if isinstance(v, nn.Module):
                    out.append((layer, k, v))
                module_leaves(v, out)
    return tuple(zip(*out))


def _same(leaves) -> bool:
    conts, keys, vals = leaves
    try:
        return all(map(operator.is_, map(operator.getitem, conts, keys),
                       vals))
    except (KeyError, IndexError):
        return False


def _table(model):
    """``(records by layout, the MoE blocks' control dicts)``, the
    records emptied when the epoch moved or an array or module they froze
    was replaced."""
    layers = model.layers
    recs = vars(model).get("_hy4_records")
    if (recs is None or recs[0] != _EPOCH[0] or recs[3] is not layers
            or not _same(recs[2])):
        if recs is not None:
            _release(recs[1])
        dicts = [d for layer in layers for d in control_dicts(layer.mlp)]
        recs = (_EPOCH[0], RecordTable(_release), _leaves(layers), layers,
                dicts)
        object.__setattr__(model, "_hy4_records", recs)
    return recs[1], recs[4]


class _Leave(Exception):
    """A layer's attention is off the row kernels: the call goes on
    plain from layer ``start``."""

    def __init__(self, start: int, h=None, pending=None):
        super().__init__(start)
        self.start, self.h, self.pending = start, h, pending


def _tail(layer, raw, x, h, post):
    """``layer``'s pending triple from its middle's output."""
    return layer.tail(layer.self_attn.epilogue(raw, x), h, post)


def _front(layer, i: int, h, x, post, at, pending=None) -> list:
    """Layer ``i``'s record outputs after its mix gave ``h``, ``x`` and
    ``post``: those, the key row and query rows, and with an indexer its
    low-rank query row, values and gates."""
    attn = layer.self_attn
    qr, q_flat, compressed = attn.project(x)
    if not attn.rows_ok(q_flat, compressed, at):
        raise _Leave(i, h, pending)
    kv, q_rows = attn.rows(q_flat, compressed, at)
    out = [x, h, post, kv, q_rows]
    if attn.indexer is not None:
        out += [qr, *attn.indexer.store(x)]
    return out


def _refused(kq, segs: dict, name, rec) -> bool:
    """Whether kq refused ``rec`` at its first replay; its segment is
    built plain from then on. A record not replayed yet is not known."""
    state = kq.fused_direct_info(rec[0]).get("state")
    if state == "replay":
        _CHECKED.add(rec[0])
    elif state == "refused":
        kq.fuse_release(rec[0])
        _HELD[0] -= 1
        segs[name] = "built"
        return True
    return False


def _segment(segs: dict, name, ins: list, build, epoch: int) -> list:
    """The outputs of segment ``name`` on ``ins``: its record's replay,
    else ``build(*ins)``, recorded where the layout has no record of it
    yet. Built alone once an invalidate came since the call began
    (``epoch``)."""
    if epoch != _EPOCH[0]:
        STATS["built"] += 1
        return build(*ins)
    rec = segs.get(name)
    if isinstance(rec, tuple):
        if rec[0] not in _CHECKED and DIRECT_ONLY[0]:
            import mlx_kquant as kq

            if _refused(kq, segs, name, rec):
                STATS["built"] += 1
                return build(*ins)
        STATS["replayed"] += 1
        return replay_graph(rec, ins)
    outs = build(*ins)
    if rec is None:
        made = None
        if _HELD[0] < _max_handles():
            made = record_graph(ins, outs, DIRECT_ONLY[0], LEVEL)
        if made is None:
            segs[name] = "built"
        else:
            segs[name] = made
            _HELD[0] += 1
            STATS["recorded"] += 1
            return outs
    STATS["built"] += 1
    return outs


def run(model, h, cache, rows, live):
    """The trunk's output (``HyV4FlashModel.run_layers``) for a call on
    the streams ``h`` through records, or None where the plain walk must
    run; nothing is built then. While records are blocked the model's
    own go here, on the thread that runs it."""
    if _BLOCKED[0]:
        recs = vars(model).pop("_hy4_records", None)
        if recs is not None:
            _release(recs[1])
        return None
    if (h.shape[0] != 1 or not MIN_ROWS <= h.shape[1] <= MAX_ROWS
            or model.training or not rows_on(h.shape[1])):
        return None
    from gmlx.models.hy_v4_flash import model as hm

    kv0, _ = hm.split_cache(cache[0])
    if kv0 is None:
        return None
    table, dicts = _table(model)
    # Route and expert controls sit on the MoE gate or block: a record
    # would freeze the call they hook.
    if controls_on(dicts):
        return None
    layers = model.layers
    key = (h.shape[1], h.dtype)
    segs = table.get(key)
    if segs is None:
        table[key] = "plain" if any(map(has_lora, layers)) else False
        STATS["plain"] += 1
        return None
    if segs == "plain":
        STATS["plain"] += 1
        return None
    if segs is False:
        segs = table[key] = {}
    start = kv0.offset
    at = mx.array([start + j for j in range(h.shape[1])], dtype=mx.int32)
    try:
        return _walk(model, hm, segs, cache, at, h, rows, live, _EPOCH[0])
    except _Leave as leave:
        import mlx_kquant as kq

        _release_segs(kq, segs)
        table[key] = "plain"
        return model.run_layers(leave.h, cache, None, rows, live,
                                start=leave.start, pending=leave.pending,
                                entered=leave.pending is None)


def _walk(model, hm, segs, cache, at, h, rows, live, epoch):
    layers = model.layers
    hook = hm._VERIFY_LAYER_HOOK
    tap = model.layer_tap
    carry = None
    for i, layer in enumerate(layers):
        prev = layers[i - 1] if i else None
        engram = layer.engram is not None and live is not None
        if carry is None or engram:
            if carry is not None:
                h = _segment(segs, ("close", i - 1), list(carry),
                             lambda *c, p=prev: [p.close(_tail(p, *c))],
                             epoch)[0]
            if hook is not None:
                h = hook(i, h)
            if engram:
                h = layer.engram(h, rows[layer.engram_slot], live)

            def front(h, at, layer=layer, i=i):
                x, post = layer.attn_hc.pre_norm(h, layer.input_layernorm)
                return _front(layer, i, h, x, post, at)

            outs = _segment(segs, ("front", i), [h, at], front, epoch)
        else:
            def boundary(*c, layer=layer, prev=prev, i=i):
                pending = _tail(prev, *c[:4])
                h, x, post = layer.attn_hc.expand_pre_norm(
                    *pending, layer.input_layernorm)
                return _front(layer, i, h, x, post, c[4], pending)

            outs = _segment(segs, ("boundary", i), [*carry, at], boundary,
                            epoch)
            if hook is not None:
                # The layers so far, up to this one's rows.
                outs = outs[:3] + [hook(i, outs[3])] + outs[4:]
        x, mid, post, kv, q_rows = outs[:5]
        qr, stored = (outs[5], tuple(outs[6:8])) if len(outs) > 5 else (
            None, None)
        raw = layer.self_attn.middle(x, cache[i], qr, kv, q_rows, stored)
        if tap is not None:
            tap(i, cache[i], layer.self_attn)
        carry = (raw, x, mid, post)
    last = layers[-1]
    return _segment(
        segs, ("close", len(layers) - 1), list(carry),
        lambda *c: [last.close_head(_tail(last, *c), model.hc_head,
                                    model.norm)], epoch)[0]


def stats(model) -> dict:
    """Counts of the records under ``model`` and what direct replay made
    of them: states, the reasons kq refused a record, replays, the calls
    that ran primitive by primitive (``plain_runs``: a refusal, or inputs
    laid out unlike the recording's), the replays that took a barrier
    ahead (``opened``), and bytes: what the records hold themselves
    (``kept_bytes``), the most one needs of the scratch pool its thread
    shares (``scratch_max_bytes``), and kq's pools of the process
    (``pool_bytes``, the scratch in them; counted once)."""
    import mlx_kquant as kq

    out = {"records": 0, "states": {}, "refused": {}, "replays": 0,
           "plain_runs": 0, "opened": 0, "kept_bytes": 0,
           "scratch_max_bytes": 0, "pool_bytes": 0, **STATS}
    recs = vars(model).get("_hy4_records")
    for segs in (recs[1].values() if recs is not None else ()):
        if not isinstance(segs, dict):
            continue
        for rec in segs.values():
            if not isinstance(rec, tuple):
                continue
            out["records"] += 1
            info = kq.fused_direct_info(rec[0])
            st = info.get("state", "")
            out["states"][st] = out["states"].get(st, 0) + 1
            for k in ("replays", "plain_runs", "opened", "kept_bytes"):
                out[k] += int(info.get(k) or 0)
            out["scratch_max_bytes"] = max(
                out["scratch_max_bytes"], int(info.get("scratch_bytes") or 0))
            out["pool_bytes"] = int(info.get("pool_bytes") or 0)
            if st == "refused":
                why = (info.get("reason", ""),
                       tuple(info.get("primitives", ()) or ()))
                out["refused"][why] = out["refused"].get(why, 0) + 1
    return out
