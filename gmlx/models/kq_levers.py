# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""kq's cache of KQ_* lever reads, for the models that record kq graphs,
and the helpers those models share.

Direct replay of a record needs the cache on. Each call that turns it on
also drops the Metal calls every record of the process has learned, so
the models turn it on through ``lever_cache_on``, once a process.

``RecordTable`` holds a layer's records and releases them when it goes.
``record_graph`` and ``replay_graph`` make and run one record;
``module_leaves`` and ``has_lora`` tell a model when its records went
stale or must not be made.
"""

import mlx.core as mx

# Whether a model turned the cache on.
_ON = [False]


def lever_cache_on() -> None:
    """Turn kq's lever cache on, unless a model already did."""
    if not _ON[0]:
        import mlx_kquant as kq

        kq.env_cache(True)
        _ON[0] = True


def gpu_stream_key(*parts) -> tuple:
    """Append the active default GPU stream to a record layout key.

    ``kq.fuse_graph`` pins each tape to the active stream when recorded.
    Keying by stream prevents a tape recorded on one stream from being
    replayed inside a bound session on another stream (such as the
    speculative generation stream).
    """
    return (*parts, repr(mx.default_stream(mx.gpu)))


class RecordTable(dict):
    """A layer's kq records by layout. ``release`` releases the records
    the table holds and empties it. It also runs when the table goes (its
    layer let go, or the table replaced), since a record holds the
    layer's arrays as constants: without it, a dropped model's records
    keep those arrays in kq's table for the life of the process."""

    __slots__ = ("release",)

    def __init__(self, release):
        super().__init__()
        self.release = release

    def __del__(self):
        try:
            self.release(self)
        except Exception:  # noqa: S110 (kq may be gone at exit)
            pass


def record_graph(inputs: list, outputs: list, direct_only: bool = True,
                 level: int = 2, bound: bool = False):
    """(handle, picked inputs, output refs): the graph from ``inputs`` to
    ``outputs`` with the inputs it does not read left out. An output that
    is an input is passed through. None where kq refuses the graph, or
    with ``direct_only`` where kq will not replay it as Metal calls (it
    would run its primitives one by one, slower than the plain call).
    ``level`` is kq's barrier level (``kq.fuse_graph``)."""
    import mlx_kquant as kq

    ins = {id(a): i for i, a in enumerate(inputs)}
    if len(ins) != len(inputs):
        return None
    outs: list = []
    refs = []
    for a in outputs:
        if id(a) in ins:
            refs.append((0, ins[id(a)]))
            continue
        j = next((j for j, o in enumerate(outs) if o is a), len(outs))
        if j == len(outs):
            outs.append(a)
        refs.append((1, j))
    # Direct replay needs the cache of KQ_* reads.
    lever_cache_on()
    try:
        probe = kq.fuse_graph(inputs, outs)
        used = kq.fused_info(probe)[2]
        kq.fuse_release(probe)
        pick = [i for i, u in enumerate(used) if u or i == 0]
        # Barrier groups: fewer barriers than the walk's order, same bits.
        fkw = {"direct": True, "level": level}
        if bound:
            fkw["bound"] = True
        handle = kq.fuse_graph([inputs[i] for i in pick], outs, **fkw)
    except (ValueError, RuntimeError, TypeError):
        return None
    if (direct_only
            and kq.fused_direct_info(handle).get("state") == "refused"):
        kq.fuse_release(handle)
        return None
    return handle, pick, refs


def replay_graph(rec, inputs: list, vb=None) -> list:
    """The outputs of ``record_graph``'s record ``rec`` on ``inputs``."""
    handle, pick, refs = rec
    picked = [inputs[i] for i in pick]
    if vb is not None and vb.live:
        res = vb.call(handle, picked)
    else:
        import mlx_kquant as kq

        res = kq.fused_call(handle, picked)
    return [(inputs if kind == 0 else res)[i] for kind, i in refs]


def module_leaves(node, out: list) -> list:
    """``(container, key, value)`` for every array and module under
    ``node``: what a record froze."""
    import mlx.nn as nn

    items = (node.items() if isinstance(node, dict)
             else enumerate(node) if isinstance(node, (list, tuple)) else ())
    for k, v in items:
        if isinstance(v, mx.array):
            out.append((node, k, v))
        elif isinstance(v, (dict, list, tuple)):
            if isinstance(v, nn.Module):
                out.append((node, k, v))
            module_leaves(v, out)
    return out


def has_lora(module) -> bool:
    """Whether an adapter is installed under ``module``."""
    from gmlx._vendor.mlx_lm.tuner.lora import (
        LoRAEmbedding,
        LoRALinear,
        LoRASwitchLinear,
    )
    from gmlx.load.modules import LoRAKQuantEmbedding, LoRAKQuantLinear

    lora_names = (
        "KQuantLoRASwitchLinear",
        "StackedLoRALinear",
        "StackedLoRASwitchLinear",
        "VeRALinear",
        "TinyLoRALinear",
    )
    for m in module.modules():
        if isinstance(
            m,
            (
                LoRAKQuantLinear,
                LoRAKQuantEmbedding,
                LoRALinear,
                LoRASwitchLinear,
                LoRAEmbedding,
            ),
        ):
            return True
        if type(m).__name__ in lora_names:
            return True
        if getattr(m, "_kq_lora", None) is not None:
            return True
        if getattr(m, "cvec", None) is not None:
            return True
        cvec_st = getattr(m, "__dict__", {}).get("_gmlx_cvec_state")
        if (
            cvec_st is not None
            and cvec_st.enabled
            and cvec_st.mode == "static"
            and bool(cvec_st.layers or cvec_st.proj_ops)
        ):
            return True
    return False
