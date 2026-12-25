# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Asher Feldman
"""Read-time rewrites that give newer GGUF layouts the names the remap knows.

``normalize`` runs on the tensors ``load_gguf_wire_bytes`` returns, so every
load path (text, VLM, native MTP head) sees the same names.

Shared-input merges. llama.cpp's converter (``_SHARED_INPUT_MERGES``) writes
two matrices that read the same input as one tensor ``[a | b]`` along the
output rows: ``attn_qkv_gate`` is ``attn_qkv`` then ``attn_gate``,
``ssm_beta_alpha`` is ``ssm_beta`` then ``ssm_alpha``, and on qwen4exp
``hc_{attn,ffn}_down_inject`` is ``hc_*_down`` then ``hc_*_inject``. Each
output row is whole in the wire bytes, so a row slice gives the two original
tensors exactly. Older files keep the split names and pass through.

The inject rows of a merged ``hc_*_down_inject`` come out as float32, the
values their wire holds, as Flash-Next's split F32 inject rows load: the
inject scales the residual streams, so a float32 inject is what runs the
streams float32 and the mixer on its two-kernel form.
``GMLX_Q4_HC_INJECT_F32=0`` keeps the wire rows.

Looped layouts. A ``sensenova_loop`` file writes the physical layers before
the loop end under their own block, the layers after it under their visit
index, and the NextN head after the last visit. ``fold_sensenova_loop``
renames those blocks to physical indices with the head right after the
last physical layer, the layout of a plain qwen35 file.
"""

from __future__ import annotations

import functools
import re
import threading
from collections.abc import MutableMapping

import mlx.core as mx

from gmlx.envflags import env_bool

from .gguf_meta import read_int, read_string

_MERGES = (
    # (merged suffix, first part, second part, header key for the second
    #  part's row count; None splits in half)
    ("attn_qkv_gate", "attn_qkv", "attn_gate", "ssm.inner_size"),
    ("ssm_beta_alpha", "ssm_beta", "ssm_alpha", None),
    ("hc_attn_down_inject", "hc_attn_down", "hc_attn_inject",
     "hyper_connection.count"),
    ("hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject",
     "hyper_connection.count"),
)
_MERGE_RE = re.compile(
    r"^blk\.(\d+)\.(" + "|".join(m[0] for m in _MERGES) + r")\.weight$")
_MERGE_PARTS = {m[0]: m[1:] for m in _MERGES}


def _scales_name(weight_name: str) -> str:
    return weight_name[: -len(".weight")] + ".scales"


def _qscale_name(weight_name: str) -> str:
    return weight_name[: -len(".weight")] + ".qscale"


def shared_input_parts(name: str) -> tuple[str, str] | None:
    """The two tensors a merged shared-input tensor ``name`` holds, first
    rows first, or None for any other name."""
    m = _MERGE_RE.match(name)
    if m is None:
        return None
    bid, kind = m.groups()
    first, second, _key = _MERGE_PARTS[kind]
    return f"blk.{bid}.{first}.weight", f"blk.{bid}.{second}.weight"


def shared_input_rows(name: str, total: int, meta: dict,
                      arch: str | None) -> tuple[int, int]:
    """The output rows of the two parts of merged tensor ``name`` with
    ``total`` rows."""
    kind = _MERGE_RE.match(name).group(2)
    first, second, key = _MERGE_PARTS[kind]
    if key is None:
        n_second = total // 2
    else:
        n_second = read_int(meta, f"{arch}.{key}") or 0
    if not (0 < n_second < total) or (key is None and total % 2):
        raise ValueError(
            f"{name}: cannot split {total} rows into {first} and "
            f"{second} ({arch}.{key} = {n_second})")
    return total - n_second, n_second


# The merged k-quant ``attn_qkv_gate`` tensors of this thread's latest load,
# by the id of their first part: (merged, first part, second part). Each part
# is a row view of the merged array, so a qwen4_exp install can run both parts
# as one call on the file's rows with no copy (take_joined_rows). Scoped per
# thread so concurrent follower segment loads never wipe a local build's rows.
class _ThreadLocalDict(MutableMapping):
    def __init__(self) -> None:
        self._tls = threading.local()

    def _cur(self) -> dict:
        d = getattr(self._tls, "data", None)
        if d is None:
            d = {}
            self._tls.data = d
        return d

    def __getitem__(self, key):
        return self._cur()[key]

    def __setitem__(self, key, value) -> None:
        self._cur()[key] = value

    def __delitem__(self, key) -> None:
        del self._cur()[key]

    def __iter__(self):
        return iter(self._cur())

    def __len__(self) -> int:
        return len(self._cur())

    def __eq__(self, other) -> bool:
        if isinstance(other, _ThreadLocalDict):
            return self._cur() == other._cur()
        return self._cur() == other

    def __repr__(self) -> str:
        return repr(self._cur())


_JOINED_ROWS = _ThreadLocalDict()


def take_joined_rows(first: mx.array, second: mx.array) -> mx.array | None:
    """The merged array whose rows ``first`` then ``second`` are, as the
    load cut them, or None. Takes it from the record."""
    e = _JOINED_ROWS.pop(id(first), None)
    if e is None or e[1] is not first or e[2] is not second:
        return None
    return e[0]


def clear_joined_rows() -> None:
    _JOINED_ROWS.clear()


def clear_joined_after(fn):
    """Ensure per-thread ``_JOINED_ROWS`` references are cleared when a loader
    returns or raises so worker threads never pin mmap views after eviction."""
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        finally:
            clear_joined_rows()

    return _wrapped


_JOINED_ARCHS = frozenset({"qwen4exp", "qwen4_exp"})


def _float_inject(name: str) -> bool:
    """Whether merged tensor ``name`` holds hyper-connection inject rows
    that load as float32."""
    return (_MERGE_RE.match(name).group(2).startswith("hc_")
            and env_bool("GMLX_Q4_HC_INJECT_F32", True))


def split_shared_input(arrays: dict, kquant_meta: dict, meta: dict,
                       shapes: dict, arch: str | None) -> int:
    """Split every merged shared-input tensor in place. Returns the count."""
    merged = [n for n in arrays if _MERGE_RE.match(n)]
    record_joined = arch in _JOINED_ARCHS
    if merged:
        _JOINED_ROWS.clear()
    for name in merged:
        a_name, b_name = shared_input_parts(name)
        arr = arrays.pop(name)
        total = arr.shape[-2] if arr.ndim >= 2 else 0
        n_first, n_second = shared_input_rows(name, total, meta, arch)
        arrays[a_name] = arr[..., :n_first, :]
        arrays[b_name] = arr[..., n_first:, :]
        codec = kquant_meta.pop(name, None)
        qscale_key = _qscale_name(name)
        qscale = arrays.pop(qscale_key, None)
        if codec is not None and qscale is None:
            arrays.pop(_scales_name(name), None)
            parts = [a_name, b_name]
            if _float_inject(name):
                import mlx_kquant as kq

                arrays[b_name] = kq.dequantize(
                    arrays[b_name], mx.zeros((1,), dtype=mx.uint8), codec,
                    dtype=mx.float32)
                parts = [a_name]
            for part in parts:
                kquant_meta[part] = codec
                arrays[_scales_name(part)] = mx.zeros((1,), dtype=mx.uint8)
            if record_joined and _MERGE_RE.match(name).group(2) == "attn_qkv_gate":
                _JOINED_ROWS[id(arrays[a_name])] = (
                    arr, arrays[a_name], arrays[b_name])
        elif qscale is not None:
            # Planar INT8 merged weight + .qscale: split both zero-copy.
            a_qs_name, b_qs_name = _qscale_name(a_name), _qscale_name(b_name)
            a_qs = qscale[:n_first]
            b_qs = qscale[n_first:]
            arrays[a_qs_name] = a_qs
            if codec is not None:
                kquant_meta[a_name] = codec
            if _float_inject(name):
                from .planar_int8 import _require_kq_planar_int8

                kq = _require_kq_planar_int8()
                arrays[b_name] = kq.planar_int8_dequantize(
                    arrays[b_name], b_qs, dtype=mx.float32)
            else:
                arrays[b_qs_name] = b_qs
                if codec is not None:
                    kquant_meta[b_name] = codec
            if record_joined and _MERGE_RE.match(name).group(2) == "attn_qkv_gate" and arr.ndim == 2:
                _JOINED_ROWS[id(arrays[a_name])] = (
                    arr, arrays[a_name], arrays[b_name])
                _JOINED_ROWS[id(a_qs)] = (qscale, a_qs, b_qs)
            qs_shape = shapes.pop(qscale_key, None)
            if qs_shape is not None:
                qs_shape = list(qs_shape)
                shapes[a_qs_name] = qs_shape[:-1] + [n_first]
                if not _float_inject(name):
                    shapes[b_qs_name] = qs_shape[:-1] + [n_second]
        elif _float_inject(name) and arrays[b_name].dtype != mx.float32:
            arrays[b_name] = arrays[b_name].astype(mx.float32)
        elif record_joined and _MERGE_RE.match(name).group(2) == "attn_qkv_gate" and arr.ndim == 2:
            _JOINED_ROWS[id(arrays[a_name])] = (
                arr, arrays[a_name], arrays[b_name])
        shape = shapes.pop(name, None)
        if shape is not None:
            shape = list(shape)
            shapes[a_name] = shape[:-1] + [n_first]
            shapes[b_name] = shape[:-1] + [n_second]
    # Skipped layers (for example segment loads via extra_skip) remain only in
    # shapes. Split their merged shape entries too so Hadamard target lookup and
    # config synthesis (gdn_split_layout) see the unmerged tensor names.
    shape_only = [n for n in shapes if _MERGE_RE.match(n)]
    for name in shape_only:
        shape = list(shapes.pop(name))
        a_name, b_name = shared_input_parts(name)
        total = int(shape[-1]) if len(shape) >= 2 else 0
        n_first, n_second = shared_input_rows(name, total, meta, arch)
        shapes[a_name] = shape[:-1] + [n_first]
        shapes[b_name] = shape[:-1] + [n_second]
        qscale_key = _qscale_name(name)
        qs_shape = shapes.pop(qscale_key, None)
        if qs_shape is not None:
            a_qs_name, b_qs_name = _qscale_name(a_name), _qscale_name(b_name)
            qs_shape = list(qs_shape)
            shapes[a_qs_name] = qs_shape[:-1] + [n_first]
            if not _float_inject(name):
                shapes[b_qs_name] = qs_shape[:-1] + [n_second]
    return len(merged) + len(shape_only)


def sensenova_loop_physical(visit: int, start: int, end: int,
                            count: int) -> int:
    """The physical layer that loop visit ``visit`` runs."""
    width = end - start
    if visit < start:
        return visit
    if visit < start + count * width:
        return start + (visit - start) % width
    return visit - (count - 1) * width


def sensenova_loop_plan(meta: dict) -> tuple[int, int, int, int, int]:
    """``(visits, physical, start, end, count)`` from a sensenova_loop
    header, with llama.cpp's refusals."""
    arch = "sensenova_loop"

    def need(key):
        v = read_int(meta, f"{arch}.{key}")
        if v is None:
            raise ValueError(f"sensenova_loop: missing GGUF field {arch}.{key}")
        return v

    blocks = need("block_count")
    nextn = read_int(meta, f"{arch}.nextn_predict_layers") or 0
    start, end, count = need("loop.start"), need("loop.end"), need("loop.count")
    visits = blocks - nextn
    extra = (count - 1) * (end - start)
    if (nextn > 1 or count < 1 or start >= end or end > visits
            or extra > visits - end):
        raise ValueError(
            f"sensenova_loop: invalid loop [{start}, {end}) x {count} for "
            f"{visits} layer visits")
    return visits, visits - extra, start, end, count


_BLK_RE = re.compile(r"^blk\.(\d+)\.")


def sensenova_loop_block(bid: int, start: int, end: int, count: int) -> int:
    """The physical layer that file block ``bid`` holds (the NextN head
    lands right after the trunk). Raises for a block a looped file never
    writes."""
    extra = (count - 1) * (end - start)
    if bid < end:
        return bid
    if bid >= end + extra:
        return bid - extra
    raise ValueError(
        f"sensenova_loop: block {bid} is a repeated loop visit; the "
        f"file should hold each looped layer once")


def fold_sensenova_loop(arrays: dict, kquant_meta: dict, meta: dict,
                        shapes: dict) -> int:
    """Rename visit-indexed blocks to physical ones. Returns the count."""
    _visits, _physical, start, end, count = sensenova_loop_plan(meta)
    moved = 0
    for table in (arrays, kquant_meta, shapes):
        renames = {}
        for name in table:
            m = _BLK_RE.match(name)
            if m is None:
                continue
            bid = int(m.group(1))
            new = sensenova_loop_block(bid, start, end, count)
            if new != bid:
                renames[name] = f"blk.{new}." + name[m.end():]
        for old, new in renames.items():
            table[new] = table.pop(old)
        if table is arrays:
            moved = sum(1 for n in renames if not n.endswith(".scales"))
    return moved


def loaded_tensor_names(shapes: dict, meta: dict,
                        arch: str | None) -> dict[str, tuple]:
    """What the reader loads each tensor of a file as: tensor name ->
    ``((name as loaded, output rows), ...)``, one entry for most tensors
    and two for a merged shared-input tensor. ``shapes`` holds the file's
    shapes in GGUF order (rows second)."""
    loop = None
    if arch == "sensenova_loop" and read_string(meta, "general.type") != "adapter":
        loop = sensenova_loop_plan(meta)[2:]
    out = {}
    for name, ne in shapes.items():
        loaded = name
        m = _BLK_RE.match(name)
        if loop is not None and m is not None:
            loaded = f"blk.{sensenova_loop_block(int(m.group(1)), *loop)}." + name[m.end():]
        rows = int(ne[1]) if len(ne) >= 2 else None
        parts = shared_input_parts(loaded)
        if parts is None or rows is None:
            out[name] = ((loaded, rows),)
        else:
            out[name] = tuple(zip(parts, shared_input_rows(loaded, rows, meta, arch)))
    return out


def strip_ggml_4d_padding(arrays: dict, shapes: dict) -> int:
    """Squeeze fixed 4-D GGML padding when a converter writes every tensor at
    ``n_dims = 4`` with trailing singleton extents (Unsloth NemoChonk,
    Muse Glimmer, and Hy4-flash GGUFs).

    Only invoked by ``normalize`` for architectures with no 1-row linear
    weights and only when every loaded tensor (excluding ``.scales`` and
    ``.biases`` placeholders) has 4 dimensions with at least one leading
    singleton extent in MLX order. ``reshape`` on contiguous arrays preserves
    zero-copy mmap views. Returns the number of reshaped arrays."""
    weights = [n for n in arrays if not n.endswith((".scales", ".biases"))]
    if not weights:
        return 0
    if not all(arrays[n].ndim == 4 for n in weights):
        return 0
    if not any(arrays[n].shape[0] == 1 for n in weights):
        return 0
    changed = 0
    for name in weights:
        arr = arrays[name]
        s = arr.shape
        i = 0
        while i < len(s) - 1 and s[i] == 1:
            i += 1
        if i:
            arrays[name] = arr.reshape(s[i:])
            changed += 1
    # Also trim 4-D padding from shape-only entries (e.g. tensors skipped via
    # extra_skip) so callers reading shapes see consistent unpadded dims.
    for name, sh in list(shapes.items()):
        if sh is not None and len(sh) == 4 and not name.endswith((".scales", ".biases")):
            trimmed = list(sh)
            while len(trimmed) > 1 and trimmed[-1] == 1:
                trimmed.pop()
            if len(trimmed) < len(sh):
                shapes[name] = type(sh)(trimmed) if isinstance(sh, tuple) else trimmed
    return changed


def normalize(arrays: dict, kquant_meta: dict, meta: dict, shapes: dict,
              arch: str | None) -> None:
    """All read-time rewrites for ``arch``, in place. A LoRA adapter keeps
    its own names: its header has no layout to fold by."""
    is_adapter = read_string(meta, "general.type") == "adapter"
    if arch in ("nemochonk", "muse-glimmer", "hy_v4_flash") and not is_adapter:
        strip_ggml_4d_padding(arrays, shapes)
    if arch == "sensenova_loop" and not is_adapter:
        fold_sensenova_loop(arrays, kquant_meta, meta, shapes)
    split_shared_input(arrays, kquant_meta, meta, shapes, arch)
