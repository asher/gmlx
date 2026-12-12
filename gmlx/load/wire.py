"""GGUF wire-byte loading and array remapping.

Reads a GGUF's raw kquant wire bytes (``load_gguf_wire_bytes``) and remaps
GGUF tensor names onto the mlx-lm/mlx-vlm parameter tree: the text path
(``remap_arrays``), MTP extras (``remap_mtp_arrays``), and the gemma4
assistant head (``remap_gemma4_assistant_arrays``).
"""
from __future__ import annotations

import re

import mlx.core as mx
import numpy as np

import mlx_kquant as kq

from . import loadlog
from .gguf_meta import read_int
from .native_fp import _strip_weight
from .planar_int8 import PLANAR_INT8_CODEC
from .preflight import find_split_shards
from .remap import RemapDecision, is_weight_scale, parse_gguf_name
from .transforms import qk_permute_wire, retarget, split_fused_gate_up_kquant


def load_gguf_wire_bytes(
    gguf_path: str,
    zero_copy: bool = True,
    shards: list[str] | None = None,
    expect_quant: bool = True,
    arch: str | None = None,
    extra_skip=(),
) -> tuple[dict[str, mx.array], dict[str, str], str | None, dict, dict]:
    """Load GGUF tensors as raw kquant wire bytes via the C++ ``kq.load_gguf``.

    ``kq.load_gguf`` reads every supported quant codec (K-quant, legacy, IQ)
    as uint8 wire
    bytes with a vestigial ``<prefix>.scales`` placeholder, and F32/F16/BF16/
    I8/I16/I32 tensors with their native dtype. By default (``zero_copy=True``)
    each tensor is a no-copy view over gguflib's mmap; ``zero_copy=False``
    memcpy's every tensor out of the mmap in C++. It also decodes all GGUF KV
    metadata, so no gguf-py GGUFReader is opened in the load path.

    Returns ``(arrays, kquant_meta, arch, meta, tensor_shapes)``:
      - ``arch`` is ``general.architecture`` from the first shard's metadata, or
        None if absent (caller may override).
      - ``meta`` is the decoded GGUF KV dict (key -> int/float/bool/str/list).
      - ``tensor_shapes`` is tensor name -> logical shape (GGUF native order).

    Handles split GGUFs by loading all shards and merging; metadata +
    tensor_shapes come from the first shard. ``shards`` may be passed (e.g. from
    a prior preflight pass) to skip re-discovery, ``arch`` to skip the header
    peek the oversize-table check needs.

    A streamable table past the device buffer ceiling gets no array: no
    MTLBuffer holds it, so the load would fail on the whole file. Nor does
    one whose bytes alone bring an over-budget load under the stream
    budget. The model reads their rows from the GGUF instead
    (``stream.table_pread``), and the loader attaches the sources with
    ``install_deferred_tables``.

    ``extra_skip`` names more tensors that get no array, as for the
    layers of a split model that another node holds. Their shapes and
    codecs are still returned, except on a later shard that holds only
    skipped tensors: that shard is not opened (``_table_only_shapes``),
    so its tensors come back with shapes only.
    """
    if shards is None:
        shards = find_split_shards(gguf_path)
    arch = _arch_of(shards, arch)
    tables = _deferred_table_names(shards, arch, extra_skip)
    skip = sorted(set(tables) | set(extra_skip)) if extra_skip else tables
    arrays: dict[str, mx.array] = {}
    kquant_meta: dict[str, str] = {}
    meta: dict = {}
    tensor_shapes: dict = {}
    for i, shard in enumerate(shards):
        if i and skip:
            held = _table_only_shapes(shard, skip)
            if held is not None:
                tensor_shapes.update(held)
                continue
        try:
            s_arrays, s_codecs, s_meta, s_shapes = _load_shard(
                gguf_path, shard, arch, zero_copy, skip)
        except TypeError as e:
            if not skip:
                raise
            if not tables:
                raise RuntimeError(
                    "loading part of a model's layers needs an mlx-kquant "
                    "with load_gguf(skip=...)") from e
            raise RuntimeError(
                f"this model has a tensor past the device buffer ceiling "
                f"({', '.join(tables)}); reading it needs an "
                f"mlx-kquant with load_gguf(skip=...)") from e
        except RuntimeError as e:
            _raise_if_oversize(shard, skip, e)
            if "unsupported type 44" in str(e):
                raise RuntimeError(
                    f"{e}. Type 44 is STQ1_0 in Hy4 GGUF files; reading it "
                    "needs mlx-kquant 0.5.15 or later") from e
            raise
        if "stq1_0" in s_codecs.values():
            _check_type43(shard, s_codecs, skip)
        arrays.update(s_arrays)
        kquant_meta.update(s_codecs)
        tensor_shapes.update(s_shapes)
        if i == 0:
            meta = s_meta
    if len(shards) > 1:
        loadlog.verbose_print(
            f"[gguf] loaded {len(shards)} shards, {len(arrays)} total tensors"
        )
    for tname, tarr in arrays.items():
        if (tname.endswith(".weight") and tarr.dtype == mx.int8
                and (_strip_weight(tname) + ".qscale") in arrays):
            kquant_meta[tname] = PLANAR_INT8_CODEC
    if expect_quant and not kquant_meta:
        loadlog.warn(
            "WARNING: no quantized tensors found - is this actually a K-quant GGUF?"
        )

    arch = meta.get("general.architecture")
    from .gguf_layout import normalize

    normalize(arrays, kquant_meta, meta, tensor_shapes, arch)
    return arrays, kquant_meta, arch, meta, tensor_shapes


def _table_only_shapes(shard: str, skip) -> dict | None:
    """Wire shapes of a later shard that holds nothing but tables read
    from the file, or None when it holds anything else. Such a shard is
    never opened by mlx-kquant, which may not know the tables' format
    (F8_E4M3 shares GGML type 43 with two formats it does read)."""
    from .headerscan import scan_gguf

    tensors = scan_gguf(shard, array_limit=0).tensors
    names = set(skip)
    if not tensors or any(t.name not in names for t in tensors):
        return None
    return {t.name: list(t.shape) for t in tensors}


def _load_shard(gguf_path: str, shard: str, arch: str | None,
                zero_copy: bool, skip):
    """``kq.load_gguf`` on one shard. The streamable tables the load
    streams for sure, when the caller installs the table stream on the
    model, map outside MLX's tracker
    (``table_stream.untracked_table_names``), so MLX neither counts nor
    wires them. Only a process under the wired cap maps one
    (``capacity.decide_cap``, before its first load); asked to map one in
    any other process, the load raises. An mlx-kquant without
    ``load_gguf(untracked=...)``, or a table it cannot view that way,
    reloads the shard tracked; the install then pins the wired limit as
    for any tracked table."""
    from gmlx.serve.capacity import cap_applies
    from gmlx.stream.table_stream import (note_untracked_load,
                                          untracked_table_names)

    args = (shard, zero_copy, skip) if skip else (shard, zero_copy)
    untracked = (untracked_table_names(gguf_path, shard, arch, skip)
                 if zero_copy else [])
    # A backstop no load reaches today: untracked_table_names names no
    # table outside the cap, and the decision never goes back once made.
    # It stays for a future step that asks for the map by another route.
    if untracked and not cap_applies():
        raise RuntimeError(
            f"{', '.join(untracked)}: a table maps outside MLX's tracker "
            "only in a process under the wired cap, decided before its "
            "first load")
    if untracked:
        try:
            out = kq.load_gguf(*args, untracked=untracked)
        except TypeError:
            loadlog.verbose_print(
                f"[stream] {', '.join(untracked)} loads MLX-tracked: this "
                "mlx-kquant has no load_gguf(untracked=...)")
        except RuntimeError as e:
            if "untracked" not in str(e):
                raise
            loadlog.warn(f"[stream] {', '.join(untracked)} loads "
                         f"MLX-tracked: {e}")
        else:
            note_untracked_load(shard, untracked)
            loadlog.note(
                f"[stream] {', '.join(untracked)} mapped untracked, "
                f"{_table_bytes(out[0], untracked) / 1e9:.1f} GB: MLX "
                "neither counts nor wires it")
            return out
    note_untracked_load(shard, ())
    if not untracked:
        return kq.load_gguf(*args)
    active0 = float(mx.get_active_memory())
    out = kq.load_gguf(*args)
    _credit_tracked_tables(_table_bytes(out[0], untracked), active0)
    return out


def _table_bytes(arrays: dict, names) -> int:
    return sum(arrays[n].nbytes for n in names if n in arrays)


def _credit_tracked_tables(nbytes: int, active0: float) -> None:
    """A serve build that expected its tables untracked
    (``table_stream.tables_load_untracked``) gave them no build credit:
    the tables that fell back to tracked buffers would read as live
    memory until their install credits them. Credit them to the build's
    owner from here."""
    from gmlx.gen.prefill_decay import (add_build_credit,
                                        untracked_weights_owner)
    from gmlx.stream.table_stream import untracked_tables_supported

    if untracked_tables_supported():
        add_build_credit(untracked_weights_owner(), nbytes, active0)


def _arch_of(shards: list[str], arch: str | None) -> str | None:
    """``arch``, or ``general.architecture`` from the first shard."""
    if arch is not None or not shards:
        return arch
    from .headerscan import scan_gguf

    return scan_gguf(shards[0], include_tensors=False,
                     array_limit=0).kv.get("general.architecture")


def _check_type43(shard: str, codecs: dict[str, str], skip) -> None:
    """GGML type id 43 is STQ1_0 or MXFP8, told apart by the bytes a tensor
    spans. An mlx-kquant that predates MXFP8 reads every id-43 tensor as
    STQ1_0; refuse rather than decode an MXFP8 tensor as ternary weights.
    A skipped table is read from the file and decoded in gmlx."""
    from .headerscan import scan_gguf

    skipped = set(skip or ())
    for t in scan_gguf(shard, array_limit=0).tensors:
        if t.name in skipped:
            continue
        if t.type_name == "MXFP8" and codecs.get(t.name) == "stq1_0":
            raise RuntimeError(
                f"{t.name} is an MXFP8 tensor, which this mlx-kquant reads "
                f"as STQ1_0 (both use GGML type 43); upgrade mlx-kquant")


def _raise_if_oversize(shard: str, skip, err: Exception) -> None:
    """Name the tensor behind a failed Metal allocation: one past the
    device buffer ceiling that no file-backed table covers."""
    if "maximum allowed buffer size" not in str(err):
        return
    import os

    from gmlx.stream.table_pread import max_buffer_bytes, oversize_names

    big = [n for n in oversize_names(shard) if n not in set(skip or ())]
    if not big:
        return
    cap = max_buffer_bytes() or 0
    raise RuntimeError(
        f"{os.path.basename(shard)}: {big[0]} is larger than the "
        f"{cap / 2**30:.1f} GiB the GPU holds in one buffer. gmlx reads "
        f"only an arch's lookup tables (engram, PLE) from the file; this "
        f"tensor needs a smaller quant or a machine with more memory") from err


def _deferred_table_names(shards: list[str], arch: str | None,
                          extra_skip=()) -> list[str]:
    """Wire names of the streamable tables the load reads from the file:
    too large for one array, or read there to bring the load under the
    stream budget; and of those it holds as their bytes, which it reads
    itself (``table_pread.load_table_sources``). A load that skips
    ``extra_skip`` prices what it holds."""
    from gmlx.stream.table_pread import load_table_sources

    if arch is None:
        from .headerscan import scan_gguf
        arch = scan_gguf(
            shards[0], include_tensors=False, array_limit=0
        ).kv.get("general.architecture")
    skipped = frozenset(extra_skip)
    holds = (lambda name: name not in skipped) if skipped else None
    return sorted(load_table_sources(shards, arch, holds=holds))


def _split_qscale_gate_up(qs: mx.array) -> tuple[mx.array, mx.array]:
    """Split a fused [..., 2*inter] or [..., 2*inter, G] qscale into gate/up."""
    if qs.ndim == 2:
        half = qs.shape[-1] // 2
        return mx.contiguous(qs[:, :half]), mx.contiguous(qs[:, half:])
    half = qs.shape[-2] // 2
    return mx.contiguous(qs[..., :half, :]), mx.contiguous(qs[..., half:, :])


def _qk_permute_qscale(qs: mx.array, n_heads: int) -> mx.array:
    """Apply the same head-row permutation as qk_permute_wire to a qscale."""
    if qs.ndim == 1:
        return qk_permute_wire(qs[:, None], n_heads).squeeze(-1)
    return qk_permute_wire(qs, n_heads)


# Tensor-name remap + layout transforms


class _RemapDict(dict):
    """Weight sink that refuses silent clobbers: two GGUF tensors remapping to
    the same target name is a table bug, never a legitimate overwrite."""

    def __setitem__(self, key, value):
        if key in self:
            raise ValueError(
                f"tensor remap collision: two source tensors map to {key!r}")
        dict.__setitem__(self, key, value)


def _own(arr: mx.array) -> mx.array:
    """Return an owned copy of ``arr`` decoupled from the source GGUF mapping.

    With zero-copy loading, native (non-quantized) tensors are views over a
    file-backed shared mapping. An in-place elementwise transform on such a view
    can be fused by the array library's buffer-donation optimization into a
    write *through* the mapping, mutating the file on disk. Copying the data out
    to host first breaks that aliasing, so the transform result is computed in a
    private buffer and the source file is never touched. Used only by the small
    arithmetic transforms (RMSNorm-unbake, SSM ``A``), where the cost is
    negligible; bulk quantized tensors stay zero-copy.
    """
    if arr.dtype == mx.bfloat16:
        # numpy has no bf16 buffer format; both transform call sites compute
        # in f32 anyway. astype allocates a fresh buffer, never the mapping.
        arr = arr.astype(mx.float32)
    return mx.array(np.array(arr))


def remap_arrays(
    arrays: dict[str, mx.array],
    kquant_meta: dict[str, str],
    arch: str,
    *,
    no_remap: bool = False,
    target_prefix: str = "",
    fail_on_unknown: bool = False,
    n_head: int | None = None,
    n_head_kv: int | None = None,
    owned_names: set[str] | None = None,
) -> tuple[dict[str, mx.array], dict[str, str], dict[str, int]]:
    """Apply name remap + layout transforms to GGUF arrays.

    Returns ``(hf_weights, hf_kquant_meta, stats)`` where ``hf_kquant_meta``
    maps the post-remap tensor name to its codec string.

    ``n_head`` / ``n_head_kv`` are required when any tensor needs the LLAMA Q/K
    permute applied. When omitted, the qk_permute transform falls back to a
    pass-through with a warning (the resulting model mis-attends).

    ``owned_names``, when given, collects the post-remap names of arithmetic
    transform results (qk_permute, SSM A, gemma norm-unbake): arrays that must
    own their buffers, never alias the source mapping (donation tripwire; see
    ``_verify_zero_copy_views``). Shape-op transforms legitimately alias and
    are not collected.
    """
    hf_weights: dict[str, mx.array] = _RemapDict()
    hf_kquant_meta: dict[str, str] = {}
    stats = {
        "mapped": 0,
        "skipped": 0,
        "split": 0,
        "failed": 0,
        "passthrough": 0,
        "qk_permute_applied": 0,
        "qk_permute_skipped": 0,
        "conv1d_unsqueeze": 0,
        "kda_conv_weight": 0,
        "gemma_norm_minus_one": 0,
    }

    # We process weight tensors; .scales / .qscale sibling tensors get
    # re-emitted alongside their weight under the HF name.
    for name, arr in arrays.items():
        if name.endswith((".scales", ".biases", ".qscale")):
            continue
        codec = kquant_meta.get(name)

        if no_remap:
            hf_name = name
            transform = "passthrough"
        else:
            dec = parse_gguf_name(arch, name)
            if dec.kind == RemapDecision.KIND_SKIP:
                stats["skipped"] += 1
                continue
            if dec.kind == RemapDecision.KIND_FAIL:
                if fail_on_unknown:
                    raise RuntimeError(f"unmapped tensor {name!r}: {dec.reason}")
                loadlog.warn(
                    f"WARNING: skipping unmapped tensor {name!r}: {dec.reason}"
                )
                stats["failed"] += 1
                continue
            hf_name = retarget(dec.hf_name, target_prefix)
            transform = dec.transform

        if transform == "passthrough":
            hf_weights[hf_name] = arr
            if codec == PLANAR_INT8_CODEC:
                hf_weights[_strip_weight(hf_name) + ".qscale"] = arrays[
                    _strip_weight(name) + ".qscale"
                ]
                hf_kquant_meta[hf_name] = codec
            elif codec is not None:
                hf_weights[_strip_weight(hf_name) + ".scales"] = arrays[
                    _strip_weight(name) + ".scales"
                ]
                hf_kquant_meta[hf_name] = codec
            stats["passthrough"] += 1
            stats["mapped"] += 1

        elif transform == "moe_split_gate_up":
            base = hf_name[: -len("gate_up_proj.weight")].rstrip(".")
            gate_name = f"{base}.gate_proj.weight"
            up_name = f"{base}.up_proj.weight"
            gate, up = split_fused_gate_up_kquant(arr)
            hf_weights[gate_name] = gate
            hf_weights[up_name] = up
            if codec == PLANAR_INT8_CODEC:
                gs, us = _split_qscale_gate_up(
                    arrays[_strip_weight(name) + ".qscale"]
                )
                hf_weights[_strip_weight(gate_name) + ".qscale"] = gs
                hf_weights[_strip_weight(up_name) + ".qscale"] = us
                hf_kquant_meta[gate_name] = codec
                hf_kquant_meta[up_name] = codec
            elif codec is not None:
                # Both halves get a vestigial scales entry under their own name.
                hf_weights[_strip_weight(gate_name) + ".scales"] = mx.zeros(
                    (1,), dtype=mx.uint8
                )
                hf_weights[_strip_weight(up_name) + ".scales"] = mx.zeros(
                    (1,), dtype=mx.uint8
                )
                hf_kquant_meta[gate_name] = codec
                hf_kquant_meta[up_name] = codec
            stats["split"] += 1
            stats["mapped"] += 2

        elif transform == "altup_split":
            # gemma-3n stores the AltUp (un)projections as one stacked 3-D
            # tensor; the MLX-native layout (GGUF dims reversed) is
            # (altup_num_inputs-1, out, in). mlx_lm wants a list of separate
            # Linears, so emit `{base}.{i}.weight` per stack slice. These are
            # plain F16 tensors (not kquant), so a pure array slice suffices.
            base = _strip_weight(hf_name)
            for i in range(arr.shape[0]):
                hf_weights[f"{base}.{i}.weight"] = arr[i]
                stats["mapped"] += 1
            stats["split"] += 1

        elif transform == "qk_permute":
            # llama.cpp's convert_hf_to_gguf::LlamaModel.permute reorders Q/K
            # rows so ggml's interleaved-pairs RoPE matches HF's concat-half
            # RoPE. mlx-lm's llama/mistral3 attention uses the HF layout, so we
            # undo the permute when loading from GGUF directly.
            is_k = hf_name.endswith("k_proj.weight")
            n_heads_for = n_head_kv if (is_k and n_head_kv is not None) else n_head
            if n_heads_for is None:
                loadlog.warn(
                    f"WARNING: qk_permute requested for {hf_name!r} but "
                    f"n_head/n_head_kv not provided; loading without "
                    f"permute (attention will be wrong)."
                )
                hf_weights[hf_name] = arr
                stats["qk_permute_skipped"] += 1
            else:
                hf_weights[hf_name] = qk_permute_wire(arr, n_heads_for)
                stats["qk_permute_applied"] += 1
                if owned_names is not None:
                    owned_names.add(hf_name)
            if codec == PLANAR_INT8_CODEC:
                qs = arrays[_strip_weight(name) + ".qscale"]
                if n_heads_for is not None:
                    qs = _qk_permute_qscale(qs, n_heads_for)
                    if owned_names is not None:
                        owned_names.add(_strip_weight(hf_name) + ".qscale")
                hf_weights[_strip_weight(hf_name) + ".qscale"] = qs
                hf_kquant_meta[hf_name] = codec
            elif codec is not None:
                hf_weights[_strip_weight(hf_name) + ".scales"] = arrays[
                    _strip_weight(name) + ".scales"
                ]
                hf_kquant_meta[hf_name] = codec
            stats["mapped"] += 1

        elif transform == "conv1d_unsqueeze":
            # Pure shape op; works on any dtype. Mamba conv weights are
            # F32/BF16 (not kquant), so codec is None here.
            hf_weights[hf_name] = arr[..., None]
            stats["conv1d_unsqueeze"] += 1
            stats["mapped"] += 1

        elif transform == "kda_conv_weight":
            # Kimi-K3 KDA depthwise short conv: GGUF ships (1, d_inner, 1,
            # d_conv) numpy order, or (d_inner, 1, d_conv) when quantization
            # drops the trailing 1. conv_step varies fastest in both, so a
            # pure reshape to (d_inner, d_conv) is exact; mlx Conv1d wants
            # (out_channels=d_inner, kernel=d_conv, in/groups=1).
            hf_weights[hf_name] = arr.reshape(-1, arr.shape[-1])[..., None]
            stats["kda_conv_weight"] += 1
            stats["mapped"] += 1

        elif transform == "ssm_a_to_a_log":
            # GGUF stores SSM_A as -exp(A_log); invert to recover A_log.
            # Squeeze extra leading dim (nemotron_h stores as [1, N]).
            # _own() first: the negate/log would otherwise be donated into the
            # source mapping (see _own docstring).
            out = mx.log(-_own(arr).astype(mx.float32))
            hf_weights[hf_name] = out.reshape(-1) if out.ndim > 1 else out
            stats["mapped"] += 1
            if owned_names is not None:
                owned_names.add(hf_name)

        elif transform == "flatten":
            # Reshape multi-dim tensor to 1D (e.g. nemotron_h ssm_norm stored as
            # [n_groups, group_size], ssm_d stored as [1, N]).
            hf_weights[hf_name] = arr.reshape(-1)
            stats["mapped"] += 1

        elif transform == "moe_split_gate_up_scale":
            # The per-expert scale of a fused gate/up weight that
            # moe_split_gate_up split in two: both halves take it.
            base = hf_name[: -len("gate_up_proj.out_scale")].rstrip(".")
            flat = arr.reshape(-1)
            hf_weights[f"{base}.gate_proj.out_scale"] = flat
            hf_weights[f"{base}.up_proj.out_scale"] = flat
            stats["mapped"] += 2

        elif transform == "gate_1d_unsqueeze":
            # Shared expert gate: GGUF stores 1D [hidden_size], but
            # nn.Linear(hidden_size, 1, bias=False) has weight [1, hidden_size].
            hf_weights[hf_name] = arr.reshape(1, -1) if arr.ndim == 1 else arr
            stats["mapped"] += 1

        elif transform == "gemma_norm_minus_one":
            # llama.cpp bakes +1 into gemma RMSNorm weights at conversion (the
            # GGUF stores hf_weight + 1, used directly by ggml). mlx_lm's
            # gemma/gemma2/gemma3 RMSNorm computes rms_norm(x, 1.0 + weight),
            # i.e. it expects the *raw* HF weight - so undo the bake here.
            # (gemma4_text uses its norm weight directly and is not tagged.)
            # _own() first so the subtract isn't donated back into the source
            # mapping (see _own docstring).
            hf_weights[hf_name] = _own(arr).astype(mx.float32) - 1.0
            stats["gemma_norm_minus_one"] += 1
            stats["mapped"] += 1
            if owned_names is not None:
                owned_names.add(hf_name)

        else:
            raise RuntimeError(f"unknown transform {transform!r} for {name!r}")

    # Hand back a plain dict: the anti-clobber guard applies to remap
    # population only. Later stages (native-fp repack, transforms)
    # legitimately replace entries in place.
    return dict(hf_weights), hf_kquant_meta, stats


def strip_nextn_trunk_overflow(
    hf_weights: dict, hf_kquant_meta: dict, meta, arch: str
) -> int:
    """Drop remapped weights of trailing NextN/MTP block(s) from the trunk tree.

    nemotron_h_moe GGUFs carry the MTP layer as ``blk.{block_count - 1}`` with
    the same tensor names as trunk blocks, so the trunk remap emits
    ``backbone.layers.{N}.*`` entries for a layer index the trunk model does not
    have (llama.cpp likewise excludes nextn layers from the trunk graph; the
    stock nemotron_h ``sanitize`` only strips HF-named ``mtp.*`` keys). The MTP
    drafter loads that block separately. Returns the number of entries dropped.
    """
    if arch != "nemotron_h_moe":
        return 0
    nextn = read_int(meta, f"{arch}.nextn_predict_layers") or 0
    block_count = read_int(meta, f"{arch}.block_count") or 0
    if nextn <= 0 or block_count <= nextn:
        return 0
    trunk = block_count - nextn
    # backbone.*: the NEMOTRON_H_MOE override table; model.*: MTP-block
    # tensors the override table does not claim (post_attention_norm) fall
    # through to the canonical map's model.layers.{N}.* naming.
    pat = re.compile(r"^(?:backbone|model)\.layers\.(\d+)\.")
    dropped = 0
    for name in list(hf_weights):
        m = pat.match(name)
        if m and int(m.group(1)) >= trunk:
            del hf_weights[name]
            hf_kquant_meta.pop(name, None)
            dropped += 1
    return dropped


# MTP / "nextn" drafter remap (native-head: the drafter weights live in the
# GGUF's own MTP block, i.e. block index >= num_hidden_layers)

# The four ``nextn.*`` extras -> the mlx-vlm ``Qwen3_5MTPDraftModel`` param tree.
# The MTP block's *standard* decoder tensors (attn_*, ffn_*, the two block norms)
# reuse the canonical text remap (``parse_gguf_name``) with ``model.layers.{N}.``
# rewritten to the drafter's ``layers.{i}.``. The embed table + LM head are not
# here - the drafter binds the target's at runtime (qwen3.5/3.6 GGUFs carry no
# ``nextn.embed_tokens`` / ``nextn.shared_head_head``).
_MTP_NEXTN_MAP = {
    "eh_proj": "fc.weight",
    "enorm": "pre_fc_norm_embedding.weight",
    "hnorm": "pre_fc_norm_hidden.weight",
    "shared_head_norm": "norm.weight",
}


def remap_mtp_arrays(
    arrays: dict[str, mx.array],
    kquant_meta: dict[str, str],
    arch: str,
    *,
    first_mtp_block: int,
    num_mtp_layers: int = 1,
    n_head: int | None = None,
    n_head_kv: int | None = None,
    nextn_map: dict[str, str] | None = None,
) -> tuple[dict[str, mx.array], dict[str, str], dict[str, int]]:
    """Remap a GGUF's native MTP block(s) onto the drafter's ``mtp.*`` tree.

    ``first_mtp_block`` is the GGUF block index of the first MTP block (equals
    the target's ``num_hidden_layers``); block ``first_mtp_block + i`` maps to the
    drafter's ``layers.{i}``. Returns drafter-relative names (no ``model.``
    prefix); the caller builds the drafter and ``load_weights`` these onto it.

    Self-contained (does not touch the text-path ``remap_arrays``): it reuses
    ``parse_gguf_name`` for the standard decoder tensors' name+transform decision
    and the shared standalone transforms for emit. ``nextn_map`` names the
    drafter targets of the ``nextn.*`` extras (default ``_MTP_NEXTN_MAP``).
    """
    if nextn_map is None:
        nextn_map = _MTP_NEXTN_MAP
    hf_weights: dict[str, mx.array] = _RemapDict()
    hf_kquant_meta: dict[str, str] = {}
    stats = {
        "mapped": 0,
        "skipped": 0,
        "split": 0,
        "passthrough": 0,
        "qk_permute_applied": 0,
        "qk_permute_skipped": 0,
        "conv1d_unsqueeze": 0,
    }

    def _emit(hf_name: str, transform: str, arr, codec, src_name: str) -> None:
        if transform == "passthrough":
            hf_weights[hf_name] = arr
            if codec == PLANAR_INT8_CODEC:
                hf_weights[_strip_weight(hf_name) + ".qscale"] = arrays[
                    _strip_weight(src_name) + ".qscale"
                ]
                hf_kquant_meta[hf_name] = codec
            elif codec is not None:
                hf_weights[_strip_weight(hf_name) + ".scales"] = arrays[
                    _strip_weight(src_name) + ".scales"
                ]
                hf_kquant_meta[hf_name] = codec
            stats["passthrough"] += 1
            stats["mapped"] += 1
        elif transform == "moe_split_gate_up":
            base = hf_name[: -len("gate_up_proj.weight")].rstrip(".")
            gate_name = f"{base}.gate_proj.weight"
            up_name = f"{base}.up_proj.weight"
            gate, up = split_fused_gate_up_kquant(arr)
            hf_weights[gate_name] = gate
            hf_weights[up_name] = up
            if codec == PLANAR_INT8_CODEC:
                gs, us = _split_qscale_gate_up(
                    arrays[_strip_weight(src_name) + ".qscale"]
                )
                hf_weights[_strip_weight(gate_name) + ".qscale"] = gs
                hf_weights[_strip_weight(up_name) + ".qscale"] = us
                hf_kquant_meta[gate_name] = codec
                hf_kquant_meta[up_name] = codec
            elif codec is not None:
                hf_weights[_strip_weight(gate_name) + ".scales"] = mx.zeros(
                    (1,), dtype=mx.uint8
                )
                hf_weights[_strip_weight(up_name) + ".scales"] = mx.zeros(
                    (1,), dtype=mx.uint8
                )
                hf_kquant_meta[gate_name] = codec
                hf_kquant_meta[up_name] = codec
            stats["split"] += 1
            stats["mapped"] += 2
        elif transform == "gate_1d_unsqueeze":
            hf_weights[hf_name] = arr.reshape(1, -1) if arr.ndim == 1 else arr
            stats["mapped"] += 1
        elif transform == "flatten":
            hf_weights[hf_name] = arr.reshape(-1)
            stats["mapped"] += 1
        elif transform == "qk_permute":
            is_k = hf_name.endswith("k_proj.weight")
            nh = n_head_kv if (is_k and n_head_kv is not None) else n_head
            if nh is None:
                loadlog.warn(
                    f"WARNING: qk_permute requested for {hf_name!r} but "
                    f"n_head/n_head_kv not provided; loading without "
                    f"permute (attention will be wrong)."
                )
                hf_weights[hf_name] = arr
                stats["qk_permute_skipped"] += 1
            else:
                hf_weights[hf_name] = qk_permute_wire(arr, nh)
                stats["qk_permute_applied"] += 1
            if codec == PLANAR_INT8_CODEC:
                qs = arrays[_strip_weight(src_name) + ".qscale"]
                if nh is not None:
                    qs = _qk_permute_qscale(qs, nh)
                hf_weights[_strip_weight(hf_name) + ".qscale"] = qs
                hf_kquant_meta[hf_name] = codec
            elif codec is not None:
                hf_weights[_strip_weight(hf_name) + ".scales"] = arrays[
                    _strip_weight(src_name) + ".scales"
                ]
                hf_kquant_meta[hf_name] = codec
            stats["mapped"] += 1
        elif transform == "conv1d_unsqueeze":
            hf_weights[hf_name] = arr[..., None]
            stats["conv1d_unsqueeze"] += 1
            stats["mapped"] += 1
        else:
            raise RuntimeError(
                f"MTP remap: unsupported transform {transform!r} for {src_name!r}"
            )

    mtp_blocks = {first_mtp_block + i: i for i in range(num_mtp_layers)}
    for name, arr in arrays.items():
        if name.endswith((".scales", ".biases", ".qscale")):
            continue
        m = re.match(r"^blk\.(\d+)\.(.+)$", name)
        if not m:
            continue
        blk = int(m.group(1))
        if blk not in mtp_blocks:
            continue
        layer_i = mtp_blocks[blk]
        rest = m.group(2)
        codec = kquant_meta.get(name)
        if rest.startswith("nextn."):
            key = rest[len("nextn.") :]
            if key.endswith(".scale"):
                # A weight scale goes to the projection it scales, on the
                # names llama.cpp scales, as in the layer branch below.
                target = nextn_map.get(key[: -len(".scale")], "")
                if not (target.endswith(".weight") and is_weight_scale(name)):
                    stats["skipped"] += 1
                    continue
                _emit(target[: -len("weight")] + "out_scale", "flatten", arr,
                      None, name)
                continue
            base = key[: -len(".weight")] if key.endswith(".weight") else key
            target = nextn_map.get(base)
            if target is None:
                # e.g. nextn.embed_tokens / shared_head_head - shared from target.
                stats["skipped"] += 1
                continue
            _emit(target, "passthrough", arr, codec, name)
        else:
            dec = parse_gguf_name(arch, name)
            if dec.kind != RemapDecision.KIND_MAP:
                stats["skipped"] += 1
                continue
            marker = f"model.layers.{blk}."
            if marker not in dec.hf_name:
                stats["skipped"] += 1
                continue
            inner = dec.hf_name.split(marker, 1)[1]
            _emit(f"layers.{layer_i}.{inner}", dec.transform, arr, codec, name)
    # Hand back a plain dict: the anti-clobber guard applies to remap
    # population only. Later stages (native-fp repack, transforms)
    # legitimately replace entries in place.
    return dict(hf_weights), hf_kquant_meta, stats


def remap_gemma4_assistant_arrays(arrays: dict, kquant_meta: dict):
    """Remap a gemma4 assistant-drafter GGUF onto the mlx-vlm
    ``Gemma4AssistantDraftModel`` param tree.

    The standard decoder / embed / norm tensors reuse the canonical gemma4 remap
    (``parse_gguf_name`` already emits the exact ``model.*`` names the drafter
    uses, including ``layer_output_scale -> layers.N.layer_scalar`` and
    ``output_norm -> model.norm``); only the two bridge projections need renaming
    and ``rope_freqs`` is dropped (it's computed, not a param). Every gemma4
    tensor maps as a passthrough (no qk-permute), so the emit is direct.
    """
    hf_weights: dict[str, mx.array] = _RemapDict()
    hf_kquant_meta: dict[str, str] = {}
    stats = {"mapped": 0, "skipped": 0}
    for name, arr in arrays.items():
        if name.endswith((".scales", ".biases", ".qscale")):
            continue
        base = name[: -len(".weight")] if name.endswith(".weight") else name
        if base.endswith("pre_proj") or base.endswith("pre_projection"):
            hf = "pre_projection.weight"
        elif base.endswith("post_proj") or base.endswith("post_projection"):
            hf = "post_projection.weight"
        elif base.endswith("centroids"):
            # ordered-embeddings sparse head (E2B/E4B); Q8_0, swapped by kquant.
            hf = "masked_embedding.centroids.weight"
        elif base.endswith("token_ordering"):
            # I32 index vector, no .weight suffix on the param, never quantized.
            hf_weights["masked_embedding.token_ordering"] = arr.astype(mx.int32)
            stats["mapped"] += 1
            continue
        elif base == "rope_freqs":
            stats["skipped"] += 1
            continue
        else:
            dec = parse_gguf_name("gemma4", name)
            if dec.kind != RemapDecision.KIND_MAP:
                stats["skipped"] += 1
                continue
            if dec.transform != "passthrough":
                raise RuntimeError(
                    f"gemma4 assistant remap: unexpected transform "
                    f"{dec.transform!r} for {name!r}"
                )
            hf = dec.hf_name
        codec = kquant_meta.get(name)
        hf_weights[hf] = arr
        if codec == PLANAR_INT8_CODEC:
            hf_weights[_strip_weight(hf) + ".qscale"] = arrays[
                _strip_weight(name) + ".qscale"
            ]
            hf_kquant_meta[hf] = codec
        elif codec is not None:
            hf_weights[_strip_weight(hf) + ".scales"] = arrays[
                _strip_weight(name) + ".scales"
            ]
            hf_kquant_meta[hf] = codec
        stats["mapped"] += 1
    # Hand back a plain dict: the anti-clobber guard applies to remap
    # population only. Later stages (native-fp repack, transforms)
    # legitimately replace entries in place.
    return dict(hf_weights), hf_kquant_meta, stats
