"""GGUF control vector I/O, validation, and architecture allowlist.

Matches llama.cpp's ``controlvector`` GGUF format (``llama-cvector-generator``
and ``llama_adapter_cvec::apply``):

- ``general.architecture = "controlvector"`` (no ``general.type`` required;
  ``general.type = "controlvector"`` is tolerated on read).
- ``controlvector.model_hint`` names the base architecture (warned on
  mismatch, never hard-failed, because external tools write loose family
  hints).
- ``controlvector.layer_count`` is ``i32`` (``n_layer - 1`` on export).
- Tensors are 1D ``direction.<k>`` in ``F32`` (``F16``/``BF16`` also read),
  where ``k`` is the 0-based decoder block index in ``1 .. n_layer - 1``.
  Block 0 is never steered in this format; ``direction.<n_layer>`` in an
  external file is warned and ignored.
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .gguf_meta import read_int, read_string

_log = logging.getLogger(__name__)

_LOAD_TRIES = 3
_DIR_RE = re.compile(r"^direction\.([0-9]+)$")

CVEC_APPLY_MODES: tuple[str, ...] = ("add", "project", "clamp")
CVEC_MODE_TO_CODE: dict[str, int] = {"add": 0, "project": 1, "clamp": 2}
CVEC_CODE_TO_MODE: dict[int, str] = {0: "add", 1: "project", 2: "clamp"}


def validate_cvec_apply_mode(mode: str | None) -> str:
    """Validate a control-vector application mode: ``add``, ``project``, or
    ``clamp`` (``None`` defaults to ``add``)."""
    if mode is None:
        return "add"
    if not isinstance(mode, str) or mode not in CVEC_APPLY_MODES:
        raise ValueError(
            f"control-vector mode must be one of {', '.join(CVEC_APPLY_MODES)}, "
            f"got {mode!r}"
        )
    return mode

# Canonical GGUF ``general.architecture`` names verified to run their trunk
# blocks through ``layer.__call__`` with standard ``[B, T, D]`` (or Gemma 4
# tuple) residual outputs. Checked directly against ``base_arch`` at both
# pre-load and attach time so loader ``model_type`` rewrites (Mixtral,
# Qwen3-VL, Gemma 4 unified text) never mismatch.
SUPPORTED_CVEC_ARCHES: frozenset[str] = frozenset({
    "llama",
    "mistral3",
    "smollm3",
    "qwen2",
    "qwen2moe",
    "qwen3",
    "qwen3moe",
    "qwen35",
    "qwen35moe",
    "qwen3vl",
    "qwen3vlmoe",
    "qwen3next",
    "phi3",
    "gemma",
    "gemma2",
    "gemma3",
    "gemma4",
    "glm4",
    "glm4moe",
    "deepseek2",
    "gpt-oss",
    "granite",
    "granitehybrid",
    "graniteswitch",
    "muse-glimmer",
    "kimi-k3",
})

# Architectures supported for ``gmlx rl --adapter-type cvec`` (excludes
# inference-only architectures that refuse checkpointed training).
SUPPORTED_CVEC_TRAIN_ARCHES: frozenset[str] = (
    SUPPORTED_CVEC_ARCHES - frozenset({"kimi-k3"})
)

# Known architectures with multi-stream residuals, custom trunk loops, or
# looped blocks, used only to produce more specific refusal messages.
_HYPER_OR_LOOP_REASONS: dict[str, str] = {
    "qwen4exp": "uses multi-stream hyper-connections and inline decode paths",
    "deepseek4": "uses multi-stream hyper-connections",
    "deepseek41": "uses multi-stream hyper-connections and custom step paths",
    "glm5-next": "uses multi-stream hyper-connections",
    "glm5next": "uses multi-stream hyper-connections",
    "hy_v4": "uses multi-stream hyper-connections and custom block bodies",
    "hyv4": "uses multi-stream hyper-connections and custom block bodies",
    "hy_v4_flash": "uses multi-stream hyper-connections and custom block bodies",
    "nemochonk": "uses multi-stream hyper-connections and an inlined trunk loop",
    "gemma3n": "uses AltUp multi-stream residuals",
    "inkling2": "runs looped physical layers multiple times per forward",
    "inkling2_loop": "runs looped physical layers multiple times per forward",
    "sensenova_loop": "runs looped physical layers multiple times per forward",
    "diffusion-gemma": "is a diffusion model, not an autoregressive text decoder",
}


def cvec_arch_refusal(base_arch: str | None, *,
                      training: bool = False) -> str | None:
    """Return a refusal reason if ``base_arch`` (a GGUF ``general.architecture``
    string) is not supported for control vectors, or ``None`` when allowed."""
    if not base_arch:
        return ("control vectors require a known GGUF general.architecture; "
                "got none")
    allow = SUPPORTED_CVEC_TRAIN_ARCHES if training else SUPPORTED_CVEC_ARCHES
    if base_arch in allow:
        return None
    if training and base_arch in SUPPORTED_CVEC_ARCHES:
        return (f"control-vector RL training is not supported on {base_arch!r} "
                "(inference steering is supported, but this architecture does "
                "not support checkpointed RL training)")
    why = _HYPER_OR_LOOP_REASONS.get(base_arch)
    if why:
        return f"control vectors are not supported on {base_arch!r}: it {why}"
    return (f"control vectors are not supported on {base_arch!r}: this "
            "architecture is not on the verified control-vector allowlist")


def is_control_vector_meta(meta: Mapping) -> bool:
    """True when GGUF metadata identifies a control-vector file."""
    return (read_string(meta, "general.architecture") == "controlvector"
            or read_string(meta, "general.type") == "controlvector")


def parse_layer_range(start: int, end: int,
                      n_layer: int | None = None) -> tuple[int, int]:
    """Validate an inclusive 0-based ``direction.<k>`` range ``[start, end]``.

    Valid block indices are ``1 .. n_layer - 1`` (block 0 is never steered in
    llama.cpp's control-vector format).
    """
    if isinstance(start, bool) or isinstance(end, bool):
        raise ValueError("control-vector layer range must be integers")
    s, e = int(start), int(end)
    if s < 1:
        raise ValueError(
            f"control-vector layer range start must be >= 1 (block 0 cannot "
            f"be steered); got {s}"
        )
    if e < s:
        raise ValueError(
            f"control-vector layer range end ({e}) must be >= start ({s})"
        )
    if n_layer is not None:
        if n_layer < 2:
            raise ValueError(
                f"model has {n_layer} layer(s); control vectors require at "
                "least 2 layers (indices 1..n_layer-1)"
            )
        if e >= n_layer:
            raise ValueError(
                f"control-vector layer range end {e} exceeds last steerable "
                f"block {n_layer - 1} for a {n_layer}-layer model"
            )
    return (s, e)


def parse_layer_spec(spec: str, n_layer: int) -> tuple[int, ...]:
    """Parse a comma/range spec such as ``10-24`` or ``4,8-12`` into sorted
    0-based block indices in ``1 .. n_layer - 1``."""
    if n_layer < 2:
        raise ValueError(
            f"model has {n_layer} layer(s); control vectors require at least "
            "2 layers (indices 1..n_layer-1)"
        )
    out: set[int] = set()
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("layer spec cannot be empty; expected e.g. '10-24'")
    for part in parts:
        if "-" in part:
            halves = part.split("-")
            if len(halves) != 2 or not halves[0].isdigit() or not halves[1].isdigit():
                raise ValueError(
                    f"invalid layer range {part!r}; expected 'START-END' with "
                    f"integers in 1..{n_layer - 1}"
                )
            lo, hi = parse_layer_range(int(halves[0]), int(halves[1]), n_layer)
            out.update(range(lo, hi + 1))
        else:
            if not part.isdigit():
                raise ValueError(
                    f"invalid layer index {part!r}; expected an integer in "
                    f"1..{n_layer - 1}"
                )
            idx = int(part)
            parse_layer_range(idx, idx, n_layer)
            out.add(idx)
    return tuple(sorted(out))


@dataclass(frozen=True)
class ControlVector:
    """A loaded control vector ready for runtime steering."""

    path: str
    model_hint: str | None
    n_layer: int
    n_embd: int
    layers: dict[int, mx.array]     # 0-based block index k (1..n_layer-1) -> [n_embd] f32
    sha256: str
    layer_range: tuple[int, int] | None = None
    nbytes: int = 0

    @property
    def active_layers(self) -> tuple[int, ...]:
        """Sorted 0-based steered block indices present after range filtering."""
        return tuple(sorted(self.layers.keys()))


def _file_key(path: str) -> tuple:
    st = os.stat(path)
    return (st.st_ino, st.st_size, st.st_mtime_ns)


def _parse_direction_index(name: str, path: str) -> int:
    m = _DIR_RE.match(name)
    if not m:
        raise ValueError(
            f"control vector {path}: unexpected tensor {name!r}; expected "
            "'direction.<k>' with integer k >= 1"
        )
    idx = int(m.group(1))
    if idx < 1:
        raise ValueError(
            f"control vector {path}: tensor {name!r} targets block 0, which "
            "llama.cpp control vectors cannot steer (indices must be >= 1)"
        )
    return idx


def scan_control_vector_header(
    path: str,
    *,
    base_arch: str | None = None,
    n_layer: int | None = None,
    n_embd: int | None = None,
    layer_range: tuple[int, int] | None = None,
) -> dict:
    """Validate a control-vector GGUF header without loading the base model."""
    from .headerscan import scan_gguf

    ap = os.path.abspath(os.path.expanduser(path))
    scan = scan_gguf(ap)
    kv = scan.kv
    if not is_control_vector_meta(kv):
        arch = read_string(kv, "general.architecture")
        gtype = read_string(kv, "general.type")
        raise ValueError(
            f"control vector {path}: expected general.architecture='controlvector' "
            f"(got architecture={arch!r}, general.type={gtype!r})"
        )
    if base_arch is not None:
        refusal = cvec_arch_refusal(base_arch)
        if refusal is not None:
            raise ValueError(refusal)
    if layer_range is not None:
        layer_range = parse_layer_range(layer_range[0], layer_range[1], n_layer)

    hint = read_string(kv, "controlvector.model_hint")

    found_embd: int | None = None
    active: list[int] = []
    ignored: list[int] = []
    allowed_types = {"F32", "F16", "BF16"}
    for t in scan.tensors:
        idx = _parse_direction_index(t.name, path)
        if t.type_name not in allowed_types:
            raise ValueError(
                f"control vector {path}: tensor {t.name!r} has dtype "
                f"{t.type_name!r}; expected F32, F16, or BF16"
            )
        if len(t.shape) != 1 or t.shape[0] <= 0:
            raise ValueError(
                f"control vector {path}: tensor {t.name!r} has shape "
                f"{tuple(t.shape)}; expected 1D [n_embd]"
            )
        dim = int(t.shape[0])
        if found_embd is None:
            found_embd = dim
        elif dim != found_embd:
            raise ValueError(
                f"control vector {path}: tensor {t.name!r} width {dim} "
                f"differs from earlier width {found_embd}"
            )
        if n_embd is not None and dim != n_embd:
            raise ValueError(
                f"control vector {path}: tensor {t.name!r} has width {dim}, "
                f"expected model hidden size {n_embd}"
            )
        if n_layer is not None:
            if idx > n_layer:
                raise ValueError(
                    f"control vector {path}: tensor {t.name!r} exceeds "
                    f"model layer count {n_layer} (valid indices 1..{n_layer - 1})"
                )
            if idx == n_layer:
                ignored.append(idx)
                continue
        if layer_range is not None and not (layer_range[0] <= idx <= layer_range[1]):
            continue
        active.append(idx)

    if ignored:
        _log.warning(
            "control vector %s: ignoring direction.%d (llama.cpp applies "
            "indices 1..%d on a %d-layer model)",
            path, ignored[0], (n_layer - 1) if n_layer else ignored[0], n_layer or 0,
        )
    if found_embd is None or not active:
        raise ValueError(
            f"control vector {path}: no active direction.<k> tensors remain"
            + (f" within layer range {layer_range[0]}..{layer_range[1]}"
               if layer_range is not None else "")
        )
    if hint and base_arch and hint != base_arch:
        reason = "continuing because hidden size matches" if n_embd is not None else "continuing"
        _log.warning(
            "control vector %s declares model_hint=%r, base model is %r; %s",
            path, hint, base_arch, reason,
        )
    active.sort()
    return {
        "path": ap,
        "model_hint": hint,
        "layer_count": read_int(kv, "controlvector.layer_count"),
        "n_embd": found_embd,
        "layers": active,
        "ignored_layers": sorted(ignored),
    }


def load_control_vector(
    path: str,
    *,
    base_arch: str | None = None,
    n_layer: int | None = None,
    n_embd: int | None = None,
    layer_range: tuple[int, int] | None = None,
) -> ControlVector:
    """Read and validate a llama.cpp-compatible control-vector GGUF file.

    Tensors are copied out of the file as contiguous ``float32`` 1D arrays
    keyed by 0-based block index ``k`` (``1 <= k <= n_layer - 1``).
    """
    from .wire import load_gguf_wire_bytes

    ap = os.path.abspath(os.path.expanduser(path))
    if base_arch is not None:
        refusal = cvec_arch_refusal(base_arch)
        if refusal is not None:
            raise ValueError(refusal)
    if layer_range is not None:
        layer_range = parse_layer_range(layer_range[0], layer_range[1], n_layer)

    for _ in range(_LOAD_TRIES):
        before = _file_key(ap)
        with open(ap, "rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        arrays, _kquant_meta, _arch, meta, _shapes = load_gguf_wire_bytes(
            ap, zero_copy=False, expect_quant=False)
        if _file_key(ap) == before:
            break
    else:
        raise ValueError(f"control vector file {path} changed while it loaded")

    if not is_control_vector_meta(meta):
        arch = read_string(meta, "general.architecture")
        gtype = read_string(meta, "general.type")
        raise ValueError(
            f"control vector {path}: expected general.architecture='controlvector' "
            f"(got architecture={arch!r}, general.type={gtype!r})"
        )

    hint = read_string(meta, "controlvector.model_hint")

    if _kquant_meta:
        bad_name, bad_codec = next(iter(_kquant_meta.items()))
        raise ValueError(
            f"control vector {path}: tensor {bad_name!r} uses quantized codec "
            f"{bad_codec!r}; expected F32, F16, or BF16"
        )

    found_embd: int | None = None
    layers: dict[int, mx.array] = {}
    ignored: list[int] = []
    allowed_dtypes = (mx.float32, mx.float16, mx.bfloat16)
    for name, arr in sorted(arrays.items()):
        idx = _parse_direction_index(name, path)
        if arr.dtype not in allowed_dtypes:
            raise ValueError(
                f"control vector {path}: tensor {name!r} has dtype "
                f"{arr.dtype}; expected float32, float16, or bfloat16"
            )
        if arr.ndim != 1 or int(arr.shape[0]) <= 0:
            raise ValueError(
                f"control vector {path}: tensor {name!r} has shape "
                f"{tuple(arr.shape)}; expected 1D [n_embd]"
            )
        dim = int(arr.shape[0])
        if found_embd is None:
            found_embd = dim
        elif dim != found_embd:
            raise ValueError(
                f"control vector {path}: tensor {name!r} width {dim} "
                f"differs from earlier width {found_embd}"
            )
        if n_embd is not None and dim != n_embd:
            raise ValueError(
                f"control vector {path}: tensor {name!r} has width {dim}, "
                f"expected model hidden size {n_embd}"
            )
        if n_layer is not None:
            if idx > n_layer:
                raise ValueError(
                    f"control vector {path}: tensor {name!r} exceeds "
                    f"model layer count {n_layer} (valid indices 1..{n_layer - 1})"
                )
            if idx == n_layer:
                ignored.append(idx)
                continue
        if layer_range is not None and not (layer_range[0] <= idx <= layer_range[1]):
            continue
        vec = mx.contiguous(arr.astype(mx.float32))
        mx.eval(vec)
        if not bool(mx.all(mx.isfinite(vec)).item()):
            raise ValueError(
                f"control vector {path}: tensor {name!r} contains NaN or Inf"
            )
        layers[idx] = vec

    if ignored:
        _log.warning(
            "control vector %s: ignoring direction.%d (llama.cpp applies "
            "indices 1..%d on a %d-layer model)",
            path, ignored[0], (n_layer - 1) if n_layer else ignored[0], n_layer or 0,
        )
    if found_embd is None or not layers:
        raise ValueError(
            f"control vector {path}: no active direction.<k> tensors remain"
            + (f" within layer range {layer_range[0]}..{layer_range[1]}"
               if layer_range is not None else "")
        )
    if hint and base_arch and hint != base_arch:
        reason = "continuing because hidden size matches" if n_embd is not None else "continuing"
        _log.warning(
            "control vector %s declares model_hint=%r, base model is %r; %s",
            path, hint, base_arch, reason,
        )

    eff_n_layer = int(n_layer) if n_layer is not None else (max(layers) + 1)
    return ControlVector(
        path=ap,
        model_hint=hint,
        n_layer=eff_n_layer,
        n_embd=found_embd,
        layers=layers,
        sha256=digest,
        layer_range=layer_range,
        nbytes=int(before[1]),
    )


def save_control_vector(
    layers: Mapping[int, mx.array | np.ndarray],
    out_path: str,
    *,
    base_arch: str | None = None,
    n_layer: int | None = None,
) -> int:
    """Write a llama.cpp-compatible ``controlvector`` GGUF file atomically.

    ``layers`` maps 0-based block index ``k`` (``1 <= k <= n_layer - 1``) to a
    1D ``[n_embd]`` array, exported as ``direction.<k>`` in float32.
    """
    import gguf

    if not layers:
        raise ValueError("control vector must contain at least one layer")

    ordered: list[tuple[int, np.ndarray]] = []
    found_embd: int | None = None
    for raw_k in sorted(layers.keys()):
        if isinstance(raw_k, bool) or not isinstance(raw_k, (int, np.integer)):
            raise ValueError(
                f"control vector layer key must be an integer, got {raw_k!r}"
            )
        k = int(raw_k)
        if k < 1:
            raise ValueError(
                f"control vector layer index must be >= 1 (block 0 cannot be "
                f"steered); got {k}"
            )
        if n_layer is not None and k >= int(n_layer):
            raise ValueError(
                f"control vector layer index {k} exceeds last steerable block "
                f"{int(n_layer) - 1} for a {int(n_layer)}-layer model"
            )
        val = layers[raw_k]
        if isinstance(val, mx.array):
            mx.eval(val)
            arr = np.asarray(val.astype(mx.float32), dtype=np.float32)
        else:
            arr = np.asarray(val, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] <= 0:
            raise ValueError(
                f"control vector layer {k}: expected 1D [n_embd] array, got "
                f"shape {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(
                f"control vector layer {k}: vector contains NaN or Inf"
            )
        dim = int(arr.shape[0])
        if found_embd is None:
            found_embd = dim
        elif dim != found_embd:
            raise ValueError(
                f"control vector layer {k}: width {dim} differs from {found_embd}"
            )
        ordered.append((k, np.ascontiguousarray(arr, dtype=np.float32)))

    layer_count = (int(n_layer) - 1) if n_layer is not None else ordered[-1][0]
    ap = os.path.abspath(os.path.expanduser(out_path))
    os.makedirs(os.path.dirname(ap), exist_ok=True)
    tmp = os.path.join(
        os.path.dirname(ap), f".{os.path.basename(ap)}.{os.getpid()}.tmp"
    )
    try:
        writer = gguf.GGUFWriter(tmp, "controlvector", use_temp_file=False)
        if base_arch:
            writer.add_string("controlvector.model_hint", str(base_arch))
        writer.add_int32("controlvector.layer_count", int(layer_count))
        for k, arr in ordered:
            writer.add_tensor(f"direction.{k}", arr)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        fd = os.open(tmp, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, ap)
    except BaseException:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return len(ordered)


def inspect_control_vector(path: str) -> dict:
    """Read a control-vector GGUF and return metadata plus per-layer norms."""
    from .headerscan import scan_gguf

    cv = load_control_vector(path)
    scan = scan_gguf(cv.path)
    layer_count = read_int(scan.kv, "controlvector.layer_count")
    stats = []
    for k in sorted(cv.layers):
        v = np.asarray(cv.layers[k], dtype=np.float32)
        norm = float(np.linalg.norm(v))
        stats.append({
            "layer": k,
            "norm": norm if math.isfinite(norm) else 0.0,
            "min": float(v.min()),
            "max": float(v.max()),
        })
    return {
        "path": cv.path,
        "model_hint": cv.model_hint,
        "layer_count": layer_count,
        "n_embd": cv.n_embd,
        "n_tensors": len(stats),
        "nbytes": cv.nbytes,
        "sha256": cv.sha256,
        "layers": stats,
    }


def cvec_load_refusal(base_gguf_path: str, cvec_specs) -> None:
    """Header-only pre-load validation for ``[(path, layer_range), ...]``
    against ``base_gguf_path`` (mirrors ``adapter.adapter_load_refusal``).
    Raises ``ValueError`` if the base arch or any control vector is invalid."""
    specs = tuple(cvec_specs or ())
    if not specs:
        return
    from .headerscan import scan_gguf

    kv = scan_gguf(base_gguf_path, include_tensors=False).kv
    base_arch = read_string(kv, "general.architecture")
    blocks = read_int(kv, f"{base_arch}.block_count") if base_arch else None
    nextn = (read_int(kv, f"{base_arch}.nextn_predict_layers") or 0) if base_arch else 0
    n_layer = (int(blocks) - int(nextn)) if blocks is not None else None
    n_embd = read_int(kv, f"{base_arch}.embedding_length") if base_arch else None
    for item in specs:
        if isinstance(item, str):
            path, lr = item, None
        else:
            path, lr = item
        scan_control_vector_header(
            path,
            base_arch=base_arch,
            n_layer=n_layer,
            n_embd=n_embd,
            layer_range=lr,
        )
