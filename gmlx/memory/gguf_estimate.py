"""Estimate the memory needed to serve a GGUF model at a given context length.

Only the GGUF header, key/value metadata, and tensor-info table are parsed.
Tensor payload bytes are never read, so estimates work even on metadata-only
files and never load weights into memory.

Run as:
    python -m gmlx.memory.gguf_estimate model.gguf --ctx 8192 \
        [--kv-bits 16] [--total-mem-gb 64]
"""

from __future__ import annotations

import argparse
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Dict, Optional, Tuple

GGUF_MAGIC = b"GGUF"
_SUPPORTED_GGUF_VERSIONS = (2, 3)

# GGUF metadata value types (all little-endian on disk).
_VALUE_UINT8 = 0
_VALUE_INT8 = 1
_VALUE_UINT16 = 2
_VALUE_INT16 = 3
_VALUE_UINT32 = 4
_VALUE_INT32 = 5
_VALUE_FLOAT32 = 6
_VALUE_BOOL = 7
_VALUE_STRING = 8
_VALUE_ARRAY = 9
_VALUE_UINT64 = 10
_VALUE_INT64 = 11
_VALUE_FLOAT64 = 12

_SCALAR_FORMATS = {
    _VALUE_UINT8: "<B",
    _VALUE_INT8: "<b",
    _VALUE_UINT16: "<H",
    _VALUE_INT16: "<h",
    _VALUE_UINT32: "<I",
    _VALUE_INT32: "<i",
    _VALUE_FLOAT32: "<f",
    _VALUE_BOOL: "<B",
    _VALUE_UINT64: "<Q",
    _VALUE_INT64: "<q",
    _VALUE_FLOAT64: "<d",
}

# GGML tensor type id -> (type name, elements per block, bytes per block).
# A tensor of n elements occupies ceil(n / block_size) blocks of block_bytes
# each on disk, following the block layouts defined in ggml.
_GGML_TYPE_INFO = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 22),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 256, 130),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("IQ1_M", 256, 56),
    25: ("BF16", 1, 2),
}

# Bounds that keep reads small even on malformed files.
_MAX_STRING_BYTES = 1 << 20
_MAX_ARRAY_ITEMS = 1 << 20
_MAX_METADATA_PAIRS = 1 << 20
_MAX_TENSOR_COUNT = 1 << 20
_MAX_TENSOR_DIMS = 16


@dataclass(frozen=True)
class GgufTensorInfo:
    """One tensor-info table entry with its exact on-disk byte size."""

    name: str
    dims: Tuple[int, ...]
    type_id: int
    type_name: str
    n_elements: int
    weight_bytes: int


@dataclass(frozen=True)
class GgufMemoryEstimate:
    """Memory estimate for one GGUF file at one context length."""

    path: str
    gguf_version: int
    tensor_count: int
    context_length: int
    kv_bits: int
    weight_bytes: int
    weight_bytes_by_type: Dict[str, int]
    kv_cache_bytes: Optional[int]
    kv_cache_unavailable_reason: Optional[str]
    arch_keys: Dict[str, int]

    @property
    def total_bytes(self) -> Optional[int]:
        if self.kv_cache_bytes is None:
            return None
        return self.weight_bytes + self.kv_cache_bytes


class _Reader:
    """Bounded little-endian reads over a binary stream."""

    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream

    def bytes(self, count: int) -> bytes:
        data = self._stream.read(count)
        if len(data) != count:
            raise ValueError("unexpected end of GGUF file")
        return data

    def scalar(self, fmt: str):
        return struct.unpack(fmt, self.bytes(struct.calcsize(fmt)))[0]

    def u32(self) -> int:
        return self.scalar("<I")

    def u64(self) -> int:
        return self.scalar("<Q")

    def string(self) -> str:
        length = self.u64()
        if length > _MAX_STRING_BYTES:
            raise ValueError(f"GGUF string too long: {length} bytes")
        return self.bytes(length).decode("utf-8")


def _read_value(reader: _Reader, value_type: int):
    fmt = _SCALAR_FORMATS.get(value_type)
    if fmt is not None:
        value = reader.scalar(fmt)
        return bool(value) if value_type == _VALUE_BOOL else value
    if value_type == _VALUE_STRING:
        return reader.string()
    if value_type == _VALUE_ARRAY:
        item_type = reader.u32()
        count = reader.u64()
        if count > _MAX_ARRAY_ITEMS:
            raise ValueError(f"GGUF metadata array too long: {count} items")
        item_fmt = _SCALAR_FORMATS.get(item_type)
        if item_fmt is not None:
            raw = reader.bytes(struct.calcsize(item_fmt) * count)
            return list(struct.unpack(f"<{count}{item_fmt[1:]}", raw))
        return [_read_value(reader, item_type) for _ in range(count)]
    raise ValueError(f"unsupported GGUF metadata value type: {value_type}")


def _tensor_info(name: str, dims: Tuple[int, ...], type_id: int) -> GgufTensorInfo:
    info = _GGML_TYPE_INFO.get(type_id)
    if info is None:
        raise ValueError(
            f"unsupported GGUF tensor type id {type_id} for tensor {name!r}"
        )
    type_name, block_size, block_bytes = info
    n_elements = 1
    for dim in dims:
        n_elements *= dim
    blocks = (n_elements + block_size - 1) // block_size
    return GgufTensorInfo(
        name=name,
        dims=dims,
        type_id=type_id,
        type_name=type_name,
        n_elements=n_elements,
        weight_bytes=blocks * block_bytes,
    )


def _parse_gguf(path: Path):
    """Parse header, KV metadata, and tensor-info table. No payload reads."""
    with open(path, "rb") as stream:
        reader = _Reader(stream)
        magic = reader.bytes(4)
        if magic != GGUF_MAGIC:
            raise ValueError("not a GGUF file: missing GGUF magic bytes")
        version = reader.u32()
        if version not in _SUPPORTED_GGUF_VERSIONS:
            raise ValueError(f"unsupported GGUF version: {version}")
        tensor_count = reader.u64()
        metadata_count = reader.u64()
        if tensor_count > _MAX_TENSOR_COUNT:
            raise ValueError(f"GGUF tensor count too large: {tensor_count}")
        if metadata_count > _MAX_METADATA_PAIRS:
            raise ValueError(f"GGUF metadata count too large: {metadata_count}")
        metadata: Dict[str, object] = {}
        for _ in range(metadata_count):
            key = reader.string()
            value_type = reader.u32()
            metadata[key] = _read_value(reader, value_type)
        tensors = []
        for _ in range(tensor_count):
            name = reader.string()
            n_dims = reader.u32()
            if n_dims > _MAX_TENSOR_DIMS:
                raise ValueError(f"tensor {name!r} has too many dimensions: {n_dims}")
            dims = tuple(reader.u64() for _ in range(n_dims))
            type_id = reader.u32()
            reader.u64()  # data-section offset; sizes come from the type table
            tensors.append(_tensor_info(name, dims, type_id))
    return version, metadata, tensors


def _arch_int(metadata: Dict[str, object], key: str) -> Optional[int]:
    value = metadata.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _kv_cache_estimate(metadata, context_length, kv_bits):
    """Return (kv_cache_bytes, unavailable_reason, arch_keys)."""
    arch = metadata.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        return None, "missing 'general.architecture' metadata", {}

    def aint(suffix: str) -> Optional[int]:
        return _arch_int(metadata, f"{arch}.{suffix}")

    keys: Dict[str, int] = {}
    n_layer = aint("block_count")
    if n_layer is None:
        return None, f"missing '{arch}.block_count' metadata", keys
    keys["n_layer"] = n_layer

    n_head_kv = aint("attention.head_count_kv")
    if n_head_kv is None:
        n_head_kv = aint("attention.head_count")
    if n_head_kv is None:
        return None, f"missing '{arch}.attention.head_count_kv' metadata", keys
    keys["n_head_kv"] = n_head_kv

    head_dim = aint("attention.key_length")
    if head_dim is None:
        n_embd = aint("embedding_length")
        n_head = aint("attention.head_count")
        if n_embd is not None and n_head:
            keys["n_embd"] = n_embd
            keys["n_head"] = n_head
            head_dim = n_embd // n_head
    if head_dim is None:
        return None, (
            f"missing '{arch}.attention.key_length' metadata and head_dim cannot "
            f"be derived from '{arch}.embedding_length' / "
            f"'{arch}.attention.head_count'"
        ), keys
    keys["head_dim"] = head_dim

    # K and V tensors: 2 * layers * kv heads * head_dim * ctx * bits/8.
    total_bits = 2 * n_layer * n_head_kv * head_dim * context_length * kv_bits
    return total_bits // 8, None, keys


def estimate_gguf_memory(
    path, context_length: int, kv_bits: int = 16
) -> GgufMemoryEstimate:
    """Estimate weight and KV-cache bytes for a GGUF file.

    Weight bytes are exact on-disk sizes derived per tensor from the file's
    tensor-info table. KV-cache bytes are derived from the file's own
    architecture metadata, or None when the file does not describe enough
    to compute one.
    """
    if context_length <= 0:
        raise ValueError(f"context_length must be positive, got {context_length}")
    if kv_bits <= 0:
        raise ValueError(f"kv_bits must be positive, got {kv_bits}")
    file_path = Path(path)
    version, metadata, tensors = _parse_gguf(file_path)

    weight_bytes = 0
    by_type: Dict[str, int] = {}
    for tensor in tensors:
        weight_bytes += tensor.weight_bytes
        by_type[tensor.type_name] = (
            by_type.get(tensor.type_name, 0) + tensor.weight_bytes
        )

    kv_cache_bytes, reason, arch_keys = _kv_cache_estimate(
        metadata, context_length, kv_bits
    )
    return GgufMemoryEstimate(
        path=str(file_path),
        gguf_version=version,
        tensor_count=len(tensors),
        context_length=context_length,
        kv_bits=kv_bits,
        weight_bytes=weight_bytes,
        weight_bytes_by_type=dict(sorted(by_type.items())),
        kv_cache_bytes=kv_cache_bytes,
        kv_cache_unavailable_reason=reason,
        arch_keys=arch_keys,
    )


def _gib(byte_count: int) -> float:
    return byte_count / (1024**3)


def _fmt_budget(value: float) -> str:
    """Format a GiB budget in fixed point, without trailing zeros.

    Uses fixed-point notation so small budgets like 0.00001 print literally
    instead of switching to scientific notation the way "%g" would.
    """
    text = f"{value:.6f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m gmlx.memory.gguf_estimate",
        description=(
            "Estimate GGUF weight and KV-cache memory from file metadata only."
        ),
    )
    parser.add_argument("gguf_file", help="path to a .gguf model file")
    parser.add_argument("--ctx", type=int, required=True, help="context length")
    parser.add_argument(
        "--kv-bits",
        type=int,
        default=16,
        help="bits per KV-cache element (default: 16)",
    )
    parser.add_argument(
        "--total-mem-gb",
        type=float,
        default=None,
        help="total memory in GiB to check the estimate against",
    )
    args = parser.parse_args(argv)

    estimate = estimate_gguf_memory(args.gguf_file, args.ctx, kv_bits=args.kv_bits)
    print(f"File: {estimate.path}")
    print(f"GGUF version: {estimate.gguf_version}")
    print(f"Tensors: {estimate.tensor_count}")
    print(f"Context length: {estimate.context_length}")
    print(
        f"Weights: {estimate.weight_bytes} bytes "
        f"({_gib(estimate.weight_bytes):.3f} GiB)"
    )
    for type_name, byte_count in estimate.weight_bytes_by_type.items():
        print(f"  {type_name}: {byte_count} bytes ({_gib(byte_count):.3f} GiB)")
    if estimate.kv_cache_bytes is None:
        print(f"KV cache: unavailable ({estimate.kv_cache_unavailable_reason})")
    else:
        print(
            f"KV cache ({estimate.kv_bits} bits): {estimate.kv_cache_bytes} bytes "
            f"({_gib(estimate.kv_cache_bytes):.3f} GiB)"
        )

    total = estimate.total_bytes
    if total is None:
        print("Total: unavailable without a KV-cache estimate")
        return 0
    print(f"Total: {total} bytes ({_gib(total):.3f} GiB)")
    if args.total_mem_gb is not None:
        if _gib(total) <= args.total_mem_gb:
            print(f"Verdict: fits in {_fmt_budget(args.total_mem_gb)} GiB")
        else:
            print(
                f"Verdict: does not fit in {_fmt_budget(args.total_mem_gb)} GiB"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
