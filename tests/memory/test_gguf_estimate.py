"""Tests for gmlx.memory.gguf_estimate against synthetic GGUF files.

The GGUF files here are written byte-by-byte with struct and contain only a
header, KV metadata, and a tensor-info table; no tensor payload section is
ever appended, which demonstrates that the estimator never needs one.
"""

import struct

import pytest

from gmlx.memory.gguf_estimate import estimate_gguf_memory, main

F16 = 1
Q4_K = 12
Q6_K = 14
IQ4_XS = 23


def _pack_string(value):
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _kv_uint32(key, value):
    return _pack_string(key) + struct.pack("<I", 4) + struct.pack("<I", value)


def _kv_string(key, value):
    return _pack_string(key) + struct.pack("<I", 8) + _pack_string(value)


def _tensor_entry(name, dims, type_id):
    entry = _pack_string(name) + struct.pack("<I", len(dims))
    for dim in dims:
        entry += struct.pack("<Q", dim)
    # The data-section offset is irrelevant to the estimator.
    return entry + struct.pack("<I", type_id) + struct.pack("<Q", 0)


def build_gguf(metadata, tensors, version=3):
    return (
        b"GGUF"
        + struct.pack("<I", version)
        + struct.pack("<Q", len(tensors))
        + struct.pack("<Q", len(metadata))
        + b"".join(metadata)
        + b"".join(
            _tensor_entry(name, dims, type_id)
            for name, dims, type_id in tensors
        )
    )


def write_gguf(tmp_path, metadata, tensors, version=3):
    path = tmp_path / "model.gguf"
    path.write_bytes(build_gguf(metadata, tensors, version))
    return path


def llama_metadata():
    return [
        _kv_string("general.architecture", "llama"),
        _kv_uint32("llama.block_count", 2),
        _kv_uint32("llama.embedding_length", 512),
        _kv_uint32("llama.attention.head_count", 8),
        _kv_uint32("llama.attention.head_count_kv", 4),
        _kv_uint32("llama.attention.key_length", 64),
    ]


def test_metadata_only_file_without_tensor_payload(tmp_path):
    # 4096 Q4_K elements -> ceil(4096 / 256) * 144 = 2304 bytes, but the file
    # ends right after the tensor-info table (a few hundred bytes of header,
    # metadata, and tensor-info entries): no payload is present or read, and
    # the estimate exceeds the file's own size.
    path = write_gguf(
        tmp_path, llama_metadata(), [("token_embd.weight", (4096,), Q4_K)]
    )
    estimate = estimate_gguf_memory(path, context_length=128)
    assert estimate.weight_bytes == 2304
    assert path.stat().st_size < estimate.weight_bytes
    assert estimate.gguf_version == 3
    assert estimate.tensor_count == 1


def test_weight_bytes_are_exact_per_quant_type(tmp_path):
    tensors = [
        ("blk.0.attn_q.weight", (512,), Q4_K),  # 2 blocks * 144 = 288
        ("blk.0.ffn.weight", (256,), IQ4_XS),  # 1 block * 136 = 136
        ("blk.0.attn_v.weight", (10, 10), F16),  # 100 elements * 2 = 200
        ("blk.1.ffn.weight", (300,), Q6_K),  # ceil(300/256)=2 blocks * 210 = 420
    ]
    path = write_gguf(tmp_path, llama_metadata(), tensors)
    estimate = estimate_gguf_memory(path, context_length=128)
    assert estimate.weight_bytes == 288 + 136 + 200 + 420
    assert estimate.weight_bytes_by_type == {
        "Q4_K": 288,
        "IQ4_XS": 136,
        "F16": 200,
        "Q6_K": 420,
    }


def test_gguf_version_2_is_accepted(tmp_path):
    path = write_gguf(
        tmp_path, llama_metadata(), [("token_embd.weight", (512,), Q4_K)], version=2
    )
    estimate = estimate_gguf_memory(path, context_length=8)
    assert estimate.gguf_version == 2
    assert estimate.weight_bytes == 288


def test_kv_cache_from_architecture_keys(tmp_path):
    path = write_gguf(tmp_path, llama_metadata(), [])
    estimate = estimate_gguf_memory(path, context_length=128, kv_bits=16)
    # 2 (K and V) * 2 layers * 4 kv heads * 64 head_dim * 128 ctx * 16 bits / 8
    assert estimate.kv_cache_bytes == 2 * 2 * 4 * 64 * 128 * 16 // 8
    assert estimate.kv_cache_bytes == 262144
    assert estimate.arch_keys == {"n_layer": 2, "n_head_kv": 4, "head_dim": 64}
    assert estimate.total_bytes == estimate.weight_bytes + estimate.kv_cache_bytes


def test_kv_bits_change_the_kv_cache_estimate(tmp_path):
    path = write_gguf(tmp_path, llama_metadata(), [])
    at_16 = estimate_gguf_memory(path, context_length=128, kv_bits=16)
    at_8 = estimate_gguf_memory(path, context_length=128, kv_bits=8)
    assert at_16.kv_cache_bytes == 262144
    assert at_8.kv_cache_bytes == 131072
    assert at_8.kv_cache_bytes * 2 == at_16.kv_cache_bytes


def test_head_dim_falls_back_to_embedding_over_heads(tmp_path):
    metadata = [
        _kv_string("general.architecture", "llama"),
        _kv_uint32("llama.block_count", 2),
        _kv_uint32("llama.embedding_length", 512),
        _kv_uint32("llama.attention.head_count", 8),
        _kv_uint32("llama.attention.head_count_kv", 4),
    ]
    path = write_gguf(tmp_path, metadata, [])
    estimate = estimate_gguf_memory(path, context_length=128)
    # head_dim = n_embd / n_head = 512 / 8 = 64, same as the explicit key.
    assert estimate.kv_cache_bytes == 262144
    assert estimate.arch_keys == {
        "n_layer": 2,
        "n_head_kv": 4,
        "n_embd": 512,
        "n_head": 8,
        "head_dim": 64,
    }


def test_kv_cache_unavailable_without_architecture_keys(tmp_path):
    path = write_gguf(
        tmp_path, [_kv_string("general.architecture", "llama")], []
    )
    estimate = estimate_gguf_memory(path, context_length=128)
    assert estimate.kv_cache_bytes is None
    assert "block_count" in estimate.kv_cache_unavailable_reason
    assert estimate.total_bytes is None


def test_kv_cache_unavailable_without_architecture_value(tmp_path):
    path = write_gguf(tmp_path, [_kv_string("general.name", "tiny")], [])
    estimate = estimate_gguf_memory(path, context_length=128)
    assert estimate.kv_cache_bytes is None
    assert "general.architecture" in estimate.kv_cache_unavailable_reason


def test_unknown_tensor_type_raises_with_type_id_and_name(tmp_path):
    path = write_gguf(tmp_path, llama_metadata(), [("blk.0.weight", (64,), 99)])
    with pytest.raises(ValueError, match=r"type id 99.*blk\.0\.weight"):
        estimate_gguf_memory(path, context_length=8)


def test_rejects_file_without_gguf_magic(tmp_path):
    path = tmp_path / "bad.gguf"
    path.write_bytes(b"JUNKJUNKJUNKJUNK")
    with pytest.raises(ValueError, match="GGUF magic"):
        estimate_gguf_memory(path, context_length=8)


def test_cli_prints_gib_breakdown_and_fits_verdict(tmp_path, capsys):
    path = write_gguf(tmp_path, llama_metadata(), [("token_embd.weight", (512,), Q4_K)])
    main([str(path), "--ctx", "128", "--total-mem-gb", "1"])
    out = capsys.readouterr().out
    assert "Weights: 288 bytes" in out
    assert "Q4_K: 288 bytes" in out
    assert "KV cache (16 bits): 262144 bytes" in out
    assert "Total: 262432 bytes" in out
    assert "Verdict: fits in 1 GiB" in out


def test_cli_prints_does_not_fit_verdict(tmp_path, capsys):
    path = write_gguf(tmp_path, llama_metadata(), [("token_embd.weight", (512,), Q4_K)])
    # Total is ~0.000244 GiB, so a 0.00001 GiB budget does not fit. The
    # budget must print in fixed point, not as "1e-05".
    main([str(path), "--ctx", "128", "--total-mem-gb", "0.00001"])
    out = capsys.readouterr().out
    assert "Verdict: does not fit in 0.00001 GiB" in out
    assert "1e-05" not in out


def test_cli_kv_bits_flag_changes_reported_cache(tmp_path, capsys):
    path = write_gguf(tmp_path, llama_metadata(), [])
    main([str(path), "--ctx", "128", "--kv-bits", "8"])
    out = capsys.readouterr().out
    assert "KV cache (8 bits): 131072 bytes" in out


def test_invalid_arguments_raise(tmp_path):
    path = write_gguf(tmp_path, llama_metadata(), [])
    with pytest.raises(ValueError, match="context_length"):
        estimate_gguf_memory(path, context_length=0)
    with pytest.raises(ValueError, match="kv_bits"):
        estimate_gguf_memory(path, context_length=8, kv_bits=0)
