"""headerscan: fast GGUF metadata scan vs gguf-py ground truth.

Parity on every KV type, skip accounting for large arrays, tensor-table
agreement, expected-size / truncation detection, the preflight refusal
for truncated downloads, and the bounds on a header that lies.
"""

import shutil
import struct
import tracemalloc

import numpy as np
import pytest

from gmlx.load import headerscan
from gmlx.load.headerscan import scan_gguf


def _mint(path, *, big_arrays=False, tensors=True):
    from gguf import GGUFWriter

    w = GGUFWriter(str(path), "llama")  # sets general.architecture
    w.add_string("general.name", "scan-fixture")
    w.add_uint32("llama.block_count", 2)
    w.add_uint32("llama.context_length", 4096)
    w.add_float32("llama.rope.freq_base", 10000.0)
    w.add_bool("tokenizer.ggml.add_bos_token", True)
    w.add_array("llama.small_ints", [1, 2, 3])
    w.add_array("llama.small_floats", [0.5, 1.5])
    w.add_array("llama.small_bools", [True, False, True])
    w.add_array("llama.small_strs", ["a", "bb", "ccc"])
    if big_arrays:
        w.add_array("tokenizer.ggml.tokens", [f"tok{i}" for i in range(5000)])
        w.add_array("tokenizer.ggml.token_type", [1] * 5000)
    if tensors:
        w.add_tensor("token_embd.weight", np.zeros((32, 64), dtype=np.float32))
        w.add_tensor("blk.0.attn_q.weight", np.zeros((64, 64), dtype=np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


def test_kv_parity_vs_ggufreader(tmp_path):
    p = _mint(tmp_path / "m.gguf")
    scan = scan_gguf(p, include_tensors=False)

    assert scan.kv["general.architecture"] == "llama"
    assert scan.kv["general.name"] == "scan-fixture"
    assert scan.kv["llama.block_count"] == 2
    assert scan.kv["llama.rope.freq_base"] == pytest.approx(10000.0)
    assert scan.kv["tokenizer.ggml.add_bos_token"] is True
    assert scan.kv["llama.small_ints"] == [1, 2, 3]
    assert scan.kv["llama.small_floats"] == pytest.approx([0.5, 1.5])
    assert scan.kv["llama.small_bools"] == [True, False, True]
    assert scan.kv["llama.small_strs"] == ["a", "bb", "ccc"]
    assert scan.skipped == {}


def test_large_arrays_skipped_not_read(tmp_path):
    p = _mint(tmp_path / "m.gguf", big_arrays=True)
    scan = scan_gguf(p, include_tensors=False)
    assert scan.skipped == {"tokenizer.ggml.tokens": 5000,
                            "tokenizer.ggml.token_type": 5000}
    assert "tokenizer.ggml.tokens" not in scan.kv
    # keys after the skipped arrays must still parse (order-independence)
    assert scan.kv["general.architecture"] == "llama"
    # raising the limit reads them for real
    full = scan_gguf(p, include_tensors=False, array_limit=10_000)
    assert full.kv["tokenizer.ggml.tokens"][4999] == "tok4999"
    assert full.skipped == {}


def test_tensor_table_matches_ggufreader(tmp_path):
    from gguf import GGUFReader

    p = _mint(tmp_path / "m.gguf", big_arrays=True)
    scan = scan_gguf(p)
    r = GGUFReader(p, "r")
    assert len(scan.tensors) == len(r.tensors) == scan.n_tensors
    for mine, ref in zip(scan.tensors, r.tensors):
        assert mine.name == ref.name
        assert mine.type_name == ref.tensor_type.name
        assert mine.nbytes == int(ref.n_bytes)
    assert scan.expected_size == scan.size
    assert not scan.truncated


def test_truncated_file_detected(tmp_path):
    p = _mint(tmp_path / "m.gguf")
    whole = scan_gguf(p)
    cut = tmp_path / "cut.gguf"
    shutil.copy(p, cut)
    with open(cut, "r+b") as f:
        f.truncate(whole.size - 128)
    scan = scan_gguf(str(cut))
    assert scan.truncated
    assert scan.expected_size == whole.expected_size


def test_preflight_refuses_truncated(tmp_path):
    from gmlx.load.preflight import preflight

    p = _mint(tmp_path / "m.gguf")
    with open(p, "r+b") as f:
        f.truncate(scan_gguf(p).size - 128)
    with pytest.raises(ValueError, match="truncated"):
        preflight(p, arch="llama")


def test_bad_magic_raises(tmp_path):
    p = tmp_path / "x.gguf"
    p.write_bytes(b"NOPE" + b"\x00" * 64)
    with pytest.raises(ValueError, match="bad magic"):
        scan_gguf(str(p))



# A header written by hand: counts and lengths that lie.
BIG = 1 << 62
MiB = 1 << 20


def _s(text: str) -> bytes:
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def _head(n_kv: int, body: bytes = b"", n_tensors: int = 0) -> bytes:
    return b"GGUF" + struct.pack("<IQQ", 3, n_tensors, n_kv) + body


def _array(key: str, etype: int, count: int, items: bytes = b"") -> bytes:
    return _s(key) + struct.pack("<IIQ", 9, etype, count) + items


def _file(path, head: bytes, tail: int = 0) -> str:
    """``head`` over ``tail`` zero bytes, sparse."""
    with open(path, "wb") as f:
        f.write(head)
        if tail:
            f.truncate(len(head) + tail)
    return str(path)


def _peak(fn) -> int:
    """The most Python memory ``fn`` held at once, in bytes."""
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    tracemalloc.reset_peak()
    base = tracemalloc.get_traced_memory()[0]
    try:
        fn()
        return tracemalloc.get_traced_memory()[1] - base
    finally:
        if started:
            tracemalloc.stop()


@pytest.mark.parametrize("case", [
    "kv count", "string length", "u8 array count", "string array count",
    "array of arrays count", "tensor count"])
def test_a_count_past_the_end_of_the_file_is_refused_before_any_walk(tmp_path, case):
    """A count or a length of 2^62 is refused as soon as it is read, over
    a tiny file or an 8 MiB tail of zeros alike, holding next to nothing."""
    heads = {
        "kv count": _head(BIG, _s("general.architecture") + struct.pack("<I", 8) + _s("llama")),
        "string length": _head(1, _s("abc") + struct.pack("<IQ", 8, BIG) + b"xyz"),
        "u8 array count": _head(1, _array("abc", 0, BIG)),
        "string array count": _head(1, _array("abc", 8, BIG)),
        "array of arrays count": _head(1, _array("abc", 9, BIG)),
        "tensor count": _head(0, n_tensors=BIG),
    }
    p = _file(tmp_path / "crafted.gguf", heads[case], 8 * MiB)

    def scan():
        with pytest.raises(ValueError, match="past the end of the file"):
            scan_gguf(p)
    assert _peak(scan) < MiB


def test_a_file_cut_inside_its_header_raises_what_the_callers_catch(tmp_path):
    """A download cut inside the key/value block: the error is a
    ValueError, as a bad header is, and a struct.error, as a read past
    the end was."""
    p = _mint(tmp_path / "m.gguf", big_arrays=True)
    with open(p, "r+b") as f:
        f.truncate(4096)
    with pytest.raises(ValueError, match="past the end of the file") as e:
        scan_gguf(p)
    assert isinstance(e.value, struct.error)


def test_arrays_the_limit_skips_are_walked_holding_nothing(tmp_path):
    """200k strings and 100k arrays that the file does hold, both over the
    limit: counted, never listed, and the key after them still reads."""
    body = (_array("strs", 8, 200_000, _s("") * 200_000)
            + _array("arrs", 9, 100_000, struct.pack("<IQ", 0, 0) * 100_000)
            + _s("general.architecture") + struct.pack("<I", 8) + _s("llama"))
    p = _file(tmp_path / "m.gguf", _head(3, body))
    got = {}
    assert _peak(lambda: got.update(scan=scan_gguf(p, include_tensors=False))) < MiB
    assert got["scan"].skipped == {"strs": 200_000, "arrs": 100_000}
    assert got["scan"].kv == {"general.architecture": "llama"}


def test_arrays_nest_up_to_the_cap(tmp_path):
    """An array of arrays reads as lists; arrays nested five deep, past
    the cap of four, are refused, read or skipped."""
    two = _array("two", 9, 2, struct.pack("<IQ", 4, 2) + struct.pack("<2I", 1, 2)
                 + struct.pack("<IQ", 4, 1) + struct.pack("<I", 3))
    assert scan_gguf(_file(tmp_path / "two.gguf", _head(1, two)),
                     include_tensors=False).kv["two"] == [[1, 2], [3]]
    deep = struct.pack("<IQ", 0, 0)
    for _ in range(4):
        deep = struct.pack("<IQ", 9, 1) + deep
    p = _file(tmp_path / "deep.gguf", _head(1, _s("deep") + struct.pack("<I", 9) + deep))
    for limit in (2048, 0):
        with pytest.raises(ValueError, match="nest more than"):
            scan_gguf(p, include_tensors=False, array_limit=limit)


def test_what_a_scan_holds_is_capped_higher_when_it_reads_whole_arrays(tmp_path, monkeypatch):
    """2000 strings of 1000 bytes: over the default cap they are refused;
    a scan that asks for whole arrays, as a tokenizer read does, has the
    higher cap and reads them."""
    monkeypatch.setattr(headerscan, "_MAX_HELD", MiB, raising=False)
    monkeypatch.setattr(headerscan, "_MAX_HELD_LONG", 8 * MiB, raising=False)
    p = _file(tmp_path / "m.gguf", _head(1, _array("strs", 8, 2000, _s("x" * 1000) * 2000)))
    with pytest.raises(ValueError, match="holds more than 1 MiB"):
        scan_gguf(p, include_tensors=False)
    assert len(scan_gguf(p, include_tensors=False, array_limit=1 << 62).kv["strs"]) == 2000
