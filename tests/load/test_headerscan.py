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
    a tiny file or an 8 MiB tail of zeros alike, holding next to nothing:
    the refusal names the bytes that count needs at the least."""
    heads = {   # the header, and the fewest bytes each element of its count takes
        "kv count": (_head(BIG, _s("general.architecture") + struct.pack("<I", 8)
                           + _s("llama")), 13),
        "string length": (_head(1, _s("abc") + struct.pack("<IQ", 8, BIG) + b"xyz"), 1),
        "u8 array count": (_head(1, _array("abc", 0, BIG)), 1),
        "string array count": (_head(1, _array("abc", 8, BIG)), 8),
        "array of arrays count": (_head(1, _array("abc", 9, BIG)), 12),
        "tensor count": (_head(0, n_tensors=BIG), 24),
    }
    head, least = heads[case]
    p = _file(tmp_path / "crafted.gguf", head, 8 * MiB)

    def scan():
        with pytest.raises(ValueError, match=f"needs {least * BIG} bytes, past the end of the file"):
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


def _free(monkeypatch, beyond_reserve: int) -> None:
    """The memory free reads ``beyond_reserve`` bytes past the reserve."""
    monkeypatch.setattr(headerscan, "_free_memory",
                        lambda: headerscan._RESERVE + beyond_reserve, raising=False)


def test_a_header_that_holds_past_the_memory_free_is_refused_naming_both(tmp_path, monkeypatch):
    """A tensor table of 350k nameless entries, each the smallest the file
    can hold, with 8 MiB free past the reserve and the unpriced floor at
    16 MiB, so the file stays small: the scan reads the memory free once
    it holds past 16 MiB and stops at the 24 MiB that leaves, naming
    what it needs and what is free."""
    _free(monkeypatch, 8 * MiB)
    monkeypatch.setattr(headerscan, "_UNPRICED", 16 * MiB)
    p = _file(tmp_path / "crafted.gguf", _head(0, n_tensors=(8 * MiB) // 24), 8 * MiB)
    with pytest.raises(ValueError, match=(
            r"needs at least 24\.\d MiB of memory for its keys, values and tensor entries, "
            r"16\.0 MiB that any scan may hold and 8\.\d MiB past it, and 1032\.0 MiB is free, "
            r"1024\.0 MiB of which stays free")):
        scan_gguf(p)


def _u64_arrays(path, arrays: int, each: int) -> str:
    body = b"".join(_array(f"a{i}", 10, each, struct.pack(f"<{each}Q", *range(each)))
                    for i in range(arrays))
    return _file(path, _head(arrays, body))


@pytest.mark.parametrize("free_mib,reads", [(32, True), (2, False)])
def test_what_a_scan_may_hold_turns_on_its_total_not_on_how_it_grew(tmp_path, monkeypatch,
                                                                   free_mib, reads):
    """The same 1.5 million u64 values, about 78 MiB charged, as one array
    or as 1200 of 1250, read whole past an unpriced floor of 64 MiB: both
    read with 32 MiB free past the reserve, and both are refused with 2."""
    _free(monkeypatch, free_mib * MiB)
    monkeypatch.setattr(headerscan, "_UNPRICED", 64 * MiB)
    shapes = {"one array": (1, 1_500_000), "1200 arrays": (1200, 1250)}
    for name, (arrays, each) in shapes.items():
        p = _u64_arrays(tmp_path / f"{arrays}.gguf", arrays, each)
        if reads:
            got = scan_gguf(p, include_tensors=False, array_limit=1 << 62)
            assert sum(len(v) for v in got.kv.values()) == 1_500_000, name
        else:
            with pytest.raises(ValueError, match="that any scan may hold"):
                scan_gguf(p, include_tensors=False, array_limit=1 << 62)


def test_the_shards_after_the_first_give_their_tensor_tables_only(tmp_path, monkeypatch):
    """A split model whose second shard holds a 200k-string array, as a
    crafted one could, on a Mac whose memory free is short past a 4 MiB
    floor: read whole the array is refused, and the shard scans read the
    first shard whole and the second for its tensor table only, so the
    array is counted, not built."""
    _free(monkeypatch, -512 * MiB)
    monkeypatch.setattr(headerscan, "_UNPRICED", 4 * MiB)
    first = _mint(tmp_path / "m-00001-of-00002.gguf")
    second = _file(tmp_path / "m-00002-of-00002.gguf", _head(1, _array(
        "tokenizer.ggml.tokens", 8, 200_000, _s("a-longer-token") * 200_000)))
    with pytest.raises(ValueError, match="that any scan may hold"):
        scan_gguf(second, array_limit=1 << 62)
    scans = headerscan.scan_shards([first, second], array_limit=1 << 62)
    assert scans[0].kv == scan_gguf(first, array_limit=1 << 62).kv
    assert scans[0].tensors and scans[1].skipped == {"tokenizer.ggml.tokens": 200_000}


def _tensor_table(path, n: int) -> str:
    """A shard of ``n`` tensor entries and no keys, as a crafted later shard
    of a split model could hold: each 4 floats at the data's start."""
    body = b"".join(_s(f"t{i:07d}") + struct.pack("<IQIQ", 1, 4, 0, 0) for i in range(n))
    return _file(path, _head(0, body, n_tensors=n))


@pytest.mark.parametrize("reader", ["shard scans", "image model view"])
def test_the_shards_of_one_model_share_the_floor_any_scan_may_hold(tmp_path, monkeypatch,
                                                                   reader):
    """A split model whose three later shards each hold a tensor table
    charged about 6 MiB, with the floor at 16 MiB and the memory free short
    of the reserve: each shard alone reads unpriced, and the scans of the
    model, whose results are held together, share the floor, so the last
    shard is refused, naming what the four hold."""
    from gmlx.image import catalog

    _free(monkeypatch, -512 * MiB)
    monkeypatch.setattr(headerscan, "_UNPRICED", 16 * MiB)
    each = (6 * MiB) // (headerscan._TENSOR + headerscan._STR + 4 * 8 + headerscan._DIM + 16)
    first = _mint(tmp_path / "m-00001-of-00004.gguf")
    later = [_tensor_table(tmp_path / f"m-0000{k}-of-00004.gguf", each) for k in (2, 3, 4)]
    for p in later:
        assert len(scan_gguf(p, array_limit=0).tensors) == each
    with pytest.raises(ValueError, match=(
            r"m-00004-of-00004\.gguf: the header and the 3 read before it need at least "
            r"16\.\d MiB of memory for their keys, values and tensor entries, 16\.0 MiB that "
            r"any scan may hold and 0\.\d MiB past it, and 512\.0 MiB is free")):
        if reader == "shard scans":
            headerscan.scan_shards([first, *later])
        else:
            catalog._view(first, [first, *later])


def _crafted(case: str, size: int) -> tuple[bytes, dict]:
    """A header of about ``size`` bytes in the shape ``case``, its counts
    true to the bytes it holds, and the scan arguments that read it."""
    key = lambda i: _s(f"k{i:07d}")  # noqa: E731
    if case == "keys of u64 values":
        n = size // 28
        return _head(n, b"".join(key(i) + struct.pack("<IQ", 10, (1 << 40) + i)
                                 for i in range(n))), {}
    if case == "arrays of 2048 empty u8 arrays":
        n = size // (31 + 2048 * 12)
        inner = struct.pack("<IQ", 0, 0) * 2048
        return _head(n, b"".join(_array(f"e{i:06d}", 9, 2048, inner) for i in range(n))), {}
    if case == "arrays of 2048 wide strings":
        one = _s("a" * 20 + "\u0100\U00010000")
        n = size // (31 + 2048 * len(one))
        return _head(n, b"".join(_array(f"s{i:06d}", 8, 2048, one * 2048) for i in range(n))), {}
    if case == "i8 arrays of 2048":
        n = size // (31 + 2048)
        vals = struct.pack("<2048b", *([-100] * 2048))
        return _head(n, b"".join(_array(f"b{i:06d}", 1, 2048, vals) for i in range(n))), {}
    if case == "arrays of 2048 chains to an empty string array":
        # Each element an array of one array of one empty string array.
        chain = struct.pack("<IQ", 9, 1) * 2 + struct.pack("<IQ", 8, 0)
        n = size // (31 + 2048 * len(chain))
        return _head(n, b"".join(_array(f"c{i:06d}", 9, 2048, chain * 2048)
                                 for i in range(n))), {}
    n = size // 52
    return _head(0, b"".join(_s(f"blk.{i:07d}.w") + struct.pack("<I4QIQ", 4, 256, 1, 1, 1, 43,
                                                                  i * 1024)
                             for i in range(n)), n_tensors=n), {"array_limit": 0}


@pytest.mark.parametrize("case", ["keys of u64 values", "arrays of 2048 empty u8 arrays",
                                  "arrays of 2048 wide strings", "i8 arrays of 2048",
                                  "arrays of 2048 chains to an empty string array",
                                  "type-43 tensor entries"])
def test_a_scan_holds_no_more_than_it_charged(tmp_path, monkeypatch, case):
    """What a scan of a 1 MiB crafted header holds at most, traced, stays
    within the most it charged itself, in the shapes that build the most
    objects a byte: the charges are what the memory free is priced
    against."""
    head, kw = _crafted(case, MiB)
    p = _file(tmp_path / "crafted.gguf", head)
    most = {"held": 0}
    real = headerscan._Header.hold

    def hold(self, n):
        real(self, n)
        most["held"] = max(most["held"], self.held)

    monkeypatch.setattr(headerscan._Header, "hold", hold)
    peak = _peak(lambda: scan_gguf(p, **kw))
    assert 0 < peak <= most["held"], (peak, most["held"])


@pytest.mark.parametrize("beyond_reserve", [200 * MiB, -512 * MiB],
                         ids=["free past the reserve", "free short of it"])
def test_a_whole_tokenizer_is_read_with_the_memory_free_ample_or_short(tmp_path, monkeypatch,
                                                                        beyond_reserve):
    """A 262k-token vocabulary with its scores, types and 500k merges, the
    size of a large real one, about 140 MiB charged when read whole, as a
    tokenizer read does: it reads with 200 MiB free past the reserve, and
    with 512 MiB less than the reserve free, as on a Mac a large model
    and other apps fill, since it holds less than the unpriced floor."""
    _free(monkeypatch, beyond_reserve)
    tokens, merges = 262_144, 500_000
    body = b"".join([
        _s("general.architecture") + struct.pack("<I", 8) + _s("llama"),
        _array("tokenizer.ggml.tokens", 8, tokens, b"".join(_s(f"tok{i}") for i in range(tokens))),
        _array("tokenizer.ggml.scores", 6, tokens, bytes(4 * tokens)),
        _array("tokenizer.ggml.token_type", 5, tokens, struct.pack("<i", 1) * tokens),
        _array("tokenizer.ggml.merges", 8, merges,
               b"".join(_s(f"tok{i} tok{i + 1}") for i in range(merges)))])
    p = _file(tmp_path / "vocab.gguf", _head(5, body))
    kv = scan_gguf(p, include_tensors=False, array_limit=1 << 62).kv
    assert (len(kv["tokenizer.ggml.tokens"]), len(kv["tokenizer.ggml.merges"])) == (tokens, merges)
    assert kv["tokenizer.ggml.merges"][-1] == f"tok{merges - 1} tok{merges}"


def test_a_scan_to_a_key_parses_nothing_past_it(tmp_path):
    """A scan that stops at the arch, which a GGUF writes first, reads
    nothing after it: a header cut off just past the arch still gives it,
    where a whole scan of that header fails."""
    import struct

    p = _mint(tmp_path / "m.gguf", big_arrays=True)
    arch = "general.architecture"
    assert scan_gguf(p, kv_until=arch).kv == {arch: "llama"}
    cut = tmp_path / "cut.gguf"
    data = open(p, "rb").read()
    cut.write_bytes(data[:data.index(b"llama") + len(b"llama")])
    got = scan_gguf(str(cut), include_tensors=False, array_limit=0,
                    kv_until=arch)
    assert got.kv == {arch: "llama"} and got.tensors == []
    with pytest.raises((ValueError, struct.error)):
        scan_gguf(str(cut), include_tensors=False, array_limit=0)


def test_a_tensor_entry_with_more_dims_than_the_cap_is_refused(tmp_path):
    """GGML tensors have at most 4 dims; a header that claims thousands of
    huge ones is refused before their product is built, whose time grows
    with the square of their count."""
    def entry(dims: int) -> bytes:
        return (_s("t") + struct.pack("<I", dims) + struct.pack(f"<{dims}Q", *[2] * dims)
                + struct.pack("<IQ", 0, 0))

    ok = scan_gguf(_file(tmp_path / "four.gguf", _head(0, entry(4), n_tensors=1), 64))
    assert ok.tensors[0].shape == (2, 2, 2, 2)
    p = _file(tmp_path / "many.gguf", _head(0, entry(20_000), n_tensors=1))
    with pytest.raises(ValueError, match="claims 20000 dims, more than 8"):
        scan_gguf(p)
