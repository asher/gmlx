#!/usr/bin/env python3
"""The resident wire check (gmlx.stream.budget.check_resident_wire) and
the table-only install's chunked expert wire
(expert_streaming._wire_resident_experts), which commits each chunk once
unwired memory covers the check's keep and the chunk, and no thread waits
on the kernel for free pages. Every memory counter is scripted: the box
from gmlx.memory import ceiling as _mc
from host_box, the vm from the case."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import host_box
import gmlx.stream.budget as budget
import gmlx.stream.expert_streaming as es
import gmlx.stream.table_stream as ts
from gmlx.stream.expert_streaming import install_expert_streaming

GiB = 1 << 30


def _box(box, *, unwired):
    """``box`` with ``unwired`` bytes neither wired nor compressed."""
    mem = box["memory_size"]
    host_box.use(box, {
        "free": int(unwired) // 2, "inactive": 0, "purgeable": 0,
        "speculative": 0, "filebacked": int(unwired) // 4,
        "wired": mem - int(unwired), "compressor": 0})


class _Clock:
    """The guard's clock: a sleep moves it on at once. Every other
    attribute is the time module's."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    def sleep(self, s):
        self.now += s

    def __getattr__(self, name):
        import time

        return getattr(time, name)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("GMLX_OVERCOMMIT", "GMLX_WIRE_CHUNK_GB",
              "GMLX_GOV_KERNEL_FLOOR_GB", "GMLX_DECODE_RAM_FLOOR_GB",
              "GMLX_DECODE_PAGECACHE_GB", "GMLX_DECODE_PROCESS_GB",
              "GMLX_DECODE_RESIDENT_CACHE_GB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(es, "time", _Clock())
    monkeypatch.setattr(ts, "_GUARDED", {})


def _check(w, room=0, **kw):
    return budget.check_resident_wire(int(w), room_bytes=int(room), **kw)


# --- the check on small and large boxes -----------------------------------


@pytest.mark.parametrize("chunk_gb", ["", "200"])
def test_a_wire_one_byte_over_2_gib_takes_the_unwired_leg(monkeypatch,
                                                         chunk_gb):
    # A wire of 2 GiB or less is judged on the budget only, so a small MoE
    # loads on a CI runner. GMLX_WIRE_CHUNK_GB sets the chunk size only.
    monkeypatch.setenv("GMLX_WIRE_CHUNK_GB", chunk_gb)
    box, _ = host_box.runner()
    _box(box, unwired=0.5 * GiB)
    assert _check(2 * GiB).fits
    check = _check(2 * GiB + 1)
    assert check.reason == "unwired" and check.unwired_bytes == GiB // 2


def test_a_big_wire_chunk_still_takes_both_live_legs(monkeypatch):
    # GMLX_WIRE_CHUNK_GB=200 on a 256 GiB Mac: a 150 GB set is judged on
    # unwired memory before its load, and its wire, one 200 GiB chunk, is
    # still guarded.
    monkeypatch.setenv("GMLX_WIRE_CHUNK_GB", "200")
    box, _ = host_box.mac(256)
    _box(box, unwired=120 * GiB)
    assert _check(150e9).reason == "unwired"
    _box(box, unwired=200 * GiB)
    assert _check(150e9).fits
    seen = {}

    def residency(model, arrays, **kw):
        seen.update(kw)
        return True

    monkeypatch.setattr(es, "_install_gpu_residency", residency)
    monkeypatch.setattr(budget, "kv_room_bytes",
                        lambda p, **kw: budget.KvRoom(0, 32768, 1, 0, 0, 0,
                                                      priced=True))
    assert es._wire_resident_experts(object(), "m.gguf", int(150e9),
                                     budget=None, prefill_step=None,
                                     skip_ids=frozenset())
    assert seen["chunk_bytes"] == 200 * GiB
    assert isinstance(seen["guard"], es._ChunkGuard)


def test_a_16gb_box_keeps_its_moe_resident():
    # A 7 GB MoE at a small run room on a mostly idle 16 GB Mac. The arena's
    # 9.5 GiB of fixed floor and overhead would stream it.
    box, _ = host_box.mac(16)
    _box(box, unwired=12 * GiB)
    check = _check(7e9, room=1 * GiB)
    assert check.fits
    assert check.keep_bytes == int(budget.kernel_floor_bytes()) + GiB


def test_the_keep_is_the_kernel_floor_and_the_room():
    # Unwired memory leaves out what the system and other processes hold
    # wired: the arena's host floor and host overhead are out of it already.
    box, _ = host_box.mac(128)
    _box(box, unwired=100 * GiB)
    assert budget.kernel_floor_bytes() == 4e9
    assert _check(50 * GiB, room=8 * GiB).keep_bytes == 4e9 + 8 * GiB


def test_flash_next_stays_in_memory_beside_apps_and_streams_beside_a_model():
    # Flash-Next's resident set and MTP drafter (93.7 GB) at the serve
    # room. Beside 30 GiB of a test run's memory, which is unwired, it
    # stays in memory: 125.1 GB unwired. Beside another model's 40 GiB of
    # wired weights it streams. GMLX_OVERCOMMIT=1 still stops its wire in
    # chunks.
    box, _ = host_box.mac(128)
    room = budget.KvRoom(int(14.4e9), 32768, 1, 0, 0, 0, priced=True)
    _box(box, unwired=125.1e9)
    assert _check(93.7e9, room=room.bytes, budget=int(108.2e9)).fits
    _box(box, unwired=125.1e9 - 40 * GiB)
    check = _check(93.7e9, room=room.bytes, budget=int(108.2e9))
    assert check.reason == "unwired"
    assert check.line(room, None) == (
        f"{budget.STREAM_FREE_NOW}: holding them takes 93.7 GB, against "
        "82.2 GB of memory not wired, less 18.4 GB kept for the kernel "
        "floor and the KV room of 14.4 GB at 32768 tokens (the serve "
        f"context). To keep them in memory, quit another model or close "
        f"other apps. {budget.OVERCOMMIT_LEVER}")


@pytest.mark.parametrize("engaged", [True, False])
def test_a_set_and_its_room_past_the_wired_cap_streams_under_the_cap(
        monkeypatch, engaged):
    # In a process under the wired cap, the resident set and its
    # KV room must fit under the wired cap, where the MLX memory limit
    # sits: past it, every eval waits for the GPU work in flight. Any
    # other process judges the set as before, with no cap leg.
    import gmlx.memory.ceiling as mem_ceiling

    box, _ = host_box.mac(128)
    _box(box, unwired=125.1e9)
    monkeypatch.setattr(mem_ceiling, "_OUTSIDE_WIRED", 0.0)
    monkeypatch.setattr(mem_ceiling, "_CAP", engaged)
    room = budget.KvRoom(int(14.4e9), 32768, 1, 0, 0, 0, priced=True)
    cap = int(mem_ceiling.wired_cap_bytes())
    assert _check(cap - room.bytes, room=room.bytes).fits
    check = _check(cap - room.bytes + 1, room=room.bytes)
    if not engaged:
        assert check.fits and check.cap_bytes is None
        return
    assert check.reason == "cap" and check.cap_bytes == cap
    assert check.line(room, None).startswith(
        f"{budget.STREAM_OVER_BUDGET}: holding them takes ")
    assert f"past the {cap / 1e9:.1f} GB wired cap." in check.line(room, None)


def test_the_budget_leg_judges_every_wire():
    box, vm = host_box.runner()
    host_box.use(box, vm)
    assert _check(1000, budget=999).reason == "budget"


def test_overcommit_admits(monkeypatch):
    box, _ = host_box.mac(128)
    _box(box, unwired=10 * GiB)
    assert not _check(82.5e9).fits
    monkeypatch.setenv("GMLX_OVERCOMMIT", "1")
    assert _check(82.5e9).fits


def test_a_full_store_s_planes_count_in_the_resident_set(monkeypatch):
    """A full expert store's planes stand where its stacks' placeholders
    stood: MLX memory not wired yet, which the unwired count holds, so the
    fit counts them as the wire inserts them."""
    from gmlx.load import expert_store

    monkeypatch.setattr(expert_store, "held",
                        lambda m: (60 * GiB, {1, 2}))
    monkeypatch.setattr(expert_store, "planes",
                        lambda m: [SimpleNamespace(nbytes=59 * GiB)])
    wire, skip = es._resident_set(object(), 100 * GiB, 20 * GiB)
    assert (wire, skip) == (79 * GiB, {1, 2})
    assert _check(wire, budget=70 * GiB).reason == "budget"


def test_the_model_s_cached_pages_count_once():
    # The model's cached pages are in the unwired reading until the wire
    # takes them: an 87 GiB model fully cached in 90 GiB of unwired memory
    # gets no second credit for them.
    box, _ = host_box.mac(128)
    _box(box, unwired=90 * GiB)
    assert _check(87 * GiB).reason == "unwired"


def test_the_room_is_kept():
    box, _ = host_box.mac(128)
    _box(box, unwired=100 * GiB)
    w = 92 * GiB              # fits beside the kernel floor
    assert _check(w).fits
    assert _check(w, room=8 * GiB).reason == "unwired"


def test_bytes_coming_free_read_as_unwired_in_the_check_and_its_settle(
        monkeypatch):
    # Wired bytes let go of and not yet freed, such as a snapshot drop in
    # flight on a segment's thread, read as unwired: in the check, and in
    # each sample of its settle wait, so a reading that rises makes the
    # check again.
    import time

    monkeypatch.setattr(time, "sleep", lambda s: None)
    box, _ = host_box.mac(128)
    _box(box, unwired=40 * GiB)
    assert _check(50 * GiB).reason == "unwired"
    assert _check(50 * GiB, freeing_bytes=20 * GiB).fits
    readings = iter([40 * GiB, 45 * GiB, 50 * GiB])
    monkeypatch.setattr(budget, "unwired_ram_bytes",
                        lambda: next(readings, 50 * GiB))
    check = budget.settled_wire_check(
        lambda: _check(50 * GiB, freeing_bytes=10 * GiB),
        freeing_bytes=10 * GiB)
    assert check.fits and check.unwired_bytes == 60 * GiB


def test_the_troubleshooting_page_is_filed_under_the_lines_a_load_prints():
    # A search for the line a load printed finds its entry.
    page = Path(__file__).parents[2] / "docs" / "troubleshooting.md"
    heads = [h for h in page.read_text().splitlines() if h.startswith("### ")]
    mtp = budget.WireCheck(1, None, 0, None, dropped_bytes=GiB).mtp_off_line()
    for sentence in (budget.STREAM_FREE_NOW, budget.STREAM_OVER_BUDGET,
                     mtp.split(", and the ")[0]):
        assert any(f"`{sentence}`" in h for h in heads), sentence


# --- the live reads -------------------------------------------------------


@pytest.mark.skipif(sys.platform != "darwin", reason="the sysctl counts")
def test_other_apps_memory_counts_as_unwired(monkeypatch):
    # Free pages, and the pageable anonymous and file-backed pages the
    # kernel compresses or drops for a wire. A failed count reads None.
    from gmlx.memory import kernel as mem_kernel

    counts = {"vm.page_free_count": 2_134_102,
              "vm.page_pageable_internal_count": 1_966_080,
              "vm.page_pageable_external_count": 5_045_639}
    monkeypatch.setattr(mem_kernel, "_sysctl_count", counts.get)
    unwired = host_box.real("unwired")
    assert unwired() == sum(counts.values()) * mem_kernel._PAGE
    del counts["vm.page_pageable_internal_count"]
    assert unwired() is None


def _free_tag_storage_bytes() -> int:
    """host_statistics64's free tag-storage pages (vm_stat's "Pages
    tag-storage free"), which no sysctl count holds. 0 on a Mac without
    memory tagging, whose kernel leaves the field unwritten."""
    import ctypes

    from gmlx.memory import kernel as kernel_vm

    class _Rev3(kernel_vm._VMStat64):
        _fields_ = [(name, ctypes.c_uint64) for name in (
            "swapped_count", "total_tag_storage_pages",
            "nontag_pageable_tag_storage_pages",
            "nontag_wired_tag_storage_pages", "free_tag_storage_pages",
            "tag_storing_tag_storage_pages", "total_tagged_pages",
            "resident_tagged_pages", "compressed_tagged_pages",
            "tagged_compressions", "tagged_decompressions",
            "compressed_tag_storage_bytes")]

    kernel_vm._bind()
    st = _Rev3()
    count = ctypes.c_uint(ctypes.sizeof(_Rev3) // 4)
    assert kernel_vm._libc.host_statistics64(
        kernel_vm._host, kernel_vm._HOST_VM_INFO64, ctypes.byref(st),
        ctypes.byref(count)) == 0
    return st.free_tag_storage_pages * kernel_vm._PAGE


@pytest.mark.skipif(sys.platform != "darwin", reason="the sysctl counts")
def test_the_unwired_read_matches_this_mac_s_mach_counters():
    # Usable RAM (RAM less the firmware carve-outs) less the wired and
    # compressor pages and the free tag storage, within the few kernel
    # pages no pageable count holds. A misnamed count would leave every
    # wire on the fallback. The mach counters refresh about once a second,
    # so the first of a few pairs to agree counts.
    import time

    from gmlx.memory import kernel as kernel_vm

    usable = kernel_vm._sysctl_count("hw.memsize_usable")
    for _ in range(5):
        real = host_box.real("snapshot")()
        unwired = host_box.real("unwired")()
        assert unwired is not None
        ram = (usable - real["wired"] - real["compressor"]
               - _free_tag_storage_bytes())
        gap = abs(unwired - ram)
        if gap <= 3 * GiB:
            break
        time.sleep(0.3)
    assert gap <= 3 * GiB
    # The /v1/metrics reading beside it reads on this mac too.
    assert kernel_vm.free_page_waiters() is not None


@pytest.mark.skipif(sys.platform != "darwin", reason="the sysctl counts")
def test_the_live_read_counts_the_speculative_pages_once(monkeypatch):
    # sysctl's free count leaves out the speculative pages, and its
    # pageable external count holds them.
    from gmlx.memory import kernel as mem_kernel

    counts = {"vm.page_free_count": 2_326_173,
              "vm.page_speculative_count": 216_071,
              "vm.page_purgeable_count": 48_710,
              "vm.page_pageable_external_count": 4_093_334}
    monkeypatch.setattr(mem_kernel, "_sysctl_count", counts.get)
    live = host_box.real("live_reclaimable")
    assert live() == (2_326_173 + 48_710 + 4_093_334) * mem_kernel._PAGE
    del counts["vm.page_purgeable_count"]
    assert live() is None


@pytest.mark.skipif(sys.platform != "darwin", reason="the sysctl counts")
def test_the_live_read_matches_this_mac_s_mach_counters():
    # A misnamed count would leave the arena's sizing on the fallback.
    real = host_box.real("snapshot")()
    live = host_box.real("live_reclaimable")()
    assert live is not None
    # Mach's free and file-backed counts both hold the speculative pages.
    want = (real["free"] + real["purgeable"] + real["filebacked"]
            - real["speculative"])
    assert abs(live - want) <= max(2 * GiB, want // 10)


def test_without_the_sysctl_counts_the_check_and_the_guard_read_mach(
        monkeypatch):
    # A sysctl read that fails: both read RAM less host_statistics64's
    # wired and compressor pages.
    from gmlx.memory import kernel as mem_kernel

    box, _ = host_box.mac(128)
    host_box.use(box, {"free": 0, "inactive": 0, "purgeable": 0,
                       "speculative": 0, "filebacked": 0,
                       "wired": 20 * GiB, "compressor": 8 * GiB})
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: None)
    check = _check(99 * GiB)
    assert check.unwired_bytes == 100 * GiB
    assert check.reason == "unwired"     # 99 GiB, 100 less the keep
    guard = es._ChunkGuard(check.keep_bytes)
    assert guard(2 * GiB) and guard.last == 100 * GiB


# --- the chunked wire -----------------------------------------------------


class _Residency:
    """mlx_kquant's residency set: changes stage until a commit applies
    them in order. ``on_commit`` sees the bytes each commit added."""

    def __init__(self, monkeypatch, on_commit=None):
        import mlx_kquant as kq

        self.members: dict = {}
        self.staged: list = []
        self.commits: list = []
        self.on_commit = on_commit
        for name, fn in (("residency_insert", self.insert),
                         ("residency_erase", self.erase),
                         ("residency_commit", self.commit)):
            monkeypatch.setattr(kq, name, fn, raising=False)

    def insert(self, a):
        self.staged.append(("+", a))
        return True

    def erase(self, a):
        self.staged.append(("-", a))

    def commit(self):
        added = 0
        for op, a in self.staged:
            if op == "+":
                added += 0 if id(a) in self.members else a.nbytes
                self.members[id(a)] = a
            elif self.members.pop(id(a), None) is not None:
                added -= a.nbytes
        self.staged.clear()
        self.commits.append(set(self.members))
        if self.on_commit is not None:
            self.on_commit(added)


class _Vm:
    """macOS memory as a wire draws on it, reported through host_box on
    ``box``: a commit takes free pages down to the kernel's free target
    (vm_page_free_target, 62.5 MiB here), then reclaims file pages, and
    then compresses other apps' memory at ``ratio`` to 1. Compressed
    pages still take RAM, so past the file pages a wired byte costs
    1 + 1 / (ratio - 1) unwired bytes. With nothing left to compress, or
    memory that does not compress (``ratio`` 1), the free pages run out.
    ``wire`` is another process wiring memory the same way."""

    TARGET = 4000 * 16384

    def __init__(self, box, free, file, apps=0, ratio=2.0, wired=None):
        self.box = box
        mem = box["memory_size"]
        self.free, self.file, self.apps = int(free), int(file), int(apps)
        self.ratio = ratio
        self.compressor = 0
        self.wired = (mem - self.free - self.file - self.apps
                      if wired is None else int(wired))
        self.lowest_free = self.free
        self.publish()

    def publish(self):
        host_box.use(self.box, {
            "free": self.free, "inactive": 0, "purgeable": 0,
            "speculative": 0, "filebacked": self.file,
            "wired": self.wired, "compressor": self.compressor})

    def take(self, nbytes):
        n = int(nbytes)
        self.wired += n
        from_free = min(n, max(0, self.free - self.TARGET))
        self.free -= from_free
        rest = n - from_free
        dropped = min(rest, self.file)
        self.file -= dropped
        rest -= dropped
        if rest:
            squeezed = 0
            if self.ratio > 1:
                packed = rest / (self.ratio - 1)
                squeezed = min(self.apps, int(rest + packed))
            self.apps -= squeezed
            self.compressor += int(squeezed / self.ratio)
            short = rest - (squeezed - int(squeezed / self.ratio))
            if short > 0:
                self.free = max(0, self.free - short)
        self.lowest_free = min(self.lowest_free, self.free)
        self.publish()

    wire = take

    def committed(self, nbytes):
        if nbytes > 0:
            self.take(nbytes)

    def unwired(self):
        return self.box["memory_size"] - self.wired - self.compressor


def _leaves(n, nbytes):
    """A model of ``n`` arrays of ``nbytes`` each, by size alone."""
    arrays = {f"w{i}": SimpleNamespace(nbytes=int(nbytes), ndim=2)
              for i in range(n)}
    return SimpleNamespace(parameters=lambda: arrays)


def _room(monkeypatch, nbytes, depth=4096):
    room = budget.KvRoom(int(nbytes), depth, 1, 0, 0, 0, priced=True)
    monkeypatch.setattr(budget, "kv_room_bytes", lambda *a, **k: room)
    monkeypatch.setattr(budget, "_WIRE_DEPTH", depth)
    return room


def _wire(m, w, budget_bytes=int(108.2e9)):
    return es._wire_resident_experts(m, None, int(w), budget=budget_bytes,
                                     prefill_step=None, skip_ids=frozenset())


def _stale_mach(monkeypatch):
    """host_statistics64 as a wire inside one of its refreshes reads it
    (about once a second): the counters of now from here on, while the
    sysctl counts move with the box."""
    from gmlx.memory import kernel as mem_kernel

    frozen = mem_kernel.snapshot()
    monkeypatch.setattr(mem_kernel, "snapshot", lambda: dict(frozen))


def test_a_full_page_cache_wires_all_of_it(monkeypatch, capsys):
    # A 128 GiB Mac with another model's pages cached (free 42.3 GiB,
    # file-backed 54.6 GiB) and a 70 GiB resident set at the run room:
    # free memory falls to the kernel's target early, and the kernel
    # reclaims file pages for every chunk after that.
    vm = _Vm(host_box.mac(128)[0], free=42.3 * GiB, file=54.6 * GiB)
    kq = _Residency(monkeypatch, on_commit=vm.committed)
    _room(monkeypatch, 8.1 * GiB)
    m = _leaves(70, 1 * GiB)
    assert _wire(m, 70 * GiB)
    assert len(kq.members) == 70 and len(kq.commits) == 35
    assert vm.lowest_free == vm.TARGET           # free sat at the target
    assert capsys.readouterr().err == ""


def test_the_wire_waits_for_the_load_s_page_cache_readers(monkeypatch):
    # The same wire, with the load's populate 20 GiB short of the end of
    # its file: the readers finish before the first chunk commits.
    import gmlx.load.populate as populate

    st = populate._Stream("m.gguf", 100 * GiB)
    st.done = 80 * GiB
    reader = SimpleNamespace(alive=True, is_alive=lambda: reader.alive)
    st.threads = [reader]
    monkeypatch.setattr(populate, "_streams", {"m.gguf": st})

    def read_on(s):
        st.done, reader.alive = st.size, False

    monkeypatch.setattr(populate, "time",
                        SimpleNamespace(perf_counter=lambda: 0.0,
                                        sleep=read_on))
    vm = _Vm(host_box.mac(128)[0], free=42.3 * GiB, file=54.6 * GiB)
    reading = []

    def committed(n):
        reading.append(reader.alive)
        vm.committed(n)

    _Residency(monkeypatch, on_commit=committed)
    _room(monkeypatch, 8.1 * GiB)
    assert _wire(_leaves(70, 1 * GiB), 70 * GiB)
    assert reading and not any(reading)


def test_an_interrupted_wire_takes_its_set_back_out(monkeypatch):
    # Ctrl-C while the guard waits before the 11th chunk: the 10 chunks
    # it committed leave the residency set.
    kq = _Residency(monkeypatch)
    judged = []

    def guard(n):
        judged.append(n)
        if len(judged) > 10:
            raise KeyboardInterrupt
        return True

    m = _leaves(30, 1 * GiB)
    with pytest.raises(KeyboardInterrupt):
        es._install_gpu_residency(m, {}, include_expert_stacks=True,
                                  chunk_bytes=2 * GiB, guard=guard)
    assert len(kq.commits) == 11
    assert kq.members == {} and m._kq_resident_arrays == []


def test_the_arrays_a_wire_holds_are_not_counted_again_in_the_model_size(
        monkeypatch):
    # Each generation reads the model's size off its module tree for the
    # working set warning. The wire keeps the arrays it inserted on the
    # model, and in the tree that list doubled the size.
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_reduce

    def size():
        return tree_reduce(
            lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc,
            m, 0)

    _Residency(monkeypatch)
    m = nn.Linear(64, 32)
    want = size()
    assert es._install_gpu_residency(m, {}, include_expert_stacks=True,
                                     say=False)
    assert len(m._kq_resident_arrays) == 2 and size() == want
    es._unwire(m)
    assert m._kq_resident_arrays == [] and size() == want


def test_a_wire_past_the_page_cache_compresses_other_apps(monkeypatch,
                                                          capsys):
    # Flash-Next's 90 GiB resident set at the serve room on a 128 GiB Mac
    # where a test run holds 30 GiB: free and file-backed memory run out
    # 86 GiB in, and the kernel compresses the test run's memory for the
    # rest of the wire.
    vm = _Vm(host_box.mac(128)[0], free=6 * GiB, file=80.5 * GiB,
             apps=30 * GiB)
    kq = _Residency(monkeypatch, on_commit=vm.committed)
    _room(monkeypatch, 14.4e9, depth=32768)
    m = _leaves(90, 1 * GiB)
    assert _wire(m, 90 * GiB)
    assert len(kq.members) == 90
    assert vm.compressor > 0
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("stale", [False, True])
def test_another_model_wiring_mid_wire_stops_it(monkeypatch, capsys, stale):
    # The same box as a full page cache: 10 chunks in, another model wires
    # 30 GiB, and unwired memory no longer covers the keep and the next
    # chunk. A warm wire commits 2 GiB in 10 to 20 ms, inside one refresh
    # of the mach counters, so only the sysctl counts show it.
    vm = _Vm(host_box.mac(128)[0], free=42.3 * GiB, file=54.6 * GiB)
    if stale:
        _stale_mach(monkeypatch)

    def committed(nbytes):
        vm.committed(nbytes)
        if len(kq.commits) == 10:
            vm.wire(30 * GiB)
    kq = _Residency(monkeypatch, on_commit=committed)
    _room(monkeypatch, 8.1 * GiB)
    m = _leaves(60, 1 * GiB)
    assert _wire(m, 60 * GiB) is False
    assert kq.members == {}                      # unwired
    err = capsys.readouterr().err
    assert err.startswith(
        f"[stream] {budget.STREAM_FREE_NOW}: holding them takes 64.4 GB, "
        "and after ")
    assert ("GB the next chunk needs beside the 12.7 GB kept for the "
            "kernel floor and the KV room of 8.7 GB at 4096 tokens (the "
            "run's prompt and max tokens). To keep them in memory, quit "
            f"another model or close other apps. {budget.OVERCOMMIT_LEVER}"
            ) in err
    assert "memory not wired stopped at" in err and "0.0 GB" not in err


def test_another_app_growing_mid_wire_does_not_stop_it(monkeypatch):
    # An app that takes 40 GiB of file pages mid-wire holds memory the
    # kernel can compress: the wire goes on past the page cache.
    vm = _Vm(host_box.mac(128)[0], free=42.3 * GiB, file=54.6 * GiB)

    def committed(nbytes):
        vm.committed(nbytes)
        if len(kq.commits) == 10:
            vm.file -= 40 * GiB
            vm.apps += 40 * GiB
            vm.publish()
    kq = _Residency(monkeypatch, on_commit=committed)
    _room(monkeypatch, 8.1 * GiB)
    assert _wire(_leaves(60, 1 * GiB), 60 * GiB)
    assert len(kq.members) == 60 and vm.compressor > 0


def test_a_live_install_s_wired_bytes_are_not_kept_again(monkeypatch):
    # A 512 GiB Studio serving a second model: the first one's 20 GiB
    # arena is wired, so unwired memory leaves it out already, and the
    # wire keeps the floor and the room beside it, not 20 GiB more.
    import gmlx.stream.installs as installs

    monkeypatch.setattr(installs, "live_wired_bytes", lambda: 20 * GiB)
    vm = _Vm(host_box.mac(512)[0], free=200 * GiB, file=100 * GiB,
             apps=10 * GiB)
    kq = _Residency(monkeypatch, on_commit=vm.committed)
    _room(monkeypatch, 8.1 * GiB)
    m = _leaves(250, 1 * GiB)
    assert _wire(m, 250 * GiB, budget_bytes=400 * GiB)
    assert len(kq.members) == 250


@pytest.mark.parametrize("stale", [False, True])
@pytest.mark.parametrize("over", [0, 1 * GiB])
def test_the_wire_stops_where_validate_s_check_does(monkeypatch, over,
                                                     stale):
    # validate's live check and the wire on the same numbers, a 128 GiB
    # Mac with another model's pages cached: a set the check keeps in
    # memory wires in full, and one a GiB past it stops at its last chunk.
    # A model that wired 10 GiB a moment ago is in the sysctl counts, and
    # not yet in the mach counters: both read the sysctl counts.
    from gmlx.stream import plan as sp

    box, _ = host_box.mac(128)
    ram = box["memory_size"]
    vm = _Vm(box, free=52.3 * GiB, file=54.6 * GiB)
    if stale:
        _stale_mach(monkeypatch)
    vm.wire(10 * GiB)
    room = sp.box_plan(sp.ModelPlan(
        arch="qwen3moe", total_bytes=GiB, expert_bytes=GiB // 2, groups={},
        moe_layers=48, n_experts=128, experts_per_token=8, ring_bytes=0,
        kv_costs=None, trained_ctx=None), ram_bytes=ram,
        ws_bytes=box["max_recommended_working_set_size"]).room
    keep = budget.wire_keep_bytes(room.bytes)
    w = vm.unwired() - keep + over
    model = sp.ModelPlan(
        arch="qwen3moe", total_bytes=w, expert_bytes=w * 9 // 10, groups={},
        moe_layers=48, n_experts=128, experts_per_token=8, ring_bytes=0,
        kv_costs=None, trained_ctx=None)
    plan = sp.box_plan(model, ram_bytes=ram,
                       ws_bytes=box["max_recommended_working_set_size"])
    assert plan.verdict == sp.VERDICT_RESIDENT
    check = sp.live_check(model, plan)
    assert check.fits is (not over) and check.keep_bytes == keep
    assert (sp.live_line(check, plan) == sp.LIVE_RESIDENT) is (not over)
    kq = _Residency(monkeypatch, on_commit=vm.committed)
    m = _leaves(w // GiB, GiB)
    m.parameters()["tail"] = SimpleNamespace(nbytes=w % GiB, ndim=2)
    guard = es._ChunkGuard(check.keep_bytes)
    assert es._install_gpu_residency(
        m, {}, include_expert_stacks=True, chunk_bytes=2 * GiB,
        guard=guard) is (not over)
    wired = sum(a.nbytes for a in kq.members.values())
    # It wires up to the check's line, and refuses the chunk that would
    # cross it.
    assert wired == w if not over else wired <= w - over < wired + guard.pending


def test_the_first_chunk_under_the_line_never_commits(monkeypatch):
    vm = _Vm(host_box.mac(128)[0], free=5 * GiB, file=0,
             wired=123 * GiB)
    kq = _Residency(monkeypatch, on_commit=vm.committed)
    m = _leaves(4, 1 * GiB)
    assert es._install_gpu_residency(
        m, {}, include_expert_stacks=True, chunk_bytes=2 * GiB,
        guard=es._ChunkGuard(4 * GiB)) is False
    assert kq.commits == []
    es._unwire(m)
    assert kq.commits == [set()]


def test_the_last_partial_chunk_is_guarded_too(monkeypatch):
    # 3 GiB in 2 GiB chunks beside a 4 GiB keep: the first finds 6.5 GiB
    # over its 6 GiB line, the 1 GiB left finds 4.5 GiB under its 5.
    vm = _Vm(host_box.mac(128)[0], free=6.5 * GiB, file=0,
             wired=121.5 * GiB)
    kq = _Residency(monkeypatch, on_commit=vm.committed)
    m = _leaves(3, 1 * GiB)
    guard = es._ChunkGuard(4 * GiB)
    assert es._install_gpu_residency(
        m, {}, include_expert_stacks=True, chunk_bytes=2 * GiB,
        guard=guard) is False
    assert len(kq.commits) == 1 and len(kq.members) == 2
    assert guard.line == 5 * GiB and guard.last == 4.5 * GiB
    assert es._unwire(m) == 3 * GiB and kq.members == {}


def _reads(monkeypatch, *values):
    """budget.unwired_ram_bytes reports ``values`` in turn, then the
    last."""
    seq = [int(v) for v in values]

    def read():
        return seq.pop(0) if len(seq) > 1 else seq[0]
    monkeypatch.setattr(budget, "unwired_ram_bytes", read)


def test_the_guard_waits_while_unwired_memory_rises(monkeypatch):
    # Another process unwires: 1 GiB a step until the line.
    _reads(monkeypatch, 1 * GiB, 2 * GiB, 3 * GiB, 4 * GiB, 9 * GiB)
    assert es._ChunkGuard(4 * GiB)(2 * GiB)


def test_a_rise_under_the_minimum_does_not_hold_the_wait(monkeypatch):
    # 4 MiB a step (80 MiB a second) keeps rising, but never by the
    # 256 MiB that counts within the stall window, so the wait ends there.
    seq = [1 * GiB + i * (4 << 20) for i in range(1000)]
    monkeypatch.setattr(budget, "unwired_ram_bytes", lambda: seq.pop(0))
    guard = es._ChunkGuard(4 * GiB)
    assert not guard(2 * GiB)
    assert guard.waited == pytest.approx(es._WIRE_STALL_S, abs=0.2)


def test_the_guard_gives_up_once_unwired_memory_stops_rising(monkeypatch):
    _reads(monkeypatch, 1 * GiB, 1 * GiB, 9 * GiB)
    assert not es._ChunkGuard(4 * GiB, stall_s=0.0)(2 * GiB)


def test_the_waits_of_one_wire_stop_at_the_deadline(monkeypatch):
    # Memory that keeps rising by 512 MiB a step from far under the line:
    # every rise counts, and the wait ends at the wire's deadline.
    level = {"v": 0}

    def read():
        level["v"] += 512 << 20
        return level["v"]
    monkeypatch.setattr(budget, "unwired_ram_bytes", read)
    guard = es._ChunkGuard(1 << 50)
    assert not guard(2 * GiB)
    assert guard.waited == pytest.approx(es._WIRE_WAIT_S, abs=0.1)
    # A later chunk of the same wire has no wait left.
    assert not guard(2 * GiB)
    assert guard.waited < es._WIRE_WAIT_S + 0.1


# --- the table-only install ----------------------------------------------


def _table_only(monkeypatch, fits=False):
    """A qwen4exp-like model over the budget whose table alone brings it
    under, with the wire chunk at one byte so every array is a chunk,
    and no exemption, so its small wire is checked and guarded.
    ``fits``: under the budget, its table streamed by GMLX_STREAM_PLE=1."""
    from mlx.utils import tree_flatten

    import mlx.core as mx

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_table_stream import _moe_table_model

    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setenv("GMLX_GPU_RESIDENT", "1")
    monkeypatch.setenv("GMLX_GPU_KEEPWARM", "0")
    monkeypatch.setenv("GMLX_WIRE_CHUNK_GB", str(1 / GiB))
    monkeypatch.setattr(budget, "WIRE_EXEMPT_BYTES", 0)
    model, glu = _moe_table_model()
    total = sum(a.nbytes for _, a in tree_flatten(model.parameters()))
    ws = (total - ts.table_bytes(model) // 2) / 0.9
    if fits:
        monkeypatch.setenv("GMLX_STREAM_PLE", "1")
        ws = 2 * total / 0.9
    # The box's own device info (its memory size) under the test budget.
    real = mx.device_info
    monkeypatch.setattr(mx, "device_info", lambda *a, **k: {
        **real(*a, **k), "max_recommended_working_set_size": ws})
    experts = {id(getattr(glu, p).weight)
               for p in ("gate_proj", "up_proj", "down_proj")}
    return model, glu, experts


def test_a_table_only_install_wires_the_experts_when_they_fit(monkeypatch):
    kq = _Residency(monkeypatch)
    model, glu, experts = _table_only(monkeypatch)
    box, _ = host_box.mac(128)
    _box(box, unwired=100 * GiB)
    install_expert_streaming(model)
    assert ts.table_streaming_active(model)
    assert not getattr(glu, "_kq_cpu_only", False)
    assert experts <= set(kq.members)


def test_a_table_only_install_streams_the_experts_when_they_do_not_fit(
        monkeypatch, capsys):
    kq = _Residency(monkeypatch)
    model, glu, experts = _table_only(monkeypatch)
    box, _ = host_box.runner()
    _box(box, unwired=0.5 * GiB)
    install_expert_streaming(model)
    assert ts.table_streaming_active(model)
    assert getattr(glu, "_kq_cpu_only", False)
    assert not any(experts & c for c in kq.commits)
    err = capsys.readouterr().err
    assert f"[stream] {budget.STREAM_FREE_NOW}: holding them takes " in err
    assert "of memory not wired, less" in err
    assert err.rstrip().endswith(budget.OVERCOMMIT_LEVER)


def test_the_ci_runner_wires_a_tiny_table_model_s_experts(monkeypatch):
    # Unwired memory under the keep: a wire of one chunk is judged on the
    # budget alone, by the check and the wire both.
    kq = _Residency(monkeypatch)
    model, glu, experts = _table_only(monkeypatch)
    monkeypatch.delenv("GMLX_WIRE_CHUNK_GB")
    monkeypatch.setattr(budget, "WIRE_EXEMPT_BYTES", 2 << 30)
    box, _ = host_box.runner()
    _box(box, unwired=0.5 * GiB)
    install_expert_streaming(model)
    assert not getattr(glu, "_kq_cpu_only", False)
    assert experts <= set(kq.members)


@pytest.mark.parametrize("fits", [False, True])
def test_unwired_memory_that_stalls_mid_wire_unwires_and_streams(
        monkeypatch, capsys, fits):
    import gmlx.load.loadlog as loadlog

    monkeypatch.setattr(loadlog, "_LAST_VERBOSE", True)
    kq = _Residency(monkeypatch)
    model, glu, experts = _table_only(monkeypatch, fits=fits)
    box, _ = host_box.mac(128)
    _box(box, unwired=100 * GiB)
    # The check and the first chunk find 100 GiB; then 1 GiB.
    _reads(monkeypatch, 100 * GiB, 100 * GiB, 1 * GiB)
    install_expert_streaming(model)
    assert getattr(glu, "_kq_cpu_only", False)
    assert len(kq.commits) > 1 and not experts & set(kq.members)
    out, err = capsys.readouterr()
    assert f"[stream] {budget.STREAM_FREE_NOW}: holding them takes " in err
    assert " of it wired, memory not wired stopped at 1.1 GB, under the " in err
    # The install's own lines name the fallback, not a flag.
    assert "its experts do not fit the memory free now" in out + err
    assert "even though" not in out + err


@pytest.mark.parametrize("above", [True, False])
def test_overcommit_keeps_the_guard_on_at_the_kernel_floor(
        monkeypatch, capsys, above):
    # A 16 GiB Mac whose unwired memory sits half a GiB over or under the
    # 1.7 GB kernel floor, under the 3.2 GiB keep: overcommit skips the
    # check, and each chunk keeps only the floor.
    kq = _Residency(monkeypatch)
    model, glu, experts = _table_only(monkeypatch)
    box, _ = host_box.mac(16)
    _box(box, unwired=14 * GiB)
    floor = budget.kernel_floor_bytes()
    assert floor == 0.1 * box["memory_size"]
    rec = floor + (GiB // 2 if above else -GiB // 2)
    _reads(monkeypatch, rec)
    assert not budget.check_resident_wire(
        GiB, room_bytes=0).fits                    # without overcommit
    monkeypatch.setenv("GMLX_OVERCOMMIT", "1")
    install_expert_streaming(model)
    assert getattr(glu, "_kq_cpu_only", False) is not above
    if above:
        assert experts <= set(kq.members)
    else:
        assert not any(experts & c for c in kq.commits)
        err = capsys.readouterr().err
        assert err.rstrip().endswith(
            "the next chunk needs beside the 1.7 GB kernel floor. To keep "
            "them in memory, quit another model or close other apps.")


# --- a plain MoE load ----------------------------------------------------


def _plain(monkeypatch, *, latched=True):
    """A MoE loaded with no stream placement and no gathered tables, on
    the GPU, its chunked wire latched by the check before the load when
    ``latched``. Returns the installs asked of install_expert_streaming."""
    import mlx.core as mx

    import gmlx.device as device
    import gmlx.serve.capacity as cap

    monkeypatch.setattr(cap, "gathered_table_bytes", lambda *a, **k: 0)
    monkeypatch.setattr(device, "cpu_default_device", lambda: False)
    monkeypatch.setattr(mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(es, "stream_budget_bytes", lambda: int(108.2e9))
    ts.guard_resident_wire("m.gguf", latched)
    installs = []
    monkeypatch.setattr(es, "install_expert_streaming",
                        lambda model, **kw: installs.append(kw))
    return installs


def test_a_plain_moe_beside_apps_wires_in_chunks_at_its_install(
        monkeypatch, capsys):
    # Flash-Next's 90 GiB with no table step, beside a test run's 30 GiB:
    # the install wires it in chunks, compressing the test run's memory
    # past the page cache, then hands the set to MLX's own residency.
    installs = _plain(monkeypatch)
    vm = _Vm(host_box.mac(128)[0], free=6 * GiB, file=80.5 * GiB,
             apps=30 * GiB)
    kq = _Residency(monkeypatch, on_commit=vm.committed)
    _room(monkeypatch, 14.4e9, depth=32768)
    assert es.install_unflagged_tables(_leaves(90, 1 * GiB), "m.gguf") is False
    assert installs == [] and vm.compressor > 0
    assert len(kq.commits) == 46 and kq.members == {}
    assert not ts.resident_wire_guarded("m.gguf")
    assert capsys.readouterr() == ("", "")


def test_a_guarded_load_waits_for_its_populate_with_the_wire_off(
        monkeypatch):
    # GMLX_GPU_RESIDENT=0 skips the chunked wire. The warm touch skipped
    # the guarded load's arrays, and with them the only other populate
    # wait, so the install waits here, or the first prefill races the
    # page-cache readers.
    import gmlx.load.populate as populate

    installs = _plain(monkeypatch)
    _Residency(monkeypatch)
    monkeypatch.setenv("GMLX_GPU_RESIDENT", "0")
    waited = []
    monkeypatch.setattr(populate, "finish_all",
                        lambda log=print: waited.append(True))
    assert es.install_unflagged_tables(_leaves(90, 1 * GiB), "m.gguf") is False
    assert waited == [True] and installs == []
    assert not ts.resident_wire_guarded("m.gguf")


def test_a_plain_moe_whose_wire_stops_streams_its_experts(monkeypatch,
                                                          capsys):
    # Another model wires 30 GiB ten chunks in: the set comes back out,
    # and the experts stream on the check's leg, not a flag.
    installs = _plain(monkeypatch)
    vm = _Vm(host_box.mac(128)[0], free=42.3 * GiB, file=54.6 * GiB)

    def committed(nbytes):
        vm.committed(nbytes)
        if len(kq.commits) == 10:
            vm.wire(30 * GiB)
    kq = _Residency(monkeypatch, on_commit=committed)
    _room(monkeypatch, 8.1 * GiB)
    assert es.install_unflagged_tables(_leaves(60, 1 * GiB), "m.gguf") is True
    assert kq.members == {}
    assert [(i["force_stream"], i["fallback"]) for i in installs] == [
        (True, "unwired")]
    assert capsys.readouterr().err.startswith(
        f"[stream] {budget.STREAM_FREE_NOW}: holding them takes 64.4 GB, "
        "and after ")


def test_a_load_the_serve_check_found_short_streams_without_the_wire(
        monkeypatch):
    # The check before the load latched the leg: the install streams the
    # experts on it and wires nothing, and the latch is spent.
    installs = _plain(monkeypatch, latched=False)
    monkeypatch.setattr(ts, "_EXPERTS_FOR_MEMORY", {})
    ts.stream_experts_for_memory("m.gguf", "unwired")
    kq = _Residency(monkeypatch)
    assert es.install_unflagged_tables(_leaves(60, 1 * GiB), "m.gguf") is True
    assert kq.commits == []
    assert [(i["force_stream"], i["fallback"]) for i in installs] == [
        (True, "unwired")]
    assert ts.experts_stream_for_memory("m.gguf") == ""


def test_the_install_keeps_the_room_the_check_before_the_load_kept(
        monkeypatch):
    # The check priced a 40 GiB KV room at the run's own step and depth.
    # The install of an MTP target knows neither, and keeps that room, not
    # one it prices again (0 here), so it stops the wire the check would
    # not have passed.
    installs = _plain(monkeypatch, latched=False)
    vm = _Vm(host_box.mac(128)[0], free=42.3 * GiB, file=54.6 * GiB)
    _Residency(monkeypatch, on_commit=vm.committed)
    _room(monkeypatch, 0)
    ts.guard_resident_wire("m.gguf", room=budget.KvRoom(
        int(40 * GiB), 32768, 1, 0, 0, 0, priced=True))
    assert es.install_unflagged_tables(_leaves(60, 1 * GiB), "m.gguf") is True
    assert [(i["force_stream"], i["fallback"]) for i in installs] == [
        (True, "unwired")]


def test_a_load_the_check_did_not_keep_in_memory_is_left_alone(monkeypatch):
    # A dense model, or a load no check judged: its install wires nothing.
    installs = _plain(monkeypatch, latched=False)
    kq = _Residency(monkeypatch)
    assert es.install_unflagged_tables(_leaves(60, 1 * GiB), "m.gguf") is False
    assert kq.commits == [] and installs == []


def test_the_warm_touch_leaves_a_latched_load_to_its_install(monkeypatch):
    # The warm touch would wire the weights in one burst before the
    # install's guard reads memory. With no latch it skips the table
    # alone, which the install streams.
    from mlx.utils import tree_flatten

    import gmlx.load.loader as loader

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_table_stream import _moe_table_model

    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    model, _ = _moe_table_model()
    pairs = tree_flatten(model.parameters())
    total = sum(a.nbytes for _, a in pairs)
    table = model.model.ple_embed
    assert ts.warm_touch_exclusions(model, total, 10 * total,
                                    paths=["m.gguf"]) == {
        id(table.weight), id(table.scales)}
    ts.guard_resident_wire("m.gguf")
    assert ts.warm_touch_exclusions(model, total, 10 * total,
                                    paths=["m.gguf"]) == {
        id(a) for _, a in pairs}
    # With every array left out, the touch does not say it wired them.
    monkeypatch.setenv("GMLX_RESIDENCY_WARM", "1")
    logs = []
    loader._warm_touch_pass([], total, log=logs.append, paths=None,
                            batch_bytes=4 << 30, threshold_bytes=None)
    assert logs == []
