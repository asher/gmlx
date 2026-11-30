"""populate: frontier registry idempotence, worker top-up, wait release,
and load-time gates. No model, no GPU - reader threads are faked (or tiny
real sleepers), the budget gate is driven via device_info."""
from __future__ import annotations

import threading

import pytest

import gmlx.load.populate as populate


@pytest.fixture(autouse=True)
def _fresh_registry(monkeypatch):
    monkeypatch.setattr(populate, "_streams", {})


class _Clock:
    """populate's clock: each poll of ``wait_for`` moves it, and calls
    ``on_poll``."""

    def __init__(self, on_poll=None):
        self.now = 0.0
        self.polls = 0
        self._on_poll = on_poll

    def perf_counter(self):
        return self.now

    def sleep(self, s):
        self.polls += 1
        self.now += s
        if self._on_poll is not None:
            self._on_poll()


class FakeThread:
    spawned: list = []

    def __init__(self, *a, **k):
        FakeThread.spawned.append(self)
        self.alive = True

    def start(self):
        pass

    def is_alive(self):
        return self.alive


@pytest.fixture()
def fake_threads(monkeypatch):
    FakeThread.spawned = []
    monkeypatch.setattr(populate.threading, "Thread", FakeThread)
    monkeypatch.setattr(populate, "resident_fraction", lambda p: 0.0)
    return FakeThread.spawned


def test_start_populate_is_idempotent_per_file(tmp_path, fake_threads):
    p = tmp_path / "m.gguf"
    p.write_bytes(b"x" * 128)

    populate.start_populate([str(p)], log=lambda *a: None)
    assert len(fake_threads) == populate._POPULATE_WORKERS

    # second full-width kickoff (e.g. the phase-7 residency warm) spawns
    # nothing, even though the file is not yet resident
    populate.start_populate([str(p)], log=lambda *a: None)
    assert len(fake_threads) == populate._POPULATE_WORKERS

    # a different path to the same file is still deduped (realpath keys)
    alias = tmp_path / "alias.gguf"
    alias.symlink_to(p)
    populate.start_populate([str(alias)], log=lambda *a: None)
    assert len(fake_threads) == populate._POPULATE_WORKERS


def test_resident_file_skipped(tmp_path, monkeypatch):
    FakeThread.spawned = []
    monkeypatch.setattr(populate.threading, "Thread", FakeThread)
    monkeypatch.setattr(populate, "resident_fraction", lambda p: 1.0)
    p = tmp_path / "m.gguf"
    p.write_bytes(b"x" * 128)
    populate.start_populate([str(p)], log=lambda *a: None)
    assert FakeThread.spawned == []
    # evicted since: the next load's kick re-probes and streams it
    monkeypatch.setattr(populate, "resident_fraction", lambda p: 0.0)
    populate.start_populate([str(p)], log=lambda *a: None)
    assert len(FakeThread.spawned) == populate._POPULATE_WORKERS


def test_finished_stream_restarts_after_eviction(tmp_path, fake_threads,
                                                 monkeypatch):
    p = tmp_path / "m.gguf"
    p.write_bytes(b"x" * 128)
    populate.start_populate([str(p)], log=lambda *a: None)
    assert len(fake_threads) == populate._POPULATE_WORKERS
    for t in list(fake_threads):
        t.alive = False  # stream finished

    # finished and still resident: nothing to re-read
    monkeypatch.setattr(populate, "resident_fraction", lambda p: 1.0)
    populate.start_populate([str(p)], log=lambda *a: None)
    assert len(fake_threads) == populate._POPULATE_WORKERS

    # finished and evicted (server: TTL unload, neighbor loads evict, then
    # a re-request in the same process): the stream restarts
    monkeypatch.setattr(populate, "resident_fraction", lambda p: 0.0)
    populate.start_populate([str(p)], log=lambda *a: None)
    assert len(fake_threads) == 2 * populate._POPULATE_WORKERS


def test_wait_for_releases_on_small_tail(tmp_path, fake_threads, monkeypatch):
    p = tmp_path / "m.gguf"
    p.write_bytes(b"x" * 1000)
    populate.start_populate([str(p)], log=lambda *a: None)
    st = next(iter(populate._streams.values()))
    st.done = 800  # remaining 20% < default 25% tail
    clock = _Clock()
    monkeypatch.setattr(populate, "time", clock)
    lines = []
    populate.wait_for([str(p)], log=lines.append)
    assert clock.polls == 0 and lines == []   # released without a wait


def test_wait_for_blocks_until_stream_done(tmp_path, monkeypatch):
    monkeypatch.setattr(populate, "resident_fraction", lambda p: 0.0)
    monkeypatch.setenv("GMLX_POPULATE_WAIT_TAIL", "0")
    p = tmp_path / "m.gguf"
    p.write_bytes(b"x" * 1000)

    release = threading.Event()
    monkeypatch.setattr(
        populate, "_reader", lambda st: release.wait(30))

    def end_stream():
        # The readers end only once wait_for waits on them.
        release.set()
        for st in populate._streams.values():
            for t in st.threads:
                t.join(30)

    clock = _Clock(on_poll=end_stream)
    monkeypatch.setattr(populate, "time", clock)
    populate.start_populate([str(p)], log=lambda *a: None)

    lines = []
    populate.wait_for([str(p)], log=lines.append)
    assert clock.polls >= 1
    assert lines and "waited" in lines[0]

    # Off, it does not wait on a stream whose readers still run.
    release.clear()
    populate.start_populate([str(p)], log=lambda *a: None)
    st = next(iter(populate._streams.values()))
    assert any(t.is_alive() for t in st.threads)
    monkeypatch.setenv("GMLX_POPULATE_WAIT", "0")
    polls = clock.polls
    populate.wait_for([str(p)], log=lines.append)
    assert clock.polls == polls and len(lines) == 1
    end_stream()


def test_residency_warm_env_disables(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(populate, "start_populate",
                        lambda *a, **k: called.append(a))
    monkeypatch.setenv("GMLX_RESIDENCY_WARM", "0")
    p = tmp_path / "m.gguf"
    p.write_bytes(b"x")
    populate.maybe_populate_for_load([str(p)])
    assert called == []


def test_populate_early_env_disables(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(populate, "start_populate",
                        lambda *a, **k: called.append(a))
    monkeypatch.setenv("GMLX_POPULATE_EARLY", "0")
    p = tmp_path / "m.gguf"
    p.write_bytes(b"x")
    populate.maybe_populate_for_load([str(p)])
    assert called == []


def test_a_streamed_table_is_left_out_of_the_populate(tmp_path, monkeypatch):
    """A load that streams its table reads every byte of the file but the
    table's; with the table kept resident it reads the table too."""
    import os

    import mlx.core as mx
    import numpy as np

    gguf = pytest.importorskip("gguf")
    from gmlx.load.headerscan import scan_gguf

    path = str(tmp_path / "t.gguf")
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_tensor("blk.0.attn_q.weight", np.ones((64, 64), np.float32))
    w.add_tensor("per_layer_token_embd.weight", np.ones((512, 96), np.int8),
                 raw_dtype=gguf.GGMLQuantizationType.I8)
    w.add_tensor("output_norm.weight", np.ones((64,), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    h = scan_gguf(path)
    t = next(t for t in h.tensors if t.name == "per_layer_token_embd.weight")
    lo, hi, size = h.data_offset + t.offset, h.data_offset + t.offset + t.nbytes, h.size
    assert 0 < lo < hi < size

    monkeypatch.setattr(
        mx, "device_info",
        lambda: {"max_recommended_working_set_size": 1 << 40})
    monkeypatch.setattr(populate, "resident_fraction", lambda p: 0.0)
    reads = []
    real = os.preadv

    def preadv(fd, bufs, off):
        r = real(fd, bufs, off)
        reads.append((off, off + r))
        return r

    monkeypatch.setattr(os, "preadv", preadv)

    def covered():
        reads.clear()
        populate._streams.clear()
        populate.maybe_populate_for_load([path], log=lambda *a: None)
        populate.finish_all(log=lambda *a: None)
        runs = []
        for a, b in sorted(reads):
            if runs and a <= runs[-1][1]:
                runs[-1][1] = max(runs[-1][1], b)
            else:
                runs.append([a, b])
        return [tuple(r) for r in runs]

    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    assert covered() == [(0, lo), (hi, size)]
    monkeypatch.setenv("GMLX_STREAM_PLE", "0")
    assert covered() == [(0, size)]


def test_over_budget_streaming_model_never_populates(tmp_path, monkeypatch):
    import mlx.core as mx

    called = []
    monkeypatch.setattr(populate, "start_populate",
                        lambda paths, log=print, **kw: called.append(paths))
    p = tmp_path / "m.gguf"
    p.write_bytes(b"x" * 4096)

    monkeypatch.setattr(
        mx, "device_info",
        lambda: {"max_recommended_working_set_size": 0})
    populate.maybe_populate_for_load([str(p)])
    assert called == []

    monkeypatch.setattr(
        mx, "device_info",
        lambda: {"max_recommended_working_set_size": 1 << 40})
    populate.maybe_populate_for_load([str(p)])
    assert called == [[str(p)]]


def _layered_gguf(path: str) -> None:
    """Three layers of two tensors, a shared table between the first two,
    the embedding before them and the norm after."""
    import numpy as np

    gguf = pytest.importorskip("gguf")
    w = gguf.GGUFWriter(path, "llama")
    w.add_tensor("token_embd.weight", np.ones((64, 64), np.float32))
    for i in range(3):
        if i == 1:
            w.add_tensor("rope_freqs.weight", np.ones((32,), np.float32))
        w.add_tensor(f"blk.{i}.attn_q.weight", np.full((64, 64), i, np.float32))
        w.add_tensor(f"blk.{i}.attn_k.weight", np.full((64, 64), i, np.float32))
    w.add_tensor("output_norm.weight", np.ones((64,), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _span(path: str, *names: str) -> tuple[int, int]:
    from gmlx.load.headerscan import scan_gguf

    h = scan_gguf(path)
    ts = [t for t in h.tensors if t.name in names]
    return (h.data_offset + min(t.offset for t in ts),
            h.data_offset + max(t.offset + t.nbytes for t in ts))


def test_a_kept_set_reads_only_its_tensors_and_counts_each_run(tmp_path, monkeypatch):
    """A segment's populate reads its layer and the shared table, in runs
    each counted to ``on_read``, and nothing else of the file."""
    import os

    from gmlx.cluster.segment import Segment

    path = str(tmp_path / "s.gguf")
    _layered_gguf(path)
    keep = Segment(1, 2, 3).holds
    lo, hi = _span(path, "rope_freqs.weight", "blk.1.attn_q.weight", "blk.1.attn_k.weight")
    assert populate.kept_ranges([path], keep) == {os.path.realpath(path): [(lo, hi)]}
    monkeypatch.setattr(populate, "resident_fraction", lambda p, **kw: 0.0)
    monkeypatch.setattr(populate, "_POPULATE_CHUNK", 4096)
    reads, counted = [], []
    real = os.preadv

    def preadv(fd, bufs, off):
        r = real(fd, bufs, off)
        reads.append((off, off + r))
        return r
    monkeypatch.setattr(os, "preadv", preadv)
    populate.start_populate([path], log=lambda *a: None, keep=keep, on_read=counted.append)
    populate.finish_all(log=lambda *a: None)
    assert sorted(reads)[0][0] == lo and max(b for _, b in reads) == hi
    assert sum(b - a for a, b in reads) == sum(counted) == hi - lo
    assert len(counted) == len(reads) > 1


def test_a_kick_that_joins_a_live_stream_adds_its_count_once(tmp_path, fake_threads):
    """The phase-7 kick of a load joins the early kick's live stream: its
    counter is on that stream once, however often it joins."""
    p = tmp_path / "m.gguf"
    p.write_bytes(b"x" * 8192)
    counted: list = []
    populate.start_populate([str(p)], log=lambda *a: None)
    for _ in range(2):
        populate.start_populate([str(p)], log=lambda *a: None, on_read=counted.append)
    (st,) = populate._streams.values()
    assert st.listeners == [(counted.append, None)]
    assert len(fake_threads) == populate._POPULATE_WORKERS
    populate._reader(st)
    assert sum(counted) == st.done == 8192


def test_a_kick_joins_only_a_stream_that_reads_all_it_wants(tmp_path, fake_threads,
                                                            monkeypatch):
    """A segment's kick joins a live stream of the whole file and counts
    only the bytes of its own tensors that stream reads. A whole load's
    kick beside a live segment stream starts its own, which reads the
    whole file, and the segment's count stays its own."""
    import os

    from gmlx.cluster.segment import Segment

    path = str(tmp_path / "s.gguf")
    _layered_gguf(path)
    size = os.path.getsize(path)
    keep = Segment(1, 2, 3).holds
    lo, hi = _span(path, "rope_freqs.weight", "blk.1.attn_q.weight", "blk.1.attn_k.weight")
    monkeypatch.setattr(populate, "resident_fraction", lambda p, **kw: 0.0)
    monkeypatch.setattr(populate, "_POPULATE_CHUNK", 4096)
    quiet = dict(log=lambda *a: None)

    whole: list = []
    part: list = []
    populate.start_populate([path], on_read=whole.append, **quiet)
    populate.start_populate([path], keep=keep, on_read=part.append, **quiet)
    (st,) = populate._streams.values()
    assert len(fake_threads) == populate._POPULATE_WORKERS
    assert st.listeners == [(whole.append, None), (part.append, [(lo, hi)])]
    populate._reader(st)
    assert sum(whole) == st.done == size and sum(part) == hi - lo

    populate._streams.clear()
    whole.clear()
    part.clear()
    populate.start_populate([path], keep=keep, on_read=part.append, **quiet)
    populate.start_populate([path], on_read=whole.append, **quiet)
    seg, full = populate._streams.values()
    assert len(fake_threads) == 3 * populate._POPULATE_WORKERS
    assert seg.wants == [(lo, hi)] and full.wants == [(0, size)]
    assert seg.listeners == [(part.append, None)] and full.listeners == [(whole.append, None)]
    with populate._lock:
        assert populate._streams_of(path) == [seg, full]
    for s in (seg, full):
        populate._reader(s)
    assert sum(part) == hi - lo and sum(whole) == size


def test_wait_for_waits_on_every_stream_of_a_file(tmp_path, fake_threads,
                                                  monkeypatch):
    """A segment's stream and a whole load's stream of one file: a wait
    for the file waits on each until it is read. Each poll here reads the
    next stream to its end."""
    from gmlx.cluster.segment import Segment

    path = str(tmp_path / "s.gguf")
    _layered_gguf(path)
    monkeypatch.setattr(populate, "resident_fraction", lambda p, **kw: 0.0)
    monkeypatch.setenv("GMLX_POPULATE_WAIT_TAIL", "0")
    quiet = dict(log=lambda *a: None)
    populate.start_populate([path], keep=Segment(1, 2, 3).holds, **quiet)
    populate.start_populate([path], **quiet)
    streams = list(populate._streams.values())
    assert len(streams) == 2

    def read_next():
        st = next(s for s in streams if s.done < s.want)
        st.done = st.want
        for t in st.threads:
            t.alive = False

    clock = _Clock(on_poll=read_next)
    monkeypatch.setattr(populate, "time", clock)
    lines: list = []
    populate.wait_for([path], log=lines.append)
    assert clock.polls == 2 and all(s.done == s.want for s in streams)
    assert lines and "waited" in lines[0]


def test_the_budget_weighs_only_the_kept_bytes(tmp_path, monkeypatch):
    """A file past the budget whose kept tensors fit is populated for them."""
    import os

    import mlx.core as mx

    from gmlx.cluster.segment import Segment

    path = str(tmp_path / "s.gguf")
    _layered_gguf(path)
    lo, hi = _span(path, "rope_freqs.weight", "blk.1.attn_q.weight", "blk.1.attn_k.weight")
    called = []
    monkeypatch.setattr(populate, "start_populate",
                        lambda paths, log=print, **kw: called.append(kw["keep"]))
    ws = int((hi - lo) / 0.9) + 1024
    assert os.path.getsize(path) > 0.9 * ws
    monkeypatch.setattr(mx, "device_info",
                        lambda: {"max_recommended_working_set_size": ws})
    populate.maybe_populate_for_load([path])
    assert called == []
    keep = Segment(1, 2, 3).holds
    populate.maybe_populate_for_load([path], keep=keep)
    assert called == [keep]
