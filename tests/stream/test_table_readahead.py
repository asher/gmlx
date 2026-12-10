"""Table read-ahead: the pages a prefill chunk and the two after it read,
read beside its forward."""

import ctypes
import os
import sys
import threading
import types

import mlx.core as mx
import numpy as np
import pytest

import gmlx.stream.table_readahead as tra
from gmlx.stream import installs


class _RowIsToken:
    """A hasher stand-in: a token reads the row of its own id, with one
    token of history."""

    context_len = 1
    eos_token_id = 0

    def __call__(self, hist):
        return np.asarray(hist)[:, 1:, None]


def test_the_read_ahead_reads_the_cold_pages_its_rows_read(tmp_path,
                                                           monkeypatch):
    page = os.sysconf("SC_PAGE_SIZE")
    path = tmp_path / "table.gguf"
    path.write_bytes(b"\0" * (page * 64))
    offset, row_bytes = 100, page // 2
    read, warm = [], set(range(0, 64, 2))
    monkeypatch.setattr(tra.TableReadAhead, "_resident",
                        lambda self, off, vec: off // page in warm)
    monkeypatch.setattr(tra.TableReadAhead, "_pread",
                        lambda self, off, buf: read.append(off // page))
    ra = tra.TableReadAhead(str(path), offset, 120, row_bytes, _RowIsToken(),
                            workers=3)
    ra.count_cold = True
    try:
        tokens = [5, 9, 5, 40, 77, 2]
        # Rows 9, 5 and 40 with token 5 before them, then row 5 with none.
        ra.submit([(tokens, 1, 4), (tokens, 0, 1)])
        assert ra.wait(10.0)
    finally:
        ra.close()
    want = set()
    for r in (9, 5, 40):
        start = offset + r * row_bytes
        want |= {start // page, (start + row_bytes - 1) // page}
    assert sorted(read) == sorted(want - warm)
    assert ra.stats["pages"] == len(want)
    assert ra.stats["cold"] == len(want - warm)


class _Touched:
    """Stands in for a mapping's bytes: records the offsets a gather
    reads."""

    def __init__(self, size, gate=None):
        self.size, self.seen, self.gate = size, [], gate
        self.entered = threading.Event()

    def take(self, idx, **kw):
        self.entered.set()
        if self.gate is not None:
            assert self.gate.wait(10.0)
        self.seen.extend(int(i) for i in idx)


def test_the_read_ahead_touches_its_pages_in_the_file_and_in_the_table(
        tmp_path):
    """Each page once through the read-ahead's mapping and once through
    the model's, at a byte of the table inside that page."""
    page = os.sysconf("SC_PAGE_SIZE")
    path = tmp_path / "table.gguf"
    path.write_bytes(b"\0" * (page * 64))
    offset, row_bytes, rows = 100, page // 2, 120
    table = _Touched(rows * row_bytes)
    ra = tra.TableReadAhead(str(path), offset, rows, row_bytes, _RowIsToken(),
                            workers=3, table_bytes=table)
    own = ra._bytes = _Touched(ra._size)
    try:
        tokens = [5, 0, 9, 40]
        ra.submit([(tokens, 1, 4)])
        assert ra.wait(10.0)
    finally:
        ra.close()
    want = set()
    for r in (0, 9, 40):
        start = offset + r * row_bytes
        want |= {start // page, (start + row_bytes - 1) // page}
    assert sorted(o // page for o in own.seen) == sorted(want)
    assert all(o % page == 0 for o in own.seen)
    assert sorted((i + offset) // page for i in table.seen) == sorted(want)
    assert all(0 <= i < table.size for i in table.seen)
    assert ra.stats["pages"] == len(want)


def test_a_drop_s_read_ahead_reads_on_two_readers_while_a_load_runs(
        tmp_path, monkeypatch):
    """A read-ahead a held table's drop built splits each submission over
    2 readers while a model load runs, and over all 16 once the load
    ends. Any other read-ahead reads on all 16 throughout."""
    import gmlx.stream.table_hold as th

    monkeypatch.setattr(th, "_LOADS", 0)
    page = os.sysconf("SC_PAGE_SIZE")
    path = tmp_path / "table.gguf"
    path.write_bytes(b"\0" * (page * 64))
    tokens = list(range(64))

    def readers(ra):
        calls: list = []
        read = ra._read
        ra._read = lambda pages: calls.append(len(pages)) or read(pages)
        ra.submit([(tokens, 1, len(tokens))])
        assert ra.wait(10.0)
        return len(calls)

    drop = tra.TableReadAhead(str(path), 0, 64, page, _RowIsToken(),
                              workers=16, for_drop=True)
    other = tra.TableReadAhead(str(path), 0, 64, page, _RowIsToken(),
                               workers=16)
    try:
        with th.loading():
            assert readers(drop) == 2 and readers(other) == 16
        assert readers(drop) == 16 and readers(other) == 16
    finally:
        drop.close()
        other.close()


def test_a_close_waits_for_a_reader_on_the_mapping(tmp_path):
    """A worker reads the mapped file itself, so the file stays mapped
    until it is back."""
    page = os.sysconf("SC_PAGE_SIZE")
    path = tmp_path / "table.gguf"
    path.write_bytes(b"\0" * (page * 8))
    gate = threading.Event()
    ra = tra.TableReadAhead(str(path), 0, 64, 90, _RowIsToken(), workers=1)
    own = ra._bytes = _Touched(ra._size, gate)
    ra.submit([([0, 3], 1, 2)])
    assert own.entered.wait(10.0)
    closer = threading.Thread(target=ra.close)
    closer.start()
    closer.join(0.3)
    assert closer.is_alive() and ra._bytes is own
    gate.set()
    closer.join(10.0)
    assert not closer.is_alive() and ra._bytes is None


def _batch(full, suffix, columns, done, step, right=None):
    return types.SimpleNamespace(
        _apc_meta=[{"full_input_ids": f} for f in full],
        _inputs_embeds=types.SimpleNamespace(shape=(len(full), columns, 8)),
        _input_ids=None, _processed_prompt_columns=done,
        prefill_step_size=step, _right_pad_per_row=right,
        _suffix_lens=suffix)


def _plan(batch, n):
    return [[(s, e) for _, s, e in spans]
            for spans in tra.plan_spans(batch, n)]


def test_each_chunk_plans_its_own_rows_then_two_steps_ahead():
    # A cold 20-token prompt in steps of 4, planned just before each
    # chunk's forward: the chunk itself, then the next two the first time,
    # then one step more each chunk.
    full = list(range(1, 21))
    b = _batch([full], [20], columns=20, done=0, step=4)
    assert _plan(b, 4) == [[(0, 4)], [(4, 12)]]
    b._inputs_embeds.shape, b._processed_prompt_columns = (1, 16, 8), 4
    assert _plan(b, 4) == [[(12, 16)]]
    b._inputs_embeds.shape, b._processed_prompt_columns = (1, 12, 8), 8
    assert _plan(b, 4) == [[(16, 20)]]
    b._inputs_embeds.shape, b._processed_prompt_columns = (1, 8, 8), 12
    assert _plan(b, 4) == []
    # The MTP prefill restored 8 tokens and trimmed its columns before its
    # first chunk: what the cache restored is never read.
    b = _batch([full], [20], columns=12, done=8, step=4)
    assert _plan(b, 4) == [[(8, 12)], [(12, 20)]]
    # A right-padded batch: a warm row with 20 of its 30 tokens restored
    # and a cold row of 16, each from its own next token.
    warm, cold = list(range(1, 31)), list(range(1, 17))
    b = _batch([warm, cold], [10, 16], columns=16, done=0, step=4,
               right=[6, 0])
    assert _plan(b, 4) == [[(20, 24), (0, 4)], [(24, 30), (4, 12)]]


def test_a_batch_with_no_cache_metadata_plans_from_its_own_prompts():
    # A server with the prompt cache off: no metadata, and the rows are
    # the whole prompts, left-padded to the longest.
    long, short = list(range(1, 21)), list(range(1, 13))
    b = _batch([], [20, 12], columns=20, done=0, step=4)
    b._inputs_embeds.shape = (2, 20, 8)
    assert _plan(b, 4) == []
    b._cold_prompt_ids = [long, short]
    assert _plan(b, 4) == [[(0, 4), (0, 4)], [(4, 12), (4, 12)]]
    b._inputs_embeds.shape, b._processed_prompt_columns = (2, 16, 8), 4
    assert _plan(b, 4) == [[(12, 16)]]
    # Metadata, when a batch has it, is what the plan reads.
    b = _batch([long], [20], columns=20, done=0, step=4)
    b._cold_prompt_ids = [short]
    assert [[len(t) for t, _, _ in spans]
            for spans in tra.plan_spans(b, 4)] == [[20], [20]]


def test_a_prompt_batch_keeps_its_prompts_only_when_it_starts_cold():
    from gmlx._vendor.mlx_vlm.generate import ar
    from gmlx._vendor.mlx_vlm.models.cache import BatchKVCache

    model = _ServedForward(types.SimpleNamespace(), [])
    model.layers = [None]
    ids = [list(range(1, 9)), list(range(1, 5))]
    cold = ar.PromptProcessingBatch(model, [0, 1], ids, [4, 4], None, {})
    assert cold._cold_prompt_ids == ids
    warm = ar.PromptProcessingBatch(
        model, [0], ids[:1], [4], None, {},
        warm_cache=[BatchKVCache(left_padding=[0])], suffix_lens=[8])
    assert warm._cold_prompt_ids is None
    held = ar.PromptProcessingBatch(
        model, [0], ids[:1], [4], None, {},
        apc_meta=[{"full_input_ids": ids[0]}])
    assert held._cold_prompt_ids is None


def _warm_table(tmp_path, monkeypatch, resident, free):
    """A read-ahead over a 60-page table whose warm reads 4 pages a
    block, with the page cache and free memory as given."""
    page = os.sysconf("SC_PAGE_SIZE")
    path = tmp_path / "table.gguf"
    path.write_bytes(b"\0" * (page * 64))
    monkeypatch.setattr(tra, "_WARM_BLOCK", page * 4)
    monkeypatch.setattr(tra, "_warm_floor", lambda: page)
    monkeypatch.setattr(tra, "_free_bytes", free)
    monkeypatch.setattr(tra.TableReadAhead, "_block_resident",
                        lambda self, off, n, vec: off // page in resident)
    ra = tra.TableReadAhead(str(path), 100, 120, page // 2, _RowIsToken(),
                            workers=1)
    return ra, page


def test_the_warm_reads_the_blocks_the_page_cache_lacks_once(tmp_path,
                                                             monkeypatch):
    # The table is bytes 100 to 100 + 60 pages: blocks at pages 0, 4, ...
    # 56 and a last one of 100 bytes at page 60. Blocks 8 and 20 are in
    # the page cache.
    ra, page = _warm_table(tmp_path, monkeypatch, {8, 20}, lambda: 1 << 40)
    try:
        assert not ra.warm()        # the load did not allow it
        ra.warm_ok = True
        assert ra.warm() and not ra.warm()
        ra._warm_thread.join(10.0)
        assert ra.stats["warm_end"] == "done"
        assert ra.stats["warm_bytes"] == page * 4 * 13 + 100
    finally:
        ra.close()


def test_the_warm_stops_where_free_memory_reaches_the_floor(tmp_path,
                                                            monkeypatch):
    # Free memory covers two blocks over the floor, then one page less
    # than the third needs.
    page = os.sysconf("SC_PAGE_SIZE")
    left = [page * 9, page * 5, page * 4]
    ra, _ = _warm_table(tmp_path, monkeypatch, set(), lambda: left.pop(0))
    try:
        ra.warm_ok = True
        assert ra.warm()
        ra._warm_thread.join(10.0)
        assert ra.stats["warm_end"] == "free memory at the floor"
        assert ra.stats["warm_bytes"] == page * 8
    finally:
        ra.close()


def test_the_warm_keeps_its_floor_when_the_governor_floor_is_zero(
        monkeypatch):
    monkeypatch.setenv("GMLX_GOV_KERNEL_FLOOR_GB", "0")
    assert tra._warm_floor() == tra._WARM_FLOOR
    monkeypatch.setenv("GMLX_GOV_KERNEL_FLOOR_GB", "8")
    assert tra._warm_floor() == 8e9


@pytest.mark.skipif(sys.platform != "darwin", reason="reads a darwin sysctl")
def test_free_memory_reads_as_a_count_of_bytes():
    free = tra._free_bytes()
    assert isinstance(free, int) and free > 0
    assert free % os.sysconf("SC_PAGE_SIZE") == 0


def test_the_warm_does_not_read_when_free_memory_is_not_readable(
        tmp_path, monkeypatch):
    ra, _ = _warm_table(tmp_path, monkeypatch, set(), lambda: None)
    try:
        ra.warm_ok = True
        assert ra.warm()
        ra._warm_thread.join(10.0)
        assert ra.stats["warm_end"] == "free memory not readable"
        assert ra.stats["warm_bytes"] == 0
    finally:
        ra.close()


def test_the_warm_asks_the_kernel_which_blocks_the_page_cache_holds(
        tmp_path, monkeypatch):
    # A file of holes never read has no page in the page cache. The warm
    # reads it (the kernel may read ahead of it), and a second warm finds
    # every block there.
    page = os.sysconf("SC_PAGE_SIZE")
    path = tmp_path / "table.gguf"
    with open(path, "wb") as f:
        f.truncate(page * 64)
    monkeypatch.setattr(tra, "_WARM_BLOCK", page * 4)
    monkeypatch.setattr(tra, "_warm_floor", lambda: page)
    monkeypatch.setattr(tra, "_free_bytes", lambda: 1 << 40)
    vec = (ctypes.c_ubyte * 5)()
    read = []
    for held in (False, True):
        ra = tra.TableReadAhead(str(path), 100, 120, page // 2,
                                _RowIsToken(), workers=1)
        try:
            assert ra._block_resident(0, page * 4, vec) is held
            ra.warm_ok = True
            assert ra.warm()
            ra._warm_thread.join(10.0)
            assert ra.stats["warm_end"] == "done"
            read.append(ra.stats["warm_bytes"])
            assert all(ra._block_resident(o, page * 4, vec)
                       for o in range(0, page * 60, page * 4))
        finally:
            ra.close()
    assert page * 4 <= read[0] <= page * 60 + 100 and read[1] == 0


def test_a_close_stops_the_warm_and_waits_for_it(tmp_path, monkeypatch):
    entered, gate = threading.Event(), threading.Event()

    def free():
        entered.set()
        assert gate.wait(10.0)
        return 1 << 40

    ra, page = _warm_table(tmp_path, monkeypatch, set(), free)
    closer = threading.Thread(target=ra.close)
    try:
        ra.warm_ok = True
        assert ra.warm()
        assert entered.wait(10.0)
        closer.start()
        closer.join(0.3)
        assert closer.is_alive() and ra._bytes is not None
    finally:
        gate.set()
        if closer.ident is None:
            ra.close()
    closer.join(10.0)
    assert not closer.is_alive() and ra._bytes is None
    assert not ra._warm_thread.is_alive()
    assert ra.stats["warm_end"] == "closed"
    assert ra.stats["warm_bytes"] == page * 4


def test_the_first_prefill_chunk_starts_the_warm_when_the_load_allows(
        tmp_path, monkeypatch):
    ra, _ = _warm_table(tmp_path, monkeypatch, set(), lambda: 1 << 40)
    owner = types.SimpleNamespace()
    setattr(owner, tra._ATTR, ra)
    b = _batch([list(range(1, 21))], [20], columns=20, done=0, step=4)
    b.model = _served(owner)
    try:
        tra.read_ahead(b, 4)
        assert ra._warm_thread is None
        ra.warm_ok = True
        monkeypatch.setenv("GMLX_TABLE_WARM", "0")
        tra.read_ahead(b, 4)
        assert ra._warm_thread is None
        monkeypatch.delenv("GMLX_TABLE_WARM")
        tra.read_ahead(b, 4)
        first = ra._warm_thread
        assert first is not None
        tra.read_ahead(b, 4)
        assert ra._warm_thread is first
        first.join(10.0)
        assert ra.stats["warm_end"] == "done"
    finally:
        ra.close()


class _Recorder:
    """A read-ahead stand-in that records what it is sent, in ``order``
    beside the forwards."""

    def __init__(self, order=None):
        self.sent, self.closed = [], False
        self.order = [] if order is None else order

    def submit(self, spans):
        self.order.append("submit")
        self.sent.append([(s, e) for _, s, e in spans])

    def close(self):
        self.closed = True


def _served(owner):
    # The text-only adapter a server holds: language_model._model is the
    # model the loader hung its helpers on.
    return types.SimpleNamespace(
        language_model=types.SimpleNamespace(_model=owner))


class _ServedForward:
    """That adapter over a stub forward that records itself in ``order``."""

    def __init__(self, owner, order):
        self.language_model = types.SimpleNamespace(_model=owner)
        self.order = order

    def __call__(self, input_ids, cache=None, inputs_embeds=None, **kw):
        self.order.append("forward")
        b, n = input_ids.shape
        kv = mx.zeros((b, 1, n, 4))
        for c in cache:
            c.update_and_fetch(kv, kv)
        return mx.zeros((b, n, 8))


def test_a_prefill_chunk_queues_its_rows_before_its_forward(monkeypatch):
    # The table gather reads the chunk's rows inside its forward, so the
    # chunk's own rows go to the read-ahead first, then the next two steps.
    from gmlx._vendor.mlx_vlm.generate import ar
    from gmlx._vendor.mlx_vlm.models.cache import BatchKVCache

    monkeypatch.setenv("GMLX_PREFILL_DECAY", "0")
    monkeypatch.setenv("GMLX_CB_PHASE", "0")
    order = []
    ra, owner = _Recorder(order), types.SimpleNamespace()
    setattr(owner, tra._ATTR, ra)
    ids = list(range(1, 21))
    batch = ar.PromptProcessingBatch(
        _ServedForward(owner, order), [0], [ids], [4], mx.zeros((1, 20, 4)),
        {}, warm_cache=[BatchKVCache(left_padding=[0])], prefill_step_size=4,
        suffix_lens=[20])
    batch._apc_meta = [{"full_input_ids": ids}]
    assert batch.prompt_step() == 4
    assert order == ["submit", "submit", "forward"]
    assert ra.sent == [[(0, 4)], [(4, 12)]]


class _PlannedForward(_ServedForward):
    """A served model whose text model takes row plans."""

    def __init__(self, order):
        owner = types.SimpleNamespace(table_rows_ahead=self._plan)
        super().__init__(owner, order)
        self.plans = []

    def _plan(self, next_ids, n):
        self.order.append("plan")
        self.plans.append((n, np.array(next_ids).tolist()))


def test_a_prefill_chunk_names_the_next_chunk_before_its_forward(monkeypatch):
    # The model starts the next chunk's row reads behind its own, so the
    # plan reaches it before the forward. The last token is no chunk's.
    from gmlx._vendor.mlx_vlm.generate import ar
    from gmlx._vendor.mlx_vlm.models.cache import BatchKVCache

    monkeypatch.setenv("GMLX_PREFILL_DECAY", "0")
    monkeypatch.setenv("GMLX_CB_PHASE", "0")
    order = []
    model = _PlannedForward(order)
    ids = list(range(1, 12))
    batch = ar.PromptProcessingBatch(
        model, [0], [ids], [4], mx.zeros((1, 11, 4)),
        {}, warm_cache=[BatchKVCache(left_padding=[0])], prefill_step_size=4,
        suffix_lens=[11])
    assert [batch.prompt_step() for _ in range(3)] == [4, 4, 2]
    assert order == ["plan", "forward", "plan", "forward", "forward"]
    assert model.plans == [(4, [[5, 6, 7, 8]]), (4, [[9, 10]])]

    monkeypatch.setenv("GMLX_TABLE_READAHEAD", "0")
    tra.plan_rows_ahead(model, mx.array([ids]), 4, 4)
    assert len(model.plans) == 2


class _HeldHasher(_RowIsToken):
    """A hasher that says when it starts its first submission and holds
    it until ``go`` is set."""

    def __init__(self):
        self.started, self.go = threading.Event(), threading.Event()

    def __call__(self, hist):
        self.started.set()
        self.go.wait(10.0)
        return super().__call__(hist)


def test_a_close_with_reads_queued_drops_them_and_stops(tmp_path):
    # A release closes the read-ahead while a submission is being hashed
    # and another waits. The hash ends as close shuts the pool down. The
    # coordinator drops both and exits, so no thread is left blocked on
    # reads handed to a pool that close shut down.
    path = tmp_path / "table.gguf"
    path.write_bytes(b"\0" * (os.sysconf("SC_PAGE_SIZE") * 8))
    hasher = _HeldHasher()
    ra = tra.TableReadAhead(str(path), 0, 64, 90, hasher, workers=2)
    tokens = list(range(1, 33))
    ra.submit([(tokens, 0, 16)])
    ra.submit([(tokens, 16, 32)])
    assert hasher.started.wait(10.0)
    shutdown = ra._pool.shutdown

    def shut_then_release(*args, **kwargs):
        shutdown(*args, **kwargs)
        hasher.go.set()

    ra._pool.shutdown = shut_then_release
    ra.close()
    ra._thread.join(10.0)
    assert not ra._thread.is_alive()
    assert ra.wait(0) and ra._pending == 0


def test_a_release_closes_the_read_ahead_its_owner_holds(tmp_path):
    path = tmp_path / "table.gguf"
    path.write_bytes(b"\0" * os.sysconf("SC_PAGE_SIZE"))
    ra = tra.TableReadAhead(str(path), 0, 1, 1, _RowIsToken(), workers=1)
    owner = types.SimpleNamespace()
    object.__setattr__(owner, tra._ATTR, ra)
    served = _served(owner)
    assert tra.readahead_of(served) is ra
    installs.release(served)
    assert ra._closed and tra.readahead_of(served) is None
