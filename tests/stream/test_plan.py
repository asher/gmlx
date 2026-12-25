"""The streaming planner: header-only pricing of a MoE file and its fit
on a box (every-token weights + KV room under the ceiling, the rest is
the decode arena)."""

import json

import numpy as np
import pytest

from gmlx.stream import plan as sp
from gmlx.stream.budget import KvRoom

GiB = 1 << 30
F16 = 2


def _mint_moe(path, *, layers=2, experts=8, used=2, expert_count_kv=True,
              big_layer=None, nextn_block=None, fused=False):
    """A llama-shaped MoE file. ``big_layer`` doubles that layer's expert
    stacks so the ring (twice the largest layer) is distinguishable;
    ``nextn_block`` makes that block a NextN block; ``fused`` stores gate
    and up as one gate_up tensor, as Gemma 4 does."""
    from gguf import GGUFWriter

    w = GGUFWriter(str(path), "llama")
    w.add_uint32("llama.block_count", layers)
    w.add_uint32("llama.context_length", 4096)
    w.add_uint32("llama.embedding_length", 64)
    w.add_uint32("llama.feed_forward_length", 128)
    w.add_uint32("llama.attention.head_count", 4)
    w.add_uint32("llama.attention.head_count_kv", 2)
    w.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    w.add_uint32("llama.rope.dimension_count", 16)
    if expert_count_kv:
        w.add_uint32("llama.expert_count", experts)
        w.add_uint32("llama.expert_used_count", used)
    w.add_tensor("token_embd.weight", np.zeros((32, 64), dtype=np.float16))
    w.add_tensor("output.weight", np.zeros((32, 64), dtype=np.float16))
    for i in range(layers):
        rows = 128 if i == big_layer else 64
        w.add_tensor(f"blk.{i}.attn_q.weight", np.zeros((64, 64), dtype=np.float16))
        w.add_tensor(f"blk.{i}.ffn_gate_inp.weight",
                     np.zeros((experts, 64), dtype=np.float16))
        w.add_tensor(f"blk.{i}.ffn_gate_shexp.weight",
                     np.zeros((16, 64), dtype=np.float16))
        if fused:
            w.add_tensor(f"blk.{i}.ffn_gate_up_exps.weight",
                         np.zeros((experts, 2 * rows, 64), dtype=np.float16))
        for kind in ("down",) if fused else ("gate", "up", "down"):
            w.add_tensor(f"blk.{i}.ffn_{kind}_exps.weight",
                         np.zeros((experts, rows, 64), dtype=np.float16))
        if i == nextn_block:
            w.add_tensor(f"blk.{i}.nextn.eh_proj.weight",
                         np.zeros((64, 128), dtype=np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


def _mint_dense(path):
    from gguf import GGUFWriter

    w = GGUFWriter(str(path), "llama")
    w.add_uint32("llama.block_count", 1)
    w.add_tensor("token_embd.weight", np.zeros((32, 64), dtype=np.float16))
    w.add_tensor("blk.0.attn_q.weight", np.zeros((64, 64), dtype=np.float16))
    w.add_tensor("blk.0.ffn_up.weight", np.zeros((64, 64), dtype=np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


@pytest.fixture
def _shexp_is_a_table(monkeypatch):
    """Declare llama's shexp tensors streamable, so the planner's table
    split can be exercised on a header a llama synth can price."""
    import gmlx.stream.table_stream as ts

    monkeypatch.setitem(
        ts.STREAMABLE_TABLES, "llama_test",
        ts.ArchTables(arch="llama",
                      name_pattern=r"blk\.\d+\.ffn_gate_shexp\.weight",
                      tiers=()))
    monkeypatch.setattr(ts, "_NAME_RE_CACHE", {})
    yield


def test_group_of_names_streamable_tables(_shexp_is_a_table):
    assert sp.group_of("blk.3.ffn_gate_shexp.weight", "llama") == "table"
    # the same name on an arch that declares no table stays every-token
    assert sp.group_of("blk.3.ffn_gate_shexp.weight") == "shared_experts"
    assert sp.group_of("blk.1.engram_embd.weight", "deepseek41") == "table"
    assert sp.group_of("blk.1.engram_embd.weight", "llama") == "other"
    assert sp.group_of("per_layer_token_embd.weight", "qwen4exp") == "table"


def test_streamable_tables_leave_the_every_token_share(tmp_path,
                                                       _shexp_is_a_table):
    p = _mint_moe(tmp_path / "moe.gguf", layers=2)
    m = sp.model_plan(sp.scan_path(p))
    tbytes = 2 * 16 * 64 * F16
    assert m.table_bytes == tbytes
    assert "table" not in m.groups          # priced as streamed, not a group
    assert "shared_experts" not in m.groups
    assert (m.every_token_bytes
            == m.total_bytes - m.expert_bytes - tbytes)
    assert sum(m.groups.values()) == m.every_token_bytes
    assert sp.to_dict(m, None)["table_bytes"] == tbytes
    assert "streamed tables" in sp.model_line(m)


def test_group_of_names_every_token_groups():
    assert sp.group_of("blk.3.ffn_gate_exps.weight") is None
    assert sp.group_of("blk.3.ffn_gate_up_exps.weight") is None
    # The tier selects with fullmatch; a longer name stays resident.
    assert sp.group_of("blk.3.ffn_gate_exps.weight.scale") == "ffn"
    assert sp.group_of("blk.3.ffn_up_shexp.weight") == "shared_experts"
    assert sp.group_of("blk.3.attn_kv_a_mqa.weight") == "attention"
    assert sp.group_of("blk.3.ssm_conv1d_q.weight") == "recurrent"
    assert sp.group_of("blk.3.ffn_gate_inp.weight") == "ffn"
    assert sp.group_of("blk.3.ffn_routed_up.weight") == "ffn"
    assert sp.group_of("token_embd.weight") == "embedding"
    assert sp.group_of("output_norm.weight") == "output"
    assert sp.group_of("rope_freqs.weight") == "other"


def test_model_plan_prices_experts_ring_and_reads(tmp_path):
    p = _mint_moe(tmp_path / "moe.gguf", layers=2, experts=8, used=2, big_layer=1)
    m = sp.model_plan(sp.scan_path(p))
    small = 3 * 8 * 64 * 64 * F16
    big = 3 * 8 * 128 * 64 * F16
    assert m.expert_bytes == small + big
    assert m.moe_layers == 2
    assert m.n_experts == 8 and m.experts_per_token == 2
    assert m.ring_bytes == 2 * big
    assert m.per_token_read_bytes == (small + big) * 2 // 8
    every = (2 * 32 * 64 + 2 * (64 * 64 + 8 * 64 + 16 * 64)) * F16
    assert m.every_token_bytes == every
    assert m.total_bytes == every + m.expert_bytes
    assert m.groups["shared_experts"] == 2 * 16 * 64 * F16
    assert m.groups["embedding"] == 32 * 64 * F16
    assert m.streamable
    assert m.kv_costs is not None and m.kv_bytes(1) > 0
    assert m.trained_ctx == 4096


def test_model_plan_prices_the_ring_of_a_fused_gate_up_file(tmp_path):
    kw = dict(layers=2, experts=8, used=2, big_layer=1)
    fused = sp.model_plan(sp.scan_path(
        _mint_moe(tmp_path / "fused.gguf", fused=True, **kw)))
    plain = sp.model_plan(sp.scan_path(_mint_moe(tmp_path / "plain.gguf", **kw)))
    assert fused.ring_bytes == plain.ring_bytes == 2 * 3 * 8 * 128 * 64 * F16


def test_model_plan_expert_count_from_shape(tmp_path):
    p = _mint_moe(tmp_path / "moe.gguf", experts=8, expert_count_kv=False)
    m = sp.model_plan(sp.scan_path(p))
    assert m.n_experts == 8
    assert m.experts_per_token is None
    assert m.per_token_read_bytes is None


def test_plan_path_none_for_dense(tmp_path):
    assert sp.plan_path(_mint_dense(tmp_path / "dense.gguf")) is None
    assert sp.plan_path(str(tmp_path / "missing.gguf")) is None
    got = sp.plan_path(_mint_moe(tmp_path / "moe.gguf"))
    assert got is not None and got[0].streamable


def test_ceiling_for_margin_and_reserve(monkeypatch):
    # Default stock ratios (3/4 on 128 GiB, 2/3 on 8/16 GiB): ceiling is ws itself.
    ram = 128 * GiB
    assert sp.ceiling_for(ram, ram * 0.75) == pytest.approx(ram * 0.75)
    for ram in (16 * GiB, 8 * GiB):
        assert sp.ceiling_for(ram, ram * 2 / 3) == pytest.approx(ram * 2 / 3)
    # Raised limits keep 0% margin; default reserve is 0.
    ram = 32 * GiB
    assert sp.ceiling_for(ram, ram * 0.84) == pytest.approx(ram * 0.84)
    ram = 8 * GiB
    assert sp.ceiling_for(ram, ram * 0.84) == pytest.approx(ram * 0.84)
    # Explicit server.reserve_gb binds when RAM - reserve < ws.
    from gmlx.memory import ceiling as mem_ceiling

    mem_ceiling.set_server_reserve_gb(2.0)
    assert sp.ceiling_for(ram, ram * 0.84) == pytest.approx(ram - 2e9)
    mem_ceiling.set_server_reserve_gb(0.0)
    # Raised limit leaving >= 32 GB outside (256 GiB at 229376 MB = 224 GiB) keeps 0 margin.
    ram = 256 * GiB
    assert sp.ceiling_for(ram, 224 * GiB) == pytest.approx(224 * GiB)


def test_weight_verdict_is_the_rule_box_plan_reads(flat_room, monkeypatch):
    """The fit of the weights alone: tables that bring the rest under the
    budget, the whole file under it, or neither. The catalog's rung state
    reads it with the file's table bytes; box_plan with what the load
    defers, and the two agree on the same model."""
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    ram, ws = 128 * GiB, 96 * GiB
    budget = int(ws * 0.9)
    table = 28_800_000_000
    total = 82_500_000_000 + table
    # Flash-Next-shaped: over the budget, under it without its table.
    assert sp.weight_verdict(total, table, budget, ram) == sp.VERDICT_TABLES
    assert sp.weight_verdict(total - table, 0, budget, ram) == sp.VERDICT_RESIDENT
    assert sp.weight_verdict(total, 0, budget, ram) is None
    # Under the budget with a table: the table is still read from the
    # file, unless GMLX_STREAM_PLE=0 keeps it.
    assert sp.weight_verdict(50e9, 10e9, budget, ram) == sp.VERDICT_TABLES
    with monkeypatch.context() as mp:
        mp.setenv("GMLX_STREAM_PLE", "0")
        assert sp.weight_verdict(50e9, 10e9, budget, ram) == sp.VERDICT_RESIDENT
    # An arch that holds its tables when the whole load fits holds them.
    assert sp.weight_verdict(50e9, 10e9, budget, ram,
                             arch="hy_v4_flash") == sp.VERDICT_RESIDENT
    # Under the budget but over by share of RAM: not resident.
    assert sp.weight_verdict(budget, 0, budget, int(budget / 0.99)) is None
    # The same answers through box_plan on the same inputs.
    for tb, verdict in ((table, sp.VERDICT_TABLES), (0, sp.VERDICT_STREAMS)):
        m = sp.ModelPlan(arch="qwen4exp", total_bytes=total,
                         expert_bytes=77_000_000_000, groups={}, moe_layers=48,
                         n_experts=512, experts_per_token=10,
                         ring_bytes=4_100_000_000, kv_costs=None,
                         trained_ctx=None, table_bytes=tb,
                         tables=((tb, "Q4_K"),) if tb else ())
        b = sp.box_plan(m, ram_bytes=ram, ws_bytes=ws,
                        max_buffer_bytes=int(0.63 * ram))
        assert b is not None and b.verdict == verdict


def test_flash_next_streams_from_32_gib_and_keeps_its_experts_from_128(
        monkeypatch):
    """Qwen3.8-Flash-Next UD-Q4_K_XL across the memory classes at the
    planner's working set and the default room: page_cache at 24 GiB,
    streams from 32 to 96, tables_from_file at 128 and resident from
    192. The table is read from the file on every class whose budget
    holds the rest but not the whole, and held where the whole fits. A
    walk that counted only resident and streams would find no class
    from 128 to 192 that holds its experts. The refresh script records
    this ladder as streams_from_gib. GMLX_STREAM_PLE=0 keeps the table:
    the model streams at 128 and is resident from 192."""
    from gmlx.memory.ceiling import working_set_for_ram

    for var in ("GMLX_STREAM_PLE", "GMLX_GOV_MARGIN", "GMLX_GOV_RESERVE_GB",
                "GMLX_DECODE_KV_RESERVE_GB", "GMLX_DECODE_PROCESS_GB",
                "GMLX_DECODE_RESIDENT_CACHE_GB", "GMLX_STREAM_CACHE_GB"):
        monkeypatch.delenv(var, raising=False)
    table = 28_800_000_000
    m = sp.ModelPlan(arch="qwen4exp", total_bytes=82_500_000_000 + table,
                     expert_bytes=77_000_000_000, groups={}, moe_layers=48,
                     n_experts=512, experts_per_token=10,
                     ring_bytes=4_100_000_000, kv_costs=None,
                     trained_ctx=None, table_bytes=table,
                     tables=((table, "Q4_K"),))
    def ladder(classes):
        out = {}
        for cls in classes:
            ram = cls * GiB
            b = sp.box_plan(m, ram_bytes=ram,
                            ws_bytes=working_set_for_ram(ram),
                            max_buffer_bytes=int(0.63 * ram))
            assert b is not None
            out[cls] = b.verdict
        return out

    assert ladder((16, 24, 32, 48, 64, 96, 128, 192, 256)) == {
        16: sp.VERDICT_TOO_BIG, 24: sp.VERDICT_PAGE_CACHE,
        32: sp.VERDICT_STREAMS, 48: sp.VERDICT_STREAMS,
        64: sp.VERDICT_STREAMS, 96: sp.VERDICT_STREAMS,
        128: sp.VERDICT_TABLES, 192: sp.VERDICT_RESIDENT,
        256: sp.VERDICT_RESIDENT}
    monkeypatch.setenv("GMLX_STREAM_PLE", "0")
    assert ladder((128, 192, 256)) == {
        128: sp.VERDICT_STREAMS, 192: sp.VERDICT_RESIDENT,
        256: sp.VERDICT_RESIDENT}


def _model(*, total, expert, ring=0):
    return sp.ModelPlan(arch="x", total_bytes=total, expert_bytes=expert,
                        groups={}, moe_layers=4, n_experts=64,
                        experts_per_token=8, ring_bytes=ring, kv_costs=None,
                        trained_ctx=None)


@pytest.fixture
def flat_room(monkeypatch):
    monkeypatch.setenv("GMLX_DECODE_KV_RESERVE_GB", "1")
    # The host overhead has its own test; zero here keeps the floor sums.
    monkeypatch.setenv("GMLX_DECODE_PROCESS_GB", "0")
    monkeypatch.setenv("GMLX_DECODE_RESIDENT_CACHE_GB", "0")
    monkeypatch.delenv("GMLX_STREAM_CACHE_GB", raising=False)
    monkeypatch.delenv("GMLX_GOV_MARGIN", raising=False)
    monkeypatch.delenv("GMLX_GOV_RESERVE_GB", raising=False)
    monkeypatch.delenv("GMLX_DECODE_RAM_FLOOR_GB", raising=False)
    monkeypatch.delenv("GMLX_DECODE_PAGECACHE_GB", raising=False)


def test_box_plan_verdicts(flat_room, monkeypatch):
    ram, ws = 60e9, 45e9
    ceiling = 45e9
    room = 1 * GiB
    floor = 6.5 * GiB          # 4 GiB base on a small box + 2.5 GiB page cache
    b = sp.box_plan(_model(total=10e9, expert=8e9), ram_bytes=ram, ws_bytes=ws)
    assert b.verdict == sp.VERDICT_RESIDENT
    assert b.room == KvRoom(room, 32768, 1, 0, 0, 0, priced=False,
                            pool_bytes=room)
    b = sp.box_plan(_model(total=250e9, expert=200e9), ram_bytes=ram, ws_bytes=ws)
    assert b.verdict == sp.VERDICT_TOO_BIG
    assert b.short_bytes == pytest.approx(50e9 + room - ceiling, abs=2)
    assert b.arena_bytes == 0
    b = sp.box_plan(_model(total=243.5e9, expert=200e9), ram_bytes=ram,
                    ws_bytes=ws)
    assert b.verdict == sp.VERDICT_PAGE_CACHE
    assert 0 < b.arena_bytes < GiB
    b = sp.box_plan(_model(total=220e9, expert=200e9, ring=5e9),
                    ram_bytes=ram, ws_bytes=ws)
    assert b.verdict == sp.VERDICT_STREAMS
    # The host floor fits in the RAM outside the ceiling, so the arena
    # does not pay it; the arena holds the ring's room and lends it at
    # each prefill.
    assert b.floor_bytes == floor and ram - ceiling > floor
    assert b.arena_bytes == pytest.approx(ceiling - 20e9 - room, abs=2)
    assert b.ring_shared_bytes == 5e9
    assert b.arena_share == pytest.approx(b.arena_bytes / 200e9)
    assert b.ring_fits
    monkeypatch.setenv("GMLX_RING_TIMESHARE", "0")
    b = sp.box_plan(_model(total=220e9, expert=200e9, ring=5e9),
                    ram_bytes=ram, ws_bytes=ws)
    assert b.arena_bytes == pytest.approx(ceiling - 20e9 - room - 5e9, abs=2)
    assert b.ring_shared_bytes == 0
    monkeypatch.delenv("GMLX_RING_TIMESHARE")
    b = sp.box_plan(_model(total=220e9, expert=200e9, ring=30e9),
                    ram_bytes=ram, ws_bytes=ws)
    assert b.verdict == sp.VERDICT_STREAMS and not b.ring_fits
    # A ring that does not fit is not built, so it takes nothing.
    assert b.arena_bytes == pytest.approx(ceiling - 20e9 - room, abs=2)


def ds41_plan(table=135_172_021_600, kind="Q5_K"):
    """DeepSeek-V4.1-Flash 1017 as its header prices it: 165.3 GB beside
    its engram table, 135.2 GB at UD-IQ2_XXS's Q5_K."""
    return sp.ModelPlan(arch="deepseek41", total_bytes=165_297_594_816 + table,
                        expert_bytes=156_881_387_520, groups={}, moe_layers=40,
                        n_experts=384, experts_per_token=6,
                        ring_bytes=9_272_033_280, kv_costs=None,
                        trained_ctx=None, table_bytes=table,
                        tables=((table, kind),))


# The boxes' working sets, with Metal's buffer cap at 0.63 of RAM: a
# 256 GB Studio at the default 75%, this 128 GB M5 Max as Metal reports
# it, and a 512 GB Studio.
STUDIO = dict(ram_bytes=256 * GiB, ws_bytes=192 * GiB,
              max_buffer_bytes=int(0.63 * 256 * GiB))
M5_MAX = dict(ram_bytes=128 * GiB, ws_bytes=120_259_084_288,
              max_buffer_bytes=int(0.63 * 128 * GiB))
STUDIO_512 = dict(ram_bytes=512 * GiB, ws_bytes=384 * GiB,
                  max_buffer_bytes=int(0.63 * 512 * GiB))
MXFP8 = 768_022_850 * 264


def test_a_table_that_brings_the_load_under_keeps_the_experts(flat_room,
                                                              monkeypatch):
    """On a 256 GB Studio the 165.3 GB DeepSeek-V4.1 keeps once its table
    is read from the file fit the 185.5 GB budget, so it loads with its
    experts in memory, and --stream-experts streams them. On a 128 GB M5
    Max they do not fit, and the experts stream."""
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    m = ds41_plan()
    b = sp.box_plan(m, **STUDIO)
    assert b is not None and b.verdict == sp.VERDICT_TABLES
    assert sp.box_lines(m, b)[1:] == [
        "tables 135.2 GB read from the file; the other 165.3 GB fit the "
        "185.5 GB resident budget",
        "=> loads with its experts in memory; --stream-experts streams them"]
    assert sp.box_summary(m, b) == (
        "tables 135.2 GB read from the file, experts in memory (165.3 GB "
        "under the 185.5 GB budget)")
    b = sp.box_plan(m, **M5_MAX)
    assert b is not None and b.verdict == sp.VERDICT_STREAMS
    assert sp.box_lines(m, b)[-1] == (
        "=> streams with --stream-experts (server: stream: experts)")
    monkeypatch.setenv("GMLX_STREAM_PLE", "0")
    b = sp.box_plan(m, **STUDIO)
    assert b is not None and b.verdict == sp.VERDICT_STREAMS


def test_a_table_no_array_holds_keeps_the_experts_without_the_flag(
        flat_room, monkeypatch):
    """A table past the buffer ceiling, or MXFP8 on an mlx-kquant without
    the codec, is read from the file even with GMLX_STREAM_PLE=0, which
    keeps a table an array can hold in memory. The other bytes fit, so
    the load keeps its experts in memory, and --stream-experts streams
    them, as the loader does."""
    import gmlx.stream.table_pread as tpr

    lines = ["=> loads with its experts in memory; --stream-experts "
             "streams them"]
    # The MXFP8 table is past the 256 GB Studio's 173.2 GB ceiling.
    m = ds41_plan(MXFP8, "MXFP8")
    monkeypatch.setenv("GMLX_STREAM_PLE", "0")
    b = sp.box_plan(m, **STUDIO)
    assert b is not None and b.verdict == sp.VERDICT_TABLES
    assert sp.box_lines(m, b)[1:] == [
        "tables 202.8 GB read from the file; the other 165.3 GB fit the "
        "185.5 GB resident budget"] + lines
    # The table is under a 512 GB Studio's ceiling and the whole model
    # under its 371.1 GB budget, but an mlx-kquant without MXFP8 holds no
    # such table.
    monkeypatch.setattr(tpr, "_kq_has", lambda codec: codec != "mxfp8")
    b = sp.box_plan(m, **STUDIO_512)
    assert b is not None and b.verdict == sp.VERDICT_TABLES
    assert sp.box_lines(m, b)[1:] == [
        "tables 202.8 GB read from the file; the other 165.3 GB fit the "
        "371.1 GB resident budget"] + lines
    monkeypatch.setattr(tpr, "_kq_has", lambda codec: True)
    b = sp.box_plan(m, **STUDIO_512)
    assert b is not None and b.verdict == sp.VERDICT_RESIDENT
    # Without the switch the table is read from the file there too.
    monkeypatch.delenv("GMLX_STREAM_PLE")
    b = sp.box_plan(m, **STUDIO_512)
    assert b is not None and b.verdict == sp.VERDICT_TABLES


def test_a_table_gathered_per_layer_that_brings_the_load_under_keeps_the_experts(
        flat_room, monkeypatch):
    """Qwen3.8-Flash-Next UD-Q4_K_XL on a 128 GB M5 Max: 111.3 GB, its
    28.8 GB per-layer embedding table gathered per layer on the CPU
    stream. The other 82.5 GB fit the 108.2 GB budget, so it loads with
    its experts in memory, as the install's ladder does."""
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    table = 28_800_000_000
    m = sp.ModelPlan(arch="qwen4exp", total_bytes=82_500_000_000 + table,
                     expert_bytes=77_000_000_000, groups={}, moe_layers=48,
                     n_experts=512, experts_per_token=10,
                     ring_bytes=4_100_000_000, kv_costs=None,
                     trained_ctx=None, table_bytes=table,
                     tables=((table, "Q4_K"),))
    b = sp.box_plan(m, **M5_MAX)
    assert b is not None and b.verdict == sp.VERDICT_TABLES
    assert sp.box_lines(m, b)[1:] == [
        "tables 28.8 GB read from the file; the other 82.5 GB fit the "
        "108.2 GB resident budget",
        "=> loads with its experts in memory; --stream-experts streams them"]
    # GMLX_STREAM_PLE=0 holds the table: past the budget, in RAM.
    monkeypatch.setenv("GMLX_STREAM_PLE", "0")
    b = sp.box_plan(m, **M5_MAX)
    assert b is not None and b.verdict == sp.VERDICT_STREAMS
    assert b.past_budget


def test_the_plan_holds_an_f8_table_while_the_whole_load_fits(monkeypatch):
    """Hy4-flash's 63.4 GB F8_E4M3 engram table, as the loader places it:
    held when the whole load fits, read from the file when it is over or
    no buffer holds it. ``tables: memory`` holds an F8 table on any arch."""
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    table = 63_360_615_936

    def plan(arch):
        return sp.ModelPlan(arch=arch, total_bytes=129_800_000_000 + table,
                            expert_bytes=120_000_000_000, groups={},
                            moe_layers=41, n_experts=512, experts_per_token=16,
                            ring_bytes=0, kv_costs=None, trained_ctx=None,
                            table_bytes=table, tables=((table, "F8_E4M3"),))

    hy, total = plan("hy_v4_flash"), 129_800_000_000 + table
    cap = 160 * GiB
    assert sp._deferred(hy, total, cap) == 0
    assert sp._deferred(hy, total - 1, cap) == table
    assert sp._deferred(hy, total, table - 1) == table
    ds = plan("deepseek41")
    assert sp._deferred(ds, total, cap) == table
    monkeypatch.setenv("GMLX_STREAM_PLE", "memory")
    assert sp._deferred(ds, total, cap) == 0
    monkeypatch.setenv("GMLX_STREAM_PLE", "disk")
    assert sp._deferred(hy, total, cap) == table


def test_the_plan_leaves_out_the_nextn_blocks(tmp_path):
    """A NextN block loads only into a drafter: the plan prices what the
    text load holds, as the loader and discovery do."""
    from gmlx.load.discovery import text_tensor_bytes

    p = _mint_moe(tmp_path / "m.gguf", layers=3, nextn_block=2)
    m = sp.model_plan(sp.scan_path(p))
    assert m.total_bytes == text_tensor_bytes(p)
    assert m.moe_layers == 2
    assert m.expert_bytes == 2 * 3 * 8 * 64 * 64 * F16


@pytest.fixture
def priced_room(monkeypatch):
    """A priced room on a 128 GiB box: 1 GB of KV, 6 GB of scores at a
    120 GB working set, and the 1 GB floor of the admission reserve."""
    import gmlx.serve.mem_preflight as mp

    for k in ("GMLX_DECODE_KV_RESERVE_GB", "GMLX_DECODE_PROCESS_GB",
              "GMLX_DECODE_RESIDENT_CACHE_GB", "GMLX_STREAM_CACHE_GB",
              "GMLX_GOV_MARGIN", "GMLX_GOV_RESERVE_GB",
              "GMLX_DECODE_RAM_FLOOR_GB", "GMLX_DECODE_PAGECACHE_GB",
              "GMLX_PREFILL_SCORE_CAP_GB", "GMLX_ADMIT_RESERVE_GB",
              "GMLX_RING_TIMESHARE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(mp, "prompt_kv_bytes", lambda costs, n: 1e9)
    return 128 * GiB, 120e9


def _chunked(activation, **kw):
    import dataclasses

    return dataclasses.replace(_model(**kw), kv_costs=((1, 1),),
                               activation_bytes=activation)


def test_validate_judges_a_resident_moe_beside_its_own_prefill_chunk(
        priced_room, monkeypatch):
    """A MoE kept in memory prefills at its resident step: validate's live
    check keeps that chunk's room, 8 GiB under the streamed chunk's, so a
    set that fits beside it reads as kept."""
    import dataclasses

    from gmlx.stream import budget

    ram, ws = priced_room
    m = dataclasses.replace(_chunked(10 * GiB, total=80e9, expert=60e9),
                            resident_activation_bytes=2 * GiB)
    b = sp.box_plan(m, ram_bytes=ram, ws_bytes=ws)
    assert b.verdict == sp.VERDICT_RESIDENT
    room = sp.resident_room(m, b)
    assert room.bytes == b.room.bytes - 8 * GiB
    keep = budget.wire_keep_bytes(room.bytes)
    monkeypatch.setattr(budget, "unwired_ram_bytes",
                        lambda: int(80e9 + keep + GiB))
    check = sp.live_check(m, b)
    assert check.fits and sp.live_line(check, b, m) == sp.LIVE_RESIDENT


def test_box_plan_prices_the_chunk_the_pool_and_the_host(priced_room,
                                                         monkeypatch):
    """The room holds one chunk's activations and the pool beside it.
    The host floor and the host overhead live outside MLX: on a 128 GiB
    box the RAM past the ceiling holds both at the stock and the raised
    GPU limit, so they leave the arena alone, and only what they need
    past that RAM comes out of it."""
    ram, ws = priced_room
    m = _chunked(3 * GiB, total=220e9, expert=200e9, ring=5e9)
    b = sp.box_plan(m, ram_bytes=ram, ws_bytes=ws)
    assert b.room.priced and b.room.activation_bytes == 3 * GiB
    assert b.host_bytes == 10 * GiB
    assert b.verdict == sp.VERDICT_STREAMS and b.ring_shared_bytes == 5e9
    assert "host overhead 10.7 GB" in sp.box_lines(m, b)[0]
    assert sp.to_dict(m, b)["box"]["host_bytes"] == 10 * GiB
    # At 128 GiB with raised 112 GiB limit: 16 GiB outside < floor+host (17.2 GiB),
    # so the stock 0.75 * ram limit holds both outside the ceiling.
    b_stock = sp.box_plan(m, ram_bytes=ram, ws_bytes=0.75 * ram)
    base = b_stock.arena_bytes
    monkeypatch.setenv("GMLX_DECODE_RESIDENT_CACHE_GB", "1")
    again = sp.box_plan(m, ram_bytes=ram, ws_bytes=0.75 * ram)
    assert again.arena_bytes == base
    monkeypatch.delenv("GMLX_DECODE_RESIDENT_CACHE_GB")
    # A host overhead past the RAM outside the ceiling: the excess comes
    # out of the arena, byte for byte.
    outside = ram - b_stock.ceiling_bytes - b_stock.floor_bytes
    monkeypatch.setenv("GMLX_DECODE_PROCESS_GB", "0")
    monkeypatch.setenv("GMLX_DECODE_RESIDENT_CACHE_GB", str(outside / GiB + 5))
    over = sp.box_plan(m, ram_bytes=ram, ws_bytes=0.75 * ram)
    assert over.arena_bytes == pytest.approx(base - 5 * GiB, abs=2)


def test_a_chunk_past_the_ceiling_still_streams_without_an_arena(priced_room):
    """The fit leaves the chunk out: with no arena the chunk takes RAM the
    page cache gives back, so a chunk too big for the ceiling costs the
    arena and the ring, not the verdict."""
    ram, ws = priced_room
    b = sp.box_plan(_chunked(115 * GiB, total=220e9, expert=200e9, ring=5e9),
                    ram_bytes=ram, ws_bytes=ws)
    assert b.room.bytes > b.ceiling_bytes
    assert b.room.fit_bytes == pytest.approx(8e9)
    assert b.verdict == sp.VERDICT_PAGE_CACHE
    assert b.arena_bytes == 0 and not b.ring_fits and b.short_bytes == 0
    b = sp.box_plan(_chunked(40 * GiB, total=235e9, expert=120e9),
                    ram_bytes=ram, ws_bytes=ws)
    assert b.verdict == sp.VERDICT_TOO_BIG
    assert b.short_bytes == pytest.approx(115e9 + 8e9 - b.ceiling_bytes, abs=2)


def test_box_plan_arena_capped_at_experts(flat_room, monkeypatch):
    # A MoE file over RAM whose experts still fit under the ceiling.
    from gmlx.memory import ceiling as mem_ceiling

    mem_ceiling.set_server_reserve_gb(1.0)
    monkeypatch.setenv("GMLX_DECODE_RAM_FLOOR_GB", "1")
    monkeypatch.setenv("GMLX_DECODE_PAGECACHE_GB", "0")
    b = sp.box_plan(_model(total=52e9, expert=20e9), ram_bytes=60e9, ws_bytes=60e9)
    assert b.verdict == sp.VERDICT_STREAMS
    assert b.arena_bytes == 20e9 and b.arena_share == 1.0


def test_box_plan_none_without_a_box(monkeypatch):
    import gmlx.load.memfit as memfit
    import gmlx.memory.ceiling as cap
    monkeypatch.setattr(cap, "working_set_bytes", lambda: None)
    monkeypatch.setattr(memfit, "total_ram_bytes", lambda: None)
    assert sp.box_plan(_model(total=10, expert=5)) is None


def test_lines_and_dict(flat_room):
    ram, ws = 60e9, 45e9
    m = _model(total=220e9, expert=200e9, ring=30e9)
    b = sp.box_plan(m, ram_bytes=ram, ws_bytes=ws)
    lines = sp.box_lines(m, b)
    assert lines[0].startswith("this Mac: 56 GB RAM, ceiling 45.0 GB, KV room 1.1 GB (flat")
    assert "decode arena" in lines[1] and "a cold token reads about 25.0 GB" in lines[1]
    assert lines[2].startswith("prefill ring 30.0 GB exceeds the arena")
    assert lines[-1].startswith("=> streams with --stream-experts")
    assert "cannot stream" in sp.box_lines(
        m, sp.box_plan(_model(total=250e9, expert=200e9), ram_bytes=ram, ws_bytes=ws))[-1]
    assert "page cache" in sp.box_lines(
        m, sp.box_plan(_model(total=243.5e9, expert=200e9), ram_bytes=ram, ws_bytes=ws))[-1]
    assert "streaming is optional" in sp.box_lines(
        m, sp.box_plan(_model(total=10e9, expert=8e9), ram_bytes=ram, ws_bytes=ws))[-1]
    assert sp.model_line(m).startswith("every-token weights 20.0 GB, routed experts 200.0 GB (4 layers, 64 experts, 8 per token), prefill ring 30.0 GB")
    assert sp.share_text(0.004) == " (under 1% of the experts)"
    assert sp.share_text(0.23) == " (23% of the experts)"
    d = sp.to_dict(m, b)
    json.dumps(d)
    assert d["every_token_bytes"] == 20e9 and d["box"]["verdict"] == "streams"
    assert d["box"]["room"]["priced"] is False
    assert sp.to_dict(m, None)["box"] is None


def _scan(path, tensors, kv=None):
    from types import SimpleNamespace

    return SimpleNamespace(
        path=path, kv=kv or {"general.architecture": "llama"},
        tensors=[SimpleNamespace(name=n, nbytes=b, shape=(1, 1, 8))
                 for n, b in tensors])


def test_ring_is_the_runtime_formula():
    # Per-kind maxima across layers, over layers with all three kinds:
    # the same rule prefill_feeder.ring_bytes applies to the offsets.
    m = sp.model_plan([_scan("a", [
        ("blk.0.ffn_gate_exps.weight", 10), ("blk.0.ffn_up_exps.weight", 10),
        ("blk.0.ffn_down_exps.weight", 50),
        ("blk.1.ffn_gate_exps.weight", 40), ("blk.1.ffn_up_exps.weight", 40),
        ("blk.1.ffn_down_exps.weight", 10),
        ("blk.2.ffn_gate_exps.weight", 90),            # incomplete layer
        ("blk.0.attn_q.weight", 7)])])
    assert m.ring_bytes == 2 * (40 + 40 + 50)
    assert m.moe_layers == 3 and m.expert_bytes == 250
    assert m.every_token_bytes == 7 and m.n_experts == 8
