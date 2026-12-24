"""MLX buffer-cache policy: precedence, auto engagement, shard sizing."""

import os

import numpy as np
import pytest

import gmlx.serve.memory as sm

GIB = sm.GIB
WS = 120 * GIB


def _resolve(monkeypatch, env=None, cfg=None, weights=0, ws=WS):
    import gmlx.memory.ceiling as mem_ceiling

    if env is None:
        monkeypatch.delenv("GMLX_CACHE_LIMIT_GB", raising=False)
    else:
        monkeypatch.setenv("GMLX_CACHE_LIMIT_GB", env)
    monkeypatch.setattr(mem_ceiling, "model_weight_bytes",
                        lambda p, stream=None: weights)
    return sm.resolve_cache_limit(cfg, ["m.gguf"], ws)


def test_env_wins_over_config_and_auto(monkeypatch):
    limit, src = _resolve(monkeypatch, env="8", cfg=4.0, weights=100 * GIB)
    assert limit == 8 * GIB and src == "env"


def test_env_zero_disables_cache(monkeypatch):
    # MLX semantics preserved: 0 = no buffer cache at all.
    limit, src = _resolve(monkeypatch, env="0")
    assert limit == 0 and src == "env"


@pytest.mark.parametrize("word", ["off", "none", "unlimited", "-1"])
def test_env_unlimited_suppresses_auto(monkeypatch, word):
    limit, src = _resolve(monkeypatch, env=word, weights=100 * GIB)
    assert limit is None and src == "env"


def test_config_key_applies(monkeypatch):
    limit, src = _resolve(monkeypatch, cfg=6.5)
    assert limit == int(6.5 * GIB) and src == "config"


def test_config_negative_forces_unlimited(monkeypatch):
    limit, src = _resolve(monkeypatch, cfg=-1.0, weights=100 * GIB)
    assert limit is None and src == "config"


def test_auto_engages_under_pressure(monkeypatch):
    # 85 GiB weights on a 120 GiB ws (the 122B case): quarter-slack ~8.75 GiB.
    limit, src = _resolve(monkeypatch, weights=85 * GIB)
    assert limit == int(0.25 * 35 * GIB)
    assert src.startswith("auto")


def test_auto_bounded_with_slack(monkeypatch):
    # 25 GiB weights (gemma-31b): no pressure, but the cache is still
    # bounded. MLX's default cache limit is the memory limit (1.5x the
    # working set); an unbounded cache held 27-48 GB of wired freed
    # buffers on an 8B model and walked a 128 GB box into a panic.
    limit, src = _resolve(monkeypatch, weights=25 * GIB)
    assert limit is not None and 4 * GIB <= limit <= 12 * GIB
    assert src.startswith("auto")


def test_auto_clamps():
    # Barely over the pressure line -> huge slack quarter clamps to the ceiling.
    assert sm.auto_cache_limit_bytes(200 * GIB, 121 * GIB) == 12 * GIB
    # Nearly no slack -> floor.
    assert sm.auto_cache_limit_bytes(100 * GIB, 99 * GIB) == 4 * GIB
    # No pressure: 5% of the working set, same clamp.
    assert sm.auto_cache_limit_bytes(120 * GIB, 25 * GIB) == 6 * GIB
    assert sm.auto_cache_limit_bytes(40 * GIB, 5 * GIB) == 4 * GIB
    assert sm.auto_cache_limit_bytes(400 * GIB, 5 * GIB) == 12 * GIB
    # Unknown working set: nothing to bound against.
    assert sm.auto_cache_limit_bytes(0, 0) is None


def test_weight_bytes_sums_shards(monkeypatch, tmp_path):
    a = tmp_path / "m-00001-of-00002.gguf"
    b = tmp_path / "m-00002-of-00002.gguf"
    a.write_bytes(b"x" * 100)
    b.write_bytes(b"y" * 50)
    assert sm.model_weight_bytes(str(a)) == 150


@pytest.mark.parametrize("untracked, capped, table_type", [
    (True, True, "IQ4_NL"), (False, True, "IQ4_NL"), (True, True, "F16"),
    (True, False, "IQ4_NL")])
def test_weight_bytes_leave_out_a_table_mlx_never_wires(
        monkeypatch, tmp_path, untracked, capped, table_type):
    """The auto cache limit sizes against the bytes a load can wire. A
    table a served load maps outside MLX's tracker, in a process under
    the wired cap, is never wired, so it comes off the file; with an
    mlx-kquant that maps it tracked, it counts, and so does an F16 table,
    which the loader casts into a buffer of its own, and any table in a
    process not under the cap."""
    gguf = pytest.importorskip("gguf")
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.stream.table_stream as ts

    a = str(tmp_path / "m.gguf")
    w = gguf.GGUFWriter(a, "qwen4exp")
    if table_type == "F16":
        w.add_tensor("per_layer_token_embd.weight",
                     np.zeros((64, 32), np.float16),
                     raw_dtype=gguf.GGMLQuantizationType.F16)
    else:
        w.add_tensor("per_layer_token_embd.weight",
                     np.zeros((64, 18), np.uint8),
                     raw_dtype=gguf.GGMLQuantizationType.IQ4_NL)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    table = 64 * (64 if table_type == "F16" else 18)
    whole = os.path.getsize(a)
    monkeypatch.setattr(ts, "untracked_tables_supported", lambda: untracked)
    monkeypatch.setattr(ts, "tables_stream_for_sure",
                        lambda p, env=None, forced=False, latched=None: True)
    monkeypatch.setattr(mem_ceiling, "_CAP", capped)
    left_out = untracked and capped and table_type != "F16"
    assert sm.model_weight_bytes(a) == whole - (table if left_out else 0)


@pytest.mark.parametrize("capped", [True, False])
def test_weight_bytes_leave_out_a_table_no_array_holds(
        monkeypatch, tmp_path, capped):
    """A plain E4M3 table (Hy4-flash) that a load reads from the file is
    never mapped, so it comes off the file in any process. Counted, the
    63 GB table put the cache limit of a model on its floor. A load that
    fits holds it in memory, but a reclaim drops it for room, so a serve
    prices it as room, as main does: only ``tables: memory``, which pins
    it, and a run or chat, which reclaim nothing, count it."""
    from helpers import mint_type43_gguf

    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.serve.capacity as capacity
    import gmlx.stream.table_stream as ts

    a = str(tmp_path / "m.gguf")
    mint_type43_gguf(
        a, [("per_layer_token_embd.weight", (8, 64), "F8_E4M3", None)],
        arch="hy_v4_flash")
    whole, table = os.path.getsize(a), 8 * 64
    monkeypatch.setattr(mem_ceiling, "_CAP", capped)
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    assert capacity.ram_table_bytes(a) == table
    assert capacity.reclaimable_table_bytes(a) == table
    assert sm.model_weight_bytes(a) == whole - table
    assert sm.model_weight_bytes(a, None, None, False) == whole
    # A figure of the file and the caller's placement: the stream flag
    # the last load latched does not reach it, and a stream placement
    # reads the table from the file.
    monkeypatch.setattr(ts, "_FORCED", True)
    assert capacity.ram_table_bytes(a) == table
    assert sm.model_weight_bytes(a, None, None, False) == whole
    monkeypatch.setattr(ts, "_FORCED", False)
    assert capacity.ram_table_bytes(a, latched=True) == 0
    assert sm.model_weight_bytes(a, "experts", None, False) == whole - table
    monkeypatch.setenv("GMLX_STREAM_PLE", "disk")
    assert sm.model_weight_bytes(a, None, None, False) == whole - table
    # The model's own tables key wins over the shell's, at the start too.
    own = {"GMLX_STREAM_PLE": "auto"}
    assert capacity.ram_table_bytes(a, env=own) == table
    assert sm.model_weight_bytes(a, None, own, False) == whole
    assert sm.model_weight_bytes(a, None, own) == whole - table
    monkeypatch.delenv("GMLX_STREAM_PLE")
    disk = {"GMLX_STREAM_PLE": "disk"}
    assert capacity.ram_table_bytes(a, env=disk) == 0
    assert sm.model_weight_bytes(a, None, disk) == whole - table
    # Pinned, the table is a weight.
    pinned = {"GMLX_STREAM_PLE": "memory"}
    assert capacity.reclaimable_table_bytes(a, env=pinned) == 0
    assert sm.model_weight_bytes(a, None, pinned) == whole


@pytest.mark.parametrize("capped", [True, False])
def test_weight_bytes_leave_out_read_ahead_tables_deferred_to_pread(
        monkeypatch, tmp_path, capped):
    """A read-ahead arch's mappable lookup table (DeepSeek-V4.1 engram) that
    ``table_pread.deferred_tables`` skips at wire load and reads from disk is
    never mapped or wired, so ``model_weight_bytes`` must exclude it even when
    not under the wired cap; otherwise auto cache sizing hits its 4 GiB floor."""
    gguf = pytest.importorskip("gguf")
    import gmlx.device as device
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.serve.capacity as capacity
    import gmlx.stream.table_stream as ts
    from gmlx.load.discovery import text_tensor_bytes

    a = str(tmp_path / "ds41.gguf")
    w = gguf.GGUFWriter(a, "deepseek41")
    w.add_tensor("token_embd.weight", np.zeros((64, 32), np.float16),
                 raw_dtype=gguf.GGMLQuantizationType.F16)
    w.add_tensor("per_layer_token_embd.weight", np.zeros((256, 18), np.uint8),
                 raw_dtype=gguf.GGMLQuantizationType.IQ4_NL)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    table = 256 * 18
    whole = os.path.getsize(a)
    text = text_tensor_bytes(a)
    assert text and text > table

    monkeypatch.setattr(mem_ceiling, "_CAP", capped)
    monkeypatch.setattr(ts, "_FORCED", False)
    monkeypatch.setattr(ts, "_FOR_MEMORY", set())
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.delenv("GMLX_CACHE_LIMIT_GB", raising=False)
    monkeypatch.delenv("GMLX_TABLE_MAX_BUFFER", raising=False)

    # Whole model over budget, rest fits without the engram table.
    monkeypatch.setattr(device, "stream_budget_bytes",
                        lambda: text - table + 1024)
    assert capacity.pread_table_bytes(a) == table
    assert sm.model_weight_bytes(a) == whole - table
    assert sm.model_weight_bytes(a, None, None, False) == whole - table
    # A prior load's stream latch must not hide the pread offload.
    monkeypatch.setattr(ts, "_FORCED", True)
    assert sm.model_weight_bytes(a) == whole - table
    monkeypatch.setattr(ts, "_FORCED", False)

    # Auto cache limit sees resident weights (whole - table), not whole file.
    ws = int((whole - table) / 0.77)  # ~77% pressure, well under 100%
    monkeypatch.setattr(mem_ceiling, "_AUTO_FLOOR", 0)
    monkeypatch.setattr(mem_ceiling, "_AUTO_CEIL", ws)
    lim, src = sm.resolve_cache_limit(None, [(a, None, None)], ws)
    assert lim == sm.auto_cache_limit_bytes(ws, whole - table)
    assert "auto:" in src

    # GMLX_STREAM_PLE=0 keeps the table resident, so the whole file counts.
    assert sm.model_weight_bytes(a, None, {"GMLX_STREAM_PLE": "0"}) == whole

    # When the whole model fits, tables: memory holds it; auto still offloads.
    monkeypatch.setattr(device, "stream_budget_bytes", lambda: text + 1024)
    assert sm.model_weight_bytes(a) == whole - table
    assert sm.model_weight_bytes(a, None, {"GMLX_STREAM_PLE": "memory"}) == whole

    # Without a budget (CPU-only) or when even the rest exceeds the budget,
    # unflagged auto does not defer mappable tables to pread.
    monkeypatch.setattr(device, "stream_budget_bytes", lambda: None)
    assert sm.model_weight_bytes(a) == whole
    monkeypatch.setattr(device, "stream_budget_bytes",
                        lambda: text - table - 1)
    assert sm.model_weight_bytes(a) == whole

    # Under forced stream without the wired cap, load_gguf maps the table
    # tracked rather than deferring to pread, so it counts.
    if not capped:
        monkeypatch.setattr(device, "stream_budget_bytes",
                            lambda: text - table + 1024)
        assert sm.model_weight_bytes(a, "experts", None, False) == whole


def test_the_start_cache_limit_reads_each_model_under_its_tables_key(
        monkeypatch):
    """The start's cache limit prices each model under its own tables key,
    never the shell's."""
    from types import SimpleNamespace

    import gmlx.config as config_mod
    import gmlx.memory.ceiling as mem_ceiling

    seen = []
    monkeypatch.delenv("GMLX_CACHE_LIMIT_GB", raising=False)
    monkeypatch.setattr(config_mod, "SHELL_STREAM_PLE", "disk")
    monkeypatch.setattr(mem_ceiling, "model_weight_bytes",
                        lambda p, stream=None, env=None: seen.append(
                            (p, stream, env)) or 0)
    monkeypatch.setattr(mem_ceiling, "working_set_bytes", lambda: 0)
    cfg = SimpleNamespace(cache_limit_gb=None, models={
        "a": SimpleNamespace(path="a.gguf", stream=None, tables="memory"),
        "b": SimpleNamespace(path="b.gguf", stream="experts", tables=None)})
    sm.apply_cache_limit(cfg)
    assert seen == [("a.gguf", None, {"GMLX_STREAM_PLE": "memory"}),
                    ("b.gguf", "experts", {"GMLX_STREAM_PLE": "disk"})]


def test_a_wired_cap_of_zero_keeps_the_cache_bounded(monkeypatch):
    """A cap of 0 (the memory wired outside the server leaves the RAM
    term nothing) is a known cap, not an unknown working set. The auto
    cache limit stays bounded, sized from the working set; the room a
    drained batch leaves reads as none rather than unknown; and the MLX
    memory limit stays MLX's own instead of 0, under which every
    allocation would empty the cache and every eval wait for the GPU."""
    import mlx.core as mx

    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.serve.capacity as capacity
    import gmlx.serve.mem_preflight as mp
    from gmlx.stream import installs

    import gmlx.stream.table_stream as ts

    monkeypatch.delenv("GMLX_CACHE_LIMIT_GB", raising=False)
    monkeypatch.setattr(mem_ceiling, "working_set_bytes", lambda: 48e9)
    monkeypatch.setattr(mem_ceiling, "wired_cap_bytes",
                        lambda ws=None, m=None: 0.0)
    monkeypatch.setattr(mem_ceiling, "note_outside_wired", lambda: 0.0)
    monkeypatch.setattr(ts, "predicts_untracked", lambda *a, **k: True)
    monkeypatch.setattr(mem_ceiling, "_CAP", None)
    # The clamp the install wraps around it goes when the test ends.
    monkeypatch.setattr(mx, "set_wired_limit", mx.set_wired_limit)
    limits: list = []
    monkeypatch.setattr(mx, "set_cache_limit", lambda n: limits.append(n) or 0)
    mlx_limit = mx.get_memory_limit()
    # The start decides the cap, then sets the cache limit.
    assert capacity.decide_cap([("/m/Flash-Next-Q4.gguf", None)])
    assert mx.get_memory_limit() == mlx_limit
    sm.apply_local_cache_limit([])
    assert limits == [sm.auto_cache_limit_bytes(48e9, 0)]
    monkeypatch.setattr(mem_ceiling, "untracked_weight_bytes", lambda: 0.0)
    monkeypatch.setattr(installs, "_ARENAS", [])
    drained = mp.available_drained_bytes()
    assert drained is not None and drained <= 0


def test_weight_bytes_hf_ref_is_zero():
    assert sm.model_weight_bytes("hf:org/repo/file.gguf") == 0
    assert sm.model_weight_bytes("/nonexistent/m.gguf") == 0
