"""Boot capacity table: frontier math, ceilings, gates, consumers."""

from gmlx.memory import policy as _mem_policy
from gmlx.memory import ceiling as _mem_ceiling
import pytest

import gmlx.serve.capacity as cap

GB = 1e9

CFG = {
    "num_hidden_layers": 10,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "head_dim": 64,
    "max_position_embeddings": 65536,
}
BPT = 2 * 8 * 64 * 2 * 10  # 20480 B/token across layers


@pytest.fixture
def rig(monkeypatch, tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"x")
    import gmlx.commands.tool_preflight as tp

    box = {"ws": 20.0 * GB, "max_buffer": 0.0, "resource_limit": 499000}

    def set_rig(weights_gb: float, ws_gb: float = 20.0,
                max_buffer_gb: float = 0.0, cfg=CFG):
        box["ws"] = ws_gb * GB
        box["max_buffer"] = max_buffer_gb * GB
        monkeypatch.setattr(tp, "_shards", lambda p: [str(f)])
        monkeypatch.setattr(cap.os.path, "getsize",
                            lambda p: int(weights_gb * GB))
        monkeypatch.setattr(tp, "_synth_config", lambda p: dict(cfg))
        import gmlx.memory.ceiling as mem_ceiling

        monkeypatch.setattr(mem_ceiling, "wired_limit_mb", lambda: 0)
        monkeypatch.setattr(mem_ceiling, "working_set_bytes", lambda: box["ws"])
        import mlx.core as mx
        monkeypatch.setattr(mx, "device_info", lambda: {
            "max_recommended_working_set_size": box["ws"],
            "max_buffer_length": box["max_buffer"],
            "resource_limit": box["resource_limit"]})
        monkeypatch.setattr(_mem_policy, "admit_reserve_bytes",
                            lambda ws, gen=None: 1.0 * GB)
        return str(f)

    monkeypatch.delenv("GMLX_OVERCOMMIT", raising=False)
    yield set_rig
    cap.clear_table()


def test_working_set_for_ram_and_the_reserve(monkeypatch):
    """The planner's working set is 2/3 of RAM under 64 GiB and 3/4 from
    it, and the budget still reads it. The reserve defaults to 0 (off) and
    is set via server.reserve_gb or deprecated GMLX_GOV_RESERVE_GB."""
    import gmlx.memory.ceiling as mem_ceiling

    monkeypatch.delenv("GMLX_GOV_RESERVE_GB", raising=False)
    monkeypatch.delenv("GMLX_GOV_MARGIN", raising=False)
    mem_ceiling.set_server_reserve_gb(0.0)
    GiB = 1 << 30
    assert cap.working_set_for_ram(8 * GiB) == pytest.approx(8 * GiB * 2 / 3)
    assert cap.working_set_for_ram(32 * GiB) == pytest.approx(32 * GiB * 2 / 3)
    assert cap.working_set_for_ram(64 * GiB) == pytest.approx(64 * GiB * 3 / 4)
    assert cap.working_set_for_ram(128 * GiB) == pytest.approx(128 * GiB * 3 / 4)
    for ram in (16 * GiB, 128 * GiB):
        ws_ram = cap.working_set_for_ram(ram)
        assert cap.ram_budget_bytes(ram) == pytest.approx(min(
            ws_ram * (1 - cap.margin(ws_ram, ram, wired_mb=0)),
            ram - cap.reserve_bytes(ram)))
    assert cap.reserve_bytes(8 * GiB) == 0.0
    assert cap.reserve_bytes(16 * GiB) == 0.0
    assert cap.reserve_bytes(32 * GiB) == 0.0
    assert cap.reserve_bytes(128 * GiB) == 0.0
    mem_ceiling.set_server_reserve_gb(5.0)
    assert cap.reserve_bytes(128 * GiB) == 5e9
    mem_ceiling.set_server_reserve_gb(0.0)
    monkeypatch.setenv("GMLX_GOV_RESERVE_GB", "5")
    assert cap.reserve_bytes(128 * GiB) == 5e9


def _ceiling_before(ws: float, mem: float) -> float:
    """The serve ceiling for a box of ``ws`` and ``mem`` without outside wired."""
    return min(ws * (1.0 - cap.margin(ws, mem)), mem - cap.reserve_bytes(mem))


def _a_mac(monkeypatch, mem: float, ws: float, *, wired_mb: int = 0) -> None:
    import mlx.core as mx

    import gmlx.memory.ceiling as mem_ceiling

    monkeypatch.delenv("GMLX_GOV_RESERVE_GB", raising=False)
    monkeypatch.delenv("GMLX_GOV_MARGIN", raising=False)
    monkeypatch.setattr(mem_ceiling, "wired_limit_mb", lambda: wired_mb)
    monkeypatch.setattr(mx, "device_info", lambda: {
        "max_recommended_working_set_size": ws, "memory_size": mem})


# The share of RAM wired outside the server up to which a stock Mac's
# wired cap is the ceiling it had: RAM less the reserve and the working
# set term, over RAM.
_STOCK_EDGES = {16: 0.250, 24: 0.267, 32: 0.267, 64: 0.1875, 128: 0.1875}


@pytest.mark.parametrize("gib", sorted(_STOCK_EDGES))
def test_a_stock_mac_plans_under_the_ceiling_it_had(monkeypatch, gib):
    """The memory wired outside the server comes off the RAM term of the
    wired cap only. macOS's own working set (2/3 of RAM under 64 GiB, 3/4
    from it) already leaves room for the system and sits under that term:
    in a process under the wired cap, a stock Mac's cap is the
    ceiling it planned under before until the memory wired outside passes
    18.75% of RAM at 64 and 128 GiB, 25.0% at 16 GiB and 26.7% at 24 and
    32 GiB, and lower past it. Any other process plans under that ceiling
    at any share."""
    mem = gib * (1 << 30)
    ws = cap.working_set_for_ram(mem)
    _a_mac(monkeypatch, mem, ws)
    before = _ceiling_before(ws, mem)
    edge = (mem - cap.reserve_bytes(mem) - ws * (1.0 - cap.margin(ws, mem, wired_mb=0))) / mem
    assert edge == pytest.approx({16: 1 / 3, 24: 1 / 3, 32: 1 / 3, 64: 0.25, 128: 0.25}[gib], abs=5e-4)
    import gmlx.memory.ceiling as mem_ceiling

    for share in (0.0, 0.10, edge - 1e-3, edge + 1e-3, 0.5):
        monkeypatch.setattr(mem_ceiling, "_OUTSIDE_WIRED", share * mem)
        assert cap.wired_cap_bytes() == pytest.approx(before)
        assert cap.working_budget_bytes() == pytest.approx(before)
    monkeypatch.setattr(mem_ceiling, "_CAP", True)
    for share in (0.0, 0.10, edge - 1e-3):
        monkeypatch.setattr(mem_ceiling, "_OUTSIDE_WIRED", share * mem)
        assert cap.wired_cap_bytes() == pytest.approx(before)
        assert cap.working_budget_bytes() == pytest.approx(before)
    monkeypatch.setattr(mem_ceiling, "_OUTSIDE_WIRED", (edge + 1e-3) * mem)
    assert cap.wired_cap_bytes() == pytest.approx(before - 1e-3 * mem)
    assert cap.wired_cap_bytes() < before


@pytest.mark.parametrize("engaged", [True, False])
def test_a_raised_working_set_meets_the_memory_wired_outside(
        monkeypatch, engaged):
    """A 128 GiB Mac whose GPU limit was raised to 112 GiB: its working
    set term (114 GB) sits above RAM less the reserve and the 10% of RAM
    wired outside the server (110 GB). In a process under the wired cap
    the cap is the RAM term, lower than the ceiling it had; any
    other process plans under that ceiling."""
    import gmlx.memory.ceiling as mem_ceiling

    mem = 128 * (1 << 30)
    ws = 112 * (1 << 30)
    _a_mac(monkeypatch, mem, ws)
    monkeypatch.setattr(mem_ceiling, "_OUTSIDE_WIRED", 0.20 * mem)
    monkeypatch.setattr(mem_ceiling, "_CAP", engaged)
    want = mem - cap.reserve_bytes(mem) - 0.20 * mem
    assert want < _ceiling_before(ws, mem)
    assert cap.wired_cap_bytes() == pytest.approx(
        want if engaged else _ceiling_before(ws, mem))


def test_the_cap_is_decided_once_before_the_first_load(monkeypatch):
    """A process decides the wired cap once, from the models it starts
    with: under the cap when any of them is predicted to map its table
    untracked, and the cap goes in then. The decision stands for the life
    of the process, so a model added later changes nothing."""
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.memory.limits as mem_limits
    import gmlx.stream.table_stream as ts

    mem = 128 * (1 << 30)
    ws = 112 * (1 << 30)
    _a_mac(monkeypatch, mem, ws)
    monkeypatch.setattr(mem_ceiling, "_OUTSIDE_WIRED", 0.20 * mem)
    monkeypatch.setattr(mem_ceiling, "note_outside_wired", lambda: 0.20 * mem)
    monkeypatch.setattr(ts, "predicts_untracked",
                        lambda path, stream=None, env=None:
                        path == "/m/flash.gguf")
    installs = []
    monkeypatch.setattr(mem_limits, "install_wired_cap",
                        lambda announce=False: installs.append(announce))
    before = _ceiling_before(ws, mem)
    monkeypatch.setattr(mem_ceiling, "_CAP", None)
    assert not cap.decide_cap([("/m/dense.gguf", None)])
    assert not cap.decide_cap([("/m/flash.gguf", None)])
    assert not cap.cap_applies() and installs == []
    assert cap.wired_cap_bytes() == pytest.approx(before)
    monkeypatch.setattr(mem_ceiling, "_CAP", None)
    assert cap.decide_cap([("/m/dense.gguf", None),
                           ("/m/flash.gguf", None)], announce=True)
    assert cap.decide_cap([])
    assert cap.cap_applies() and installs == [True]
    assert cap.wired_cap_bytes() < before


@pytest.mark.parametrize("entry", ["model_dirs", "hf", "var"])
def test_serve_decides_from_the_paths_its_builds_load(
        monkeypatch, tmp_path, request, entry):
    """A config server decides from the resolved (path, stream) each build
    loads. The config gmlx writes names a model relative to a model_dirs
    root; an hf: ref names a file in the Hugging Face cache and a $VAR path
    one under an environment variable. Read as written, none of them
    names a file, the table is predicted tracked, and the server never
    goes under the cap."""
    import huggingface_hub

    import gmlx.cluster as cluster_mod
    import gmlx.serve.bridge_vlm as serving
    import gmlx.stream.table_stream as ts
    from gmlx.config import build_config
    from gmlx.serve.server import _serve

    monkeypatch.setattr(cluster_mod, "_server_env", cluster_mod._server_env)

    root = tmp_path / "models"
    (root / "sub").mkdir(parents=True)
    flash = root / "sub" / "flash.gguf"
    flash.write_bytes(b"x")
    dense = root / "dense.gguf"
    dense.write_bytes(b"x")
    monkeypatch.setenv("GMLX_TEST_MODELS", str(root))
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda repo, filename, revision=None: str(flash))
    path = {"model_dirs": "sub/flash.gguf", "hf": "hf:org/repo/flash.gguf",
            "var": "$GMLX_TEST_MODELS/sub/flash.gguf"}[entry]
    cfg = build_config({
        "server": {"model_dirs": [str(root)], "family_defaults": False},
        "models": {"dense": {"path": "dense.gguf"},
                   "flash": {"path": path, "stream": "experts"}}})
    request.addfinalizer(serving.clear_resolved_models)

    asked = []

    def predicts(p, stream=None, env=None):
        asked.append((p, stream))
        return p == str(flash)

    class Decided(Exception):
        pass

    def stop(cfg):
        raise Decided

    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.memory.limits as mem_limits

    monkeypatch.setattr(ts, "predicts_untracked", predicts)
    monkeypatch.setattr(mem_ceiling, "note_outside_wired", lambda: 0.0)
    monkeypatch.setattr(mem_limits, "install_wired_cap",
                        lambda announce=False: None)
    monkeypatch.setattr(_mem_ceiling, "apply_cache_limit", stop)
    monkeypatch.setattr(mem_ceiling, "_CAP", None)
    with pytest.raises(Decided):
        _serve(cfg, None, None)
    assert asked == [(str(dense), None), (str(flash), "experts")]
    assert cap.cap_applies()


def test_table_math_and_monotone_frontier(rig, monkeypatch):
    monkeypatch.delenv("GMLX_GOV_MARGIN", raising=False)
    path = rig(weights_gb=10.0, ws_gb=20.0)
    t = cap.derive_table(path)
    # Default macOS wired limit (0% margin): budget 20, minus weights 10
    # and reserve 1 leaves 9 GB for w*kv(d) + transient(d).
    assert t["budget_bytes"] == int(20.0 * GB)
    ctx = t["max_ctx"]
    assert all(ctx[a] >= ctx[b] for a, b in zip((1, 2, 4, 8, 16),
                                                (2, 4, 8, 16, 32)))
    d1 = ctx[1]
    kv = d1 * BPT
    from gmlx.gen.prefill_decay import _transient_price

    tr = _transient_price(None, d1, 8, 2048, hold_at_cap=True)
    assert 10.0 * GB + kv + tr + 1.0 * GB <= t["budget_bytes"]
    assert t["max_width_at_depth"][4096] >= 1
    assert t["trained_ctx"] == 65536
    # Explicit margin still trims the working-set budget.
    monkeypatch.setenv("GMLX_GOV_MARGIN", "0.05")
    assert cap.derive_table(path)["budget_bytes"] == int(20.0 * GB * 0.95)


def test_max_buffer_ceiling_binds(rig):
    # Generous bytes but a tiny max single buffer. With heads present
    # the priced score transient (also one buffer) binds first; without
    # them one layer's cache tensor (bpt_layer=2048 B/token) caps
    # context at buffer/2048, halved again at width 2.
    headless = {k: v for k, v in CFG.items()
                if k != "num_attention_heads"}
    headless["num_key_value_heads"] = 8
    path = rig(weights_gb=1.0, ws_gb=100.0, max_buffer_gb=0.1,
               cfg=headless)
    t = cap.derive_table(path)
    assert t["max_ctx"][1] == int(0.1 * GB / 2048)
    assert t["max_ctx"][2] == int(0.1 * GB / 4096)

    path = rig(weights_gb=1.0, ws_gb=100.0, max_buffer_gb=0.1)
    t = cap.derive_table(path)
    # transient bound: _transient_price(None, d, 8, 2048) <= 0.1 GB
    assert t["max_ctx"][1] == 1003


def test_kv_env_prices_the_table(rig, monkeypatch):
    # The table must price kv-quantized layers like request admission
    # does, or the saved bytes never widen the ceilings.
    monkeypatch.delenv("KV_BITS", raising=False)
    path = rig(weights_gb=10.0, ws_gb=20.0)
    base = cap.derive_table(path)
    kv8 = cap.derive_table(path, env={"KV_BITS": "8"})
    assert kv8["max_ctx"][1] > base["max_ctx"][1]
    # admission prices batched mode: MTP runs fp16 KV when batched
    mtp = cap.derive_table(
        path, env={"KV_BITS": "8", "MLX_VLM_GGUF_SPECULATIVE": "1"})
    assert mtp["max_ctx"] == base["max_ctx"]
    # a qat-marked id loads with its kv cache quantized
    qat = cap.derive_table(path + "-qat", env={"KV_BITS": "8"})
    assert qat["max_ctx"] == kv8["max_ctx"]
    # malformed widths keep fp16 pricing
    bad = cap.derive_table(path, env={"KV_BITS": "5"})
    assert bad["max_ctx"] == base["max_ctx"]


def _boot_costs(cfg, env, layers=4):
    """(fp16 costs, priced costs) for a dense stack of ``layers`` growing
    KV entries under ``env``, through the boot pricing derive_table uses."""
    from types import SimpleNamespace

    import gmlx.serve.mem_preflight as mp

    geo = [mp.LayerGeometry(True, None, 0.0)] * layers
    model = SimpleNamespace(config=cfg)
    bpe, regions, steps = cap._boot_pricing(geo, env, "m", cfg)
    return (mp.kv_layer_costs(model, geometry=geo),
            mp.kv_layer_costs(model, per_layer_bpe=bpe,
                              per_layer_regions=regions,
                              per_layer_steps=steps, geometry=geo))


def test_unset_scheme_prices_what_auto_picks(kvarn_ops_ok):
    # The header twin of the load's auto pick: kvarn records on a
    # recurrent hybrid, affine on dense attention and on a head dim
    # kvarn has no kernel for.
    import gmlx.serve.mem_preflight as mp
    from gmlx.cache.kv_policy import packed_bytes_per_element

    hybrid = [mp.LayerGeometry(True, None, 0.0),
              mp.LayerGeometry(False, None, 1.0)] * 2
    dense = [mp.LayerGeometry(True, None, 0.0)] * 4
    cfg = dict(CFG, head_dim=128)
    _, regions, _ = cap._boot_pricing(hybrid, {"KV_BITS": "6"}, "m", cfg)
    assert regions is not None and regions[0]
    for env in ({"KV_BITS": "8"}, {"KV_BITS": "8", "KV_QUANT_SCHEME": "auto"}):
        bpe, regions, _ = cap._boot_pricing(dense, env, "m", cfg)
        assert regions is None
        assert bpe[0] == packed_bytes_per_element(8, 64)
    bpe, regions, _ = cap._boot_pricing(hybrid, {"KV_BITS": "8"}, "m", CFG)
    assert regions is None and bpe[0] == packed_bytes_per_element(8, 64)
    # Off stays fp16, and a qat-marked id prices as any other.
    assert cap._boot_pricing(hybrid, {}, "m", cfg) == (None, None, None)
    assert (cap._boot_pricing(hybrid, {"KV_BITS": "6"}, "m-qat", cfg)
            == cap._boot_pricing(hybrid, {"KV_BITS": "6"}, "m", cfg))
    assert (cap._boot_pricing(dense, {"KV_BITS": "8"}, "m-qat", cfg)
            == cap._boot_pricing(dense, {"KV_BITS": "8"}, "m", cfg))


def test_attention_that_cannot_read_packed_kv_prices_fp16(kvarn_ops_ok):
    # gpt-oss sinks and an MLA latent read drop the load to fp16, so the
    # header twin must not price the affine width; GLM-5.3's MLA reads a
    # packed cache and keeps it.
    import gmlx.serve.mem_preflight as mp

    dense = [mp.LayerGeometry(True, None, 0.0)] * 4
    for cfg in (dict(CFG, model_type="gpt_oss"),
                dict(CFG, model_type="kimi_k3", kv_lora_rank=512)):
        for env in ({"KV_BITS": "8"},
                    {"KV_BITS": "8", "KV_QUANT_SCHEME": "uniform"}):
            assert cap._boot_pricing(dense, env, "m", cfg) == (None,) * 3
    glm = dict(CFG, model_type="glm5_next", kv_lora_rank=512)
    bpe, _, _ = cap._boot_pricing(dense, {"KV_BITS": "8"}, "m", glm)
    assert bpe is not None and bpe[0] < 2.0


def test_kvarn_env_prices_the_table(kvarn_ops_ok, rig, monkeypatch):
    from gmlx.cache import kvarn_sdpa

    for k in ("GMLX_KVARN", "GMLX_KVARN_BITS", "KV_BITS", "KV_QUANT_SCHEME",
              "KV_TAIL_TOKENS"):
        monkeypatch.delenv(k, raising=False)
    cfg = dict(CFG, head_dim=128)
    path = rig(weights_gb=10.0, ws_gb=20.0, cfg=cfg)
    base = cap.derive_table(path)
    # the scheme alone engages at the default width, qat ids included
    kvarn = cap.derive_table(path + "-qat", env={"KV_QUANT_SCHEME": "kvarn"})
    assert kvarn["max_ctx"][1] > base["max_ctx"][1]
    # a width affine rejects is a kvarn width
    kvarn5 = cap.derive_table(
        path, env={"KV_QUANT_SCHEME": "kvarn", "KV_BITS": "5"})
    assert base["max_ctx"][1] < kvarn5["max_ctx"][1]
    assert kvarn["max_ctx"][1] < kvarn5["max_ctx"][1]
    # the fixed fp16 rows cost context against affine at the same width
    affine6 = cap.derive_table(path, env={"KV_BITS": "6"})
    assert kvarn["max_ctx"][8] != affine6["max_ctx"][8]
    # the arm prices a short request the way admission does: a full code
    # slab per taken layer plus the fp16 rows, so one token costs more
    # than fp16 and 32k tokens cost less
    import gmlx.serve.mem_preflight as mp
    from gmlx.cache.kv_policy import kvarn_fixed_tokens

    fp16, priced = _boot_costs(cfg, {"KV_QUANT_SCHEME": "kvarn"})
    bpt = fp16[0][1]
    assert priced[:4] == [(4096, bpt * 0.796875 / 2.0)] * 3 + [(None, bpt)]
    assert all(isinstance(w, mp.StepTokens) for w, _ in priced[:3])
    assert priced[4:] == [(kvarn_fixed_tokens(1024), bpt)] * 3
    assert all(isinstance(w, mp.FixedRows) for w, _ in priced[4:])
    assert mp.prompt_kv_bytes(priced, 1) > mp.prompt_kv_bytes(fp16, 1)
    assert mp.prompt_kv_bytes(priced, 32768) < mp.prompt_kv_bytes(fp16, 32768)
    # absent ops price fp16
    monkeypatch.setattr(kvarn_sdpa, "_probe_result", ("no ops",))
    assert cap.derive_table(path, env={"KV_QUANT_SCHEME": "kvarn"})[
        "max_ctx"] == base["max_ctx"]
    # shapes kvarn declines keep fp16 pricing: head_dim 64, MLA latents
    path64 = rig(weights_gb=10.0, ws_gb=20.0, cfg=CFG)
    base64 = cap.derive_table(path64)
    assert cap.derive_table(path64, env={"KV_QUANT_SCHEME": "kvarn"})[
        "max_ctx"] == base64["max_ctx"]
    mla = dict(cfg, kv_lora_rank=512, qk_rope_head_dim=64)
    pmla = rig(weights_gb=10.0, ws_gb=20.0, cfg=mla)
    assert cap.derive_table(pmla, env={"KV_QUANT_SCHEME": "kvarn"})[
        "max_ctx"] == cap.derive_table(pmla)["max_ctx"]


def test_kvarn_mtp_table_charges_the_b1_residue(kvarn_ops_ok, rig, monkeypatch):
    # On an mlx-kquant without per-row ends the batched MTP rows run fp16,
    # but the B=1 stack still holds the fixed fp16 rows and one code slab
    # per taken layer: the table charges them on top of fp16 growth, so it
    # reads below the fp16 table.
    import gmlx.serve.mem_preflight as mp
    from gmlx.cache import kvarn_sdpa
    from gmlx.cache.kv_policy import kvarn_fixed_tokens

    monkeypatch.setattr(kvarn_sdpa, "_row_ends_result", (False,))
    for k in ("GMLX_KVARN", "GMLX_KVARN_BITS", "KV_BITS", "KV_QUANT_SCHEME",
              "KV_TAIL_TOKENS", "MLX_VLM_GGUF_SPECULATIVE"):
        monkeypatch.delenv(k, raising=False)
    cfg = dict(CFG, head_dim=128)
    path = rig(weights_gb=10.0, ws_gb=20.0, cfg=cfg)
    base = cap.derive_table(path)
    mtp = cap.derive_table(path, env={"KV_QUANT_SCHEME": "kvarn",
                                      "MLX_VLM_GGUF_SPECULATIVE": "1"})
    assert mtp["max_ctx"][1] < base["max_ctx"][1]
    fp16, priced = _boot_costs(
        cfg, {"KV_QUANT_SCHEME": "kvarn", "MLX_VLM_GGUF_SPECULATIVE": "1"})
    assert priced[:4] == fp16
    bpt = fp16[0][1]
    slab = (4096, bpt * 0.796875 / 2.0)
    rows = (kvarn_fixed_tokens(1024), bpt)
    assert priced[4:] == [slab, rows] * 3
    assert all(isinstance(w, mp.FixedRows) for w, _ in priced[4:])


def test_kvarn_mtp_table_prices_records_with_row_ends(kvarn_ops_ok, rig,
                                                      monkeypatch):
    """With per-row ends installed the batched MTP rows keep their
    records: the MTP table and its costs equal the plain kvarn ones."""
    for k in ("GMLX_KVARN", "GMLX_KVARN_BITS", "KV_BITS", "KV_QUANT_SCHEME",
              "KV_TAIL_TOKENS", "MLX_VLM_GGUF_SPECULATIVE"):
        monkeypatch.delenv(k, raising=False)
    cfg = dict(CFG, head_dim=128)
    path = rig(weights_gb=10.0, ws_gb=20.0, cfg=cfg)
    plain = cap.derive_table(path, env={"KV_QUANT_SCHEME": "kvarn"})
    mtp = cap.derive_table(path, env={"KV_QUANT_SCHEME": "kvarn",
                                      "MLX_VLM_GGUF_SPECULATIVE": "1"})
    assert mtp["max_ctx"] == plain["max_ctx"]
    fp16, priced_plain = _boot_costs(cfg, {"KV_QUANT_SCHEME": "kvarn"})
    _, priced_mtp = _boot_costs(
        cfg, {"KV_QUANT_SCHEME": "kvarn", "MLX_VLM_GGUF_SPECULATIVE": "1"})
    assert priced_mtp == priced_plain
    assert priced_mtp[:3] != fp16[:3]


def test_kvarn_table_reads_a_nested_text_config(kvarn_ops_ok, rig, monkeypatch):

    for k in ("GMLX_KVARN", "GMLX_KVARN_BITS", "KV_BITS", "KV_QUANT_SCHEME",
              "KV_TAIL_TOKENS"):
        monkeypatch.delenv(k, raising=False)
    nested = {"text_config": dict(CFG, head_dim=128), "model_type": "gemma4"}
    path = rig(weights_gb=10.0, ws_gb=20.0, cfg=nested)
    base = cap.derive_table(path)
    kvarn = cap.derive_table(path, env={"KV_QUANT_SCHEME": "kvarn"})
    assert kvarn["max_ctx"][1] > base["max_ctx"][1]


def test_boot_refusal_with_numbers(rig):
    # Weights under ceiling (19 GB <= 20 GB) no longer refuse on estimated max_ctx[1] == 0.
    path = rig(weights_gb=19.0, ws_gb=20.0)
    assert cap.install_boot_table(path, None, "m") is not None
    # Known weights over ceiling refuse with numbers.
    path_over = rig(weights_gb=25.0, ws_gb=20.0)
    with pytest.raises(RuntimeError, match="model weights do not fit"):
        cap.install_boot_table(path_over, None, "m")
    with pytest.raises(RuntimeError, match="25.0 GB"):
        cap.install_boot_table(path_over, None, "m")


def test_overcommit_disables_refusal_and_ceilings(rig, monkeypatch):
    path = rig(weights_gb=19.0, ws_gb=20.0)
    monkeypatch.setenv("GMLX_OVERCOMMIT", "1")
    t = cap.install_boot_table(path, None, "m")
    assert t is not None and t["overcommit"] is True
    assert cap.frontier_width() is None       # derived ceilings off


def test_frontier_width_and_decode_bound(rig, monkeypatch):
    path = rig(weights_gb=10.0, ws_gb=20.0)
    t = cap.install_boot_table(path, None, "m")
    widths = [w for w in (1, 2, 4, 8, 16, 32)
              if t["max_ctx"][w] >= 4096]
    assert cap.frontier_width() == max(widths)

    from gmlx.serve.decode_batch import decode_batch
    monkeypatch.delenv("GMLX_DECODE_BATCH", raising=False)
    monkeypatch.setattr(cap, "frontier_width", lambda min_ctx=4096: 2)
    assert decode_batch() == 2
    monkeypatch.setenv("GMLX_DECODE_BATCH", "6")
    assert decode_batch() == 6                # explicit env wins


def test_preload_gate(rig, monkeypatch):
    rig(weights_gb=10.0, ws_gb=20.0)
    import gmlx.memory.ceiling as mem_ceiling
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: 5.0 * GB)
    monkeypatch.setattr(mem_ceiling, "working_budget_bytes", lambda: 20.0 * GB)
    monkeypatch.setattr(_mem_policy, "_kernel_gate", lambda *a, **k: None)

    cap.preload_gate(4.0 * GB, "small")       # fits: no raise
    with pytest.raises(cap.LoadDeferred, match="deferred"):
        cap.preload_gate(10.0 * GB, "busybox")           # typed: the 503 seam
    with pytest.raises(RuntimeError, match="does not fit"):
        cap.preload_gate(25.0 * GB, "huge")
    monkeypatch.setenv("GMLX_OVERCOMMIT", "1")
    cap.preload_gate(25.0 * GB, "huge")       # override skips


def test_preload_gate_judges_the_serve_ceiling(rig, monkeypatch):
    # headroom_bytes() is measured against the full working set; the gate
    # takes the margin + reserve off it (the ceiling everything else uses).
    # 2026-08-25: judged raw, 86.7 GB was admitted next to a pinned 31.5 GB
    # resident on a 112 GB wire limit and Metal OOM'd.
    rig(weights_gb=10.0, ws_gb=20.0)
    import gmlx.memory.ceiling as mem_ceiling
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: 5.0 * GB)
    monkeypatch.setattr(mem_ceiling, "working_budget_bytes", lambda: 18.0 * GB)
    monkeypatch.setattr(_mem_policy, "_kernel_gate", lambda *a, **k: None)
    cap.preload_gate(3.0 * GB, "fits")                   # 5 - (20 - 18) = 3
    with pytest.raises(cap.LoadDeferred, match="free working set 3.0 GB") as ei:
        cap.preload_gate(3.5 * GB, "edge")
    # What the measure is short by, for the drain of a load of this Mac's.
    assert ei.value.short_bytes == pytest.approx(0.5 * GB)


@pytest.mark.parametrize("engaged", [True, False])
def test_preload_gate_judges_the_wired_cap(rig, monkeypatch, engaged):
    # In a process under the wired cap, the gate reads the free
    # memory under the wired cap, the budget the boot table and admission
    # use, with the memory wired outside the server off its RAM term. Any
    # other process reads it under the serve ceiling, as before.
    rig(weights_gb=10.0, ws_gb=20.0)
    import mlx.core as mx

    import gmlx.memory.ceiling as mem_ceiling
    monkeypatch.delenv("GMLX_GOV_MARGIN", raising=False)
    monkeypatch.delenv("GMLX_GOV_RESERVE_GB", raising=False)
    monkeypatch.setattr(mx, "device_info", lambda: {
        "max_recommended_working_set_size": 20.0 * GB,
        "memory_size": 22.0 * GB})
    for name in ("_UNTRACKED_WEIGHTS", "_STREAMED_TRACKED", "_STREAMED_CAP",
                 "_BUILD_CREDIT"):
        monkeypatch.setattr(mem_ceiling, name, {})
    monkeypatch.setattr(mem_ceiling, "_OUTSIDE_WIRED", 3.0 * GB)
    monkeypatch.setattr(mem_ceiling, "_CAP", engaged)
    monkeypatch.setattr(mx, "get_active_memory", lambda: 14.0 * GB)
    monkeypatch.setattr(mx, "get_cache_memory", lambda: 0)
    monkeypatch.setattr(_mem_policy, "_kernel_gate", lambda *a, **k: None)
    if engaged:
        # The cap: 22 GB of RAM less 3 GB wired outside = 19.0 GB under the
        # 20 GB working set; 14 GB is held -> 5.0 GB free.
        fits, free = 4.9, 5.0
    else:
        # The 20 GB working set less 14 GB held -> 6.0 GB free.
        fits, free = 5.9, 6.0
    cap.preload_gate(fits * GB, "fits")
    with pytest.raises(cap.LoadDeferred,
                       match=f"free working set {free:.1f} GB"):
        cap.preload_gate((free + 0.2) * GB, "edge")


def test_preload_gate_keeps_a_streamed_residents_room(rig, monkeypatch):
    # A resident streamed model's released ring and priced KV room read
    # as free working set. A load into them sheds the stream's arena at
    # its next prefill, so the gate takes them off the measure.
    rig(weights_gb=10.0, ws_gb=20.0)
    import gmlx.memory.ceiling as mem_ceiling
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: 5.0 * GB)
    monkeypatch.setattr(mem_ceiling, "working_budget_bytes", lambda: 20.0 * GB)
    monkeypatch.setattr(_mem_policy, "_kernel_gate", lambda *a, **k: None)
    cap.preload_gate(4.0 * GB, "fits")
    with pytest.raises(cap.LoadDeferred, match="working set 2.0 GB less the 3.0 GB"):
        cap.preload_gate(4.0 * GB, "room-taker", reserved_bytes=3.0 * GB)
    cap.preload_gate(2.0 * GB, "fits-beside", reserved_bytes=3.0 * GB)


def test_preload_gate_kernel_floor(rig, monkeypatch):
    # The kernel's view: other processes' wired pages are invisible to MLX
    # accounting, so a load must also leave the governor's floor unwired.
    # No armed floor (no governor) = no kernel check.
    rig(weights_gb=10.0, ws_gb=20.0)
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.memory.kernel as mem_kernel
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: 50.0 * GB)
    monkeypatch.setattr(mem_ceiling, "working_budget_bytes", lambda: 20.0 * GB)
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: 6.0 * GB)
    monkeypatch.setattr(_mem_policy, "armed_kernel_floor_bytes", lambda: 0.0)
    cap.preload_gate(4.0 * GB, "unarmed")               # no governor: MLX only
    monkeypatch.setattr(_mem_policy, "armed_kernel_floor_bytes", lambda: 3.0 * GB)
    cap.preload_gate(3.0 * GB, "fits")                   # 6 - 3 floor = 3
    with pytest.raises(cap.LoadDeferred,
                       match="the 6.0 GB of memory not wired less the 3.0 GB") as ei:
        cap.preload_gate(4.0 * GB, "squeezed")
    assert ei.value.short_bytes == pytest.approx(1.0 * GB)
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: None)
    cap.preload_gate(4.0 * GB, "no-probe")               # probe unavailable admits


def test_preload_gate_reads_memory_coming_free_as_free(rig, monkeypatch):
    # Snapshot drops still in flight on a segment's thread are memory
    # coming free: both the MLX measure and the kernel's read them as free,
    # so a load that fits once they land does not wait for them.
    rig(weights_gb=10.0, ws_gb=20.0)
    import time as _time

    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.memory.kernel as mem_kernel
    monkeypatch.setattr(_time, "sleep", lambda s: None)
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: 5.0 * GB)
    monkeypatch.setattr(mem_ceiling, "working_budget_bytes", lambda: 20.0 * GB)
    monkeypatch.setattr(_mem_policy, "armed_kernel_floor_bytes", lambda: 0.0)
    with pytest.raises(cap.LoadDeferred, match="free working set 5.0 GB"):
        cap.preload_gate(6.0 * GB, "short")
    cap.preload_gate(6.0 * GB, "coming", freeing_bytes=1.0 * GB)
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: 50.0 * GB)
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: 6.0 * GB)
    monkeypatch.setattr(_mem_policy, "armed_kernel_floor_bytes", lambda: 3.0 * GB)
    with pytest.raises(cap.LoadDeferred, match="6.0 GB of memory not wired"):
        cap.preload_gate(4.0 * GB, "squeezed")
    cap.preload_gate(4.0 * GB, "coming", freeing_bytes=1.0 * GB)


def test_preload_gate_reads_coming_bytes_after_the_headroom(rig, monkeypatch):
    # Bytes coming free are read after each memory read: a drop that lands
    # between the two reads is then in the memory and no longer coming, so
    # it counts once.
    rig(weights_gb=10.0, ws_gb=20.0)
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.memory.kernel as mem_kernel
    reads: list = []

    def read(name, v):
        return lambda: reads.append(name) or v
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", read("memory", 5.0 * GB))
    monkeypatch.setattr(mem_kernel, "unwired_bytes", read("unwired", 50.0 * GB))
    monkeypatch.setattr(mem_ceiling, "working_budget_bytes", lambda: 20.0 * GB)
    monkeypatch.setattr(_mem_policy, "armed_kernel_floor_bytes", lambda: 3.0 * GB)
    cap.preload_gate(6.0 * GB, "coming", freeing_bytes=read("coming", GB))
    assert reads == ["memory", "coming", "unwired", "coming"]


def test_kernel_gate_judges_the_whole_model_against_unwired_memory(
        rig, monkeypatch):
    # A 90 GB model on a 128 GiB Mac. Its cached pages are unwired until
    # it runs, so they count once, in the reading: an idle box admits it,
    # and 40 GB that another model holds wired defers it.
    rig(weights_gb=90.0, ws_gb=200.0)
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.memory.kernel as mem_kernel
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: 500.0 * GB)
    monkeypatch.setattr(mem_ceiling, "working_budget_bytes", lambda: 200.0 * GB)
    monkeypatch.setattr(_mem_policy, "armed_kernel_floor_bytes", lambda: 4.0 * GB)
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: 125.0 * GB)
    cap.preload_gate(90.0 * GB, "idle")
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: 85.0 * GB)
    with pytest.raises(cap.LoadDeferred, match="hold the rest wired"):
        cap.preload_gate(90.0 * GB, "beside-another-model")


def test_kernel_gate_holds_a_resident_stream_s_room(rig, monkeypatch):
    # The RAM a resident streamed model keeps is held back from the
    # reading too, and a streamed load names its every-token weights.
    rig(weights_gb=30.0, ws_gb=200.0)
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.memory.kernel as mem_kernel
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: 500.0 * GB)
    monkeypatch.setattr(mem_ceiling, "working_budget_bytes", lambda: 200.0 * GB)
    monkeypatch.setattr(_mem_policy, "armed_kernel_floor_bytes", lambda: 4.0 * GB)
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: 40.0 * GB)
    cap.preload_gate(30.0 * GB, "alone")
    with pytest.raises(cap.LoadDeferred, match="a resident streamed model"):
        cap.preload_gate(30.0 * GB, "beside", reserved_ram_bytes=10.0 * GB)
    cap.preload_gate(26.0 * GB, "fits-beside", reserved_ram_bytes=10.0 * GB)
    with pytest.raises(cap.LoadDeferred, match="every-token weights 40.0 GB"):
        cap.preload_gate(40.0 * GB, "streamed", streaming=True)


def test_memfit_delegates_to_capacity(monkeypatch):
    from gmlx.load.memfit import classify_fit
    assert classify_fit(65, 100) == "fits"
    assert classify_fit(66, 100) == "tight"
    assert classify_fit(85, 100) == "tight"
    assert classify_fit(86, 100) == "over"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


def test_kernel_gate_waits_for_memory_still_being_freed(rig, monkeypatch):
    """A reload right after an unload reads the kernel before the torn-down
    model's pages are unwired: the gate re-samples while the reading rises
    and admits once it clears, and only defers once it stops rising."""
    rig(weights_gb=10.0, ws_gb=200.0)
    import gmlx.memory.ceiling as mem_ceiling
    import gmlx.memory.kernel as mem_kernel
    import time as _time
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: 500.0 * GB)
    monkeypatch.setattr(mem_ceiling, "working_budget_bytes", lambda: 200.0 * GB)
    monkeypatch.setattr(_mem_policy, "armed_kernel_floor_bytes", lambda: 8.0 * GB)
    slept = []
    monkeypatch.setattr(_time, "sleep", lambda s: slept.append(s))
    # rising: 20 -> 60 -> 100 -> 120 GB; 104 + 8 needs 112
    readings = iter([60.0 * GB, 100.0 * GB, 120.0 * GB, 120.0 * GB])
    monkeypatch.setattr(mem_kernel, "unwired_bytes",
                        lambda: next(readings, 120.0 * GB))
    cap.preload_gate(104.0 * GB, "reload")             # first read 60: waits, admits
    assert len(slept) == 2                              # 100, then 120 cleared it
    # flat: 20 -> 20 -> 20: two non-rising samples end the wait, deferred
    slept.clear()
    monkeypatch.setattr(mem_kernel, "unwired_bytes", lambda: 20.0 * GB)
    with pytest.raises(cap.LoadDeferred, match="20.0 GB of memory not wired"):
        cap.preload_gate(104.0 * GB, "other-process")
    assert len(slept) == 2
    # rising but never enough: the deadline ends it
    slept.clear()
    clock = [0.0]
    monkeypatch.setattr(_time, "monotonic", lambda: clock[0])

    def creeping():
        clock[0] += 1.0
        return 20.0 * GB + clock[0] * GB
    monkeypatch.setattr(mem_kernel, "unwired_bytes", creeping)
    with pytest.raises(cap.LoadDeferred):
        cap.preload_gate(104.0 * GB, "creeping")
    assert 0 < len(slept) <= 4


HYBRID = {
    "num_hidden_layers": 32,
    "num_attention_heads": 16,
    "num_key_value_heads": 4,
    "head_dim": 256,
    "full_attention_interval": 4,
    "linear_num_value_heads": 32,
    "linear_num_key_heads": 16,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    "max_position_embeddings": 262144,
}
DENSE_TWIN = {k: v for k, v in HYBRID.items() if not k.startswith(
    ("full_attention", "linear_"))}


def test_hybrid_table_prices_state_not_growth(rig, monkeypatch):
    monkeypatch.delenv("KV_BITS", raising=False)
    dense = cap.derive_table(rig(weights_gb=10.0, ws_gb=20.0,
                                 cfg=DENSE_TWIN))
    hybrid = cap.derive_table(rig(weights_gb=10.0, ws_gb=20.0, cfg=HYBRID))
    # 8 of 32 layers grow; the 24 recurrent layers hold 51 MB in total.
    # The score transient (heads x 2048 x depth) bounds both tables, so
    # the 4x KV saving lands as about 2x context at width 1.
    assert hybrid["max_ctx"][1] > 1.8 * dense["max_ctx"][1]
    assert hybrid["max_width_at_depth"][65536] > dense["max_width_at_depth"][65536]
    kv8 = cap.derive_table(rig(weights_gb=10.0, ws_gb=20.0, cfg=HYBRID),
                           env={"KV_BITS": "8"})
    assert kv8["max_ctx"][1] > hybrid["max_ctx"][1]


def test_nested_text_config_prices_like_flat(rig):
    flat = cap.derive_table(rig(weights_gb=10.0, ws_gb=20.0))
    nested = cap.derive_table(rig(weights_gb=10.0, ws_gb=20.0, cfg={
        "text_config": dict(CFG), "model_type": "gemma4"}))
    assert nested["max_ctx"] == flat["max_ctx"]


def _kvarn_cache_bytes(c):
    """Every K/V buffer the cache holds. The batch class also keeps int32
    per-row vectors (a few bytes a row of bookkeeping, not KV)."""
    import mlx.core as mx

    arrays = {id(a): a for a in vars(c).values()
              if isinstance(a, mx.array) and a.ndim > 1}
    mx.eval(list(arrays.values()))
    return sum(a.nbytes for a in arrays.values())


@pytest.mark.needs_kvarn_ops
@pytest.mark.parametrize("width,bits,tail", [(1, 6, 1024), (1, 4, 0), (2, 6, 1024)])
def test_kvarn_pricing_matches_a_real_cache(monkeypatch, width, bits, tail):
    """The boot price of one kvarn layer against the bytes a filled cache
    holds: exact at slab multiples for a single stream and for batch rows
    alike (each row carries its own horizon group), at most one slab over
    just past a boundary (the planner charges the next slab before the
    sink and horizon offsets make the cache grow it)."""
    from types import SimpleNamespace

    import mlx.core as mx

    import gmlx.serve.mem_preflight as mp
    from gmlx.cache.kvarn_cache import BatchKVarNKVCache, KVarNKVCache

    monkeypatch.delenv("GMLX_KVARN_BITS", raising=False)
    h, d = 2, 128
    cfg = {"num_attention_heads": h, "num_key_value_heads": h,
           "head_dim": d, "hidden_size": h * d}
    env = {"KV_QUANT_SCHEME": "kvarn", "KV_BITS": str(bits),
           "KV_TAIL_TOKENS": str(tail)}
    geo = [mp.LayerGeometry(True, None, 0.0)]
    bpe, regions, steps = cap._boot_pricing(geo, env, "m", cfg)
    costs = mp.kv_layer_costs(SimpleNamespace(config=cfg), per_layer_bpe=bpe,
                              per_layer_regions=regions,
                              per_layer_steps=steps, geometry=geo)
    cache = (KVarNKVCache(bits, bits, tail) if width == 1
             else BatchKVarNKVCache([0] * width, bits, bits, tail))
    pos = 0
    slack = 0
    slab = width * 4096 * sum(b for w, b in costs if isinstance(w, mp.StepTokens))
    for t in (1, 1664, 4096, 4224, 8192, 8320, 16384):
        while pos < t:
            n = min(1024, t - pos)
            k = mx.random.normal((width, h, n, d)).astype(mx.float16)
            cache.update_and_fetch(k, k)
            pos += n
        actual = _kvarn_cache_bytes(cache)
        planned = width * mp.prompt_kv_bytes(costs, t)
        assert planned >= actual, (t, planned, actual)
        # just past a slab boundary the planner charges the next slab
        # before the sink and horizon offsets make the cache grow it
        band = slab if t % 4096 else 0
        assert planned - actual <= slack + band, (t, planned, actual)


def test_boot_costs_and_seeded_rates(rig):
    path = rig(weights_gb=10.0, ws_gb=20.0)
    from types import SimpleNamespace

    cfg, costs, heads, kv_fp16 = cap.boot_costs(path)
    assert kv_fp16
    assert heads == 8 and cfg["num_hidden_layers"] == 10
    assert sum(bpt for _, bpt in costs) == BPT
    assert cap.boot_kv_rates(None) == {}
    t = cap.derive_table(path)
    assert all(w is None for w, _ in t["kv_costs"])
    assert sum(b for _, b in t["kv_costs"]) == BPT
    cap.install_boot_table(path, 10.0 * GB, "m")
    assert "kv_costs" not in cap.get_table()        # not in the metrics dump
    model = SimpleNamespace(_kq_boot_kv_costs=cap.boot_kv_costs(path))
    assert cap.boot_kv_rates(model) == {
        "_boot:None": {"rate": float(BPT), "window": None}}
    cap.clear_table()
    assert cap.boot_kv_costs(path) == []


def test_unstamped_model_warns_once(caplog):
    from types import SimpleNamespace

    cap.clear_table()
    model = SimpleNamespace(language_model=SimpleNamespace())
    with caplog.at_level("WARNING", logger="gmlx.serve.capacity"):
        assert cap.boot_kv_rates(model) == {}
        assert cap.boot_kv_rates(model) == {}
    assert sum("no boot KV costs stamped" in r.message
               for r in caplog.records) == 1
    assert cap.boot_kv_rates(None) == {}


def test_unstamped_model_at_a_freed_id_warns(caplog, monkeypatch):
    """A reloaded model at the id of a freed one warns again. Every model
    gets the same id here, so the reuse does not depend on the allocator."""
    import gc

    class Model:
        pass

    cap.clear_table()
    keyed = []

    def one_id(obj):
        keyed.append(id(obj))
        return 1

    monkeypatch.setattr(cap, "id", one_id, raising=False)
    old = Model()
    with caplog.at_level("WARNING", logger="gmlx.serve.capacity"):
        assert cap.boot_kv_rates(old) == {}
        assert id(old) in keyed           # the key goes through the stand-in
        del old
        gc.collect()
        assert cap.boot_kv_rates(Model()) == {}
    assert sum("no boot KV costs stamped" in r.message
               for r in caplog.records) == 2


def test_refused_table_leaves_the_previous_one_installed(rig, monkeypatch):
    path = rig(weights_gb=10.0, ws_gb=20.0)
    monkeypatch.delenv("GMLX_OVERCOMMIT", raising=False)
    good = cap.install_boot_table(path, 10.0 * GB, "m")
    assert cap.get_table() is good
    with pytest.raises(RuntimeError, match="model weights do not fit"):
        cap.install_boot_table(path, 25.0 * GB, "m")
    assert cap.get_table() is good


def test_preload_gate_names_every_token_weights_when_streaming(rig, monkeypatch):
    rig(weights_gb=10.0, ws_gb=20.0)
    import gmlx.memory.ceiling as mem_ceiling
    monkeypatch.setattr(mem_ceiling, "headroom_bytes", lambda: 5.0 * GB)
    monkeypatch.setattr(mem_ceiling, "working_budget_bytes", lambda: 20.0 * GB)
    monkeypatch.setattr(_mem_policy, "_kernel_gate", lambda *a, **k: None)
    with pytest.raises(RuntimeError) as e:
        cap.preload_gate(25.0 * GB, "huge", streaming=True)
    msg = str(e.value)
    assert "huge every-token weights 25.0 GB exceed" in msg
    assert "smaller every-token tensors" in msg
    assert "--stream-experts" not in msg
    with pytest.raises(RuntimeError, match="huge weights 25.0 GB exceed"):
        cap.preload_gate(25.0 * GB, "huge")
    with pytest.raises(cap.LoadDeferred, match="busybox every-token weights"):
        cap.preload_gate(10.0 * GB, "busybox", streaming=True)


# DeepSeek-V4.1-Flash-1017's engram table: 768,022,850 rows at Q5_K, Q6_K
# and MXFP8 row sizes, beside 165.3 GB of every-token weights and experts.
@pytest.mark.parametrize("row_bytes", [176, 210, 264])
@pytest.mark.parametrize("max_buffer", [86.6 * GB, 173.2 * GB, 1e15])
@pytest.mark.parametrize("budget", [108.0 * GB, 185.6 * GB])
def test_discovery_preflight_and_serve_read_the_table_rule_alike(
        monkeypatch, row_bytes, max_buffer, budget):
    """Experts stream only when the model stays over the budget without
    its table: discovery marks it, and the run preflight and a plain
    serve entry price the same resident bytes. Otherwise the table is
    read from the file, with no mark. A stream build predicts the
    experts streamed beside the table either way."""
    from types import SimpleNamespace

    import gmlx.device as dev
    import gmlx.load.discovery as disc
    import gmlx.load.headerscan as hs
    import gmlx.load.preflight as pre
    import gmlx.stream.table_pread as tpr
    from gmlx.serve.residency import _plain_footprint

    name = "blk.1.engram_embd.weight"
    table, rest, experts = 768_022_850 * row_bytes, 165.3 * GB, 156.9 * GB
    text = int(rest + table)
    path = "/m/DS-00001-of-00006.gguf"
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(pre, "find_split_shards", lambda p: [path])
    monkeypatch.setattr(hs, "scan_gguf", lambda *a, **k: SimpleNamespace(
        kv={"general.architecture": "deepseek41"}))
    monkeypatch.setattr(tpr, "_table_sources", lambda shards, arch, cap: (
        {name: SimpleNamespace(nbytes=table)},
        {name} if table > max_buffer else set()))
    monkeypatch.setattr(disc, "text_tensor_bytes", lambda p: text)
    monkeypatch.setattr(disc, "_gguf_set_bytes", lambda p: text + 10**6)
    monkeypatch.setattr(disc, "_stream_budget_bytes", lambda: int(budget))
    monkeypatch.setattr(dev, "stream_budget_bytes", lambda: int(budget))
    monkeypatch.setattr(cap, "streamed_table_bytes", lambda p: table)
    monkeypatch.setattr(cap, "streamed_expert_bytes", lambda p: int(experts))

    must_stream = rest > budget
    resident = text - cap.deferred_table_bytes(path)
    # validate's plan on the same box: 128 GiB at the 108 GB budget,
    # 256 GiB at 185.6 GB.
    from gmlx.stream import plan as sp
    m = sp.ModelPlan(arch="deepseek41", total_bytes=text,
                     expert_bytes=int(experts), groups={}, moe_layers=40,
                     n_experts=384, experts_per_token=6, ring_bytes=0,
                     kv_costs=None, trained_ctx=None, table_bytes=table,
                     tables=((table, {176: "Q5_K", 210: "Q6_K",
                                      264: "MXFP8"}[row_bytes]),))
    monkeypatch.setattr(tpr, "_kq_has", lambda codec: True)
    box = sp.box_plan(m, ram_bytes=(128 if budget < 150 * GB else 256) << 30,
                      ws_bytes=budget / 0.9, max_buffer_bytes=int(max_buffer))
    assert box is not None
    assert (box.verdict == sp.VERDICT_TABLES) == (not must_stream)
    entry = disc.ClassifiedGguf(path, "model", "deepseek_v41", False,
                                "IQ2_XXS", True)
    assert (disc._over_budget(entry) is not None) == must_stream
    assert (resident > budget) == must_stream
    assert _plain_footprint(path, text + 10**6) == resident + 10**6
    assert cap.predicted_stream_bytes(path) == (table, int(experts))
    # The loader reads the table ahead, so a load without a stream flag
    # installs no table ladder.
    assert cap.gathered_table_bytes(path) == 0


# Qwen3.8-Flash-Next quants: a Q2_K on a 36 GB Mac, whose 28.8 GB
# per-layer embedding table is past the 24.4 GB buffer ceiling, and the
# UD-Q4_K_XL on a 128 GB M5 Max, whose table maps.
@pytest.mark.parametrize("table_gb, rest_gb, budget_gb, held", [
    (28.8, 20.0, 26.1, True),
    (28.8, 82.5, 108.2, False),
])
def test_a_table_gathered_per_layer_that_brings_the_model_under_gets_no_mark(
        monkeypatch, table_gb, rest_gb, budget_gb, held):
    """The arch gathers its table per layer, so the load keeps it on the
    CPU stream from the file, and the experts fit the budget beside the
    every-token weights. Discovery writes no mark, and the run preflight
    and a plain serve entry price the model without the table. Past the
    budget without it, the mark stays and nothing is taken off. A model
    that fits whole holds its table on a load the check before it
    cleared, and the serve entry prices it as reclaimable room, so the
    entry is main's. A load no check cleared, a check that found the
    memory free now short of it, or GMLX_STREAM_PLE=1 reads it from the
    file."""
    from types import SimpleNamespace

    import gmlx.device as dev
    import gmlx.load.discovery as disc
    import gmlx.load.headerscan as hs
    import gmlx.load.preflight as pre
    import gmlx.stream.table_pread as tpr
    import gmlx.stream.table_stream as ts
    from gmlx.serve.residency import _plain_footprint

    name, path = "per_layer_token_embd.weight", "/m/QN-Q4.gguf"
    table, rest = int(table_gb * GB), int(rest_gb * GB)
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(pre, "find_split_shards", lambda p: [path])
    monkeypatch.setattr(hs, "scan_gguf", lambda *a, **k: SimpleNamespace(
        kv={"general.architecture": "qwen4exp"}))
    monkeypatch.setattr(tpr, "_table_sources", lambda shards, arch, cap: (
        {name: SimpleNamespace(nbytes=table)}, {name} if held else set()))
    monkeypatch.setattr(cap, "streamed_table_bytes", lambda p: table)
    monkeypatch.setattr(disc, "text_tensor_bytes", lambda p: rest + table)
    monkeypatch.setattr(disc, "_gguf_set_bytes", lambda p: rest + table)
    entry = disc.ClassifiedGguf(path, "model", "qwen4_exp", False, "Q4",
                                True)
    def check(budget, off, marked, gathered=None, room=0):
        monkeypatch.setattr(disc, "_stream_budget_bytes", lambda: budget)
        monkeypatch.setattr(dev, "stream_budget_bytes", lambda: budget)
        assert cap.deferred_table_bytes(path) == off
        assert cap.gathered_table_bytes(path) == (
            off if gathered is None else gathered)
        assert cap.reclaimable_table_bytes(path) == room
        assert _plain_footprint(path, rest + table) == (
            rest + table - off - room)
        assert (disc._over_budget(entry) is not None) == marked

    check(int(budget_gb * GB), table, False)
    check(rest - 1, 0, True)
    whole = rest + table + 1
    check(whole, 0, False, gathered=table, room=table)
    ts.allow_table_hold(path)
    try:
        check(whole, 0, False, room=table)
    finally:
        ts.allow_table_hold(path, False)
    assert cap.held_table_bytes(path) == (table if held else 0)
    ts.stream_tables_for_memory(path)
    try:
        check(whole, table, False)
    finally:
        ts.stream_tables_for_memory(path, False)
    monkeypatch.setenv("GMLX_STREAM_PLE", "1")
    check(whole, table, False)


def test_a_per_layer_table_is_read_from_the_file_only_when_the_file_is_over(
        tmp_path, monkeypatch):
    """A qwen4exp header whose whole file is under the stream budget holds
    its table on a load the check before it cleared: the pricing takes
    off no table bytes and counts them reclaimable, and only a load no
    check cleared gathers it. Over the budget whole with the rest under
    it, the table is gathered from the file and they report its bytes.
    Past the budget without the table, or with GMLX_STREAM_PLE=0, they
    report none."""
    import gmlx.stream.table_stream as ts
    import numpy as np

    gguf = pytest.importorskip("gguf")
    path = str(tmp_path / "q.gguf")
    w = gguf.GGUFWriter(path, "qwen4exp")
    w.add_tensor("per_layer_token_embd.weight", np.ones((1000, 33), np.int8),
                 raw_dtype=gguf.GGMLQuantizationType.I8)
    w.add_tensor("token_embd.weight", np.zeros((4, 8), np.float32),
                 raw_dtype=gguf.GGMLQuantizationType.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    table, rest = 1000 * 33, 4 * 8 * 4
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    whole, over = 2 * (table + rest), rest + table // 2
    assert cap.streamed_table_bytes(path) == table
    assert cap.gathered_table_bytes(path, budget=whole) == table
    assert cap.deferred_table_bytes(path, budget=whole) == 0
    assert cap.gathered_hold_bytes(path, budget=whole) == table
    ts.allow_table_hold(path)
    try:
        assert cap.gathered_table_bytes(path, budget=whole) == 0
        assert cap.deferred_table_bytes(path, budget=whole) == 0
    finally:
        ts.allow_table_hold(path, False)
    assert cap.gathered_table_bytes(path, budget=over) == table
    assert cap.deferred_table_bytes(path, budget=over) == table
    assert cap.gathered_hold_bytes(path, budget=over) == 0
    assert cap.gathered_table_bytes(path, budget=rest - 1) == 0
    assert cap.deferred_table_bytes(path, budget=rest - 1) == 0
    off = {"GMLX_STREAM_PLE": "0"}
    assert cap.gathered_table_bytes(path, budget=over, env=off) == 0
    assert cap.deferred_table_bytes(path, budget=over, env=off) == 0
