"""Tool preflight: fit math, refusal gating, and the run-loop guard."""

import pytest

import gmlx.commands.tool_preflight as tp

GB = 1e9

CFG = {
    "num_hidden_layers": 10,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "head_dim": 64,
    "max_position_embeddings": 65536,
}
# per token: 2 * 8 * 64 * 2 bytes * 10 layers = 20480 B/token


@pytest.fixture
def rig(monkeypatch, tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"x")

    def set_rig(weights_gb: float, ws_gb: float, cfg=CFG):
        monkeypatch.setattr(tp, "_shards", lambda p: [str(f)])
        monkeypatch.setattr(tp.os.path, "getsize",
                            lambda p: int(weights_gb * GB))
        monkeypatch.setattr(tp, "_synth_config", lambda p: dict(cfg))
        monkeypatch.setattr(tp, "working_set_bytes", lambda: ws_gb * GB)
        return str(f)

    return set_rig


def test_estimate_math_and_fit(rig):
    path = rig(weights_gb=10.0, ws_gb=20.0)
    est = tp.estimate(path, ctx_tokens=8192)
    kv = 8192 * 20480
    transient = 8 * 2048 * (8192 + 2048) * 2.0
    assert est["need"] == pytest.approx(10.0 * GB + kv + transient)
    assert est["fits"] is True
    assert est["largest_fit_ctx"] > 8192


def test_estimate_leaves_out_the_tables_read_from_the_file(rig, monkeypatch):
    """The load reads a lookup table from the file when no array holds it,
    or when it alone brings the model under the budget: the weights it
    maps are the file less that table."""
    import gmlx.serve.capacity as cap

    path = rig(weights_gb=40.0, ws_gb=30.0)
    monkeypatch.setattr(cap, "deferred_table_bytes", lambda p, **k: 25 * GB)
    est = tp.estimate(path)
    assert est["weights"] == 15 * GB
    assert est["fits"]


def test_estimate_refuses_over_working_set(rig):
    path = rig(weights_gb=30.0, ws_gb=20.0)
    est = tp.estimate(path, ctx_tokens=4096)
    assert est["fits"] is False
    assert est["largest_fit_ctx"] == 0
    assert "weights alone exceed" in tp.refusal_text(est)


def test_overcommit_judges_the_fit_against_ram(rig, monkeypatch, capsys):
    # A 128 GB Mac (120.3 GB working set): GMLX_OVERCOMMIT=1 lets a load
    # past the working set through, and refuses one past RAM.
    import gmlx.stream.budget as budget

    monkeypatch.setenv("GMLX_OVERCOMMIT", "1")
    monkeypatch.setattr(budget, "ram_bytes", lambda: 128 << 30)
    assert tp.check_or_exit(rig(weights_gb=125.0, ws_gb=120.3))["fits"]
    with pytest.raises(SystemExit):
        tp.check_or_exit(rig(weights_gb=300.5, ws_gb=120.3))
    assert ("this box's RAM is 137.4 GB; the weights alone exceed RAM"
            in capsys.readouterr().err)


def test_largest_fit_ctx_is_the_boundary(rig):
    path = rig(weights_gb=10.0, ws_gb=20.0)
    est = tp.estimate(path, ctx_tokens=1024)
    z = est["largest_fit_ctx"]
    at = tp.estimate(path, ctx_tokens=z)
    over = tp.estimate(path, ctx_tokens=z + 1)
    assert at["fits"] and not over["fits"]
    assert str(z) in tp.refusal_text(over)


def test_default_ctx_prices_a_floor_session(rig):
    path = rig(weights_gb=1.0, ws_gb=20.0)
    assert tp.estimate(path)["ctx"] == 4096
    small = dict(CFG, max_position_embeddings=2048)
    path = rig(weights_gb=1.0, ws_gb=20.0, cfg=small)
    assert tp.estimate(path)["ctx"] == 2048


def test_check_or_exit_refuses_with_numbers(rig, capsys):
    path = rig(weights_gb=30.0, ws_gb=20.0)
    with pytest.raises(SystemExit) as ei:
        tp.check_or_exit(path, ctx_tokens=4096)
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert "cannot fit" in err and "30.0 GB" in err and "20.0 GB" in err


def test_check_or_exit_permits_fit_skip_and_warns_on_kv_estimate(rig, monkeypatch, capsys):
    path = rig(weights_gb=10.0, ws_gb=20.0)
    assert tp.check_or_exit(path)["fits"] is True
    assert tp.check_or_exit(path, streaming=True) is None
    # Weights fit (10 GB < 20 GB), only huge KV estimate exceeds limit -> warn and proceed.
    est = tp.check_or_exit(path, ctx_tokens=1_000_000)
    assert est is not None and est["fits"] is False
    assert "warning:" in capsys.readouterr().err
    # Weights exceed limit -> overcommit overrides (while under RAM).
    import gmlx.stream.budget as budget
    monkeypatch.setattr(budget, "ram_bytes", lambda: 64 << 30)
    monkeypatch.setenv("GMLX_OVERCOMMIT", "1")
    over = rig(weights_gb=30.0, ws_gb=20.0)
    assert tp.check_or_exit(over)["fits"] is True


def test_estimator_failure_permits(rig, monkeypatch):
    path = rig(weights_gb=30.0, ws_gb=20.0)
    monkeypatch.setattr(tp, "_synth_config",
                        lambda p: (_ for _ in ()).throw(ValueError("nope")))
    assert tp.estimate(path) is None
    assert tp.check_or_exit(path) is None


def test_guard_run_translates_allocator_errors(capsys):
    def boom():
        raise RuntimeError("[metal::malloc] Attempting to allocate "
                           "103918075904 bytes which is greater than ...")

    with pytest.raises(SystemExit) as ei:
        tp.guard_run(boom, est={"need": 30 * GB, "ctx": 4096})
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert "out of GPU memory mid-run" in err and "~30.0 GB" in err


def test_guard_run_passes_through_other_errors():
    with pytest.raises(RuntimeError, match="unrelated"):
        tp.guard_run(lambda: (_ for _ in ()).throw(
            RuntimeError("unrelated failure")))
    assert tp.guard_run(lambda: 41 + 1) == 42


def test_synth_config_merges_shard_tensor_shapes(monkeypatch):
    # An MLA synth derives head dims from a projection tensor that a
    # later shard may hold; metadata comes from the first shard.
    from types import SimpleNamespace

    import gmlx.commands.tool_preflight as tp
    import gmlx.load.config_synth as cs
    import gmlx.load.headerscan as hs

    shards = {"a-00001-of-00002.gguf": [("blk.0.attn_q.weight", [4, 4])],
              "a-00002-of-00002.gguf": [("blk.0.attn_q_b.weight", [8, 2])]}
    monkeypatch.setattr(tp, "_shards", lambda p: list(shards))
    monkeypatch.setattr(hs, "scan_gguf", lambda p, include_tensors=True: SimpleNamespace(
        kv={"shard": p},
        tensors=[SimpleNamespace(name=n, shape=s) for n, s in shards[p]]))
    seen = {}

    def synth(kv, shapes, **kw):
        seen.update(kv=kv, shapes=shapes)
        return {"ok": 1}

    monkeypatch.setattr(cs, "synthesize_config", synth)
    assert tp._synth_config("a-00001-of-00002.gguf") == {"ok": 1}
    assert seen["kv"] == {"shard": "a-00001-of-00002.gguf"}
    assert seen["shapes"] == {"blk.0.attn_q.weight": [4, 4],
                              "blk.0.attn_q_b.weight": [8, 2]}
