#!/usr/bin/env python3
"""`cli.main` pre-load validation: fail-fast path checks (before the heavy
loader imports), --mmproj flag-compatibility errors/warnings, and the
--speculative ignored-flags warning. CPU-only: every load seam is a stub.
"""

from __future__ import annotations

import sys

import pytest

import gmlx.commands.cli as cli  # noqa: E402

# The modules main() imports for its dispatch exception types - transitively
# heavy (transformers). Poisoning them proves a check runs *before* them.
_HEAVY = ("gmlx.load.arch_table", "gmlx.load.preflight", "gmlx.load.vlm")


@pytest.fixture
def no_heavy_imports(monkeypatch):
    """Make the loader-stack imports explode so a test fails loudly if the
    pre-load validation no longer runs first."""
    for mod in _HEAVY:
        monkeypatch.setitem(sys.modules, mod, None)


@pytest.fixture
def gguf(tmp_path):
    p = tmp_path / "m.gguf"
    p.write_bytes(b"GGUF")
    return str(p)


@pytest.fixture
def mmproj(tmp_path):
    p = tmp_path / "mmproj.gguf"
    p.write_bytes(b"GGUF")
    return str(p)


# fail-fast path validation (before any heavy import)
def test_missing_gguf_fails_before_heavy_imports(no_heavy_imports, capsys):
    assert cli.main(["/no/such/model.gguf"]) == 2
    assert "no such file" in capsys.readouterr().err


def test_remote_ref_hint_fails_before_heavy_imports(no_heavy_imports, capsys):
    assert cli.main(["hf:org/repo/model.gguf"]) == 2
    assert "gmlx pull" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--mmproj", "--draft-gguf", "--adapter"])
def test_missing_companion_file_fails_fast(no_heavy_imports, gguf, flag, capsys):
    assert cli.main([gguf, flag, "/no/such/companion.gguf"]) == 2
    err = capsys.readouterr().err
    assert flag in err and "no such file" in err


# --mmproj flag compatibility
@pytest.mark.parametrize("extra,named", [
    (["--bench", "512"], "--bench"),
    (["--bench-depths", "0,4096"], "--bench-depths"),
    (["--report-only"], "--report-only"),
    (["--stream-cpu"], "--stream-cpu"),
])
def test_mmproj_rejects_unsupported_modes(no_heavy_imports, gguf, mmproj,
                                          extra, named, capsys):
    assert cli.main([gguf, "--mmproj", mmproj, *extra]) == 2
    err = capsys.readouterr().err
    assert named in err and "not supported with --mmproj" in err


def test_mmproj_accepts_stream_experts(no_heavy_imports, gguf, mmproj):
    """An over-RAM VLM is over-RAM in its text experts: --stream-experts has to
    reach the VLM path (placement runs on the text tower post-load) or the
    family is unloadable rather than merely slow. Clearing the compatibility
    check means main() runs on into the poisoned loader imports instead of
    returning 2."""
    with pytest.raises(ModuleNotFoundError):
        cli.main([gguf, "--mmproj", mmproj, "--stream-experts"])


def test_mmproj_error_names_all_offending_flags(no_heavy_imports, gguf, mmproj,
                                                capsys):
    rc = cli.main([gguf, "--mmproj", mmproj, "--bench", "512", "--stream-cpu"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "--bench" in err and "--stream-cpu" in err


def test_mmproj_warns_on_text_only_sampling_flags(gguf, mmproj, monkeypatch,
                                                  capsys):
    monkeypatch.setattr(cli, "_run_vlm", lambda args: 0)
    rc = cli.main([gguf, "--mmproj", mmproj, "--stop", "END",
                   "--xtc-probability", "0.5"])
    assert rc == 0                       # warned, still dispatched to VLM
    err = capsys.readouterr().err
    assert "ignored in VLM mode" in err
    assert "--stop" in err and "--xtc-probability" in err
    assert "--xtc-threshold" not in err  # unset flags are not named


def test_mmproj_no_warning_when_flags_unset(gguf, mmproj, monkeypatch, capsys):
    monkeypatch.setattr(cli, "_run_vlm", lambda args: 0)
    assert cli.main([gguf, "--mmproj", mmproj]) == 0
    assert "ignored in VLM mode" not in capsys.readouterr().err


# --speculative ignored-flags warning
@pytest.fixture
def spec_stubs(monkeypatch):
    """Stub the MTP load/generate seams so the speculative branch runs on CPU."""
    import gmlx.gen.generation as generation
    import gmlx.spec.mtp_load as mtp_load

    class _Tok:
        chat_template = None

    monkeypatch.setattr(mtp_load, "load_mtp_model",
                        lambda *a, **k: (object(), object(), {}, _Tok()))
    seen = {}

    def fake_generate_speculative(model, drafter, tok, prompt, **kwargs):
        seen.update(kwargs)
        return {"text": "", "tokens": 1, "elapsed_s": 0.1, "prefill_s": 0.0,
                "decode_tps": 10.0, "accept_rate": 0.5, "mean_accept_len": 1.5,
                "rounds": 1}
    monkeypatch.setattr(generation, "generate_speculative",
                        fake_generate_speculative)
    return seen


def test_speculative_warns_on_dropped_flags(gguf, spec_stubs, capsys):
    rc = cli.main([gguf, "--speculative", "--stop", "END", "--kv-bits", "8",
                   "--presence-penalty", "0.5", "--system-prompt", "be brief"])
    assert rc == 0
    err = capsys.readouterr().err
    assert "not applied on the MTP path" in err
    assert "--stop" in err
    assert "--presence-penalty" not in err    # applied on the MTP rounds
    assert spec_stubs["presence_penalty"] == 0.5
    assert "--logit-bias" not in err          # unset flags are not named
    assert "--system-prompt" not in err       # supported on MTP (baked), not dropped
    # --kv-bits is handled by the MTP engine itself (pooled packing or an
    # accurate per-model note), not the generic dropped-flags warning.
    assert "--kv-bits" not in err
    assert spec_stubs["kv_bits"] == 8         # forwarded to the engine
    assert spec_stubs["system_prompt"] == "be brief"   # forwarded to the walk


def test_speculative_no_warning_on_supported_flags(gguf, spec_stubs, capsys):
    rc = cli.main([gguf, "--speculative", "--temp", "0.7", "--top-k", "40"])
    assert rc == 0
    assert "not applied on the MTP path" not in capsys.readouterr().err
    # the supported sampling surface is forwarded
    assert spec_stubs["temp"] == 0.7 and spec_stubs["top_k"] == 40


# native-head MTP auto-enable (resolve_speculative)
@pytest.fixture
def native_head(monkeypatch):
    """Pretend the positional GGUF carries a native MTP head (skip the GGUF read)."""
    monkeypatch.setattr(cli, "_has_native_mtp_head", lambda *a, **k: True)


def _args(argv):
    return cli._build_parser().parse_args(argv)


def test_resolve_auto_on_for_native_head_clean(native_head, gguf):
    on, note = cli.resolve_speculative(_args([gguf]), gguf)
    assert on and "native MTP head detected" in note


def test_resolve_auto_off_without_native_head(gguf, monkeypatch):
    monkeypatch.setattr(cli, "_has_native_mtp_head", lambda *a, **k: False)
    monkeypatch.setattr(cli, "_companion_drafter", lambda p: None)
    on, note = cli.resolve_speculative(_args([gguf]), gguf)
    assert not on and note == ""


def test_resolve_auto_on_for_companion_family(gguf, monkeypatch):
    # A Qwen3.8-Flash-Next or Muse Glimmer text run pairs its companion
    # the way the --mmproj path does, not only a DeepSeek-V4 one.
    monkeypatch.setattr(cli, "_has_native_mtp_head", lambda *a, **k: False)
    monkeypatch.setattr(cli, "_companion_drafter",
                        lambda p: "/x/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf")
    on, note = cli.resolve_speculative(_args([gguf]), gguf)
    assert on and "mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf" in note


@pytest.mark.parametrize("flag", [
    ["--max-kv-size", "4096"], ["--repetition-penalty", "1.1"],
    ["--stop", "END"], ["--kv-bits", "8"], ["--logit-bias", '{"1": -100}'],
    ["--xtc-probability", "0.5"],
])
def test_resolve_auto_stays_on_despite_soft_flag(native_head, gguf, flag):
    # sticky AUTO: a soft sampler flag is dropped+warned at dispatch, NOT deferred,
    # so a habitual penalty never silently disables auto-MTP.
    on, note = cli.resolve_speculative(_args([gguf, *flag]), gguf)
    assert on and "native MTP head detected" in note


def test_resolve_stays_on_with_system_prompt(native_head, gguf):
    # both surfaces keep MTP on; the system prompt is baked into the templated turn.
    a = _args([gguf, "--system-prompt", "be brief", "--stop", "END"])
    assert cli.resolve_speculative(a, gguf)[0] is True
    assert cli.resolve_speculative(a, gguf)[0] is True


def test_resolve_hard_flag_defers_silently(native_head, gguf):
    on, note = cli.resolve_speculative(_args([gguf, "--stream-cpu"]), gguf)
    assert not on and note == ""        # no note: respecting an incompatible request


def test_resolve_adapter_composes_with_auto_mtp(native_head, gguf):
    on, note = cli.resolve_speculative(_args([gguf, "--adapter", "/x.gguf"]),
                                       gguf)
    assert on and "native MTP head detected" in note


def test_resolve_stream_experts_defers_auto_allows_explicit(native_head, gguf):
    # --stream-experts composes with MTP but auto stays OFF under streaming
    # (measured wash at no-think acceptance); explicit --speculative opts in.
    # --stream-cpu stays hard-incompatible either way.
    on, note = cli.resolve_speculative(_args([gguf, "--stream-experts"]), gguf)
    assert not on and note == ""
    on, _ = cli.resolve_speculative(
        _args([gguf, "--stream-experts", "--speculative"]), gguf)
    assert on
    assert cli.resolve_speculative(_args([gguf, "--stream-cpu"]), gguf)[0] is False


def test_resolve_explicit_mtp_forces_on_despite_flag(native_head, gguf):
    on, note = cli.resolve_speculative(
        _args([gguf, "--mtp", "--repetition-penalty", "1.3"]), gguf)
    assert on and note == ""            # explicit: the warning happens at dispatch


def test_resolve_no_mtp_forces_off(native_head, gguf):
    assert cli.resolve_speculative(_args([gguf, "--no-mtp"]),
                                   gguf)[0] is False


def test_resolve_config_false_disables_auto(native_head, gguf):
    a = _args([gguf])
    a.speculative = False               # config 'speculative: false' overlay
    on, note = cli.resolve_speculative(a, gguf)
    assert not on and note == ""


def test_main_auto_enables_mtp_for_native_head(gguf, spec_stubs, native_head,
                                               capsys):
    rc = cli.main([gguf, "--temp", "0.7"])   # no --speculative
    assert rc == 0
    assert "native MTP head detected" in capsys.readouterr().out
    assert spec_stubs["temp"] == 0.7         # dispatched through generate_speculative


# VLM x MTP: a loaded VLM serves text-only requests through the MTP path
@pytest.fixture
def draft(tmp_path):
    p = tmp_path / "draft.gguf"
    p.write_bytes(b"GGUF")
    return str(p)


@pytest.fixture
def vlm_mtp_stubs(monkeypatch):
    """Stub the VLM x MTP load/generate seams + the plain-VLM fallback (CPU)."""
    import gmlx.gen.generation as generation
    import gmlx.spec.mtp_load as mtp_load

    class _Tok:
        chat_template = None

    calls = {"mtp": 0, "vlm": 0, "gen_kwargs": None}

    def fake_load_vlm_mtp_model(*a, **k):
        return object(), object(), {}, _Tok(), object()

    def fake_generate_speculative(model, drafter, tok, prompt, **kwargs):
        calls["mtp"] += 1
        calls["gen_kwargs"] = kwargs
        return {"text": "", "tokens": 1, "elapsed_s": 0.1, "prefill_s": 0.0,
                "decode_tps": 10.0, "accept_rate": 0.5, "mean_accept_len": 1.5,
                "rounds": 1}

    def fake_run_vlm(args):
        calls["vlm"] += 1
        return 0

    monkeypatch.setattr(mtp_load, "load_vlm_mtp_model", fake_load_vlm_mtp_model)
    monkeypatch.setattr(generation, "generate_speculative", fake_generate_speculative)
    monkeypatch.setattr(cli, "_run_vlm", fake_run_vlm)
    return calls


def test_vlm_text_only_with_draft_routes_to_mtp(gguf, mmproj, draft,
                                                vlm_mtp_stubs, capsys):
    rc = cli.main([gguf, "--mmproj", mmproj, "--draft-gguf", draft,
                   "--prompt", "hi", "--system-prompt", "be brief"])
    assert rc == 0
    assert vlm_mtp_stubs["mtp"] == 1 and vlm_mtp_stubs["vlm"] == 0
    assert vlm_mtp_stubs["gen_kwargs"]["system_prompt"] == "be brief"
    assert "MTP speculative" in capsys.readouterr().out


def test_vlm_image_with_draft_routes_to_plain_vlm(gguf, mmproj, draft,
                                                  vlm_mtp_stubs):
    # an image request keeps the VLM path; the drafter is unused that request
    rc = cli.main([gguf, "--mmproj", mmproj, "--draft-gguf", draft,
                   "--image", "/some/pic.png", "--prompt", "describe"])
    assert rc == 0
    assert vlm_mtp_stubs["vlm"] == 1 and vlm_mtp_stubs["mtp"] == 0


def test_vlm_native_head_text_only_routes_to_mtp(gguf, mmproj, vlm_mtp_stubs,
                                                 monkeypatch):
    # no --draft-gguf: a native MTP head in the LLM GGUF drives VLM x MTP for a
    # text-only request (qwen3.5/3.6).
    monkeypatch.setattr(cli, "_has_native_mtp_head", lambda *a, **k: True)
    rc = cli.main([gguf, "--mmproj", mmproj, "--prompt", "hi"])
    assert rc == 0
    assert vlm_mtp_stubs["mtp"] == 1 and vlm_mtp_stubs["vlm"] == 0


def test_vlm_no_drafter_routes_to_plain_vlm(gguf, mmproj, vlm_mtp_stubs,
                                            monkeypatch):
    # no drafter available (no --draft-gguf, no native head) -> plain VLM
    monkeypatch.setattr(cli, "_has_native_mtp_head", lambda *a, **k: False)
    rc = cli.main([gguf, "--mmproj", mmproj, "--prompt", "hi"])
    assert rc == 0
    assert vlm_mtp_stubs["vlm"] == 1 and vlm_mtp_stubs["mtp"] == 0


def test_vlm_native_head_image_request_stays_plain_vlm(gguf, mmproj, vlm_mtp_stubs,
                                                       monkeypatch):
    # even with a native head, an image request stays on the VLM path
    monkeypatch.setattr(cli, "_has_native_mtp_head", lambda *a, **k: True)
    rc = cli.main([gguf, "--mmproj", mmproj, "--image", "/p.png", "--prompt", "x"])
    assert rc == 0
    assert vlm_mtp_stubs["vlm"] == 1 and vlm_mtp_stubs["mtp"] == 0


@pytest.fixture
def plain_image_family(monkeypatch):
    """The target header names a family with plain image positions."""
    import gmlx.load.discovery as discovery

    monkeypatch.setattr(discovery, "header_meta",
                        lambda *a, **k: {"arch": "inkling2"})
    monkeypatch.setattr(cli, "unfit_request", lambda *a, **k: None)
    seen = {}

    def fake_image_prompt(model, processor, prompt, images):
        seen["images"] = images
        return [1, 2, 3], "rows"

    monkeypatch.setattr(cli, "image_prompt", fake_image_prompt)
    return seen


def test_plain_position_image_with_draft_routes_to_mtp(
        gguf, mmproj, draft, vlm_mtp_stubs, plain_image_family):
    # Inkling 2 places image rows at plain positions: the drafted run
    # prefills them as prompt rows.
    rc = cli.main([gguf, "--mmproj", mmproj, "--draft-gguf", draft,
                   "--image", "/p.png", "--prompt", "x",
                   "--no-chat-template"])
    assert rc == 0
    assert vlm_mtp_stubs["mtp"] == 1 and vlm_mtp_stubs["vlm"] == 0
    assert plain_image_family["images"] == ["/p.png"]
    assert vlm_mtp_stubs["gen_kwargs"]["prompt_rows"] == "rows"


def test_a_resized_image_stays_plain_vlm(gguf, mmproj, draft, vlm_mtp_stubs,
                                         plain_image_family):
    rc = cli.main([gguf, "--mmproj", mmproj, "--draft-gguf", draft,
                   "--image", "/p.png", "--prompt", "x",
                   "--resize-shape", "224"])
    assert rc == 0
    assert vlm_mtp_stubs["vlm"] == 1 and vlm_mtp_stubs["mtp"] == 0


# _vlm_mtp_drafter_available precedence
def test_drafter_available_native_head(gguf, mmproj, monkeypatch):
    monkeypatch.setattr(cli, "_has_native_mtp_head", lambda *a, **k: True)
    assert cli._vlm_mtp_drafter_available(_args([gguf, "--mmproj", mmproj])) is True


def test_drafter_available_assistant_draft(gguf, mmproj, draft, monkeypatch):
    # an assistant drafter qualifies without consulting the GGUF for a native head
    monkeypatch.setattr(cli, "_has_native_mtp_head",
                        lambda *a, **k: pytest.fail("should not peek with --draft-gguf"))
    a = _args([gguf, "--mmproj", mmproj, "--draft-gguf", draft])
    assert cli._vlm_mtp_drafter_available(a) is True


def test_drafter_available_no_mtp_opts_out(gguf, mmproj, monkeypatch):
    monkeypatch.setattr(cli, "_has_native_mtp_head", lambda *a, **k: True)
    a = _args([gguf, "--mmproj", mmproj, "--no-mtp"])
    assert cli._vlm_mtp_drafter_available(a) is False


def test_drafter_available_none_without_head_or_draft(gguf, mmproj, monkeypatch):
    monkeypatch.setattr(cli, "_has_native_mtp_head", lambda *a, **k: False)
    monkeypatch.setattr(cli, "_companion_drafter", lambda p: None)
    assert cli._vlm_mtp_drafter_available(_args([gguf, "--mmproj", mmproj])) is False


def test_drafter_available_companion_auto(gguf, mmproj, monkeypatch):
    # A discoverable companion for a companion-only family auto-enables
    # VLM text-only MTP, same as the text path's auto.
    monkeypatch.setattr(cli, "_has_native_mtp_head", lambda *a, **k: False)
    monkeypatch.setattr(cli, "_companion_drafter",
                        lambda p: "/x/mtp-companion.gguf")
    assert cli._vlm_mtp_drafter_available(_args([gguf, "--mmproj", mmproj])) is True


def test_companion_drafter_restricted_to_auto_families(monkeypatch):
    import gmlx.load.discovery as discovery

    monkeypatch.setattr(discovery, "find_mtp_companion",
                        lambda gguf, arches, **_kw: "/x/companion.gguf")
    arch = {"v": "qwen4exp"}
    monkeypatch.setattr(discovery, "header_meta",
                        lambda p: {"arch": arch["v"]})
    assert cli._companion_drafter("/x/t.gguf") == "/x/companion.gguf"
    # qwen35 has a drafter row (dflash2) but its native head wins over a
    # sidecar: no auto.
    arch["v"] = "qwen35"
    assert cli._companion_drafter("/x/t.gguf") is None


# A companion-only family's auto MTP: DeepSeek-V4 declares a head its load
# never takes, and drafts only with a companion GGUF.
def _tiny_gguf(path, arch, kv):
    """A GGUF of ``arch`` at ``path`` with the uint32 keys ``kv`` and one
    small tensor."""
    import numpy as np
    from gguf import GGUFWriter

    path.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(path), arch)
    for k, v in kv.items():
        w.add_uint32(k, v)
    w.add_tensor("token_embd.weight", np.zeros((64, 4), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


def _dsv4(root, *, companion):
    """A DeepSeek-V4 GGUF under ``root`` whose header declares a head, with
    its DSpark drafter in MTP/ beside it when ``companion``."""
    folder = root / "DeepSeek-V4-Flash-GGUF"
    target = _tiny_gguf(folder / "DeepSeek-V4-Flash-Q4_K_M.gguf", "deepseek4",
                        {"deepseek4.embedding_length": 4096,
                         "deepseek4.nextn_predict_layers": 1})
    if companion:
        _tiny_gguf(folder / "MTP" / "DeepSeek-V4-Flash-DSpark-Q8_0.gguf",
                   "deepseek4-dspark", {"deepseek4-dspark.embedding_length": 4096})
    return target


_OFF = "speculative decoding off"


class _Loaded(Exception):
    """The load a run reached; the run stops there."""


@pytest.fixture
def loads(monkeypatch, tmp_path):
    """The plain and MTP text loads, stubbed to record which one a run
    takes and stop it there."""
    import gmlx.load.loader as loader
    import gmlx.spec.mtp_load as mtp_load

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    seen = []

    def stop(kind):
        def load(*a, **k):
            seen.append(kind)
            raise _Loaded(kind)
        return load

    monkeypatch.setattr(loader, "load_model", stop("plain"))
    monkeypatch.setattr(mtp_load, "load_mtp_model", stop("mtp"))
    return seen


def test_a_dsv4_run_with_no_companion_loads_plain_and_says_why(
        loads, tmp_path, capsys):
    # `gmlx run` with no flag took the head the header declares as a
    # drafter, and the load refused for want of a companion: the run
    # exited and never loaded plain.
    target = _dsv4(tmp_path, companion=False)
    with pytest.raises(_Loaded):
        cli.main([target, "--prompt", "hi", "--max-tokens", "1"])
    assert loads == ["plain"]
    out = capsys.readouterr().out
    assert _OFF in out and "--draft-gguf" in out


def test_a_dsv4_run_drafts_with_the_companion_it_finds(loads, tmp_path):
    target = _dsv4(tmp_path, companion=True)
    with pytest.raises(_Loaded):
        cli.main([target, "--prompt", "hi", "--max-tokens", "1"])
    assert loads == ["mtp"]


def _refusal_names_both_ways_out(err):
    assert "needs its companion drafter" in err
    assert "--draft-gguf <path> (config: draft_gguf)" in err
    assert "--no-mtp (config: speculative: false)" in err


@pytest.mark.parametrize("flag", ["--speculative", "--native-mtp"])
def test_a_dsv4_run_that_asks_for_mtp_with_no_companion_refuses_before_a_read(
        flag, monkeypatch, tmp_path, capsys):
    # The real MTP load refuses before it pages the file in or reads the
    # target's tensors, naming both ways out for run and for a config;
    # the run never loads plain.
    import gmlx.load.loader as loader
    import gmlx.spec.mtp_load as mtp_load

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    target = _dsv4(tmp_path, companion=False)
    plain, read = [], []
    monkeypatch.setattr(loader, "load_model",
                        lambda *a, **k: plain.append(a) or pytest.fail("plain load"))
    monkeypatch.setattr(mtp_load, "maybe_populate_for_load",
                        lambda *a, **k: read.append("populate"))
    monkeypatch.setattr(mtp_load, "load_gguf_wire_bytes",
                        lambda *a, **k: read.append("tensors") or pytest.fail("read"))
    rc = cli.main([target, flag, "--prompt", "hi", "--max-tokens", "1"])
    err = capsys.readouterr().err
    assert rc == 1 and plain == [] and read == []
    _refusal_names_both_ways_out(err)


@pytest.mark.parametrize("flag", ["--speculative", "--native-mtp"])
def test_a_dsv4_vlm_run_that_asks_for_mtp_with_no_companion_refuses_before_a_build(
        flag, mmproj, monkeypatch, tmp_path, capsys):
    # The VLM MTP load built the whole VLM, then found no companion.
    import gmlx.load.vlm as vlm

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    target = _dsv4(tmp_path, companion=False)
    built, plain = [], []

    def build(*a, **k):
        built.append(a)
        raise RuntimeError("VLM build")

    monkeypatch.setattr(vlm, "load_vlm_model", build)
    monkeypatch.setattr(cli, "_run_vlm", lambda args: plain.append(args) or 0)
    rc = cli.main([target, "--mmproj", mmproj, flag, "--prompt", "hi"])
    err = capsys.readouterr().err
    assert rc == 1 and built == [] and plain == []
    _refusal_names_both_ways_out(err)


def _stop_at_the_read_and_the_build(monkeypatch):
    """Stub the text MTP load's page-in and the VLM build to record which
    one a load reached and stop it there."""
    import gmlx.load.vlm as vlm
    import gmlx.spec.mtp_load as mtp_load

    reached = []

    def stop(kind):
        def f(*a, **k):
            reached.append(kind)
            raise _Loaded(kind)
        return f

    monkeypatch.setattr(mtp_load, "maybe_populate_for_load", stop("read"))
    monkeypatch.setattr(vlm, "load_vlm_model", stop("build"))
    return reached


@pytest.mark.parametrize("vlm", [False, True])
def test_a_dsv4_run_with_a_named_drafter_loads_with_it(
        vlm, mmproj, monkeypatch, tmp_path, capsys):
    # --draft-gguf on a DeepSeek-V4 with no companion beside it: the load
    # takes the named file without a search, so it goes on to read the
    # model (text) or build the VLM, where a search would refuse.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    target = _dsv4(tmp_path, companion=False)
    named = _tiny_gguf(tmp_path / "drafters" / "DeepSeek-V4-Flash-DSpark-BF16.gguf",
                       "deepseek4-dspark",
                       {"deepseek4-dspark.embedding_length": 4096})
    reached = _stop_at_the_read_and_the_build(monkeypatch)
    with pytest.raises(_Loaded):
        cli.main([target, "--draft-gguf", named, "--prompt", "hi",
                  "--max-tokens", "1", *(["--mmproj", mmproj] if vlm else [])])
    assert reached == ["build" if vlm else "read"]
    assert "needs its companion drafter" not in capsys.readouterr().err


@pytest.mark.parametrize("vlm", [False, True])
def test_a_run_whose_arch_names_dsv4_refuses_before_a_read(
        vlm, mmproj, monkeypatch, tmp_path, capsys):
    # A DeepSeek-V4 GGUF whose header names an arch gmlx does not know,
    # run with --arch deepseek4 and --speculative and no companion: the
    # load judges the family by --arch, as the rest of the load does, so
    # it refuses before it reads the file or builds the VLM.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    target = _tiny_gguf(
        tmp_path / "DeepSeek-V4-Flash-GGUF" / "DeepSeek-V4-Flash-Q4_K_M.gguf",
        "deepseek-v4", {"deepseek-v4.embedding_length": 4096,
                        "deepseek-v4.nextn_predict_layers": 1})
    reached = _stop_at_the_read_and_the_build(monkeypatch)
    rc = cli.main([target, "--arch", "deepseek4", "--speculative", "--prompt",
                   "hi", "--max-tokens", "1",
                   *(["--mmproj", mmproj] if vlm else [])])
    assert rc == 1 and reached == []
    _refusal_names_both_ways_out(capsys.readouterr().err)


@pytest.mark.parametrize("vlm", [False, True])
@pytest.mark.parametrize("family", ["qwen35", "dsv4"])
def test_only_a_companion_family_looks_for_its_drafter_before_the_read(
        family, vlm, mmproj, monkeypatch, tmp_path):
    # Qwen3.5 drafts with the head in its own file and looks for a drafter
    # only once its config is read. DeepSeek-V4 looks first, so a missing
    # companion refuses before the file is read or the VLM built.
    import gmlx.spec.mtp_load as mtp_load

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    if family == "qwen35":
        target = _tiny_gguf(tmp_path / "Qwen3.5-9B-GGUF" / "Qwen3.5-9B-Q4_K_M.gguf",
                            "qwen35", {"qwen35.block_count": 2,
                                       "qwen35.embedding_length": 4096,
                                       "qwen35.nextn_predict_layers": 1})
    else:
        target = _dsv4(tmp_path, companion=True)
    real = mtp_load._resolve_companion_drafter
    searched = []
    monkeypatch.setattr(
        mtp_load, "_resolve_companion_drafter",
        lambda mt, path, *, log: searched.append(mt) or real(mt, path, log=log))
    reached = _stop_at_the_read_and_the_build(monkeypatch)
    with pytest.raises(_Loaded):
        if vlm:
            mtp_load.load_vlm_mtp_model(target, mmproj)
        else:
            mtp_load.load_mtp_model(target)
    assert reached == ["build" if vlm else "read"]
    assert searched == ([] if family == "qwen35" else ["deepseek_v4"])


def _qwen4(root, *, head):
    """A Qwen4 GGUF whose header declares an MTP head, with the head's
    tensors in the file when ``head`` (a quant may strip them)."""
    import numpy as np
    from gguf import GGUFWriter

    path = root / "Qwen4-35B-A3B-GGUF" / "Qwen4-35B-A3B-Q4_K_M.gguf"
    path.parent.mkdir(parents=True, exist_ok=True)
    w = GGUFWriter(str(path), "qwen4exp")
    w.add_uint32("qwen4exp.block_count", 2)
    w.add_uint32("qwen4exp.embedding_length", 4096)
    w.add_uint32("qwen4exp.nextn_predict_layers", 1)
    w.add_tensor("token_embd.weight", np.zeros((64, 4), np.float32))
    if head:
        w.add_tensor("blk.1.nextn.eh_proj.weight", np.zeros((8, 4), np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return str(path)


@pytest.mark.parametrize("vlm", [False, True])
@pytest.mark.parametrize("head", [True, False])
def test_a_qwen4_file_that_carries_its_head_drafts_with_it(
        head, vlm, mmproj, monkeypatch, tmp_path):
    # Qwen4's family drafts with a companion, but a file that carries its
    # head drafts with the head. With no companion beside it, run, chat and
    # serve keep it speculative, the load searches for no companion before
    # the read, and the fit check prices the head. A quant that stripped
    # the head drafts only with a companion, so with none it loads plain.
    from types import SimpleNamespace

    import gmlx.load.discovery as discovery
    import gmlx.spec.mtp_load as mtp_load
    from gmlx.serve.residency_build import _no_drafter_to_find

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    target = _qwen4(tmp_path, head=head)
    assert cli._companion_only(target) is not head
    spec = SimpleNamespace(speculative=True, speculative_auto=True,
                           draft_gguf=None)
    assert _no_drafter_to_find(target, spec) == (None if head else "qwen4_exp")
    assert discovery.speculative_drafter_bytes(target) == (
        discovery.mtp_block_bytes(target) if head else 0)
    if head:
        assert discovery.mtp_block_bytes(target) > 0
    # A named drafter's line points at the head only where the head drafts.
    note = mtp_load._named_drafter_note("qwen4_exp", 1, "/m/d.gguf", target)
    assert (note is not None) is head
    reached = _stop_at_the_read_and_the_build(monkeypatch)
    load = (lambda: mtp_load.load_vlm_mtp_model(target, mmproj) if vlm
            else mtp_load.load_mtp_model(target))
    if head:
        with pytest.raises(_Loaded):
            load()
        assert reached == ["build" if vlm else "read"]
    else:
        with pytest.raises(ValueError, match="needs its companion drafter"):
            load()
        assert reached == []


def test_a_named_drafter_points_at_the_head_only_where_the_head_drafts():
    # A load with --draft-gguf on a file that declares a head says
    # --native-mtp would use it. DeepSeek-V4's head never drafts, so its
    # load does not say so.
    from gmlx.spec.mtp_load import _named_drafter_note

    note = _named_drafter_note("qwen3_5", 1, "/m/Qwen3.5-9B-DFlash-Q8_0.gguf")
    assert note == ("[mtp] native MTP head present; using external drafter "
                    "Qwen3.5-9B-DFlash-Q8_0.gguf (pass --native-mtp to use the "
                    "head)")
    assert _named_drafter_note("qwen3_5", 0, "/m/d.gguf") is None
    assert _named_drafter_note("deepseek_v4", 1, "/m/d.gguf") is None


@pytest.mark.parametrize("model_type", ["qwen3_5", "deepseek_v4"])
def test_a_vlm_load_with_a_named_drafter_says_the_head_could_draft(
        monkeypatch, capsys, model_type):
    # A verbose VLM MTP load prints the line before it loads the drafter.
    # DeepSeek-V4's head never drafts, so its load does not say so.
    from types import SimpleNamespace

    import gmlx.load.vlm as vlm
    import gmlx.spec.mtp_load as mtp_load

    class _LM:
        def __getattr__(self, name):              # every hook the load probes
            return object()

    config = {"model_type": model_type,
              "text_config": {"model_type": model_type, "mtp_num_hidden_layers": 1}}
    monkeypatch.setattr(vlm, "load_vlm_model", lambda *a, **k: (
        SimpleNamespace(language_model=_LM()), config, SimpleNamespace(),
        SimpleNamespace(chat_template=None)))
    monkeypatch.setattr(mtp_load, "_arm_spec_target", lambda *a, **k: None)

    def stop(*a, **k):
        raise _Loaded("drafter")

    monkeypatch.setattr(mtp_load, "_load_assistant_drafter", stop)
    with pytest.raises(_Loaded):
        mtp_load.load_vlm_mtp_model(
            "/m/Qwen3.5-9B-Q4_K_M.gguf", "/m/mmproj-F16.gguf",
            draft_gguf_path="/m/Qwen3.5-9B-DFlash-Q8_0.gguf", verbose=True)
    hint = ("[mtp] native MTP head present; using external drafter "
            "Qwen3.5-9B-DFlash-Q8_0.gguf (pass --native-mtp to use the head)")
    assert (hint in capsys.readouterr().out) is (model_type == "qwen3_5")


def test_a_dsv4_vlm_run_with_no_companion_takes_the_plain_vlm_path(
        vlm_mtp_stubs, mmproj, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    target = _dsv4(tmp_path, companion=False)
    assert cli.main([target, "--mmproj", mmproj, "--prompt", "hi"]) == 0
    assert vlm_mtp_stubs["vlm"] == 1 and vlm_mtp_stubs["mtp"] == 0
    assert capsys.readouterr().out.count(_OFF) == 1


@pytest.mark.parametrize("companion", [False, True])
def test_a_dsv4_image_run_decodes_plain_and_gives_no_advice(
        companion, vlm_mtp_stubs, mmproj, monkeypatch, tmp_path, capsys):
    # DeepSeek-V4 drafts on no image: an image run decodes plain with or
    # without a companion, so --draft-gguf would not turn drafting on.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    target = _dsv4(tmp_path, companion=companion)
    img = tmp_path / "x.png"
    img.write_bytes(b"\x89PNG")
    assert cli.main([target, "--mmproj", mmproj, "--image", str(img),
                     "--prompt", "hi"]) == 0
    assert vlm_mtp_stubs["vlm"] == 1 and vlm_mtp_stubs["mtp"] == 0
    assert _OFF not in capsys.readouterr().out


def test_a_dsv4_vlm_run_with_no_mtp_says_nothing_of_a_drafter(
        vlm_mtp_stubs, mmproj, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    target = _dsv4(tmp_path, companion=False)
    assert cli.main([target, "--mmproj", mmproj, "--no-mtp",
                     "--prompt", "hi"]) == 0
    assert vlm_mtp_stubs["vlm"] == 1 and vlm_mtp_stubs["mtp"] == 0
    assert _OFF not in capsys.readouterr().out


def test_a_flash_next_vlm_run_with_no_head_and_no_companion_stays_quiet(
        vlm_mtp_stubs, mmproj, monkeypatch, tmp_path, capsys):
    # A Qwen3.8-Flash-Next file declares no head: with no companion it
    # decodes plain and quiet, as its text run does.
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    target = _tiny_gguf(
        tmp_path / "Qwen3.8-Flash-Next-GGUF" / "Qwen3.8-Flash-Next-Q4_K_M.gguf",
        "qwen4exp", {"qwen4exp.block_count": 2,
                     "qwen4exp.embedding_length": 4096})
    assert cli.resolve_speculative(_args([target]), target) == (False, "")
    assert cli.main([target, "--mmproj", mmproj, "--prompt", "hi"]) == 0
    assert vlm_mtp_stubs["vlm"] == 1 and vlm_mtp_stubs["mtp"] == 0
    assert _OFF not in capsys.readouterr().out


def test_a_dsv4_vlm_run_names_the_companion_it_drafts_with(
        vlm_mtp_stubs, mmproj, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    target = _dsv4(tmp_path, companion=True)
    assert cli.main([target, "--mmproj", mmproj, "--prompt", "hi"]) == 0
    assert vlm_mtp_stubs["mtp"] == 1 and vlm_mtp_stubs["vlm"] == 0
    out = capsys.readouterr().out
    assert "companion MTP drafter detected: DeepSeek-V4-Flash-DSpark-Q8_0.gguf" in out
    assert _OFF not in out


def test_a_dsv4_vlm_run_drafts_only_with_a_companion_or_when_asked(
        mmproj, monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    bare = _dsv4(tmp_path / "bare", companion=False)
    paired = _dsv4(tmp_path / "paired", companion=True)
    assert cli._run_mode(_args([bare, "--mmproj", mmproj])) == "vlm"
    assert cli._run_mode(_args([paired, "--mmproj", mmproj])) == "vlm_mtp"
    # An explicit --speculative keeps the drafter path, whose load refuses.
    assert cli._run_mode(_args([bare, "--mmproj", mmproj,
                                "--speculative"])) == "vlm_mtp"


@pytest.fixture
def chat_load(monkeypatch, tmp_path, capsys):
    """``gmlx chat`` up to its model load: the MTP decision the backend
    gets, and what the chat printed before it."""
    import gmlx.tui.chat as chat

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    def run(argv):
        seen = {}

        def backend(args, kv_kwargs, *, speculative, vlm_mtp):
            seen.update(speculative=speculative, vlm_mtp=vlm_mtp)
            raise chat._ChatExit(0)

        monkeypatch.setattr(chat, "_load_chat_backend", backend)
        assert chat.cmd_chat(argv) == 0
        return seen, capsys.readouterr().out
    return run


@pytest.mark.parametrize("vlm", [False, True])
def test_a_dsv4_chat_with_no_companion_loads_plain_and_says_why_once(
        vlm, chat_load, mmproj, tmp_path):
    target = _dsv4(tmp_path, companion=False)
    seen, out = chat_load([target, *(["--mmproj", mmproj] if vlm else [])])
    assert seen == {"speculative": False, "vlm_mtp": False}
    assert out.count(_OFF) == 1


def test_a_dsv4_vlm_chat_drafts_text_turns_with_its_companion(
        chat_load, mmproj, tmp_path):
    target = _dsv4(tmp_path, companion=True)
    seen, out = chat_load([target, "--mmproj", mmproj])
    assert seen == {"speculative": False, "vlm_mtp": True}
    assert _OFF not in out


def test_a_dsv4_vlm_chat_with_no_mtp_says_nothing_of_a_drafter(
        chat_load, mmproj, tmp_path):
    target = _dsv4(tmp_path, companion=False)
    seen, out = chat_load([target, "--mmproj", mmproj, "--no-mtp"])
    assert seen == {"speculative": False, "vlm_mtp": False}
    assert _OFF not in out


def test_speculative_forwards_template_config_and_warns_new_drops(
        gguf, spec_stubs, capsys):
    rc = cli.main([gguf, "--speculative",
                   "--chat-template-config", '{"enable_thinking": false}',
                   "--thinking-budget", "256",
                   "--prefill-step-size", "1024",
                   "--max-kv-size", "512"])
    assert rc == 0
    err = capsys.readouterr().err
    # forwarded, not dropped
    assert spec_stubs["template_kwargs"] == {"enable_thinking": False}
    assert "--chat-template-config" not in err
    # the budget and prefill step ride the owned rounds now: forwarded, not warned
    assert spec_stubs["thinking_budget"] == 256
    assert "--thinking-budget" not in err
    assert spec_stubs["prefill_step_size"] == 1024
    assert "--prefill-step-size" not in err
    # still-dropped flags fire the warning + --no-mtp hint
    assert "--max-kv-size" in err
    assert "not applied on the MTP path" in err


def test_vlm_mtp_forwards_kv_bits_and_template_config(gguf, mmproj, draft,
                                                      vlm_mtp_stubs):
    rc = cli.main([gguf, "--mmproj", mmproj, "--draft-gguf", draft,
                   "--prompt", "hi", "--kv-bits", "8",
                   "--chat-template-config", '{"enable_thinking": false}'])
    assert rc == 0
    kw = vlm_mtp_stubs["gen_kwargs"]
    assert kw["kv_bits"] == 8 and kw["kv_group_size"] == 64
    assert kw["template_kwargs"] == {"enable_thinking": False}
