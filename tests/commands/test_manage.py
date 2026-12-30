#!/usr/bin/env python3
"""``validate`` / ``pull`` verbs - local + remote header validation and the
download path. CPU-only: the HTTP fetch (``remote.http_get_prefix``) and the
downloaders (``manage._hf_download`` / ``manage._url_download``) are seams.
"""

from __future__ import annotations

import errno
import json
import urllib.error

import numpy as np
import pytest

from gguf import GGMLQuantizationType as GT  # noqa: E402
from gguf import GGUFWriter, quants  # noqa: E402

import gmlx.commands.manage as manage  # noqa: E402
import gmlx.load.remote as remote  # noqa: E402


def _weight(codec):
    if codec.name.startswith(("IQ", "TQ")):
        from gguf.constants import GGML_QUANT_SIZES
        _, tsize = GGML_QUANT_SIZES[codec]
        return np.zeros((4, 2 * tsize), dtype=np.uint8)
    s = np.random.default_rng(0).standard_normal((8, 64)).astype(np.float32) * 0.1
    return quants.quantize(s, codec)


def _mint(path, *, arch="llama", codec=GT.Q4_0) -> bytes:
    w = GGUFWriter(str(path), arch)
    w.add_tensor("plain.f32", np.zeros((4, 16), dtype=np.float32), raw_dtype=GT.F32)
    w.add_tensor("blk.0.attn_q.weight", _weight(codec), raw_dtype=codec)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with open(path, "rb") as f:
        return f.read()


def _serve(monkeypatch, payload: bytes, total: int | None = None):
    """Point remote header reads at fixed bytes (no network). The seam returns
    ``(data, total)`` like a real range response; ``total`` overrides the size
    it advertises, which is where remote size/fit verdicts come from."""
    size = len(payload) if total is None else total
    monkeypatch.setattr(remote, "http_get_prefix",
                        lambda url, end, *, timeout=30.0: (payload[:end], size))


def _serve_shards(monkeypatch, mapping: dict, totals: dict | None = None):
    """Serve different header bytes per shard, keyed by a substring of the URL.
    ``totals`` gives each shard the size its range response advertises."""
    def fake_get(url, end, *, timeout=30.0):
        for key, payload in mapping.items():
            if key in url:
                size = (totals or {}).get(key, len(payload))
                return payload[:end], size
        raise AssertionError(f"unexpected url: {url}")
    monkeypatch.setattr(remote, "http_get_prefix", fake_get)


@pytest.fixture(autouse=True)
def _offline_listing(monkeypatch):
    """Keep the repo-listing call (pull's disk pre-check) off the network.
    Tests that need a listing monkeypatch ``remote.hf_list_dir`` themselves."""
    def offline(*a, **k):
        raise remote.RemoteError("no network in tests")
    monkeypatch.setattr(remote, "hf_list_dir", offline)


def _listing(monkeypatch, files: dict):
    """Fake the HF tree listing with fixed per-file sizes."""
    monkeypatch.setattr(
        remote, "hf_list_dir",
        lambda repo, path, revision="main", **k:
        [(n, "file", s) for n, s in files.items()])


# validate: local
def test_validate_local_ok(tmp_path, capsys):
    p = tmp_path / "ok.gguf"
    _mint(p, arch="llama", codec=GT.Q4_0)
    rc = manage.cmd_validate([str(p)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "loadable" in out and "not loadable" not in out
    assert "llama" in out


def test_validate_local_adapter_companion(tmp_path, capsys):
    # A trained LoRA adapter (general.type=adapter) carries its BASE arch, so
    # without the type check it grades loadable and later 500s if served.
    import gguf

    p = tmp_path / "my-lora.gguf"
    w = GGUFWriter(str(p), "qwen3")
    w.add_type(gguf.GGUFType.ADAPTER)
    w.add_string(gguf.Keys.Adapter.TYPE, "lora")
    w.add_tensor("blk.0.attn_q.weight.lora_a",
                 np.zeros((8, 64), dtype=np.float32), raw_dtype=GT.F32)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    rc = manage.cmd_validate([str(p)])
    out = capsys.readouterr().out
    assert rc == 0                                # valid for its purpose
    assert "adapter companion" in out
    assert "[LoRA adapter]" in out
    assert "=> loadable" not in out


def test_validate_local_unsupported_fails(tmp_path, capsys):
    # Ternary TQ stays unkernelled (the whole IQ family now loads).
    p = tmp_path / "tq.gguf"
    _mint(p, codec=GT.TQ1_0)
    rc = manage.cmd_validate([str(p)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "not loadable" in out
    assert "TQ1_0" in out


def test_validate_unknown_arch_fails(tmp_path, capsys):
    p = tmp_path / "bogus.gguf"
    _mint(p, arch="totally_made_up_arch", codec=GT.Q4_0)
    rc = manage.cmd_validate([str(p)])
    out = capsys.readouterr().out
    assert rc == 1                       # codecs ok, but arch is unmapped
    assert "[unsupported]" in out


def test_validate_hadamard_fold_outside_loader_support_fails(tmp_path, capsys):
    # The loader applies the fold only for version 1 on HADAMARD_ARCHES, so a
    # folded llama file must not grade loadable.
    p = tmp_path / "folded.gguf"
    w = GGUFWriter(str(p), "llama")
    w.add_uint32("prism.hadamard.version", 1)
    w.add_tensor("blk.0.attn_q.weight", _weight(GT.Q4_0), raw_dtype=GT.Q4_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    rc = manage.cmd_validate([str(p)])
    out = capsys.readouterr().out
    assert rc == 1
    assert "not loadable" in out and "Hadamard fold" in out


def test_hadamard_fold_error_matches_loader_gate():
    from gmlx.load.preflight import hadamard_fold_error

    assert hadamard_fold_error("llama", None) is None
    assert hadamard_fold_error("qwen35", 1) is None
    assert "version 1" in hadamard_fold_error("qwen35", 2)
    assert "llama" in hadamard_fold_error("llama", 1)


def test_validate_json(tmp_path, capsys):
    p = tmp_path / "ok.gguf"
    _mint(p, codec=GT.Q4_0)
    rc = manage.cmd_validate([str(p), "--json"])
    v = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert v["loadable"] is True
    assert v["arch"] == "llama"
    assert v["codecs"]["Q4_0"] == 1


def test_validate_missing_local_file(tmp_path, capsys):
    rc = manage.cmd_validate([str(tmp_path / "nope.gguf")])
    assert rc == 2
    assert "no such file" in capsys.readouterr().err


def test_validate_incomplete_split_reports_cleanly(tmp_path, capsys):
    # First shard present, 2 and 3 missing: validate must report the gap as a clean
    # verdict (rc 2 + stderr message), not crash with a FileNotFoundError traceback.
    _mint(tmp_path / "m-00001-of-00003.gguf", codec=GT.Q4_0)
    rc = manage.cmd_validate([str(tmp_path / "m-00001-of-00003.gguf")])
    assert rc == 2
    err = capsys.readouterr().err
    assert "incomplete split GGUF" in err and "2/3 shard(s) missing" in err


# validate: remote
def test_validate_remote_ok(tmp_path, monkeypatch, capsys):
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    rc = manage.cmd_validate(["hf:org/repo/model.gguf"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "loadable" in out
    assert "source: hf" in out


def test_validate_remote_unsupported_fails(tmp_path, monkeypatch, capsys):
    _serve(monkeypatch, _mint(tmp_path / "tq.gguf", codec=GT.TQ1_0))
    rc = manage.cmd_validate(["https://example.com/iq.gguf"])
    assert rc == 1
    assert "not loadable" in capsys.readouterr().out


# pull
def _list(monkeypatch, entries):
    """Fake the HF tree listing. ``entries`` is [(path, type, size), ...]."""
    monkeypatch.setattr(remote, "hf_list_dir",
                        lambda repo, path, rev, **kw: entries)


def test_group_shard_sets():
    paths = [
        "UD-Q5_K_M/m-00001-of-00004.gguf", "UD-Q5_K_M/m-00002-of-00004.gguf",
        "UD-Q5_K_M/m-00003-of-00004.gguf", "UD-Q5_K_M/m-00004-of-00004.gguf",
        "UD-Q2_K/m-00001-of-00002.gguf", "UD-Q2_K/m-00002-of-00002.gguf",
        "plain.gguf",
    ]
    reps = sorted(manage._group_shard_sets(paths).values())
    assert reps == ["UD-Q2_K/m-00001-of-00002.gguf",
                    "UD-Q5_K_M/m-00001-of-00004.gguf", "plain.gguf"]


def test_resolve_folder_single_set(monkeypatch, capsys):
    _list(monkeypatch, [
        ("UD-Q5_K_M/m-00001-of-00002.gguf", "file", 8),
        ("UD-Q5_K_M/m-00002-of-00002.gguf", "file", 49),
    ])
    ref = manage._resolve_to_file(remote.parse_ref("hf:org/repo/UD-Q5_K_M"))
    assert ref.is_dir is False
    assert ref.path_in_repo == "UD-Q5_K_M/m-00001-of-00002.gguf"
    assert "[resolved]" in capsys.readouterr().err


def test_resolve_folder_multi_lists(monkeypatch):
    _list(monkeypatch, [
        ("UD-Q5_K_M/m-00001-of-00002.gguf", "file", 8),
        ("UD-Q5_K_M/m-00002-of-00002.gguf", "file", 49),
        ("UD-Q2_K/m.gguf", "file", 20),
    ])
    with pytest.raises(remote.RemoteError) as ei:
        manage._resolve_to_file(remote.parse_ref("hf:org/repo"))
    msg = str(ei.value)
    assert "2 GGUF models" in msg
    assert "hf:org/repo/UD-Q5_K_M/m-00001-of-00002.gguf" in msg
    assert "hf:org/repo/UD-Q2_K/m.gguf" in msg


def test_validate_repo_multi_lists_stdout_exit_zero(monkeypatch, capsys):
    _list(monkeypatch, [
        ("UD-Q5_K_M/m-00001-of-00002.gguf", "file", 8),
        ("UD-Q5_K_M/m-00002-of-00002.gguf", "file", 49),
        ("UD-Q2_K/m.gguf", "file", 20),
    ])
    rc = manage.cmd_validate(["hf:org/repo"])
    assert rc == 0
    out, err = capsys.readouterr()
    assert "2 GGUF models" in out
    assert "hf:org/repo/UD-Q5_K_M/m-00001-of-00002.gguf" in out
    assert "hf:org/repo/UD-Q2_K/m.gguf" in out
    assert "error" not in err


def test_validate_repo_multi_json(monkeypatch, capsys):
    _list(monkeypatch, [
        ("a.gguf", "file", 8),
        ("b.gguf", "file", 9),
    ])
    rc = manage.cmd_validate(["hf:org/repo", "--json"])
    assert rc == 0
    v = json.loads(capsys.readouterr().out)
    assert v["repo"] == "org/repo"
    assert v["models"] == ["hf:org/repo/a.gguf", "hf:org/repo/b.gguf"]


def test_pull_repo_multi_still_errors(tmp_path, monkeypatch, capsys):
    _list(monkeypatch, [
        ("a.gguf", "file", 8),
        ("b.gguf", "file", 9),
    ])
    rc = manage.cmd_pull(["hf:org/repo", "--to", str(tmp_path)])
    assert rc != 0
    assert "pass one" in capsys.readouterr().err


def test_resolve_folder_no_gguf_lists_subdirs(monkeypatch):
    _list(monkeypatch, [("UD-Q5_K_M", "directory", 0),
                        ("UD-Q2_K_XL", "directory", 0),
                        ("README.md", "file", 1)])
    with pytest.raises(remote.RemoteError) as ei:
        manage._resolve_to_file(remote.parse_ref("hf:org/repo"))
    msg = str(ei.value)
    assert "no .gguf files" in msg
    assert "hf:org/repo/UD-Q5_K_M" in msg


@pytest.mark.parametrize("path,named", [
    ("Mainline_Support/m-UD-Q4_K_XL.gguf_file", True),
    ("missing-folder", False),
])
def test_a_ref_to_another_file_type_says_so(monkeypatch, path, named):
    def gone(repo, path, revision="main", **kw):
        raise remote.RemoteError(f"not found on Hugging Face: {repo}/{path}")

    monkeypatch.setattr(remote, "hf_list_dir", gone)
    with pytest.raises(remote.RemoteError) as ei:
        manage._resolve_to_file(remote.parse_ref(f"hf:org/repo/{path}"))
    assert ("is not a .gguf file" in str(ei.value)) is named
    assert "not found on Hugging Face" in str(ei.value)


def test_validate_folder_resolves_and_checks(tmp_path, monkeypatch, capsys):
    _list(monkeypatch, [("d/m-00001-of-00001.gguf", "file", 8)])
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    rc = manage.cmd_validate(["hf:org/repo/d"])
    assert rc == 0
    assert "loadable" in capsys.readouterr().out


def test_validate_remote_split_aggregates(tmp_path, monkeypatch, capsys):
    # shard 1 is loadable on its own; shard 2 hides a TQ codec. The aggregate
    # verdict must be not loadable - the whole point of checking every shard.
    s1 = _mint(tmp_path / "s1.gguf", arch="llama", codec=GT.Q4_0)
    s2 = _mint(tmp_path / "s2.gguf", arch="llama", codec=GT.TQ1_0)
    _serve_shards(monkeypatch, {"00001-of-00002": s1, "00002-of-00002": s2})
    rc = manage.cmd_validate(["hf:org/repo/model-00001-of-00002.gguf"])
    out = capsys.readouterr().out
    assert rc == 1
    assert "across 2 shards" in out
    assert "TQ1_0" in out and "not loadable" in out
    assert "llama" in out                    # arch came from shard 1


def test_validate_remote_split_from_any_shard(tmp_path, monkeypatch):
    # A ref to shard 2 still enumerates and checks the whole set.
    s1 = _mint(tmp_path / "s1.gguf", arch="llama", codec=GT.Q4_0)
    s2 = _mint(tmp_path / "s2.gguf", arch="llama", codec=GT.TQ1_0)
    _serve_shards(monkeypatch, {"00001-of-00002": s1, "00002-of-00002": s2})
    rc = manage.cmd_validate(["hf:org/repo/model-00002-of-00002.gguf", "--json"])
    assert rc == 1


def test_remote_shard_urls_hf_split():
    ref = remote.parse_ref("hf:org/repo/dir/m-00001-of-00002.gguf")
    urls = manage._remote_shard_urls(ref)
    assert len(urls) == 2
    assert urls[0].endswith("/resolve/main/dir/m-00001-of-00002.gguf")
    assert urls[1].endswith("/resolve/main/dir/m-00002-of-00002.gguf")


def test_remote_shard_urls_url_split():
    ref = remote.parse_ref("https://x/y/m-00001-of-00003.gguf")
    assert manage._remote_shard_urls(ref) == [
        "https://x/y/m-00001-of-00003.gguf",
        "https://x/y/m-00002-of-00003.gguf",
        "https://x/y/m-00003-of-00003.gguf",
    ]


def test_remote_shard_urls_single_keeps_original():
    ref = remote.parse_ref("hf:org/repo/model.gguf")
    assert manage._remote_shard_urls(ref) == [ref.url]


def test_pull_split_refuses_on_late_shard_codec(tmp_path, monkeypatch, capsys):
    s1 = _mint(tmp_path / "s1.gguf", arch="llama", codec=GT.Q4_0)
    s2 = _mint(tmp_path / "s2.gguf", arch="llama", codec=GT.TQ1_0)
    _serve_shards(monkeypatch, {"00001-of-00002": s1, "00002-of-00002": s2})
    monkeypatch.setattr(manage, "_download_ref",
                        lambda ref, dest, **k: pytest.fail("must not download"))
    rc = manage.cmd_pull(
        ["hf:org/repo/model-00001-of-00002.gguf", "--to", str(tmp_path)])
    assert rc == 1
    assert "refusing to download" in capsys.readouterr().err


def test_pull_out_is_alias_for_to(tmp_path, monkeypatch, capsys):
    # --out maps to the same destination as --to (the codec refusal path proves
    # parsing reached the dest dir).
    s1 = _mint(tmp_path / "s1.gguf", arch="llama", codec=GT.Q4_0)
    s2 = _mint(tmp_path / "s2.gguf", arch="llama", codec=GT.TQ1_0)
    _serve_shards(monkeypatch, {"00001-of-00002": s1, "00002-of-00002": s2})
    monkeypatch.setattr(manage, "_download_ref",
                        lambda ref, dest, **k: pytest.fail("must not download"))
    rc = manage.cmd_pull(
        ["hf:org/repo/model-00001-of-00002.gguf", "--out", str(tmp_path)])
    assert rc == 1
    assert "refusing to download" in capsys.readouterr().err


def test_shard_names_split():
    names = manage._shard_names("model-00001-of-00003.gguf")
    assert names == [
        "model-00001-of-00003.gguf",
        "model-00002-of-00003.gguf",
        "model-00003-of-00003.gguf",
    ]


def test_shard_names_single():
    assert manage._shard_names("model.gguf") == ["model.gguf"]


def test_pull_local_ref_rejected(capsys):
    rc = manage.cmd_pull(["/some/local/model.gguf"])
    assert rc == 2
    assert "already on disk" in capsys.readouterr().err


def test_pull_skips_local_sibling_and_pulls_the_hf_ref(tmp_path, monkeypatch,
                                                        capsys):
    """A bare sibling name that collides with a CWD file parses as a local ref.
    pull used to print `using it` and then abort the whole pull, downloading
    nothing - including the hf ref that preceded it."""
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "mmproj.gguf").write_bytes(b"GGUF")
    got = []
    monkeypatch.setattr(manage, "_hf_download",
                        lambda repo, filename, revision, dest_dir:
                        got.append(filename) or f"{dest_dir}/{filename}")

    rc = manage.cmd_pull(["hf:org/repo/model.gguf", "mmproj.gguf",
                          "--to", str(tmp_path)])
    err = capsys.readouterr().err
    assert rc == 0
    assert got == ["model.gguf"]           # the hf ref still downloads
    assert "skipping" in err and "hf:org/repo/mmproj.gguf" in err


def test_expand_refs_notes_a_local_collision_without_an_anchor(
        tmp_path, monkeypatch, capsys):
    """An http(s) ref resets the sibling anchor, so a following bare name that
    matches a CWD file used to be filtered with no note at all - a silent skip
    that flips with the working directory."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "mmproj.gguf").write_bytes(b"GGUF")
    refs = manage._expand_refs(["http://host/model.gguf", "mmproj.gguf"])
    err = capsys.readouterr().err
    assert [r.kind for r in refs] == ["url", "local"]
    assert "skipping" in err and "'mmproj.gguf'" in err
    assert "repo sibling" not in err       # no anchor, so no hf: hint


def test_pull_local_only_refs_still_error(capsys):
    rc = manage.cmd_pull(["/some/local/model.gguf"])
    assert rc == 2
    assert "already on disk" in capsys.readouterr().err


def test_pull_adapter_refusal_omits_arch_reason(tmp_path, monkeypatch, capsys):
    """An unloadable LoRA adapter is refused for its codec, not for a
    nonexistent arch problem (the arch gate is skipped for adapters)."""
    import gguf

    p = tmp_path / "lora.gguf"
    w = GGUFWriter(str(p), "llama")
    w.add_type(gguf.GGUFType.ADAPTER)
    w.add_string(gguf.Keys.Adapter.TYPE, "lora")
    w.add_tensor("blk.0.attn_q.weight.lora_a", _weight(GT.TQ1_0),
                 raw_dtype=GT.TQ1_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    _serve(monkeypatch, p.read_bytes())
    monkeypatch.setattr(manage, "_download_ref",
                        lambda ref, dest, **k: pytest.fail("must not download"))

    rc = manage.cmd_pull(["hf:org/repo/lora.gguf", "--to", str(tmp_path)])
    err = capsys.readouterr().err
    assert rc == 1
    assert "no kernel for codec" in err
    assert "unsupported arch" not in err


def test_pull_refuses_unloadable(tmp_path, monkeypatch, capsys):
    _serve(monkeypatch, _mint(tmp_path / "iq.gguf", codec=GT.TQ1_0))
    called = []
    monkeypatch.setattr(manage, "_download_ref",
                        lambda ref, dest, **k: called.append((ref, dest)) or [])
    rc = manage.cmd_pull(["hf:org/repo/iq.gguf", "--to", str(tmp_path)])
    assert rc == 1
    assert called == []                  # never downloaded
    assert "refusing to download" in capsys.readouterr().err


def test_pull_force_downloads_unloadable(tmp_path, monkeypatch):
    _serve(monkeypatch, _mint(tmp_path / "iq.gguf", codec=GT.TQ1_0))
    called = []
    monkeypatch.setattr(manage, "_download_ref",
                        lambda ref, dest, **k: called.append((ref, dest)) or ["/x"])
    rc = manage.cmd_pull(["hf:org/repo/iq.gguf", "--to", str(tmp_path), "--force"])
    assert rc == 0
    assert len(called) == 1


def test_pull_ok_downloads(tmp_path, monkeypatch, capsys):
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    got = []

    def fake_hf(repo, filename, revision, dest_dir):
        got.append((repo, filename, revision, dest_dir))
        return f"{dest_dir}/{filename}"

    monkeypatch.setattr(manage, "_hf_download", fake_hf)
    rc = manage.cmd_pull(["hf:org/repo/model.gguf", "--to", str(tmp_path)])
    assert rc == 0
    assert got == [("org/repo", "model.gguf", "main", str(tmp_path))]
    assert "downloaded 1 file" in capsys.readouterr().out


def test_pull_sharded_downloads_all(tmp_path, monkeypatch):
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    got = []
    monkeypatch.setattr(
        manage, "_hf_download",
        lambda repo, filename, revision, dest: got.append(filename) or filename)
    rc = manage.cmd_pull(
        ["hf:org/repo/model-00001-of-00003.gguf", "--to", str(tmp_path)])
    assert rc == 0
    assert got == [
        "model-00001-of-00003.gguf",
        "model-00002-of-00003.gguf",
        "model-00003-of-00003.gguf",
    ]


# pull: disk-space pre-check
def test_pull_insufficient_space_refuses(tmp_path, monkeypatch, capsys):
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    _listing(monkeypatch, {"model.gguf": 10 * 1024**3})
    monkeypatch.setattr(manage, "_disk_free", lambda p: 1 * 1024**3)
    called = []
    monkeypatch.setattr(manage, "_download_ref",
                        lambda ref, dest, **k: called.append(dest) or ["/x"])
    rc = manage.cmd_pull(["hf:org/repo/model.gguf", "--to", str(tmp_path)])
    err = capsys.readouterr().err
    assert rc == 1 and called == []
    assert "not enough disk space" in err
    assert "10.0 GB" in err and "1.0 GB" in err


def test_pull_sufficient_space_proceeds(tmp_path, monkeypatch):
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    _listing(monkeypatch, {"model.gguf": 10 * 1024**3})
    monkeypatch.setattr(manage, "_disk_free", lambda p: 20 * 1024**3)
    called = []
    monkeypatch.setattr(manage, "_download_ref",
                        lambda ref, dest, **k: called.append(dest) or ["/x"])
    rc = manage.cmd_pull(["hf:org/repo/model.gguf", "--to", str(tmp_path)])
    assert rc == 0 and len(called) == 1


def test_pull_part_file_reduces_need(tmp_path, monkeypatch):
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    _listing(monkeypatch, {"model.gguf": 1000})
    (tmp_path / "model.gguf.part").write_bytes(b"x" * 800)
    monkeypatch.setattr(manage, "_disk_free", lambda p: 300)
    called = []
    monkeypatch.setattr(manage, "_download_ref",
                        lambda ref, dest, **k: called.append(dest) or ["/x"])
    rc = manage.cmd_pull(["hf:org/repo/model.gguf", "--to", str(tmp_path)])
    assert rc == 0 and len(called) == 1           # need 200 < 300 free


def test_pull_sharded_space_sums_all_shards(tmp_path, monkeypatch, capsys):
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    _listing(monkeypatch, {"model-00001-of-00002.gguf": 600,
                           "model-00002-of-00002.gguf": 600})
    monkeypatch.setattr(manage, "_disk_free", lambda p: 1000)
    called = []
    monkeypatch.setattr(manage, "_download_ref",
                        lambda ref, dest, **k: called.append(dest) or ["/x"])
    rc = manage.cmd_pull(
        ["hf:org/repo/model-00001-of-00002.gguf", "--to", str(tmp_path)])
    assert rc == 1 and called == []               # 1200 needed, 1000 free
    assert "not enough disk space" in capsys.readouterr().err


def test_pull_unknown_size_proceeds(tmp_path, monkeypatch):
    # A shard absent from the listing (or a failed listing, the autouse
    # default) means the size is unknown: never block the download.
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    _listing(monkeypatch, {"model-00001-of-00002.gguf": 600})
    monkeypatch.setattr(manage, "_disk_free", lambda p: 0)
    called = []
    monkeypatch.setattr(manage, "_download_ref",
                        lambda ref, dest, **k: called.append(dest) or ["/x"])
    rc = manage.cmd_pull(
        ["hf:org/repo/model-00001-of-00002.gguf", "--to", str(tmp_path)])
    assert rc == 0 and len(called) == 1


def test_pull_force_bypasses_space_check(tmp_path, monkeypatch):
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    _listing(monkeypatch, {"model.gguf": 10 * 1024**3})
    monkeypatch.setattr(manage, "_disk_free", lambda p: 0)
    called = []
    monkeypatch.setattr(manage, "_download_ref",
                        lambda ref, dest, **k: called.append(dest) or ["/x"])
    rc = manage.cmd_pull(
        ["hf:org/repo/model.gguf", "--to", str(tmp_path), "--force"])
    assert rc == 0 and len(called) == 1


def _write_config(path, model_dirs):
    import yaml
    path.write_text(yaml.safe_dump({"server": {"model_dirs": model_dirs}}))
    return str(path)


def test_pull_default_dest_is_model_dir(tmp_path, monkeypatch):
    # No --to: the default destination is the config's first model_dirs root, and
    # an hf ref nests under <dir>/<org>__<repo>/ so discovery's recursive scan
    # (and `sync-models`) picks it up.
    lib = tmp_path / "lib"
    cfg = _write_config(tmp_path / "config.yaml", [str(lib)])
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    dests = []
    monkeypatch.setattr(
        manage, "_hf_download",
        lambda repo, filename, revision, dest: dests.append(dest) or filename)
    rc = manage.cmd_pull(["hf:org/repo/model.gguf", "--config", cfg])
    assert rc == 0
    assert dests == [str(lib / "org__repo")]    # model_dirs[0]/<org>__<repo>, not cwd


def test_pull_to_is_literal_no_nesting(tmp_path, monkeypatch):
    # --to DIR writes straight into DIR - no <org>__<repo> subdir.
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    dests = []
    monkeypatch.setattr(
        manage, "_hf_download",
        lambda repo, filename, revision, dest: dests.append(dest) or filename)
    rc = manage.cmd_pull(["hf:org/repo/model.gguf", "--to", str(tmp_path)])
    assert rc == 0
    assert dests == [str(tmp_path)]


def test_pull_no_config_errors(tmp_path, monkeypatch, capsys):
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    monkeypatch.setattr(manage, "_hf_download",
                        lambda *a: pytest.fail("must not download"))
    # No --to and no config in the standard locations.
    from gmlx import config as cfgmod
    monkeypatch.setattr(cfgmod, "default_config_paths", lambda: [])
    rc = manage.cmd_pull(["hf:org/repo/model.gguf"])
    assert rc == 2
    assert "needs a server config" in capsys.readouterr().err


def test_pull_multiple_files_same_repo(tmp_path, monkeypatch):
    # A model plus a bare-named sibling (e.g. an mmproj) fetch in one go, both
    # resolved against the first ref's repo.
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    got = []
    monkeypatch.setattr(
        manage, "_hf_download",
        lambda repo, filename, revision, dest: got.append((repo, filename)) or filename)
    rc = manage.cmd_pull(
        ["hf:org/repo/model-Q4_K_M.gguf", "mmproj-F16.gguf", "--to", str(tmp_path)])
    assert rc == 0
    assert got == [("org/repo", "model-Q4_K_M.gguf"),
                   ("org/repo", "mmproj-F16.gguf")]


def test_pull_bare_filename_needs_anchor(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(manage, "_hf_download",
                        lambda *a: pytest.fail("must not download"))
    rc = manage.cmd_pull(["mmproj-F16.gguf", "--to", str(tmp_path)])
    assert rc == 2
    assert "is not a model ref" in capsys.readouterr().err


def test_pull_url_downloads(tmp_path, monkeypatch):
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    got = []

    def fake_url(url, dest_path):
        got.append((url, dest_path))
        return dest_path

    monkeypatch.setattr(manage, "_url_download", fake_url)
    rc = manage.cmd_pull(
        ["https://example.com/d/model.gguf", "--to", str(tmp_path)])
    assert rc == 0
    assert got[0][0] == "https://example.com/d/model.gguf"


def test_pull_url_single_file_keeps_query(tmp_path, monkeypatch):
    # The validated URL must be the downloaded URL - a signed/?download=true
    # query string can't be dropped between the two.
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    got = []
    monkeypatch.setattr(manage, "_url_download",
                        lambda url, dest_path: got.append(url) or dest_path)
    url = "https://example.com/d/model.gguf?download=true&sig=abc"
    rc = manage.cmd_pull([url, "--to", str(tmp_path)])
    assert rc == 0
    assert got == [url]


def test_url_download_passes_timeout_and_writes(tmp_path, monkeypatch):
    dest = tmp_path / "m.gguf"
    seen = {}

    class Resp:
        def __init__(self):
            self.data = b"GGUFbytes"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, n=-1):
            d, self.data = self.data, b""
            return d

    def fake_open(req, *, timeout):
        seen["timeout"] = timeout
        seen["url"] = req.full_url
        return Resp()

    monkeypatch.setattr(remote, "http_open", fake_open)
    out = manage._url_download("https://example.com/m.gguf", str(dest))
    assert out == str(dest)
    assert dest.read_bytes() == b"GGUFbytes"
    assert seen["timeout"] == 60
    assert seen["url"] == "https://example.com/m.gguf"


def test_url_download_keeps_partial_on_error(tmp_path, monkeypatch):
    # A failed transfer must leave a .part behind (so a re-run resumes) and must
    # NOT publish a half file at the final path.
    dest = tmp_path / "m.gguf"

    class Drops:
        def __init__(self):
            self.first = True

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, n=-1):
            if self.first:                   # one chunk lands, then the wire dies
                self.first = False
                return b"partial"
            raise OSError("connection dropped")

    monkeypatch.setattr(remote, "http_open",
                        lambda req, *, timeout: Drops())
    with pytest.raises(OSError, match="connection dropped"):
        manage._url_download("https://example.com/m.gguf", str(dest), retries=0)
    assert not dest.exists()                          # no half file at the final path
    assert (tmp_path / "m.gguf.part").read_bytes() == b"partial"   # kept for resume


class _Ranged:
    """A 206 response carrying ``data``."""
    status = 206

    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n=-1):
        d, self.data = self.data, b""
        return d


def test_url_download_retries_bounded_after_a_400(tmp_path, monkeypatch):
    # HF's xet CDN refuses an open-ended range and an unranged GET alike. The
    # remote length is probed once and the transfer repeats with an end offset,
    # off the failure budget (nothing was wrong with the transfer).
    dest = tmp_path / "m.gguf"
    ranges = []

    def fake_open(req, *, timeout):
        rng = req.get_header("Range")
        ranges.append(rng)
        if rng is None or rng.endswith("-"):
            raise urllib.error.HTTPError(
                req.full_url, 400, "Bad Request", {}, None)
        return _Ranged(b"GGUFbytes")

    monkeypatch.setattr(remote, "http_open", fake_open)
    monkeypatch.setattr(manage, "_remote_total", lambda url, *, timeout: 9)
    monkeypatch.setattr(manage, "_pull_sleep",
                        lambda s: pytest.fail("a bounded retry must not sleep"))
    out = manage._url_download("https://example.com/m.gguf", str(dest))
    assert out == str(dest)
    assert ranges == [None, "bytes=0-8"]
    assert dest.read_bytes() == b"GGUFbytes"


def test_url_download_bounded_resume_from_part(tmp_path, monkeypatch):
    # The same CDN on a resume: the open-ended bytes=4- is refused, and the
    # retry names the end so the remaining bytes append onto the .part.
    dest = tmp_path / "m.gguf"
    (tmp_path / "m.gguf.part").write_bytes(b"GGUF")
    ranges = []

    def fake_open(req, *, timeout):
        rng = req.get_header("Range")
        ranges.append(rng)
        if rng.endswith("-"):
            raise urllib.error.HTTPError(
                req.full_url, 400, "Bad Request", {}, None)
        return _Ranged(b"more")

    monkeypatch.setattr(remote, "http_open", fake_open)
    monkeypatch.setattr(manage, "_remote_total", lambda url, *, timeout: 8)
    out = manage._url_download("https://example.com/m.gguf", str(dest))
    assert out == str(dest)
    assert ranges == ["bytes=4-", "bytes=4-7"]
    assert dest.read_bytes() == b"GGUFmore"


def test_url_download_bounded_rejects_stale_part(tmp_path, monkeypatch):
    # A .part longer than the remote file must not be promoted; with the length
    # known this is decided without asking the server.
    dest = tmp_path / "m.gguf"
    (tmp_path / "m.gguf.part").write_bytes(b"toolongalready")

    def fake_open(req, *, timeout):
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {}, None)

    monkeypatch.setattr(remote, "http_open", fake_open)
    monkeypatch.setattr(manage, "_remote_total", lambda url, *, timeout: 8)
    with pytest.raises(remote.RemoteError, match="stale partial download"):
        manage._url_download("https://example.com/m.gguf", str(dest))


def test_remote_total_reads_content_range(monkeypatch):
    seen = {}

    class Resp:
        headers = {"Content-Range": "bytes 0-0/12345"}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_open(req, *, timeout):
        seen["range"] = req.get_header("Range")
        return Resp()

    monkeypatch.setattr(remote, "http_open", fake_open)
    assert manage._remote_total("https://example.com/m.gguf", timeout=5) == 12345
    assert seen["range"] == "bytes=0-0"


def test_remote_total_is_none_when_unavailable(monkeypatch):
    monkeypatch.setattr(remote, "http_open", lambda req, *, timeout: (_ for _ in ()).throw(
        urllib.error.URLError("no route")))
    assert manage._remote_total("https://example.com/m.gguf", timeout=5) is None


def test_url_download_resumes_from_part(tmp_path, monkeypatch):
    # A pre-existing .part triggers a Range request; a 206 means we append.
    dest = tmp_path / "m.gguf"
    (tmp_path / "m.gguf.part").write_bytes(b"GGUF")   # 4 bytes already on disk
    seen = {}

    class Resp:
        status = 206

        def __init__(self):
            self.data = b"more"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, n=-1):
            d, self.data = self.data, b""
            return d

    def fake_open(req, *, timeout):
        seen["range"] = req.get_header("Range")
        return Resp()

    monkeypatch.setattr(remote, "http_open", fake_open)
    out = manage._url_download("https://example.com/m.gguf", str(dest))
    assert out == str(dest)
    assert seen["range"] == "bytes=4-"
    assert dest.read_bytes() == b"GGUFmore"           # appended onto the partial
    assert not (tmp_path / "m.gguf.part").exists()     # renamed into place


def test_url_download_skips_completed(tmp_path, monkeypatch):
    # An already-complete file short-circuits - idempotent re-pull, no network.
    dest = tmp_path / "m.gguf"
    dest.write_bytes(b"done")
    monkeypatch.setattr(remote, "http_open",
                        lambda *a, **k: pytest.fail("must not hit the network"))
    assert manage._url_download("https://example.com/m.gguf", str(dest)) == str(dest)
    assert dest.read_bytes() == b"done"


def test_url_download_416_without_content_range_refuses(tmp_path, monkeypatch):
    # 416 with no Content-Range gives no way to tell a complete .part from a
    # stale oversized one - only an exact size match proves completion, so the
    # .part is kept for inspection instead of promoted unverified.
    dest = tmp_path / "m.gguf"
    (tmp_path / "m.gguf.part").write_bytes(b"GGUFcomplete")

    def fake_open(req, *, timeout):
        raise urllib.error.HTTPError(
            req.full_url, 416, "Range Not Satisfiable", {}, None)

    monkeypatch.setattr(remote, "http_open", fake_open)
    with pytest.raises(remote.RemoteError, match="no Content-Range"):
        manage._url_download("https://example.com/m.gguf", str(dest))
    assert not dest.exists()
    assert (tmp_path / "m.gguf.part").read_bytes() == b"GGUFcomplete"


def test_url_download_rejects_truncated_transfer(tmp_path, monkeypatch):
    # A clean early close reads as EOF (read() returns b"" mid-transfer), so
    # the byte count must be checked against Content-Length before the rename;
    # promoting would make the truncated file permanent via the completed-
    # download short-circuit.
    dest = tmp_path / "m.gguf"

    class Truncated:
        def __init__(self):
            self.data = b"x" * 50

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, n=-1):
            d, self.data = self.data, b""
            return d

        def getheader(self, name):
            return "100" if name == "Content-Length" else None

    monkeypatch.setattr(remote, "http_open",
                        lambda req, *, timeout: Truncated())
    with pytest.raises(remote.RemoteError, match="closed early"):
        manage._url_download("https://example.com/m.gguf", str(dest), retries=0)
    assert not dest.exists()                          # nothing promoted
    assert (tmp_path / "m.gguf.part").read_bytes() == b"x" * 50  # resumable


class _Attempt:
    """One scripted transfer: hand back ``data``, then drop or close cleanly."""

    def __init__(self, data, drop, have, total):
        self.data, self.drop, self.have, self.total = data, drop, have, total
        self.status = 206 if have else 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, n=-1):
        if self.data is not None:
            d, self.data = self.data, None
            return d
        if self.drop:
            raise TimeoutError("The read operation timed out")
        return b""

    def getheader(self, name):
        if name != "Content-Range":
            return None
        return f"bytes {self.have}-{self.total - 1}/{self.total}"


def _script(scripted, ranges):
    """An ``http_open`` fake driving ``scripted`` [(data, drop)] attempts."""
    def fake_open(req, *, timeout):
        rng = req.get_header("Range")
        ranges.append(rng)
        have = int(rng.split("=")[1].rstrip("-")) if rng else 0
        data, drop = scripted.pop(0)
        return _Attempt(data, drop, have, 6)
    return fake_open


def test_url_download_retries_and_resumes(tmp_path, monkeypatch):
    # A mid-stream read timeout must not discard the bytes already written: the
    # next attempt asks for a Range covering them and finishes the file.
    dest = tmp_path / "m.gguf"
    ranges, slept = [], []
    monkeypatch.setattr(remote, "http_open",
                        _script([(b"aabb", True), (b"cc", False)], ranges))
    monkeypatch.setattr(manage, "_pull_sleep", slept.append)
    out = manage._url_download("https://example.com/m.gguf", str(dest))
    assert out == str(dest)
    assert dest.read_bytes() == b"aabbcc"
    assert ranges == [None, "bytes=4-"]
    assert slept == [1.0]
    assert not (tmp_path / "m.gguf.part").exists()


def test_url_download_progress_resets_failure_budget(tmp_path, monkeypatch):
    # A server dropping after every chunk still finishes on a budget of 1: each
    # attempt moves bytes, so the *consecutive* failure count never reaches it.
    dest = tmp_path / "m.gguf"
    ranges, slept = [], []
    monkeypatch.setattr(
        remote, "http_open",
        _script([(b"aa", True), (b"bb", True), (b"cc", False)], ranges))
    monkeypatch.setattr(manage, "_pull_sleep", slept.append)
    out = manage._url_download("https://example.com/m.gguf", str(dest),
                               retries=1)
    assert out == str(dest)
    assert dest.read_bytes() == b"aabbcc"
    assert ranges == [None, "bytes=2-", "bytes=4-"]
    assert slept == [1.0, 1.0]          # no escalation: the budget keeps resetting


def test_url_download_gives_up_after_retries(tmp_path, monkeypatch):
    # No attempt moves a byte, so the budget runs out and the last error is the
    # one the caller sees. The backoff doubles between tries.
    dest = tmp_path / "m.gguf"
    calls, slept = [], []

    def fake_open(req, *, timeout):
        calls.append(1)
        raise TimeoutError("The read operation timed out")

    monkeypatch.setattr(remote, "http_open", fake_open)
    monkeypatch.setattr(manage, "_pull_sleep", slept.append)
    with pytest.raises(OSError, match="timed out"):
        manage._url_download("https://example.com/m.gguf", str(dest), retries=3)
    assert len(calls) == 4                            # first try plus 3 retries
    assert slept == [1.0, 2.0, 4.0]


def test_url_download_honours_retry_after(tmp_path, monkeypatch):
    # A rate-limited host names the wait it wants; the backoff defers to it.
    dest = tmp_path / "m.gguf"
    slept, ranges = [], []
    inner = _script([(b"aabbcc", False)], ranges)
    first = [True]

    def fake_open(req, *, timeout):
        if first[0]:
            first[0] = False
            raise urllib.error.HTTPError(
                req.full_url, 429, "Too Many Requests",
                {"Retry-After": "7"}, None)
        return inner(req, timeout=timeout)

    monkeypatch.setattr(remote, "http_open", fake_open)
    monkeypatch.setattr(manage, "_pull_sleep", slept.append)
    assert manage._url_download("https://example.com/m.gguf",
                                str(dest)) == str(dest)
    assert slept == [7.0]
    assert dest.read_bytes() == b"aabbcc"


def test_url_download_does_not_retry_client_error(tmp_path, monkeypatch):
    # A 404 is permanent; retrying only spends the user's time.
    dest = tmp_path / "m.gguf"
    calls, slept = [], []

    def fake_open(req, *, timeout):
        calls.append(1)
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    monkeypatch.setattr(remote, "http_open", fake_open)
    monkeypatch.setattr(manage, "_pull_sleep", slept.append)
    with pytest.raises(urllib.error.HTTPError):
        manage._url_download("https://example.com/m.gguf", str(dest))
    assert len(calls) == 1
    assert slept == []


def test_url_download_does_not_retry_full_disk(tmp_path, monkeypatch):
    # ENOSPC never clears by waiting - the write side, not the wire.
    dest = tmp_path / "m.gguf"
    calls, slept = [], []

    class Full:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, n=-1):
            raise OSError(errno.ENOSPC, "No space left on device")

    def fake_open(req, *, timeout):
        calls.append(1)
        return Full()

    monkeypatch.setattr(remote, "http_open", fake_open)
    monkeypatch.setattr(manage, "_pull_sleep", slept.append)
    with pytest.raises(OSError, match="No space left"):
        manage._url_download("https://example.com/m.gguf", str(dest))
    assert len(calls) == 1
    assert slept == []


def test_url_download_env_overrides_timeout_and_retries(tmp_path, monkeypatch):
    dest = tmp_path / "m.gguf"
    seen, calls = {}, []
    monkeypatch.setenv("GMLX_PULL_TIMEOUT", "5")
    monkeypatch.setenv("GMLX_PULL_RETRIES", "1")
    monkeypatch.setattr(manage, "_pull_sleep", lambda s: None)

    def fake_open(req, *, timeout):
        seen["timeout"] = timeout
        calls.append(1)
        raise TimeoutError("stalled")

    monkeypatch.setattr(remote, "http_open", fake_open)
    with pytest.raises(OSError):
        manage._url_download("https://example.com/m.gguf", str(dest))
    assert seen["timeout"] == 5.0
    assert len(calls) == 2                            # first try plus 1 retry


def test_hf_download_delegates_to_url_download(tmp_path, monkeypatch):
    # _hf_download resolves the HF URL and delegates to _url_download.
    seen = {}

    def fake_url_download(url, dest_path):
        seen["url"] = url
        seen["dest"] = dest_path
        from pathlib import Path
        Path(dest_path).touch()
        return dest_path

    monkeypatch.setattr(manage, "_url_download", fake_url_download)
    out = manage._hf_download("org/repo", "model.gguf", "main", str(tmp_path))
    assert out == str(tmp_path / "model.gguf")
    assert seen["url"] == "https://huggingface.co/org/repo/resolve/main/model.gguf"


def test_hf_download_creates_subdirectories(tmp_path, monkeypatch):
    # Filenames with subdirectories (e.g. UD-Q5_K_M/model.gguf) are handled.
    seen = {}

    def fake_url_download(url, dest_path):
        seen["dest"] = dest_path
        from pathlib import Path
        Path(dest_path).touch()
        return dest_path

    monkeypatch.setattr(manage, "_url_download", fake_url_download)
    manage._hf_download("org/repo", "sub/model.gguf", "main", str(tmp_path))
    assert (tmp_path / "sub").is_dir()
    assert seen["dest"] == str(tmp_path / "sub" / "model.gguf")


# mmproj companion files
def _mint_mmproj(path) -> bytes:
    """A float-only GGUF with general.architecture='clip' - the mmproj shape."""
    w = GGUFWriter(str(path), "clip")
    w.add_tensor("v.patch_embd.weight", np.zeros((4, 16), dtype=np.float32),
                 raw_dtype=GT.F32)
    w.add_tensor("v.blk.0.attn_q.weight",
                 np.zeros((8, 8), dtype=np.float16), raw_dtype=GT.F16)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with open(path, "rb") as f:
        return f.read()


def test_validate_local_mmproj_companion(tmp_path, capsys):
    p = tmp_path / "mmproj.gguf"
    _mint_mmproj(p)
    rc = manage.cmd_validate([str(p)])
    out = capsys.readouterr().out
    assert rc == 0                       # valid for its purpose
    assert "mmproj companion" in out
    assert "--mmproj" in out             # the message says how to use it
    assert "not loadable" not in out and "[unsupported]" not in out


def test_validate_mmproj_json(tmp_path, capsys):
    p = tmp_path / "mmproj.gguf"
    _mint_mmproj(p)
    rc = manage.cmd_validate([str(p), "--json"])
    v = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert v["mmproj"] is True
    assert v["loadable"] is False        # not a standalone model
    assert v["usable"] is True


# drafter companion files (MTP / DSpark sidecars, incl. llama.cpp's dflash)
@pytest.mark.parametrize("arch", ["deepseek4-dspark", "dflash",
                                  "deepseek4_mtp_support", "qwen4exp-mtp"])
def test_validate_local_drafter_companion(tmp_path, capsys, arch):
    p = tmp_path / "drafter.gguf"
    _mint(p, arch=arch, codec=GT.Q8_0)
    rc = manage.cmd_validate([str(p)])
    out = capsys.readouterr().out
    assert rc == 0                       # valid for its purpose
    assert "draft-model companion" in out
    assert "--draft-gguf" in out         # the message says how to use it
    assert "not loadable" not in out and "[unsupported]" not in out


def test_validate_drafter_json(tmp_path, capsys):
    p = tmp_path / "drafter.gguf"
    _mint(p, arch="dflash", codec=GT.Q8_0)
    rc = manage.cmd_validate([str(p), "--json"])
    v = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert v["drafter"] is True
    assert v["loadable"] is False        # not a standalone model
    assert v["usable"] is True


def test_pull_mmproj_no_force_needed(tmp_path, monkeypatch):
    _serve(monkeypatch, _mint_mmproj(tmp_path / "mmproj.gguf"))
    called = []
    monkeypatch.setattr(manage, "_download_ref",
                        lambda ref, dest, **k: called.append((ref, dest)) or ["/x"])
    rc = manage.cmd_pull(["hf:org/repo/mmproj-model-f16.gguf",
                          "--to", str(tmp_path)])
    assert rc == 0
    assert len(called) == 1


# list - the models a config defines (ids, aliases, default), not a directory scan

def _write_cfg(tmp_path, body):
    lib = tmp_path / "lib"
    lib.mkdir(exist_ok=True)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(body.replace("<LIB>", str(lib)))
    return cfg


_LIST_CFG = """
server:
  model_dirs:
    - <LIB>
  defaults:
    model: qwen3-0.6b
models:
  qwen3-0.6b:
    path: qwen.gguf
  gemma-e2b:
    path: gemma.gguf
    mmproj: mmproj.gguf
aliases:
  fast: qwen3-0.6b
"""


def test_list_config_models_aliases_default(tmp_path, capsys):
    cfg = _write_cfg(tmp_path, _LIST_CFG)
    rc = manage.cmd_list(["--config", str(cfg)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "qwen3-0.6b" in out and "gemma-e2b" in out
    assert "vlm" in out                       # gemma carries an mmproj
    assert "fast" in out and "->" in out      # the alias is listed
    assert "default model" in out             # the default-model footer
    assert "* qwen3-0.6b" in out              # default-marked row
    assert "NAME" in out and "SIZE" in out    # table header
    assert "missing" in out                   # paths don't exist in tmp_path
    assert "qwen.gguf" not in out             # paths hidden by default


def test_list_paths_flag_and_size(tmp_path, capsys):
    cfg = _write_cfg(tmp_path, _LIST_CFG)
    lib = tmp_path / "lib"
    (lib / "qwen.gguf").write_bytes(b"x" * 2_000_000)
    rc = manage.cmd_list(["--config", str(cfg), "-v"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "qwen.gguf" in out                 # -v shows the path lines
    assert "2 MB" in out                      # size read from disk
    assert "missing" in out                   # gemma.gguf still absent


def test_list_json(tmp_path, capsys):
    cfg = _write_cfg(tmp_path, _LIST_CFG)
    rc = manage.cmd_list(["--config", str(cfg), "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert doc["config"].endswith("cfg.yaml")
    assert doc["default_model"] == "qwen3-0.6b"
    assert doc["aliases"]["fast"] == "qwen3-0.6b"
    ids = [m["id"] for m in doc["models"]]
    assert ids == ["gemma-e2b", "qwen3-0.6b"]            # sorted by id
    gemma = next(m for m in doc["models"] if m["id"] == "gemma-e2b")
    assert gemma["source"] == "config" and "vlm" in gemma["flags"]


def test_list_missing_explicit_config_exits_nonzero(tmp_path, capsys):
    rc = manage.cmd_list(["--config", str(tmp_path / "nope.yaml")])
    assert rc == 2
    assert "no config file" in capsys.readouterr().err


def test_list_no_config_found(tmp_path, monkeypatch, capsys):
    from gmlx import config as gcfg
    monkeypatch.setattr(gcfg, "default_config_paths",
                        lambda: [tmp_path / "absent.yaml"])
    rc = manage.cmd_list([])
    err = capsys.readouterr().err
    assert rc == 2
    assert "no server config found" in err and "gmlx init" in err


# ps

def test_ps_unreachable_server(capsys):
    rc = manage.cmd_ps(["--url", "http://127.0.0.1:1"])   # nothing listens there
    assert rc == 3                       # not-running is a status, like `status`
    assert "no gmlx server reachable" in capsys.readouterr().err


def test_ps_bare_resolves_managed_target(monkeypatch, capsys):
    # Bare `ps` must share status/stop's target resolution instead of silently
    # probing 8080 (which can be a different server than the managed one).
    import gmlx.serve.lifecycle as lifecycle
    monkeypatch.setattr(lifecycle, "auto_target", lambda h, p: ("127.0.0.1", 1))
    rc = manage.cmd_ps([])
    assert rc == 3
    assert "127.0.0.1:1" in capsys.readouterr().err       # probed the resolved target


def test_ps_shows_the_kind_of_each_resident_model(monkeypatch, capsys):
    import io
    import json as _json

    body = {"server": {"resident_models": [
        {"ids": ["chat"], "kind": "chat", "model_path": "/m/chat.gguf",
         "footprint_bytes": 4 << 30, "idle_s": 3, "ttl_s": 900},
        {"ids": ["zit"], "kind": "image", "model_path": "/m/z.gguf",
         "footprint_bytes": 9 << 30, "idle_s": 1, "ttl_s": None,
         "pinned": True}]}}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(manage.urllib.request, "urlopen",
                        lambda req, timeout=None: _Resp(
                            _json.dumps(body).encode()))
    assert manage.cmd_ps(["--url", "http://127.0.0.1:9"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert "KIND" in lines[1]
    rows = {ln.split()[0]: ln.split() for ln in lines[2:]
            if ln and not ln.startswith(" ")}
    assert rows["chat"][1] == "chat" and rows["zit"][1] == "image"


# rm - delete a model's files and its config entry

_RM_CFG = """
# keep this comment
server:
  model_dirs:
    - <LIB>
  defaults:
    model: gone
models:
  gone:
    path: gone.gguf
  keep:
    path: keep.gguf     # hand note
aliases:
  fast: gone@coding
  slow: keep
"""


def _rm_setup(tmp_path, body=_RM_CFG, files=("gone.gguf", "keep.gguf")):
    cfg = _write_cfg(tmp_path, body)
    lib = tmp_path / "lib"
    for f in files:
        _mint(lib / f)
    return cfg, lib


def _record_share(folder) -> None:
    """Record ``folder`` as a folder that a container session shared
    read-write, as launch does before the session starts."""
    from gmlx.container import settings
    from gmlx.safe_path import canonical
    history = settings.shared_history_path()
    history.parent.mkdir(parents=True, exist_ok=True)
    history.write_text(json.dumps({"shared": [canonical(folder)]}))


def test_rm_refuses_a_config_link_that_a_container_client_can_change(tmp_path, capsys):
    """rm checks where the config leads before it deletes a file, so a
    link in a read-write share that leads out of it never leaves a deleted
    model in the config, and the file that it leads to keeps its text."""
    cfg, lib = _rm_setup(tmp_path)
    share = tmp_path / "proj"
    share.mkdir()
    _record_share(share)
    planted = share / "gmlx.yaml"
    planted.symlink_to(cfg)
    before = cfg.read_text()
    assert manage.cmd_rm(["gone", "--config", str(planted), "--yes"]) == 2
    assert (lib / "gone.gguf").exists() and cfg.read_text() == before
    assert "A container client can change where it leads" in capsys.readouterr().err


def test_rm_keeps_the_model_files_when_it_cannot_write_the_config(tmp_path, capsys):
    """A config link into a read-only folder, as home-manager makes: rm
    deletes nothing, so the config never names a deleted file, and the
    message names the real file and the next step."""
    cfg, lib = _rm_setup(tmp_path)
    store = tmp_path / "store"
    store.mkdir()
    real = store / "gmlx.yaml"
    cfg.rename(real)
    cfg.symlink_to(real)
    store.chmod(0o555)
    try:
        rc = manage.cmd_rm(["gone", "--config", str(cfg), "--yes"])
    finally:
        store.chmod(0o755)
    assert rc == 2 and (lib / "gone.gguf").exists() and "gone:" in real.read_text()
    err = capsys.readouterr().err
    assert "store, the folder of the config" in err and ".gmlx-config" not in err
    assert "Change the config where it is managed, or pass --config" in err


def test_rm_names_one_step_when_the_config_write_fails_after_the_delete(tmp_path,
                                                                        monkeypatch, capsys):
    """The config write can still fail after rm deletes the files, such as
    on a full disk. The message gives the one step that is left."""
    import gmlx.config as cfgmod
    monkeypatch.setenv("HOME", str(tmp_path))

    def full(*_args):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(cfgmod, "_replace_in", full)
    cfg, lib = _rm_setup(tmp_path)
    assert manage.cmd_rm(["gone", "--config", str(cfg), "--yes"]) == 1
    assert not (lib / "gone.gguf").exists() and "gone:" in cfg.read_text()
    assert capsys.readouterr().err == (
        f"error: could not write the config ~/{cfg.name} (No space left on device). The "
        "model files are deleted, but the config still names gone. Remove gone from the "
        "config by hand.\n")


def test_rm_reloads_running_server(monkeypatch, tmp_path):
    # rm rewrites the config like init/sync-models/pull do - it must SIGHUP a
    # server running that config the same way, or the removed id stays served
    # (a phantom in /v1/models) until a manual reload.
    import gmlx.serve.server as srv_mod
    calls = []
    monkeypatch.setattr(srv_mod, "_reload_running",
                        lambda path, skip: calls.append((str(path), skip)))
    cfg, lib = _rm_setup(tmp_path)
    assert manage.cmd_rm(["gone", "--config", str(cfg), "--yes"]) == 0
    assert calls == [(str(cfg), False)]
    calls.clear()
    assert manage.cmd_rm(["keep", "--config", str(cfg), "--yes",
                          "--no-reload"]) == 0
    assert calls == [(str(cfg), True)]


def test_rm_removes_file_entry_alias_default(tmp_path, capsys):
    import yaml
    cfg, lib = _rm_setup(tmp_path)
    rc = manage.cmd_rm(["gone", "--config", str(cfg), "--yes"])
    out = capsys.readouterr().out
    assert rc == 0
    assert not (lib / "gone.gguf").exists()
    assert (lib / "keep.gguf").exists()
    doc = yaml.safe_load(cfg.read_text())
    assert "gone" not in doc["models"] and "keep" in doc["models"]
    assert doc["aliases"] == {"slow": "keep"}
    assert "model" not in (doc["server"].get("defaults") or {})
    text = cfg.read_text()
    assert "# keep this comment" in text and "# hand note" in text
    assert "dropping alias fast" in out
    assert "clearing server.defaults.model" in out


def test_rm_alias_resolves_to_id(tmp_path, capsys):
    cfg, lib = _rm_setup(tmp_path)
    rc = manage.cmd_rm(["fast", "--config", str(cfg), "--yes"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "alias fast -> gone" in out
    assert not (lib / "gone.gguf").exists()


def test_rm_sharded_removes_all_and_parts(tmp_path):
    body = _RM_CFG.replace("path: gone.gguf",
                           "path: gone-00001-of-00002.gguf")
    cfg, lib = _rm_setup(tmp_path, body,
                         files=("gone-00001-of-00002.gguf",
                                "gone-00002-of-00002.gguf", "keep.gguf"))
    (lib / "gone-00002-of-00002.gguf.part").write_bytes(b"x")
    rc = manage.cmd_rm(["gone", "--config", str(cfg), "--yes"])
    assert rc == 0
    assert not list(lib.glob("gone-*"))
    assert (lib / "keep.gguf").exists()


def test_rm_removes_what_an_interrupted_pull_left(tmp_path, capsys):
    """rm deletes, and lists in its plan, what a pull stopped part way
    leaves beside a model file: the partial download, its sha256 mark
    and the copy an update was replacing."""
    cfg, lib = _rm_setup(tmp_path)
    left = ["gone.gguf.part", "gone.gguf.part.sha256", "gone.gguf.old"]
    for name in left:
        (lib / name).write_bytes(b"x")
    assert manage.cmd_rm(["gone", "--config", str(cfg), "--yes"]) == 0
    plan = capsys.readouterr().out
    assert all(str(lib / name) in plan for name in left), plan
    assert not list(lib.glob("gone*"))
    assert (lib / "keep.gguf").exists()


def test_rm_shared_mmproj_kept_exclusive_removed(tmp_path, capsys):
    body = """
server:
  model_dirs:
    - <LIB>
models:
  a:
    path: a.gguf
    mmproj: mm.gguf
  b:
    path: b.gguf
    mmproj: mm.gguf
"""
    cfg, lib = _rm_setup(tmp_path, body, files=("a.gguf", "b.gguf", "mm.gguf"))
    rc = manage.cmd_rm(["a", "--config", str(cfg), "--yes"])
    assert rc == 0
    assert not (lib / "a.gguf").exists()
    assert (lib / "mm.gguf").exists()
    assert "mmproj kept" in capsys.readouterr().out
    rc = manage.cmd_rm(["b", "--config", str(cfg), "--yes"])
    assert rc == 0
    assert not (lib / "b.gguf").exists()
    assert not (lib / "mm.gguf").exists()      # now exclusive


def test_rm_keep_files(tmp_path):
    import yaml
    cfg, lib = _rm_setup(tmp_path)
    rc = manage.cmd_rm(["gone", "--config", str(cfg), "--yes", "--keep-files"])
    assert rc == 0
    assert (lib / "gone.gguf").exists()
    assert "gone" not in yaml.safe_load(cfg.read_text())["models"]


def test_rm_decline_changes_nothing(tmp_path, monkeypatch, capsys):
    import yaml
    cfg, lib = _rm_setup(tmp_path)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda *a: "n")
    rc = manage.cmd_rm(["gone", "--config", str(cfg)])
    assert rc == 1
    assert "aborted" in capsys.readouterr().err
    assert (lib / "gone.gguf").exists()
    assert "gone" in yaml.safe_load(cfg.read_text())["models"]


def test_rm_non_tty_needs_yes(tmp_path, monkeypatch, capsys):
    cfg, lib = _rm_setup(tmp_path)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    rc = manage.cmd_rm(["gone", "--config", str(cfg)])
    assert rc == 2
    assert "pass --yes" in capsys.readouterr().err
    assert (lib / "gone.gguf").exists()


def test_rm_unknown_id(tmp_path, capsys):
    cfg, _lib = _rm_setup(tmp_path)
    rc = manage.cmd_rm(["nope", "--config", str(cfg), "--yes"])
    assert rc == 2
    assert "unknown model id" in capsys.readouterr().err


def test_rm_json(tmp_path, capsys):
    cfg, lib = _rm_setup(tmp_path)
    assert manage.cmd_rm(["gone", "--config", str(cfg), "--json"]) == 2
    assert "--json requires --yes" in capsys.readouterr().err
    rc = manage.cmd_rm(["gone", "--config", str(cfg), "--yes", "--json"])
    v = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert v["id"] == "gone" and v["config_entry_removed"] is True
    assert v["files_deleted"] == [str(lib / "gone.gguf")]
    assert v["bytes_freed"] > 0
    assert v["aliases_removed"] == ["fast"] and v["default_cleared"] is True


def test_rm_discovered_model_files_only(tmp_path, capsys):
    body = """
server:
  model_dirs:
    - <LIB>
discover:
  - {}
"""
    cfg, lib = _rm_setup(tmp_path, body, files=("loose.gguf",))
    manage.cmd_list(["--config", str(cfg), "--json"])
    data = json.loads(capsys.readouterr().out)
    (row,) = [r for r in data["models"] if r["source"] == "discovered"]
    before = cfg.read_text()
    rc = manage.cmd_rm([row["id"], "--config", str(cfg), "--yes"])
    out = capsys.readouterr().out
    assert rc == 0
    assert not (lib / "loose.gguf").exists()
    assert cfg.read_text() == before          # no config entry to touch
    assert "discovered model - no config entry" in out


def test_rm_missing_file_entry_only(tmp_path, capsys):
    import yaml
    cfg, lib = _rm_setup(tmp_path, files=("keep.gguf",))   # gone.gguf absent
    rc = manage.cmd_rm(["gone", "--config", str(cfg), "--yes"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "model file not found" in out
    assert "gone" not in yaml.safe_load(cfg.read_text())["models"]


@pytest.mark.parametrize("left", [
    ("gone.gguf.old", "gone.gguf.part", "gone.gguf.part.sha256"),
    ("gone.gguf.part", "gone.gguf.part.sha256")], ids=["update", "first"])
@pytest.mark.parametrize("form", ["relative", "absolute"])
def test_rm_of_a_model_a_killed_pull_left_without_its_file(
        tmp_path, monkeypatch, capsys, left, form):
    """An entry whose file a killed pull left missing, named relative to
    a model_dirs root as pull registers it or by its absolute path, has
    what the pull left where the file would be removed and listed: the
    old copy of an update, the partial download and its sha256 mark. The
    folder rm runs from is never searched."""
    body = _RM_CFG
    if form == "absolute":
        body = body.replace("path: gone.gguf", "path: <LIB>/gone.gguf")
    cfg, lib = _rm_setup(tmp_path, body, files=("keep.gguf",))
    for name in left:
        (lib / name).write_bytes(b"x")
    here = tmp_path / "here"
    here.mkdir()
    (here / "gone.gguf.part").write_bytes(b"x")
    monkeypatch.chdir(here)
    assert manage.cmd_rm(["gone", "--config", str(cfg), "--yes"]) == 0
    plan = capsys.readouterr().out
    assert all(str(lib / name) in plan for name in left), plan
    assert "removing what an interrupted pull left" in plan
    assert not list(lib.glob("gone*"))
    assert (here / "gone.gguf.part").exists()


def test_rm_keeps_what_a_pull_left_of_a_missing_file_another_model_names(
        tmp_path, capsys):
    """A missing file another entry names too keeps what a pull left of
    it."""
    body = _RM_CFG.replace("aliases:", "  also:\n    path: gone.gguf\n"
                           "aliases:")
    cfg, lib = _rm_setup(tmp_path, body, files=("keep.gguf",))
    left = ("gone.gguf.old", "gone.gguf.part", "gone.gguf.part.sha256")
    for name in left:
        (lib / name).write_bytes(b"x")
    assert manage.cmd_rm(["gone", "--config", str(cfg), "--yes"]) == 0
    assert "model file kept: another model references it" in (
        capsys.readouterr().out)
    assert all((lib / name).exists() for name in left)


def test_validate_junk_local_file_is_clean_verdict(tmp_path, capsys):
    # Vetting dubious files is validate's whole job: garbage bytes must be a
    # named refusal, not a GGUFReader traceback.
    junk = tmp_path / "junk.gguf"
    junk.write_bytes(b"definitely not a gguf " * 8)
    rc = manage.cmd_validate([str(junk)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "junk.gguf" in err and err.startswith("error:")


def test_validate_directory_is_clean_verdict(tmp_path, capsys):
    rc = manage.cmd_validate([str(tmp_path)])
    assert rc == 2
    assert "directory" in capsys.readouterr().err


def test_shard_names_zero_total_rejected():
    import gmlx.load.remote as remote
    with pytest.raises(remote.RemoteError, match="zero shard"):
        manage._shard_names("m-00001-of-00000.gguf")


def _http_416(content_range):
    import email.message
    import urllib.error

    hdr = email.message.Message()
    if content_range:
        hdr["Content-Range"] = content_range

    def opener(req, timeout=30):
        raise urllib.error.HTTPError(req.full_url, 416, "range", hdr, None)
    return opener


def test_url_download_416_stale_oversized_part_rejected(tmp_path, monkeypatch):
    import gmlx.load.remote as remote
    dest = tmp_path / "m.gguf"
    (tmp_path / "m.gguf.part").write_bytes(b"12345")
    monkeypatch.setattr(remote, "http_open", _http_416("bytes */3"))
    with pytest.raises(remote.RemoteError, match="stale partial"):
        manage._url_download("http://x/m.gguf", str(dest))
    assert not dest.exists()                 # nothing promoted


def test_url_download_416_exact_size_promotes(tmp_path, monkeypatch):
    import gmlx.load.remote as remote
    dest = tmp_path / "m.gguf"
    (tmp_path / "m.gguf.part").write_bytes(b"12345")
    monkeypatch.setattr(remote, "http_open", _http_416("bytes */5"))
    assert manage._url_download("http://x/m.gguf", str(dest)) == str(dest)
    assert dest.read_bytes() == b"12345"
    assert not (tmp_path / "m.gguf.part").exists()


def test_rm_drops_dangling_assistant_aliases(tmp_path, capsys):
    import yaml

    from gmlx.config import build_config

    body = _RM_CFG.replace("""  defaults:
    model: gone""", """  defaults:
    model: gone
  assistants:
    helper:
      model: gone
      memory: true
    survivor:
      model: keep""")
    cfg, lib = _rm_setup(tmp_path, body=body)
    rc = manage.cmd_rm(["gone", "--config", str(cfg), "--yes"])
    assert rc == 0
    err = capsys.readouterr().err
    assert "helper" in err
    doc = yaml.safe_load(cfg.read_text())
    asst = doc["server"]["assistants"]
    assert set(asst) == {"survivor"}
    build_config(doc)  # config still validates after the removal


# size + RAM-fit reporting (validate / pull)
def _ram(monkeypatch, n_bytes):
    import gmlx.load.memfit as memfit
    monkeypatch.setattr(memfit, "total_ram_bytes", lambda: n_bytes)


def test_validate_local_reports_size_and_fit(tmp_path, monkeypatch, capsys):
    p = tmp_path / "ok.gguf"
    _mint(p)
    _ram(monkeypatch, 64 * 1024**3)
    rc = manage.cmd_validate([str(p)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "size:" in out
    assert "fits this Mac's 64 GB RAM" in out


def test_validate_local_over_ram_notes_streaming(tmp_path, monkeypatch, capsys):
    p = tmp_path / "big.gguf"
    _mint(p)
    _ram(monkeypatch, 256)                  # tiny "machine": any file is over
    rc = manage.cmd_validate([str(p)])
    out = capsys.readouterr().out
    assert rc == 0                          # advisory only, still loadable
    assert "exceeds this Mac's" in out and "--stream-experts" in out


def test_validate_json_carries_size_and_fit(tmp_path, monkeypatch, capsys):
    p = tmp_path / "ok.gguf"
    _mint(p)
    _ram(monkeypatch, 64 * 1024**3)
    rc = manage.cmd_validate([str(p), "--json"])
    v = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert v["size_bytes"] == (tmp_path / "ok.gguf").stat().st_size
    assert v["fit"] == "fits"
    assert v["ram_bytes"] == 64 * 1024**3


def test_validate_remote_size_rides_the_header_read(tmp_path, monkeypatch,
                                                    capsys):
    """The size comes off the range response the header read already makes -
    validate must not spend a repo listing on it."""
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0),
           total=8 * 1024**3)
    listed = []
    monkeypatch.setattr(remote, "hf_list_dir",
                        lambda *a, **k: listed.append(a) or [])
    _ram(monkeypatch, 64 * 1024**3)
    rc = manage.cmd_validate(["hf:org/repo/model.gguf"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "size: 8.0 GB" in out
    assert "fits this Mac's 64 GB RAM" in out
    assert listed == []                     # no extra listing request


def test_validate_remote_split_sums_all_shards(tmp_path, monkeypatch, capsys):
    payload = _mint(tmp_path / "m.gguf", codec=GT.Q4_0)
    _serve_shards(monkeypatch,
                  {"00001-of-00002": payload, "00002-of-00002": payload},
                  totals={"00001-of-00002": 3 * 1024**3,
                          "00002-of-00002": 5 * 1024**3})
    _ram(monkeypatch, 64 * 1024**3)
    rc = manage.cmd_validate(["hf:org/repo/model-00001-of-00002.gguf"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "size: 8.0 GB" in out and "2 shards" in out


def test_validate_repo_listing_has_size_and_fit_columns(monkeypatch, capsys):
    _list(monkeypatch, [
        ("small.gguf", "file", 8 * 1024**3),
        ("huge.gguf", "file", 200 * 1024**3),
    ])
    _ram(monkeypatch, 64 * 1024**3)
    rc = manage.cmd_validate(["hf:org/repo"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "fit vs this Mac's 64 GB RAM" in out
    small = next(ln for ln in out.splitlines() if "small.gguf" in ln)
    huge = next(ln for ln in out.splitlines() if "huge.gguf" in ln)
    assert "8.0 GB" in small and small.rstrip().endswith("fits")
    assert "200.0 GB" in huge and huge.rstrip().endswith("over RAM")


def test_pull_over_ram_notes_but_proceeds(tmp_path, monkeypatch, capsys):
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0),
           total=200 * 1024**3)
    _listing(monkeypatch, {"model.gguf": 200 * 1024**3})
    _ram(monkeypatch, 64 * 1024**3)
    monkeypatch.setattr(manage, "_disk_free", lambda p: 500 * 1024**3)
    got = []
    monkeypatch.setattr(
        manage, "_hf_download",
        lambda repo, filename, revision, dest: got.append(filename) or filename)
    rc = manage.cmd_pull(["hf:org/repo/model.gguf", "--to", str(tmp_path)])
    _out, err = capsys.readouterr()
    assert rc == 0 and got == ["model.gguf"]        # advisory: pull proceeds
    assert "note:" in err and "exceeds this Mac's 64 GB RAM" in err


def test_pull_fitting_model_has_no_note(tmp_path, monkeypatch, capsys):
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    _listing(monkeypatch, {"model.gguf": 8 * 1024**3})
    _ram(monkeypatch, 64 * 1024**3)
    monkeypatch.setattr(manage, "_disk_free", lambda p: 500 * 1024**3)
    monkeypatch.setattr(
        manage, "_hf_download",
        lambda repo, filename, revision, dest: filename)
    rc = manage.cmd_pull(["hf:org/repo/model.gguf", "--to", str(tmp_path)])
    _out, err = capsys.readouterr()
    assert rc == 0
    assert "note:" not in err


def test_validate_no_ram_probe_omits_fit(tmp_path, monkeypatch, capsys):
    p = tmp_path / "ok.gguf"
    _mint(p)
    _ram(monkeypatch, None)
    rc = manage.cmd_validate([str(p)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "size:" in out                   # size still shown
    assert "RAM" not in out                 # fit note omitted


# streaming plan block (MoE files)
def _mint_moe_bytes(path, *, experts=8) -> bytes:
    w = GGUFWriter(str(path), "llama")
    w.add_uint32("llama.block_count", 1)
    w.add_uint32("llama.expert_count", experts)
    w.add_uint32("llama.expert_used_count", 2)
    w.add_tensor("token_embd.weight", np.zeros((32, 64), dtype=np.float16))
    w.add_tensor("blk.0.attn_q.weight", np.zeros((64, 64), dtype=np.float16))
    for kind in ("gate", "up", "down"):
        w.add_tensor(f"blk.0.ffn_{kind}_exps.weight",
                     np.zeros((experts, 64, 64), dtype=np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    with open(path, "rb") as f:
        return f.read()


def _box(monkeypatch, *, ram_gb=64, ws_gb=48):
    """Pin the machine the plan fits on: the CPU default device (CI) has
    no working set to read."""
    import gmlx.load.memfit as memfit
    import gmlx.memory.ceiling as cap
    monkeypatch.setattr(memfit, "total_ram_bytes", lambda: ram_gb * 1024**3)
    monkeypatch.setattr(cap, "working_set_bytes", lambda: ws_gb * 1e9)


def test_validate_local_moe_prints_streaming_plan(tmp_path, monkeypatch, capsys):
    _box(monkeypatch)
    p = tmp_path / "moe.gguf"
    _mint_moe_bytes(p)
    rc = manage.cmd_validate([str(p)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "  streaming: every-token weights 0.0 GB, routed experts 0.0 GB (1 layers, 8 experts, 2 per token)" in out
    assert "    every-token by group: " in out
    assert "    this Mac: 64 GB RAM, ceiling 48.0 GB, KV room " in out
    assert "    => the whole file fits in RAM; streaming is optional" in out


@pytest.mark.parametrize("box", ["studio", "m5max"])
def test_validate_reports_the_table_read_from_the_file(tmp_path, monkeypatch,
                                                       capsys, box):
    """DeepSeek-V4.1-Flash 1017 UD-IQ2_XXS: 300.5 GB, 135.2 GB of it the
    engram table. On a 256 GB Studio the table is read from the file and
    the other 165.3 GB stay in memory, so validate says the experts stay
    resident, and --stream-experts streams them. On a 128 GB M5 Max they
    stream."""
    import gmlx.load.memfit as memfit
    import gmlx.memory.ceiling as cap
    from gmlx.stream import plan as sp

    ram, ws = {"studio": (256 * 1024**3, 192 * 1024**3),
               "m5max": (128 * 1024**3, 120_259_084_288)}[box]
    monkeypatch.setattr(memfit, "total_ram_bytes", lambda: ram)
    monkeypatch.setattr(cap, "working_set_bytes", lambda: ws)
    monkeypatch.delenv("GMLX_STREAM_PLE", raising=False)
    monkeypatch.setattr(sp, "model_plan", lambda scans: sp.ModelPlan(
        arch="deepseek41", total_bytes=300_469_616_416,
        expert_bytes=156_881_387_520, groups={}, moe_layers=40, n_experts=384,
        experts_per_token=6, ring_bytes=9_272_033_280, kv_costs=None,
        trained_ctx=None, table_bytes=135_172_021_600))
    monkeypatch.setattr(manage, "_ref_size_bytes",
                        lambda ref, report: 300_469_616_416)
    # The load's check on the box, idle: 220 GiB unwired.
    import gmlx.stream.budget as budget
    monkeypatch.setattr(budget, "ram_bytes", lambda: ram)
    monkeypatch.setattr(budget, "unwired_ram_bytes", lambda: 220 << 30)
    monkeypatch.delenv("GMLX_OVERCOMMIT", raising=False)
    p = tmp_path / "moe.gguf"
    _mint_moe_bytes(p)
    assert manage.cmd_validate([str(p)]) == 0
    out = capsys.readouterr().out
    if box == "studio":
        assert ("  size: 279.8 GB  - with its tables read from the file, "
                "fits this Mac's 256 GB RAM") in out
        # The live check wires the 165.3 GB the table leaves.
        assert ("    tables 135.2 GB read from the file; the other 165.3 GB "
                "fit the 185.5 GB resident budget\n"
                "    => loads with its experts in memory; --stream-experts "
                "streams them\n"
                f"    {sp.LIVE_RESIDENT}\n") in out
    else:
        assert "  size: 279.8 GB  - exceeds this Mac's 128 GB RAM" in out
        assert "tables read from the file" not in out
        assert ("    => streams with --stream-experts (server: stream: "
                "experts)\n") in out
        assert "with the memory free now" not in out
        assert "do not fit in the memory free now" not in out


def test_validate_says_the_experts_stay_in_memory_with_the_memory_free_now(
        tmp_path, monkeypatch, capsys):
    # The load's own check on the bytes it would wire: a tiny MoE fits.
    _box(monkeypatch)
    for k in ("GMLX_OVERCOMMIT", "GMLX_WIRE_CHUNK_GB"):
        monkeypatch.delenv(k, raising=False)
    p = tmp_path / "moe.gguf"
    _mint_moe_bytes(p)
    assert manage.cmd_validate([str(p)]) == 0
    out = capsys.readouterr().out
    assert ("if streamed)\n    => with the memory free now, its experts "
            "stay in memory\n") in out
    manage.cmd_validate([str(p), "--json"])
    assert json.loads(capsys.readouterr().out)["stream"][
        "experts_in_memory_now"] is True


@pytest.mark.parametrize("total,free_gib,line", [
    # 16 GiB unwired on a 64 GiB Mac: the unwired leg.
    (30_000_000_000, 10, "{free_now}: holding them takes 30.0 GB, against "
     "17.2 GB of memory not wired, less {keep} kept for the kernel floor "
     "and the KV room of 8.6 GB. To keep them in memory, quit another model "
     "or close other apps. "
     "{lever}"),
    # In RAM, past the 43.2 GB budget of a 48 GB working set.
    (50_000_000_000, 200, "{over}: holding them takes 50.0 GB, past the "
     "43.2 GB budget. {lever}"),
])
def test_validate_prints_the_stream_line_a_load_would_print(
        tmp_path, monkeypatch, capsys, total, free_gib, line):
    # A load without a stream flag streams these experts, and validate
    # says so in the same sentence, under the plan. The plan says the file
    # fits only for the model under the budget, where the memory free now
    # decides.
    import host_box
    import gmlx.stream.budget as budget
    from gmlx.stream import plan as sp

    box, _ = host_box.mac(64)
    host_box.use(box, {"free": free_gib << 30, "inactive": 0,
                       "purgeable": 0, "speculative": 0,
                       "filebacked": 6 << 30,
                       "wired": max(0, box["memory_size"]
                                    - ((free_gib + 6) << 30)),
                       "compressor": 0})
    _box(monkeypatch, ram_gb=64, ws_gb=48)
    for k in ("GMLX_OVERCOMMIT", "GMLX_WIRE_CHUNK_GB",
              "GMLX_DECODE_KV_RESERVE_GB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sp, "model_plan", lambda scans: sp.ModelPlan(
        arch="qwen3moe", total_bytes=total, expert_bytes=total * 9 // 10,
        groups={}, moe_layers=48, n_experts=128, experts_per_token=8,
        ring_bytes=1_200_000_000, kv_costs=None, trained_ctx=None))
    monkeypatch.setattr(manage, "_ref_size_bytes",
                        lambda ref, report: total)
    p = tmp_path / "moe.gguf"
    _mint_moe_bytes(p)
    assert manage.cmd_validate([str(p)]) == 0
    out = capsys.readouterr().out
    keep = "12.6 GB"         # the 4.0 GB kernel floor and the room
    want = "    => " + line.format(
        free_now=budget.STREAM_FREE_NOW, over=budget.STREAM_OVER_BUDGET,
        keep=keep, lever=budget.OVERCOMMIT_LEVER) + "\n"
    verdicts = [ln for ln in out.splitlines() if ln.startswith("    => ")]
    if total < 43.2e9:
        assert verdicts[0].startswith(
            "    => the whole file fits in RAM; streaming is optional ")
        assert verdicts[1:] == [want.rstrip("\n")]
    else:
        assert verdicts == [want.rstrip("\n")]
    manage.cmd_validate([str(p), "--json"])
    assert json.loads(capsys.readouterr().out)["stream"][
        "experts_in_memory_now"] is False


@pytest.mark.parametrize("free_gib,table,line,mtp_off", [
    (40, 0, "with the memory free now, its experts stay in memory", False),
    (36, 0, "with the memory free now, auto MTP is off: the experts stay in "
     "memory, and the 3.0 GB MTP drafter does not fit beside them. "
     "--speculative streams the experts to keep it.", True),
    # The plan reads its tables from the file, which keeps the experts
    # and the drafter.
    (36, 10_000_000_000, "with the memory free now, its experts stay in "
     "memory", False),
    # Streaming turns auto MTP off, so the line counts the model alone.
    (10, 0, "{free_now}: holding them takes 30.0 GB, against 17.2 GB of "
     "memory not wired, less", True),
])
def test_validate_prices_the_auto_mtp_head_a_run_loads(
        tmp_path, monkeypatch, capsys, free_gib, table, line, mtp_off):
    # A 30 GB MoE with its own 3 GB MTP head, which `gmlx run` loads by
    # default, on a 64 GiB Mac with 13.7 GB kept: validate says what the
    # run decides, through the run's own rule. ``table``: streamable
    # tables in its 30 GB.
    import host_box
    import gmlx.commands.cli as cli
    import gmlx.load.discovery as discovery
    import gmlx.stream.budget as budget
    from gmlx.stream import plan as sp

    box, _ = host_box.mac(64)
    host_box.use(box, {"free": free_gib << 30, "inactive": 0,
                       "purgeable": 0, "speculative": 0,
                       "filebacked": 6 << 30,
                       "wired": max(0, box["memory_size"]
                                    - ((free_gib + 6) << 30)),
                       "compressor": 0})
    _box(monkeypatch, ram_gb=64, ws_gb=48)
    for k in ("GMLX_OVERCOMMIT", "GMLX_WIRE_CHUNK_GB",
              "GMLX_DECODE_KV_RESERVE_GB"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(sp, "model_plan", lambda scans: sp.ModelPlan(
        arch="qwen3moe", total_bytes=30_000_000_000,
        expert_bytes=27_000_000_000 - table, groups={}, moe_layers=48,
        n_experts=128, experts_per_token=8, ring_bytes=1_200_000_000,
        kv_costs=None, trained_ctx=None, table_bytes=table,
        tables=((table, "Q4_K"),) if table else ()))
    monkeypatch.setattr(manage, "_ref_size_bytes",
                        lambda ref, report: 30_000_000_000)
    monkeypatch.setattr(cli, "_has_native_mtp_head", lambda p: True)
    monkeypatch.setattr(cli, "_sibling_drafter", lambda p: None)
    monkeypatch.setattr(discovery, "mtp_block_bytes",
                        lambda p: 3_000_000_000)
    p = tmp_path / "moe.gguf"
    _mint_moe_bytes(p)
    assert manage.cmd_validate([str(p)]) == 0
    live = [ln for ln in capsys.readouterr().out.splitlines()
            if ln.startswith("    => ")][-1]
    assert live.startswith(
        "    => " + line.format(free_now=budget.STREAM_FREE_NOW))
    manage.cmd_validate([str(p), "--json"])
    stream = json.loads(capsys.readouterr().out)["stream"]
    assert stream["experts_in_memory_now"] is (free_gib > 10)
    assert stream["auto_mtp_off_now"] is mtp_off
    assert stream["box"]["deferred_bytes"] == table
    assert stream["tables_from_file_now"] is bool(table)


def test_validate_local_moe_without_a_readable_box(tmp_path, monkeypatch, capsys):
    import gmlx.memory.ceiling as cap
    monkeypatch.setattr(cap, "working_set_bytes", lambda: None)
    p = tmp_path / "moe.gguf"
    _mint_moe_bytes(p)
    manage.cmd_validate([str(p)])
    out = capsys.readouterr().out
    assert "  streaming: every-token weights" in out
    assert "    this Mac: working set not readable, no fit verdict" in out


def test_validate_local_moe_json_carries_plan(tmp_path, capsys):
    p = tmp_path / "moe.gguf"
    _mint_moe_bytes(p)
    manage.cmd_validate([str(p), "--json"])
    v = json.loads(capsys.readouterr().out)
    plan = v["stream"]
    assert plan["expert_bytes"] == 3 * 8 * 64 * 64 * 2
    assert plan["every_token_bytes"] == (32 * 64 + 64 * 64) * 2
    assert plan["moe_layers"] == 1 and plan["n_experts"] == 8
    assert plan["ring_bytes"] == 2 * plan["expert_bytes"]
    assert plan["box"] is None or plan["box"]["verdict"] in (
        "resident", "tables_from_file", "streams", "page_cache", "too_big")
    assert plan["lines"][0].startswith("every-token weights")


def test_validate_dense_has_no_plan(tmp_path, capsys):
    p = tmp_path / "ok.gguf"
    _mint(p, arch="llama", codec=GT.Q4_0)
    manage.cmd_validate([str(p), "--json"])
    v = json.loads(capsys.readouterr().out)
    assert v["stream"] is None
    assert "streaming:" not in json.dumps(v)


def test_validate_remote_split_moe_plans_from_range_reads(tmp_path, monkeypatch, capsys):
    # The experts live in shard 2; the plan sums both shards' headers with
    # no request beyond the codec check's own range reads.
    s1 = _mint(tmp_path / "s1.gguf", arch="llama", codec=GT.Q4_0)
    s2 = _mint_moe_bytes(tmp_path / "s2.gguf")
    _serve_shards(monkeypatch, {"00001-of-00002": s1, "00002-of-00002": s2})
    rc = manage.cmd_validate(["hf:org/repo/model-00001-of-00002.gguf", "--json"])
    v = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert v["stream"]["expert_bytes"] == 3 * 8 * 64 * 64 * 2
    assert v["stream"]["moe_layers"] == 1


def test_validate_remote_plan_absent_when_scan_fails(tmp_path, monkeypatch, capsys):
    import gmlx.load.headerscan as hs
    payload = _mint_moe_bytes(tmp_path / "moe.gguf")
    _serve(monkeypatch, payload)

    def boom(*a, **k):
        raise ValueError("no scan")
    monkeypatch.setattr(hs, "scan_bytes", boom)
    rc = manage.cmd_validate(["hf:org/repo/moe.gguf", "--json"])
    v = json.loads(capsys.readouterr().out)
    assert rc == 0 and v["loadable"]
    assert v["stream"] is None


def test_repo_listing_hints_streaming_for_over_ram_models(monkeypatch, capsys):
    import gmlx.load.memfit as memfit
    monkeypatch.setattr(memfit, "total_ram_bytes", lambda: 16 * 1024**3)
    _list(monkeypatch, [
        ("A-Q4.gguf", "file", 100 * 1024**3),
        ("B-Q2.gguf", "file", 4 * 1024**3),
    ])
    rc = manage.cmd_validate(["hf:org/repo"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "over RAM" in out
    assert "A MoE model over RAM can stream its experts." in out


def test_validate_plan_rendering_failure_degrades(tmp_path, monkeypatch, capsys):
    from gmlx.stream import plan as sp
    _box(monkeypatch)
    p = tmp_path / "moe.gguf"
    _mint_moe_bytes(p)

    def boom(*a, **k):
        raise RuntimeError("render")
    monkeypatch.setattr(sp, "box_lines", boom)
    rc = manage.cmd_validate([str(p), "--json"])
    v = json.loads(capsys.readouterr().out)
    assert rc == 0 and v["loadable"] and v["stream"] is None


# pull: a copy on disk that is not the repo's current file
def _like_hf(monkeypatch, content: dict, got: list):
    """A download seam that behaves as the real one: a file on disk stays,
    else it is written with ``content[name]``."""
    import os

    def fake(repo, filename, revision, dest_dir):
        dest = os.path.join(dest_dir, filename)
        got.append(filename)
        if not os.path.exists(dest):
            with open(dest, "wb") as f:
                f.write(content[filename])
        return dest
    monkeypatch.setattr(manage, "_hf_download", fake)


def _sha_listing(monkeypatch, files: dict):
    """Fake the HF tree listing with each file's size and sha256."""
    import hashlib
    monkeypatch.setattr(
        remote, "hf_list_dir",
        lambda repo, path, revision="main", **k:
        [(n, "file", len(b), hashlib.sha256(b).hexdigest()) for n, b in files.items()])


def test_pull_replaces_a_copy_whose_size_changed(tmp_path, monkeypatch, capsys):
    payload = _mint(tmp_path / "m.gguf", codec=GT.Q4_0)
    _serve(monkeypatch, payload)
    new = payload + b"\0" * 32
    _sha_listing(monkeypatch, {"model.gguf": new})
    got = []
    _like_hf(monkeypatch, {"model.gguf": new}, got)
    (tmp_path / "model.gguf").write_bytes(payload)
    assert manage.cmd_pull(["hf:org/repo/model.gguf", "--to", str(tmp_path)]) == 0
    assert (tmp_path / "model.gguf").read_bytes() == new
    assert not (tmp_path / "model.gguf.old").exists()
    io = capsys.readouterr()
    assert "model.gguf: the copy on disk differs from Hugging Face, downloading the current file" in io.err
    assert "downloaded 1 file" in io.out
    # The current copy stays, with no hashing and no second download.
    monkeypatch.setattr(manage, "_sha256", lambda p: pytest.fail("hashed without --verify"))
    assert manage.cmd_pull(["hf:org/repo/model.gguf", "--to", str(tmp_path)]) == 0
    assert "differs from Hugging Face" not in capsys.readouterr().err
    assert (tmp_path / "model.gguf").read_bytes() == new


def test_pull_refuses_an_update_the_disk_cannot_hold_beside_the_old_copy(
        tmp_path, monkeypatch, capsys):
    """An update keeps the old copy until the new one is complete, so it
    needs room for the whole new file beside it: one that does not fit is
    refused before any download, with the shortfall and the command that
    deletes the old model, and nothing is deleted."""
    _serve(monkeypatch, _mint(tmp_path / "m.gguf", codec=GT.Q4_0))
    _listing(monkeypatch, {"model.gguf": 10 * 1024**3})
    old = tmp_path / "model.gguf"
    with open(old, "wb") as f:                # sparse: 9 GiB, no disk
        f.truncate(9 * 1024**3)
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"server:\n  model_dirs:\n    - {tmp_path}\n"
                   "models:\n  old-model:\n    path: model.gguf\n")
    monkeypatch.setattr(manage, "_disk_free", lambda p: 5 * 1024**3)
    called = []
    monkeypatch.setattr(manage, "_download_ref",
                        lambda ref, dest, **k: called.append(dest) or ["/x"])
    rc = manage.cmd_pull(["hf:org/repo/model.gguf", "--to", str(tmp_path),
                          "--config", str(cfg)])
    err = capsys.readouterr().err
    assert rc == 1 and called == [], err
    assert (f"error: not enough disk space to update model.gguf: the new copy "
            f"needs 10.0 GB beside the old one until it is complete, and 5.0 GB "
            f"is free at {tmp_path}, 5.0 GB short; nothing was downloaded or "
            "deleted. To delete the old model first, run `gmlx rm old-model`, "
            "then pull again (or pass --to DIR on another volume, or --force)"
            ) in err
    assert old.stat().st_size == 9 * 1024**3
    assert not (tmp_path / "model.gguf.old").exists()


@pytest.mark.parametrize("found", ["discovered", "nowhere"])
def test_an_update_refusal_names_the_discovered_id_or_the_files(
        tmp_path, monkeypatch, capsys, found):
    """An old copy no config entry holds is deleted with `gmlx rm` of the id
    discovery lists it under; one discovery does not list either is named
    as the file to delete."""
    payload = _mint(tmp_path / "hdr.gguf", codec=GT.Q4_0)
    _serve(monkeypatch, payload)
    _listing(monkeypatch, {"model.gguf": 10 * 1024**3})
    lib = tmp_path / "lib"
    lib.mkdir()
    old = lib / "model.gguf"
    old.write_bytes(payload)
    scan = f"discover:\n  - dir: {lib}\n" if found == "discovered" else ""
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(f"server:\n  model_dirs:\n    - {lib}\n{scan}models: {{}}\n")
    monkeypatch.setattr(manage, "_disk_free", lambda p: 5 * 1024**3)
    called = []
    monkeypatch.setattr(manage, "_download_ref",
                        lambda ref, dest, **k: called.append(dest) or ["/x"])
    rc = manage.cmd_pull(["hf:org/repo/model.gguf", "--to", str(lib),
                          "--config", str(cfg)])
    err = capsys.readouterr().err
    assert rc == 1 and called == [], err
    hint = ("To delete the old model first, run `gmlx rm model`, then pull "
            "again" if found == "discovered" else
            f"To delete the old copy first, delete {old}, then pull again")
    assert f"nothing was downloaded or deleted. {hint} (or pass --to" in err
    assert old.read_bytes() == payload


@pytest.mark.parametrize("current", [True, False])
def test_pull_restores_the_copy_a_killed_update_set_aside(
        tmp_path, monkeypatch, capsys, current):
    """A hard kill mid-update leaves the old copy as model.gguf.old and no
    model.gguf: the next pull puts it back before anything else, keeps it
    when it is current, and updates it when it is not."""
    payload = _mint(tmp_path / "m.gguf", codec=GT.Q4_0)
    _serve(monkeypatch, payload)
    new = payload if current else payload + b"\0" * 32
    _sha_listing(monkeypatch, {"model.gguf": new})
    got = []
    _like_hf(monkeypatch, {"model.gguf": new}, got)
    (tmp_path / "model.gguf.old").write_bytes(payload)
    assert manage.cmd_pull(["hf:org/repo/model.gguf", "--to", str(tmp_path)]) == 0
    assert (tmp_path / "model.gguf").read_bytes() == new
    assert not (tmp_path / "model.gguf.old").exists()
    err = capsys.readouterr().err
    assert ("model.gguf: restoring the copy an interrupted update set aside"
            in err)
    assert ("differs from Hugging Face" in err) is not current


def test_pull_removes_the_old_copy_a_killed_update_left_beside_the_new_one(
        tmp_path, monkeypatch, capsys):
    """A kill between the new copy landing and the old one's removal leaves
    model.gguf.old beside a current model.gguf: the next pull downloads
    nothing and removes it."""
    payload = _mint(tmp_path / "m.gguf", codec=GT.Q4_0)
    _serve(monkeypatch, payload)
    _sha_listing(monkeypatch, {"model.gguf": payload})
    got = []
    _like_hf(monkeypatch, {"model.gguf": payload}, got)
    (tmp_path / "model.gguf").write_bytes(payload)
    (tmp_path / "model.gguf.old").write_bytes(payload[:-32])
    assert manage.cmd_pull(["hf:org/repo/model.gguf", "--to", str(tmp_path)]) == 0
    assert not (tmp_path / "model.gguf.old").exists()
    assert (tmp_path / "model.gguf").read_bytes() == payload
    err = capsys.readouterr().err
    assert "differs from Hugging Face" not in err
    assert ("model.gguf: removing the old copy an interrupted update left "
            "beside the current one") in err


def test_pull_verify_catches_a_change_of_the_same_size(tmp_path, monkeypatch, capsys):
    payload = _mint(tmp_path / "m.gguf", codec=GT.Q4_0)
    _serve(monkeypatch, payload)
    same_size = payload[:-1] + b"\x01"
    _sha_listing(monkeypatch, {"model.gguf": same_size})
    _like_hf(monkeypatch, {"model.gguf": same_size}, [])
    (tmp_path / "model.gguf").write_bytes(payload)
    # The size check alone keeps it.
    assert manage.cmd_pull(["hf:org/repo/model.gguf", "--to", str(tmp_path)]) == 0
    assert (tmp_path / "model.gguf").read_bytes() == payload
    capsys.readouterr()
    assert manage.cmd_pull(["hf:org/repo/model.gguf", "--to", str(tmp_path), "--verify"]) == 0
    assert (tmp_path / "model.gguf").read_bytes() == same_size
    assert "the sha256 on disk differs from Hugging Face, downloading" in capsys.readouterr().err


def test_a_failed_or_corrupt_replacement_keeps_the_old_copy(tmp_path, monkeypatch):
    import hashlib
    old, new = b"old-version", b"the-new-version"
    sha = hashlib.sha256(new).hexdigest()
    (tmp_path / "m.gguf").write_bytes(old)

    def offline(repo, filename, revision, dest_dir):
        raise remote.RemoteError("network down")
    monkeypatch.setattr(manage, "_hf_download", offline)
    with pytest.raises(remote.RemoteError, match="network down"):
        manage._fetch_hf_file("org/r", "m.gguf", "main", str(tmp_path), len(new), sha, False)
    assert (tmp_path / "m.gguf").read_bytes() == old
    # A download whose bytes miss the sha256 is refused under --verify.
    _like_hf(monkeypatch, {"m.gguf": b"corrupt-version"}, [])
    with pytest.raises(remote.RemoteError, match="after the download"):
        manage._fetch_hf_file("org/r", "m.gguf", "main", str(tmp_path), len(new), sha, True)
    assert (tmp_path / "m.gguf").read_bytes() == old


def test_a_partial_download_of_another_version_is_not_resumed(tmp_path, monkeypatch):
    import hashlib
    new = b"the-new-version"
    sha = hashlib.sha256(new).hexdigest()
    seen = {}

    def record(repo, filename, revision, dest_dir):
        seen["part"] = (tmp_path / "m.gguf.part").exists()
        (tmp_path / "m.gguf").write_bytes(new)
        return str(tmp_path / "m.gguf")
    monkeypatch.setattr(manage, "_hf_download", record)
    (tmp_path / "m.gguf.part").write_bytes(b"old-ver")
    (tmp_path / "m.gguf.part.sha256").write_text("0" * 64)
    manage._fetch_hf_file("org/r", "m.gguf", "main", str(tmp_path), len(new), sha, False)
    assert seen["part"] is False and not (tmp_path / "m.gguf.part.sha256").exists()
    # A partial of this version resumes.
    (tmp_path / "m.gguf").unlink()
    (tmp_path / "m.gguf.part").write_bytes(b"the-")
    (tmp_path / "m.gguf.part.sha256").write_text(sha)
    manage._fetch_hf_file("org/r", "m.gguf", "main", str(tmp_path), len(new), sha, False)
    assert seen["part"] is True


def test_verify_goes_with_a_download_of_a_model_or_a_ref(tmp_path, capsys):
    assert manage.cmd_pull(["--list", "--verify"]) == 2
    assert "--list downloads nothing, so --verify does not go with it" in capsys.readouterr().err
    assert manage.cmd_pull(["z-image-turbo", "--verify", "--to", str(tmp_path)]) == 2
    assert "--verify goes with a model name or an hf: ref" in capsys.readouterr().err


def test_validate_json_template_controls_embedded_and_bundled(tmp_path, capsys):
    from pathlib import Path

    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    q4_tmpl = (fixtures / "qwen4_template.jinja").read_text()

    p_q4 = tmp_path / "qwen4.gguf"
    w = GGUFWriter(str(p_q4), "llama")
    w.add_chat_template(q4_tmpl)
    w.add_tensor("blk.0.attn_q.weight", _weight(GT.Q4_0), raw_dtype=GT.Q4_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

    rc = manage.cmd_validate([str(p_q4), "--json"])
    assert rc == 0
    v_q4 = json.loads(capsys.readouterr().out)
    assert v_q4["template_controls"] == {
        "has_template": True,
        "thinking_var": "enable_thinking",
        "thinking_modes": ["on", "off"],
        "off_by_budget": False,
        "reasoning_effort_var": "reasoning_effort",
        "reasoning_effort_levels": ["off", "low", "high", "xhigh"],
        "reasoning_effort_constrained": True,
        "supports_numeric_effort": False,
    }

    # Bundled template wins over missing or stale embedded GGUF template (deepseek41).
    p_ds = tmp_path / "ds41.gguf"
    w2 = GGUFWriter(str(p_ds), "deepseek41")
    w2.add_tensor("blk.0.attn_q.weight", _weight(GT.Q4_0), raw_dtype=GT.Q4_0)
    w2.write_header_to_file()
    w2.write_kv_data_to_file()
    w2.write_tensors_to_file()
    w2.close()

    manage.cmd_validate([str(p_ds), "--json"])
    v_ds = json.loads(capsys.readouterr().out)
    assert v_ds["template_controls"]["has_template"] is True
    assert v_ds["template_controls"]["reasoning_effort_levels"] == ["low", "high", "max"]
    assert v_ds["template_controls"]["supports_numeric_effort"] is True

    # Bare GGUF without chat template reports has_template=False.
    p_plain = tmp_path / "plain.gguf"
    _mint(p_plain, arch="llama", codec=GT.Q4_0)
    manage.cmd_validate([str(p_plain), "--json"])
    v_plain = json.loads(capsys.readouterr().out)
    assert v_plain["template_controls"]["has_template"] is False

    # Companion GGUF (adapter) sets template_controls to None.
    import gguf

    p_ad = tmp_path / "ad.gguf"
    w3 = GGUFWriter(str(p_ad), "llama")
    w3.add_type(gguf.GGUFType.ADAPTER)
    w3.add_string(gguf.Keys.Adapter.TYPE, "lora")
    w3.add_tensor(
        "blk.0.attn_q.weight.lora_a",
        np.zeros((4, 16), dtype=np.float32),
        raw_dtype=GT.F32,
    )
    w3.write_header_to_file()
    w3.write_kv_data_to_file()
    w3.write_tensors_to_file()
    w3.close()
    manage.cmd_validate([str(p_ad), "--json"])
    v_ad = json.loads(capsys.readouterr().out)
    assert v_ad["template_controls"] is None


def test_validate_json_remote_multishard_preserves_shard0_template_controls(
    tmp_path, monkeypatch, capsys
):
    from pathlib import Path

    import gmlx.load.headerscan as hs

    fixtures = Path(__file__).resolve().parents[1] / "fixtures"
    q4_tmpl = (fixtures / "qwen4_template.jinja").read_text()

    s0 = tmp_path / "shard0.gguf"
    w0 = GGUFWriter(str(s0), "llama")
    w0.add_chat_template(q4_tmpl)
    w0.add_tensor("blk.0.attn_q.weight", _weight(GT.Q4_0), raw_dtype=GT.Q4_0)
    w0.write_header_to_file()
    w0.write_kv_data_to_file()
    w0.write_tensors_to_file()
    w0.close()

    s1 = _mint(tmp_path / "shard1.gguf", arch="llama", codec=GT.Q4_0)
    _serve_shards(
        monkeypatch,
        {"00001-of-00002": s0.read_bytes(), "00002-of-00002": s1},
        totals={"00001-of-00002": 1 << 30, "00002-of-00002": 1 << 30},
    )

    orig_scan = hs.scan_bytes
    calls = [0]

    def flaky_scan(buf, url, total):
        calls[0] += 1
        if calls[0] == 2:
            raise ValueError("simulated shard-1 header scan failure")
        return orig_scan(buf, url, total)

    monkeypatch.setattr(hs, "scan_bytes", flaky_scan)
    _ram(monkeypatch, 64 * 1024**3)
    rc = manage.cmd_validate(["hf:org/repo/model-00001-of-00002.gguf", "--json"])
    assert rc == 0
    v = json.loads(capsys.readouterr().out)
    assert v["n_shards"] == 2
    assert v["template_controls"]["has_template"] is True
    assert v["template_controls"]["reasoning_effort_levels"] == [
        "off",
        "low",
        "high",
        "xhigh",
    ]

    # Even if headerscan.scan_bytes fails on shard 0 itself, _parse_header_full
    # still captures tokenizer.chat_template for remote validate --json.
    def always_fail_scan(_buf, _url, _total):
        raise ValueError("simulated shard-0 header scan failure")

    monkeypatch.setattr(hs, "scan_bytes", always_fail_scan)
    rc2 = manage.cmd_validate(["hf:org/repo/model-00001-of-00002.gguf", "--json"])
    assert rc2 == 0
    v2 = json.loads(capsys.readouterr().out)
    assert v2["template_controls"]["has_template"] is True
    assert v2["template_controls"]["reasoning_effort_levels"] == [
        "off",
        "low",
        "high",
        "xhigh",
    ]
