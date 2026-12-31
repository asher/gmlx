#!/usr/bin/env python3
"""``gmlx validate`` / ``gmlx pull`` - check that a GGUF will load before
committing to a multi-GB download, and (for ``pull``) fetch it to a plain local
file rather than the Hugging Face blob cache.

``validate`` accepts a local path, an ``hf:<org>/<repo>/<file.gguf>[@rev]`` id, or
an ``http(s)://`` URL. A local file is classified by reading its header with
gguf-py; a remote ref is checked by range-reading just the GGUF header (a few MB)
- see :mod:`gmlx.load.remote`. Both report the architecture (and whether the
installed ``mlx-lm`` implements it) plus the per-tensor codec histogram, and they
agree by reusing preflight's codec sets.

``pull`` runs the same remote header validation first and refuses an unloadable
GGUF unless ``--force``, then downloads (all shards of a split file) - never the
HF cache. It lands in the server config's first ``model_dirs`` root by default
(under ``<dir>/<org>__<repo>/`` for hf refs, so ``serve`` discovery / ``sync-models``
find it), or into ``--to DIR`` exactly. Several files fetch in one go - multipart
GGUFs expand automatically, and extra bare filenames resolve in the first ref's
repo (an mmproj companion, a second quant). Interrupted transfers resume: a
stalled or dropped read retries with backoff from the bytes already on disk
(``GMLX_PULL_RETRIES``, ``GMLX_PULL_TIMEOUT``).

``list`` tables the local GGUFs a directory holds (the same header-only scan
``serve`` discovery uses); ``ps`` shows the models resident in a running server.
"""
from __future__ import annotations

import argparse
import errno
import http.client
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request

from gmlx.envflags import env_float, env_int
from gmlx.textfmt import plural_s
import gmlx.load.remote as remote
from gmlx.load.preflight import (
    SPLIT_SHARD_RE,
    find_split_shards,
    loadable_type,
    shard_names,
)


# Classification (local) + verdict shared by both verbs
def _scan_local(path: str) -> list:
    """Header scans of every shard of a local GGUF, the metadata shard first."""
    from gmlx.load.headerscan import scan_gguf

    return [scan_gguf(shard, include_tensors=True)
            for shard in find_split_shards(path)]


def _classify_local(path: str, *, arch: str | None = None) -> remote.HeaderReport:
    """Build the same :class:`remote.HeaderReport` from a local GGUF (all shards),
    reusing preflight's codec sets so a local verdict matches the remote one.
    Scans via headerscan (not gguf-py's ``GGUFReader``) so type ids newer than
    the installed gguf-py still classify (QUANT_TYPE_FALLBACK)."""
    return _report_from_scans(_scan_local(path), arch=arch)


def _report_from_scans(scans: list, *, arch: str | None = None) -> remote.HeaderReport:
    detected = arch
    gguf_type = None
    hadamard = None
    hist: dict[str, int] = {}
    unsup: dict[str, int] = {}
    for i, hs in enumerate(scans):
        if i == 0:
            detected = arch or hs.kv.get("general.architecture")
            if detected is None:
                raise ValueError("GGUF missing 'general.architecture' KV field "
                                 "- can't detect arch")
            v = hs.kv.get("general.type")
            gguf_type = v if v is None or isinstance(v, str) else str(v)
            hadamard = hs.kv.get("prism.hadamard.version")
        for t in hs.tensors:
            tn = t.type_name
            hist[tn] = hist.get(tn, 0) + 1
            if not loadable_type(tn):
                unsup[tn] = unsup.get(tn, 0) + 1
    return remote.HeaderReport(detected, hist, unsup, sum(hist.values()),
                               gguf_type, hadamard=hadamard)


def _arch_status(arch: str | None, *, hf_source: str | None = None):
    """``(supported: bool, error: str | None)`` - runs the same arch gate the
    loader does (mapping -> not-disabled -> mlx-lm has the model -> config synth)."""
    if not arch:
        return False, "could not determine architecture from GGUF metadata"
    from gmlx.load.arch_table import UnsupportedArchError, gate
    try:
        gate(arch, hf_source=hf_source)
        return True, None
    except UnsupportedArchError as e:
        return False, str(e)


def _build_report(ref: remote.Ref, *, arch: str | None = None,
                  max_mb: int | None = None
                  ) -> tuple[remote.HeaderReport, int, list | None]:
    """Classify a GGUF, **across all shards** of a split file, and return
    ``(report, n_shards, scans)``. Local reads every on-disk shard; remote
    range-reads each shard's header and unions them - so a codec used by a
    single tensor in any shard can't slip through. ``scans`` are the
    per-shard header scans the streaming plan prices from, or None when
    a remote header does not parse as one (the report still stands)."""
    if ref.kind == "local":
        local_path = os.path.expanduser(ref.raw)
        if not os.path.exists(local_path):
            raise remote.RemoteError(
                f"no such file: {ref.raw} (validate takes a local path, "
                "hf:<org>/<repo>/<file.gguf>, or an http(s):// URL)")
        try:
            scans = _scan_local(local_path)
            return _report_from_scans(scans, arch=arch), len(scans), scans
        except FileNotFoundError as e:
            # An incomplete split set - surface it as a clean verdict, not a traceback.
            raise remote.RemoteError(str(e)) from e
        except IsADirectoryError as e:
            raise remote.RemoteError(
                f"{ref.raw} is a directory, not a GGUF file") from e
        except Exception as e:
            # Vetting dubious files is this verb's job: any header-parse
            # failure is a verdict, never a traceback.
            raise remote.RemoteError(
                f"cannot read {ref.raw} as GGUF ({e}) - truncated download "
                f"or not a GGUF file?") from e

    kwargs = {}
    if max_mb is not None:
        if max_mb <= 0:
            raise remote.RemoteError(f"--max-mb must be positive (got {max_mb})")
        kwargs["max_bytes"] = max_mb * 1024 * 1024
        kwargs["initial"] = min(4 * 1024 * 1024, max_mb * 1024 * 1024)
    urls = _remote_shard_urls(ref)
    reports = []
    first_scan = None
    scans: list | None = []
    for u in urls:
        buf, total = remote.fetch_header_bytes(u, **kwargs)
        r = remote.classify_header(buf, total)
        r.total_bytes = total
        reports.append(r)
        if scans is not None:
            try:
                from gmlx.load.headerscan import scan_bytes
                sc = scan_bytes(buf, u, total or 0)
                if first_scan is None:
                    first_scan = sc
                scans.append(sc)
            except Exception:                              # noqa: BLE001
                scans = None
    report = remote.aggregate_reports(reports)
    if arch:
        report.arch = arch
    if first_scan is not None and not report.chat_template:
        from gmlx.load.gguf_meta import read_string

        report.chat_template = read_string(first_scan.kv, "tokenizer.chat_template")
    return report, len(urls), scans


def _repo_files(repo: str, revision: str, listing_cache: dict) -> dict | None:
    """``{path_in_repo: (bytes, sha256 or None)}`` for a repo at ``revision``
    (cached per repo+revision), or ``None`` when the listing failed."""
    key = (repo, revision)
    if key not in listing_cache:
        try:
            listing_cache[key] = {
                e[0]: (e[2], e[3] if len(e) > 3 else None)
                for e in remote.hf_list_dir(repo, "", revision, with_sha=True)
                if e[1] == "file"}
        except remote.RemoteError:
            listing_cache[key] = None
    return listing_cache[key]


def _repo_file_sizes(ref: remote.Ref, listing_cache: dict) -> dict | None:
    """``{path_in_repo: bytes}`` for an hf ref's repo (cached per repo+revision),
    or ``None`` when the listing failed / the ref is not hf."""
    if ref.kind != "hf":
        return None
    files = _repo_files(ref.repo, ref.revision, listing_cache)
    return None if files is None else {p: size for p, (size, _sha) in files.items()}


def _ref_size_bytes(ref: remote.Ref, report: remote.HeaderReport) -> int | None:
    """Total on-disk bytes a model ref stands for (every shard of a split
    file), or ``None`` when unknown. Local refs stat the files; remote refs
    take the total the header range-read already reported, so the size line
    costs no request of its own. Advisory, so unknown never fails anything."""
    if ref.kind != "local":
        return report.total_bytes
    try:
        return sum(os.path.getsize(p) for p in find_split_shards(ref.raw))
    except OSError:
        return None


def _stream_plan(scans: list | None, path: str | None = None) -> dict | None:
    """The streaming plan of a MoE file on this Mac as a JSON-ready dict
    with its report lines, or None (dense file, or unreadable scans). For
    a local ``path``, the live line counts the auto MTP drafter that
    ``gmlx run`` loads beside the experts."""
    if not scans:
        return None
    from gmlx.stream import plan as sp
    try:
        model = sp.model_plan(scans)
        if not model.streamable:
            return None
        box = sp.box_plan(model)
        out = sp.to_dict(model, box)
        lines = [sp.model_line(model), sp.group_line(model)]
        if box is not None:
            lines += sp.box_lines(model, box)
            drafter = 0
            if path:
                from gmlx.commands.cli import bare_run_drafter_bytes

                drafter = bare_run_drafter_bytes(path)
            live = sp.live_check(model, box, drafter)
            if live is not None:
                lines.append(sp.live_line(live, box, model))
                out["experts_in_memory_now"] = live.fits
                out["auto_mtp_off_now"] = live.mtp_off
                out["tables_from_file_now"] = bool(
                    live.table_bytes or (live.fits and box.deferred_bytes))
        else:
            lines.append("this Mac: working set not readable, no fit verdict")
    except Exception:                                      # noqa: BLE001
        return None
    out["lines"] = lines
    return out


def _image_role(report: remote.HeaderReport,
                scans: list | None) -> tuple[str | None, str | None]:
    """``("dit" | "vae", family)`` for an image GGUF, else ``(None,
    None)``. A text arch answers at once, without the image tables."""
    if report.gguf_type == "vae" or report.arch == "autoencoder":
        fam = scans[0].kv.get("gmlx.vae.family") if scans else None
        return "vae", (str(fam) if fam else None)
    from gmlx.load.config_synth import supported_arches
    if report.arch in supported_arches():
        return None, None
    from gmlx.image.catalog import image_arches
    from gmlx.image.registry import families
    if report.arch is not None and report.arch not in image_arches():
        return None, None
    if scans:
        from gmlx.image.fingerprint import (Refusal, strip_prefix,
                                            view_from_scans)
        view = view_from_scans(scans)
        for fam in families():
            try:
                hit = fam.fingerprint(strip_prefix(view, fam.strip_prefixes))
            except ValueError:
                continue
            if hit is None:
                continue
            # The first family whose tensors answer decides, as in
            # identify(): a refusal, or a label that family does not
            # carry, is a file gmlx image refuses.
            if isinstance(hit, Refusal) or (
                    report.arch is not None and report.arch not in
                    fam.arch_strings | fam.shared_arch_strings):
                return None, None
            return "dit", fam.name
    named = [f.name for f in families() if report.arch in f.arch_strings
             and report.arch is not None]
    return ("dit", named[0]) if named else (None, None)


def _image_refusal(report: remote.HeaderReport,
                   scans: list | None) -> str | None:
    """Why gmlx image refuses a file that _image_role names no family for,
    when the file is an image GGUF: its label is one image DiTs carry, or
    it has none and a family's tensors answer. None for any other file."""
    from gmlx.image.catalog import image_arches
    labeled = report.arch is not None and report.arch in image_arches()
    if not (labeled or report.arch is None):
        return None
    word = "an image GGUF gmlx does not load"
    if not scans:
        return word if labeled else None
    from gmlx.image.fingerprint import (ImageModelError, identify,
                                        strip_prefix, view_from_scans)
    from gmlx.image.registry import families
    try:
        view = view_from_scans(scans)
        if not labeled and all(
                f.fingerprint(strip_prefix(view, f.strip_prefixes)) is None
                for f in families()):
            return None
        identify(view)
    except (ImageModelError, ValueError) as e:
        return f"{word}: {e}"
    return word if labeled else None


def _image_companion_bytes(family: str | None,
                           ram: int | None) -> int | None:
    """Bytes of the encoder (with its vision tower) and VAE a pull of an
    image family takes on this Mac, for the combined figure."""
    from gmlx.image.catalog import RECIPES, companion_bytes
    for r in RECIPES.values():
        if r.family == family:
            return companion_bytes(r, ram)
    return None


def _verdict(ref: remote.Ref, report: remote.HeaderReport, *,
             hf_source: str | None = None, n_shards: int = 1,
             size_bytes: int | None = None, scans: list | None = None) -> dict:
    # An mmproj (vision/audio projector) carries general.architecture="clip".
    # It is not a standalone model, so the arch gate doesn't apply - but it's a
    # perfectly valid file for its purpose (pair it with the LLM GGUF).
    mmproj = report.arch == "clip"
    # A speech encoder that feeds a text model's embeddings pairs like one.
    from gmlx.load.arch_table import NATIVE_ASR_ENCODER_ARCHES
    mmproj = mmproj or report.arch in NATIVE_ASR_ENCODER_ARCHES
    # A LoRA adapter carries its base model's arch (general.type = "adapter"),
    # so like mmproj it's a valid companion file, never a standalone model.
    adapter = report.gguf_type == "adapter"
    controlvector = (report.arch == "controlvector"
                     or report.gguf_type == "controlvector")
    # A draft model (MTP / DSpark / assistant) is likewise a companion: it
    # rides a target model, so the standalone arch gate doesn't apply.
    from gmlx.load.discovery import is_drafter_arch
    drafter = not (mmproj or adapter or controlvector) and is_drafter_arch(report.arch)
    # A speech companion transcribes audio for a text model (Granite Switch).
    from gmlx.load.arch_table import ASR_ARCHES
    speech = report.arch in ASR_ARCHES
    # An image DiT or VAE loads through gmlx image, beside its companions,
    # so the chat arch gate does not apply; a DiT's fit counts its text
    # encoder and VAE too.
    image, image_family = ((None, None) if mmproj or adapter or controlvector or drafter or speech
                           else _image_role(report, scans))
    # A DiT this chip does not run is refused like an unloadable file; its
    # cast below then counts 0.
    chip_error = None
    if image == "dit" and image_family:
        from gmlx.image.dtypes import chip_refusal
        from gmlx.image.registry import get_family
        chip_error = chip_refusal(image_family, get_family(image_family).title)
    from gmlx.load.memfit import classify_fit, total_ram_bytes
    ram = total_ram_bytes()
    combined = None
    if image == "dit" and size_bytes:
        extra = _image_companion_bytes(image_family, ram)
        # The load gate counts the 16-bit tensors the DiT casts too.
        cast = 0
        if scans and image_family:
            from gmlx.image.fingerprint import view_from_scans

            from .image_preflight import cast_of
            cast = cast_of(view_from_scans(scans), image_family)
        combined = size_bytes + cast + extra if extra else None
    if mmproj or adapter or controlvector or drafter or speech or image:
        arch_ok, arch_err = False, None
    else:
        arch_ok, arch_err = _arch_status(report.arch, hf_source=hf_source)
        if not arch_ok:
            arch_err = _image_refusal(report, scans) or arch_err
    from gmlx.load.preflight import hadamard_fold_error
    fold_err = hadamard_fold_error(report.arch, report.hadamard)
    runs = report.loadable_codecs and arch_ok and fold_err is None
    stream = (_stream_plan(scans,
                           os.path.expanduser(ref.raw)
                           if ref.kind == "local" else None)
              if not (mmproj or adapter or controlvector or drafter or speech or image) else None)
    # A load that reads its tables from the file holds the rest.
    resident = None
    if size_bytes and stream and _tables_from_file(stream):
        resident = max(0, size_bytes - stream["box"]["deferred_bytes"])
    template_controls = None
    if not (mmproj or adapter or controlvector or drafter or speech or image):
        from gmlx.load.gguf_meta import read_string
        from gmlx.load.tokenizer import bundled_chat_template_for_arch
        from gmlx.tui.reasoning import describe_template_controls

        tmpl = bundled_chat_template_for_arch(report.arch)
        if not tmpl and scans:
            tmpl = read_string(scans[0].kv, "tokenizer.chat_template")
        if not tmpl:
            tmpl = report.chat_template
        template_controls = describe_template_controls(tmpl)
    return {
        "ref": ref.raw,
        "kind": ref.kind,
        "size_bytes": size_bytes,
        "ram_bytes": ram,
        # fits / tight / over vs this machine's RAM (None = size or RAM
        # unknown); companions (mmproj/adapter) ride a base model, so their
        # standalone fit is not judged.
        "fit": (classify_fit(combined or resident or size_bytes, ram)
                if size_bytes and not (mmproj or adapter or controlvector or drafter or speech
                                       or image == "vae")
                else None),
        # The bytes a load keeps in memory when it reads the tables from
        # the file, else None.
        "resident_bytes": resident,
        "arch": report.arch,
        "arch_supported": arch_ok,
        "arch_error": arch_err,
        "mmproj": mmproj,
        "adapter": adapter,
        "controlvector": controlvector,
        "drafter": drafter,
        "speech": speech,
        # "dit" or "vae" for an image GGUF, with its image family, and for
        # a DiT the bytes of the DiT, its text encoder and its VAE.
        "image": image,
        "image_family": image_family,
        "combined_bytes": combined,
        "chip_error": chip_error,
        "n_shards": n_shards,
        "n_tensors": report.n_tensors,
        "codecs": dict(sorted(report.histogram.items())),
        "unsupported_codecs": dict(sorted(report.unsupported.items())),
        "codecs_loadable": report.loadable_codecs,
        # prism.hadamard.version when the weights are stored rotated.
        "hadamard": report.hadamard,
        "hadamard_error": fold_err,
        # The streaming plan (every-token weights, experts, this Mac's
        # arena and verdict) for a MoE file; None for a dense one.
        "stream": stream,
        "template_controls": template_controls,
        "loadable": runs,
        # loadable = runs standalone; usable also admits a healthy companion
        # (mmproj / LoRA adapter / control vector).
        "usable": runs
                  or (bool(mmproj or adapter or controlvector or drafter or speech or image)
                      and report.loadable_codecs and chip_error is None),
    }


def _tables_from_file(stream: dict) -> bool:
    from gmlx.stream import plan as sp

    box = stream.get("box")
    return bool(box) and box.get("verdict") == sp.VERDICT_TABLES


def _fit_note(v: dict) -> str | None:
    """The fit sentence of a validate report: the image set for a DiT,
    the bytes kept in memory for a load that reads its tables from the
    file, else the file."""
    from gmlx.load.memfit import fit_sentence

    if v.get("combined_bytes"):
        return _image_fit_note(v)
    if v.get("fit") is None:
        return None
    resident = v.get("resident_bytes")
    note = fit_sentence(resident or v["size_bytes"], v.get("ram_bytes"))
    if note and resident:
        note = f"with its tables read from the file, {note}"
    return note


def _image_fit_note(v: dict) -> str | None:
    """The fit of an image DiT with its text encoder and VAE."""
    from gmlx.load.memfit import fit_label
    ram = v.get("ram_bytes")
    if not v.get("fit") or not ram:
        return None
    return (f"{_human_gb(v['combined_bytes'])} with its text encoder and "
            f"VAE, {fit_label(v['fit'])} on this Mac's {_human_gb(ram, 0)} RAM")


def _print_report(v: dict) -> None:
    print(f"GGUF validation: {v['ref']}")
    print(f"  source: {v['kind']}")
    arch = v["arch"] or "?"
    if v.get("mmproj"):
        print(f"  architecture: {arch}  [mmproj companion]")
    elif v.get("adapter"):
        print(f"  architecture: {arch}  [LoRA adapter]")
    elif v.get("controlvector"):
        print(f"  architecture: {arch}  [control vector]")
    elif v.get("drafter"):
        print(f"  architecture: {arch}  [draft-model companion]")
    elif v.get("speech"):
        print(f"  architecture: {arch}  [speech companion]")
    elif v.get("image"):
        what = "image DiT" if v["image"] == "dit" else "image VAE"
        fam = f", {v['image_family']}" if v.get("image_family") else ""
        print(f"  architecture: {arch}  [{what}{fam}]")
    elif v["arch_supported"]:
        print(f"  architecture: {arch}  [supported]")
    else:
        print(f"  architecture: {arch}  [unsupported]")
        if v["arch_error"]:
            print(f"    {v['arch_error']}")
    size = v.get("size_bytes")
    if size:
        sline = f"  size: {_human_gb(size)}"
        if v.get("n_shards", 1) > 1:
            sline += f"  ({v['n_shards']} shards)"
        note = _fit_note(v)
        if note:
            sline += f"  - {note}"
        print(sline)
    stream = v.get("stream")
    if stream and stream.get("lines"):
        lines = stream["lines"]
        print(f"  streaming: {lines[0]}")
        for line in lines[1:]:
            print(f"    {line}")
    tline = f"  tensors: {v['n_tensors']}"
    if v.get("n_shards", 1) > 1:
        tline += f"   (across {v['n_shards']} shards)"
    print(tline)
    print("  codecs:")
    for name, n in v["codecs"].items():
        mark = "   <- no kernel" if name in v["unsupported_codecs"] else ""
        print(f"    {name:<8} x{n}{mark}")
    if v.get("hadamard") is not None:
        print(f"  weights: Hadamard-folded (prism.hadamard v{v['hadamard']})")
        if v.get("hadamard_error"):
            print(f"    {v['hadamard_error']}")
    if v["loadable"]:
        print("  => loadable")
    elif v.get("mmproj") and v["codecs_loadable"]:
        print("  => mmproj companion: a vision/audio projector, not a standalone")
        print("     model - pair it with its LLM GGUF: --mmproj on run/chat/serve,")
        print("     or `mmproj:` per model in the server config. For an")
        print("     EmbeddingGemma 2 embedder: server.embeddings_mmproj.")
    elif v.get("adapter") and v["codecs_loadable"]:
        print("  => adapter companion: a LoRA adapter, not a standalone model -")
        print("     attach it to its base GGUF: --adapter on run/chat/serve, or")
        print("     `adapter:` per model in the server config.")
    elif v.get("controlvector") and v["codecs_loadable"]:
        print("  => control-vector companion: a residual steering vector, not a")
        print("     standalone model - attach it to its base GGUF: --control-vector")
        print("     on run/chat/serve, or `control_vectors:` per model in the")
        print("     server config.")
    elif v.get("image") == "dit" and v["codecs_loadable"] \
            and not v.get("chip_error"):
        print("  => image DiT: it runs with its text encoder and VAE. `gmlx pull`")
        print("     with the model name fetches all three, and `image_models:` in")
        print("     the server config serves them.")
    elif v.get("image") == "vae" and v["codecs_loadable"]:
        print("  => image VAE: `vae:` of an image_models entry, beside its DiT.")
    elif v.get("drafter") and v["codecs_loadable"]:
        print("  => draft-model companion: a speculative-decoding drafter, not a")
        print("     standalone model - keep it in its target's folder, where")
        print("     pull and sync-models pair it, or pass --draft-gguf.")
    else:
        reasons = []
        if not v["codecs_loadable"]:
            bad = ", ".join(f"{k}x{n}"
                            for k, n in v["unsupported_codecs"].items())
            reasons.append(f"unsupported codecs ({bad})")
        if not v["arch_supported"] and not (v.get("mmproj") or v.get("adapter")
                                            or v.get("controlvector")
                                            or v.get("drafter")
                                            or v.get("image")):
            reasons.append("architecture not supported")
        if v.get("hadamard_error"):
            reasons.append("Hadamard fold not supported for this file")
        if v.get("chip_error"):
            reasons.append(v["chip_error"])
        print(f"  => not loadable: {'; '.join(reasons)}")


def _print_repo_listing(e: remote.AmbiguousRepo) -> None:
    """The pick-one repo listing, with per-variant size and a fits-this-Mac
    column when both the sizes and the machine RAM are known."""
    from gmlx.serve.lifecycle import human_gb
    from gmlx.load.memfit import classify_fit, fit_label, total_ram_bytes

    ram = total_ram_bytes()
    shown = e.refs[:40]
    sizes = (e.sizes or [None] * len(e.refs))[:40]
    have_sizes = any(isinstance(s, int) and s > 0 for s in sizes)
    head = f"{e.where} has {len(e.refs)} GGUF models:"
    if have_sizes and ram:
        head += f"   (fit vs this Mac's {human_gb(ram, 0)} RAM)"
    print(head)
    wid = max(len(r) for r in shown)
    for r, s in zip(shown, sizes):
        if not have_sizes:
            print(f"  {r}")
            continue
        size = human_gb(s) if isinstance(s, int) and s > 0 else "?"
        fit = fit_label(classify_fit(s, ram)) if isinstance(s, int) else ""
        print(f"  {r:<{wid}}  {size:>8}  {fit}".rstrip())
    if len(e.refs) > 40:
        print(f"  ...and {len(e.refs) - 40} more")
    if have_sizes and ram and any(
            isinstance(s, int) and classify_fit(s, ram) == "over" for s in sizes):
        print("  A MoE model over RAM can stream its experts. Validate one "
              "ref for the streaming plan.")


def validate(
    ref: str | os.PathLike[str],
    *,
    arch: str | None = None,
    hf_source: str | None = None,
    max_mb: int | None = None,
) -> dict:
    """Validate a local GGUF, ``hf:`` ref, or HTTP(S) URL without loading weights.

    Returns the same dict that ``gmlx validate --json`` emits (including
    ``loadable``, ``usable``, ``arch``, and ``template_controls`` for text
    models). Raises ``gmlx.load.remote.RemoteError`` on fetch/parse errors, or
    ``gmlx.load.remote.AmbiguousRepo`` when an ``hf:`` repo holds multiple GGUFs.
    """
    resolved = _resolve_to_file(remote.parse_ref(os.fspath(ref)))
    report, n_shards, scans = _build_report(resolved, arch=arch, max_mb=max_mb)
    size_bytes = _ref_size_bytes(resolved, report)
    return _verdict(resolved, report, hf_source=hf_source, n_shards=n_shards,
                    size_bytes=size_bytes, scans=scans)


# validate
def cmd_validate(argv: list | None = None, prog: str = "gmlx validate") -> int:
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Check whether a GGUF will load locally, or by range-reading "
                    "the header of a remote file without a full download.")
    ap.add_argument("ref", help="Local path, hf:<org>/<repo>/<file.gguf>[@rev], "
                                "or an http(s):// URL.")
    ap.add_argument("--arch", default=None,
                    help="Override architecture detection (default: from GGUF metadata).")
    ap.add_argument("--hf-source", default=None,
                    help="Treat the architecture as loadable with this Hugging Face "
                         "config override, matching run --hf-source (default: none).")
    ap.add_argument("--max-mb", type=int, default=None,
                    help="Cap the remote header range-read in MB (default: 128).")
    ap.add_argument("--json", action="store_true",
                    help="Emit the verdict as JSON, including template_controls for "
                         "text models, instead of a human-readable report (default: off).")
    a = ap.parse_args(argv)

    try:
        v = validate(a.ref, arch=a.arch, hf_source=a.hf_source, max_mb=a.max_mb)
    except remote.AmbiguousRepo as e:
        # A repo with several models is a listing, not a failure: print the
        # ready-to-paste refs and succeed (the README promises exactly this).
        if a.json:
            print(json.dumps({"repo": e.where, "models": e.refs,
                              "sizes": e.sizes}, indent=2))
        else:
            _print_repo_listing(e)
        return 0
    except remote.RemoteError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if a.json:
        print(json.dumps(v, indent=2))
    else:
        _print_report(v)
    return 0 if v["usable"] else 1


# pull - validate the header, then download (not into the HF cache)
def _shard_names(filename: str) -> list[str]:
    """Expand a split-GGUF basename to every shard name; non-split -> ``[filename]``.
    ``preflight.shard_names`` with its malformed-name ValueError as a RemoteError."""
    try:
        return shard_names(filename)
    except ValueError as exc:
        raise remote.RemoteError(str(exc)) from None


def _group_shard_sets(paths: list[str]) -> dict[str, str]:
    """Map each GGUF model in ``paths`` to one representative shard - the
    lowest-index shard of a split set, or the file itself."""
    singles: dict[str, str] = {}
    split_min: dict[str, tuple[int, str]] = {}
    for p in paths:
        m = SPLIT_SHARD_RE.search(p)
        if not m:
            singles[p] = p
            continue
        idx, prefix = int(m.group(1)), p[:m.start()]
        cur = split_min.get(prefix)
        if cur is None or idx < cur[0]:
            split_min[prefix] = (idx, p)
    out = dict(singles)
    for prefix, (_idx, p) in split_min.items():
        out[prefix] = p
    return out


def _resolve_to_file(ref: remote.Ref) -> remote.Ref:
    """Turn an hf *directory* / repo ref into a concrete first-shard file ref by
    listing it: a sole GGUF model auto-resolves (noted on stderr); several models
    raise listing the pickable refs; none raises (naming any subfolders to drill
    into). File refs (and non-hf refs) pass through untouched."""
    if ref.kind != "hf" or not ref.is_dir:
        return ref
    try:
        entries = remote.hf_list_dir(ref.repo, ref.path_in_repo or "",
                                     ref.revision)
    except remote.RemoteError as e:
        # A file with another extension is not a folder, so its listing
        # fails. Name the real cause.
        name = (ref.path_in_repo or "").rsplit("/", 1)[-1]
        if "not found" in str(e) and "." in name.strip("."):
            raise remote.RemoteError(
                f"{name} is not a .gguf file: gmlx pull fetches .gguf files "
                f"and folders of them ({e})") from None
        raise
    where = f"{ref.repo}/{ref.path_in_repo}" if ref.path_in_repo else ref.repo
    ggufs = [p for p, typ, _ in entries if typ == "file" and p.endswith(".gguf")]
    if not ggufs:
        dirs = sorted(p for p, typ, _ in entries if typ == "directory")
        hint = ("\nsubfolders to try:\n"
                + "\n".join(f"  hf:{ref.repo}/{d}" for d in dirs[:40])) if dirs else ""
        raise remote.RemoteError(f"no .gguf files under {where}{hint}")
    groups = _group_shard_sets(ggufs)
    reps = sorted(groups.values())
    if len(reps) == 1:
        rep = reps[0]
        print(f"[resolved] {where} -> hf:{ref.repo}/{rep}", file=sys.stderr)
        return remote._make_hf_ref(ref.repo, rep, ref.revision,
                                   f"hf:{ref.repo}/{rep}")
    # Per-model total bytes (all shards of a set), from the listing already in
    # hand - so the pick-one listing can carry sizes and a fits-this-Mac
    # marker without another request. Unknown sizes stay None.
    file_sizes = {p: s for p, typ, s in entries if typ == "file"}
    totals: dict[str, int] = {}
    for p in ggufs:
        m = SPLIT_SHARD_RE.search(p)
        key = p[:m.start()] if m else p
        s = file_sizes.get(p)
        if isinstance(s, int) and s > 0 and totals.get(key, 0) is not None:
            totals[key] = totals.get(key, 0) + s
        else:
            totals[key] = None                  # any unknown shard -> unknown
    rep_sizes = {rep: totals.get(key)
                 for key, rep in groups.items()}
    listing = "\n".join(f"  hf:{ref.repo}/{r}" for r in reps[:40])
    more = "" if len(reps) <= 40 else f"\n  ...and {len(reps) - 40} more"
    raise remote.AmbiguousRepo(
        f"{where} has {len(reps)} GGUF models - pass one:\n{listing}{more}",
        where, [f"hf:{ref.repo}/{r}" for r in reps],
        sizes=[rep_sizes.get(r) for r in reps])


def _remote_shard_urls(ref: remote.Ref) -> list[str]:
    """Every shard's fetch URL for a remote ref (one entry for a non-split file).
    The given ref can point at any shard; the whole ``-of-000NN`` set is derived."""
    if ref.kind == "hf":
        names = _shard_names(ref.path_in_repo)
        if len(names) == 1:
            return [ref.url]
        return [remote.hf_resolve_url(ref.repo, n, ref.revision) for n in names]
    names = _shard_names(ref.filename)
    if len(names) == 1:
        return [ref.url]                     # keep the original URL (query intact)
    base = ref.url.rsplit("/", 1)[0]
    return [f"{base}/{n}" for n in names]


def _hf_download(repo: str, filename: str, revision: str, dest_dir: str) -> str:
    """Download one repo file into ``dest_dir`` via URL + ``.part``-file resume.
    Module-level seam: monkeypatched in tests."""
    url = remote.hf_resolve_url(repo, filename, revision)
    dest_path = os.path.join(dest_dir, filename)
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    return _url_download(url, dest_path)


# Pull streams tens of GB off a CDN that stalls, resets and rate-limits, so one
# bad read must not discard the whole transfer. Each retry resumes from the
# .part file, and the socket timeout doubles as the per-read stall budget.
_PULL_TIMEOUT_S = 60.0
_PULL_RETRIES = 10
_BACKOFF_CAP_S = 30.0
_RETRY_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
# Local filesystem failures never clear by waiting.
_FATAL_ERRNOS = frozenset({errno.ENOSPC, errno.EDQUOT, errno.EACCES,
                           errno.EPERM, errno.EROFS, errno.ENOENT,
                           errno.EISDIR, errno.EFBIG})


def _retryable(e: BaseException) -> bool:
    """True when a later attempt may get past ``e``."""
    if isinstance(e, urllib.error.HTTPError):    # before OSError: a subclass
        return e.code in _RETRY_STATUS
    if isinstance(e, remote.RemoteError):
        # A truncated body resumes; a stale/oversized .part needs the user.
        return "connection closed early" in str(e)
    if isinstance(e, http.client.HTTPException):
        return True
    if isinstance(e, OSError):                   # timeouts, resets, DNS
        return e.errno not in _FATAL_ERRNOS
    return False


def _retry_after_s(e: BaseException) -> float | None:
    """``Retry-After`` seconds from a 429/503, else None (a date form falls
    back to the backoff)."""
    headers = getattr(e, "headers", None)
    try:
        return max(0.0, float(str(headers["Retry-After"]).strip()))
    except (TypeError, ValueError, KeyError):
        return None


def _retry_delay(failures: int) -> float:
    return min(_BACKOFF_CAP_S, 2.0 ** failures)


def _pull_sleep(seconds: float) -> None:
    """Backoff sleep. Module-level seam: monkeypatched in tests."""
    time.sleep(seconds)


def _url_download(url: str, dest_path: str, *, retries: int | None = None,
                  timeout: float | None = None) -> str:
    """Stream a URL to ``dest_path``, retrying a stalled or dropped transfer.

    Every attempt resumes from the ``.part`` file, so a retry re-reads nothing
    already on disk. ``retries`` bounds *consecutive* failures: an attempt that
    moves bytes resets the count, so one download survives many separate stalls
    (and, against a server that drops after every chunk, still ends -- each
    attempt starts further into the file). A failure that waiting cannot fix
    (an unlisted 4xx, a full disk, a stale ``.part``) raises at once. A ``400``
    is the exception: a CDN that wants a bounded range answers that way, so the
    remote length is probed once and the transfer repeats with an end offset.
    ``GMLX_PULL_RETRIES`` and ``GMLX_PULL_TIMEOUT`` set the defaults; 0 retries
    restores single-shot behaviour. Module-level seam: monkeypatched in tests."""
    if retries is None:
        retries = max(0, env_int("GMLX_PULL_RETRIES", _PULL_RETRIES))
    if timeout is None:
        timeout = env_float("GMLX_PULL_TIMEOUT", _PULL_TIMEOUT_S)
    part = dest_path + ".part"
    fname = os.path.basename(dest_path)
    failures = 0
    size = None
    while True:
        before = os.path.getsize(part) if os.path.exists(part) else 0
        try:
            return _url_download_once(url, dest_path, timeout=timeout,
                                      remote_total=size)
        except Exception as e:
            after = os.path.getsize(part) if os.path.exists(part) else 0
            print(file=sys.stderr)           # close the unterminated progress line
            if (size is None and isinstance(e, urllib.error.HTTPError)
                    and e.code == 400):
                # HF's xet CDN refuses an open-ended range and an unranged GET
                # alike. Name the end offset and go again - once, and off the
                # failure budget, since nothing was wrong with the transfer.
                size = _remote_total(url, timeout=timeout)
                if size is not None:
                    continue
            failures = 0 if after > before else failures + 1
            if retries <= 0 or failures > retries or not _retryable(e):
                raise
            delay = _retry_after_s(e)
            if delay is None:
                delay = _retry_delay(max(0, failures - 1))
            # failures == 0 means the attempt still moved bytes, so the budget
            # reset and quoting it would read as "retry 0 of 10".
            budget = "resuming" if not failures else f"retry {failures}/{retries}"
            print(f"  {fname}: {e} - {budget} in {delay:.0f}s", file=sys.stderr)
            _pull_sleep(delay)


def _remote_total(url: str, *, timeout: float) -> int | None:
    """The remote file's length from a one-byte range probe, or ``None`` when the
    server will not say. Transfers ask for a bounded range, so the end offset has
    to be known before one starts. Module-level seam: monkeypatched in tests."""
    req = urllib.request.Request(
        url, headers={"Range": "bytes=0-0", **remote._auth_headers(url)})
    try:
        with remote.http_open(req, timeout=timeout) as resp:
            return remote._response_total_bytes(resp)
    except (urllib.error.URLError, OSError, ValueError):
        return None


# HF's xet CDN refuses a range that spans a whole very large file: on a 340 GiB
# GGUF, 128 GiB was served and 256 GiB answered 400, which takes an unranged GET
# and an open-ended ``bytes=N-`` with it. A transfer that knows the length walks
# the file in windows well under that.
_RANGE_WINDOW = 8 << 30


def _url_download_once(url: str, dest_path: str, *, timeout: float,
                       remote_total: int | None = None) -> str:
    """One transfer attempt for :func:`_url_download`.

    Downloads to a sibling ``.part`` file, continuing from the bytes already
    there. With ``remote_total`` known the file is walked in ``_RANGE_WINDOW``
    ranges (see that constant); without it a single request asks for the rest,
    and a ``200`` answer means the server ignored the Range, so we restart from
    byte 0. The ``.part`` is renamed into place only on completion -- a failure
    leaves it behind so the next attempt resumes rather than restarts. A
    finished ``dest_path`` short-circuits (idempotent re-pull)."""
    if os.path.exists(dest_path):
        return dest_path
    part = dest_path + ".part"
    fname = os.path.basename(dest_path)
    t0 = time.monotonic()
    moved = 0
    last_print = 0.0
    clear = "\x1b[K" if sys.stderr.isatty() else ""
    announced = False
    total = remote_total

    def show(written: int, total: int | None, done: bool) -> None:
        remaining = (total - written) if total else None
        stats = _transfer_stats(t0, moved, None if done else remaining)
        if total:
            pct = written * 100 // total
            line = (f"  {fname}: {_human_gb(written, 2)} / "
                    f"{_human_gb(total, 2)} ({pct}%) {stats}")
        else:
            line = f"  {fname}: {_human_gb(written, 2)} {stats}"
        print("\r" + line.rstrip() + clear, end="", file=sys.stderr, flush=True)

    while True:
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if remote_total is not None:
            if have == remote_total:
                break
            if have > remote_total:
                raise remote.RemoteError(
                    f"stale partial download: {part} has {have} bytes but the "
                    f"remote file is {remote_total} - delete the .part and "
                    f"re-pull")
        headers = dict(remote._auth_headers(url))
        window = None
        if remote_total is not None:
            window = min(_RANGE_WINDOW, remote_total - have)
            headers["Range"] = f"bytes={have}-{have + window - 1}"
        elif have:
            headers["Range"] = f"bytes={have}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            resp = remote.http_open(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code == 416 and have > 0:
                # 416 = our .part already covers the remote range. Only an exact
                # size match proves completion; a stale .part larger than the
                # remote file must not be promoted to a corrupt final download.
                cr = ((e.headers.get("Content-Range") or "").strip()
                      if e.headers else "")
                m = re.match(r"bytes \*/(\d+)$", cr)
                if m and int(m.group(1)) == have:
                    os.replace(part, dest_path)
                    return dest_path
                if m:
                    raise remote.RemoteError(
                        f"stale partial download: {part} has {have} bytes but "
                        f"the remote file is {m.group(1)} - delete the .part "
                        f"and re-pull") from e
                raise remote.RemoteError(
                    f"range not satisfiable and no Content-Range to confirm "
                    f"{part} ({have} bytes) is complete - delete the .part and "
                    f"re-pull") from e
            raise
        with resp:
            status = getattr(resp, "status", 200)
            ignored = status != 206
            resumed = have > 0 and not ignored
            total = remote_total or _download_total(resp, have, resumed)
            if resumed and not announced:
                announced = True
                print(f"  resuming {fname} from {_human_gb(have, 2)}"
                      + (f" / {_human_gb(total, 2)}" if total else ""),
                      file=sys.stderr)
            with open(part, "ab" if resumed else "wb") as f:
                written = have if resumed else 0
                got = 0
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    written += len(chunk)
                    got += len(chunk)
                    moved += len(chunk)
                    now = time.monotonic()
                    if now - last_print >= 2.0:
                        last_print = now
                        show(written, total, False)
        # A clean early close reads as EOF (read() returns b"" instead of
        # raising), so an unchecked rename would publish a truncated file that
        # the completed-download short-circuit then makes permanent.
        short = (got != window if window is not None and not ignored
                 else bool(total) and written != total)
        if short:
            if total or written:
                show(written, total, True)
                print(file=sys.stderr)
            raise remote.RemoteError(
                f"connection closed early: got {written} of {total} bytes for "
                f"{fname} - re-run to resume from the .part")
        if ignored or remote_total is None:
            break
    if moved:
        show(os.path.getsize(part), total, True)
        print(file=sys.stderr)
    os.replace(part, dest_path)
    return dest_path


def _fmt_duration(s: float) -> str:
    s = int(s)
    if s < 3600:
        return f"{s // 60}:{s % 60:02d}"
    return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def _transfer_stats(t0: float, session_bytes: int,
                    remaining: int | None) -> str:
    elapsed = time.monotonic() - t0
    if elapsed < 0.5:
        return ""
    rate = session_bytes / elapsed
    if rate < 1:
        return f"[{_fmt_duration(elapsed)}]"
    rate_s = (f"{rate / 1e6:.1f} MB/s" if rate < 1e9
              else f"{rate / 1e9:.2f} GB/s")
    if remaining is not None and remaining > 0:
        eta = remaining / rate
        return f"[{_fmt_duration(elapsed)}<{_fmt_duration(eta)}, {rate_s}]"
    return f"[{_fmt_duration(elapsed)}, {rate_s}]"


def _download_total(resp, have: int, resumed: bool) -> int | None:
    """Extract the total file size from the response headers."""
    cr = getattr(resp, "getheader", lambda _: None)("Content-Range")
    if cr:
        try:
            return int(cr.rsplit("/", 1)[-1])
        except (ValueError, IndexError):
            pass
    cl = getattr(resp, "getheader", lambda _: None)("Content-Length")
    if cl:
        try:
            return int(cl) + (have if resumed else 0)
        except ValueError:
            pass
    return None


def _model_dir_dest(config_path: str | None = None) -> str:
    """Resolve the default download dir from a server config's first ``model_dirs``
    root (where ``pull`` lands files unless ``--to`` is given). Searches the standard
    config locations unless ``config_path`` is given. Raises :class:`remote.RemoteError`
    with an actionable message when there's no config or no ``model_dirs``."""
    import gmlx.config as cfgmod

    if config_path:
        config_path = os.path.expanduser(config_path)
        if not os.path.exists(config_path):
            raise remote.RemoteError(f"--config not found: {config_path}")
        path = config_path
    else:
        path = next((str(c) for c in cfgmod.default_config_paths()
                     if os.path.exists(c)), None)
        if path is None:
            raise remote.RemoteError(
                "pull needs a server config to find your model dir, but none was "
                "found in the default locations; run `gmlx init --models-dir "
                "DIR` first, pass --config FILE, or use --to DIR.")
    try:
        cfg = cfgmod.load_config(path)
    except cfgmod.ConfigError as e:
        raise remote.RemoteError(f"could not load config {path}: {e}")
    if not cfg.model_dirs:
        raise remote.RemoteError(
            f"config {path} defines no server.model_dirs; pass --to DIR.")
    return os.path.expanduser(os.path.expandvars(cfg.model_dirs[0]))


# Files a pull downloaded again because the copy on disk was out of date.
_replaced: set = set()


def _sha256(path: str) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def _out_of_date(path: str, size: int | None, sha: str | None, verify: bool) -> str | None:
    """Why the file at ``path`` is not the repo's current file, or None."""
    if size is not None and os.path.getsize(path) != size:
        return "the copy on disk differs from Hugging Face"
    if verify and sha:
        print(f"  {os.path.basename(path)}: checking sha256", file=sys.stderr)
        if _sha256(path) != sha:
            return "the sha256 on disk differs from Hugging Face"
    return None


def _restore_old(path: str) -> None:
    """Put back the copy an update set aside as ``path.old`` when the
    update ended before its new copy landed, as a hard kill leaves it."""
    old = path + ".old"
    if not os.path.exists(path) and os.path.isfile(old):
        print(f"  {os.path.basename(path)}: restoring the copy an interrupted "
              "update set aside", file=sys.stderr)
        os.replace(old, path)


def _fetch_hf_file(repo: str, name: str, revision: str, dest_dir: str,
                   size: int | None, sha: str | None, verify: bool) -> str:
    """Download one repo file unless the copy on disk is current. An out of
    date copy stays in place until the new one is complete, so a failed
    download leaves the model that worked. A partial download of another
    version of the file is discarded instead of resumed."""
    dest = os.path.join(dest_dir, name)
    _restore_old(dest)
    old = None
    if os.path.isfile(dest):
        why = _out_of_date(dest, size, sha, verify)
        if why is None:
            if os.path.isfile(dest + ".old"):
                # An update ended after its new copy landed.
                print(f"  {name}: removing the old copy an interrupted update "
                      "left beside the current one", file=sys.stderr)
                os.remove(dest + ".old")
            return _hf_download(repo, name, revision, dest_dir)    # returns the file in place
        print(f"  {name}: {why}, downloading the current file", file=sys.stderr)
        old = dest + ".old"
        os.replace(dest, old)
    part, mark = dest + ".part", dest + ".part.sha256"
    if sha:
        try:
            with open(mark) as f:
                marked = f.read().strip()
        except OSError:
            marked = None
        if marked not in (None, sha) and os.path.exists(part):
            os.remove(part)
        os.makedirs(os.path.dirname(mark), exist_ok=True)
        with open(mark, "w") as f:
            f.write(sha)
    try:
        got = _hf_download(repo, name, revision, dest_dir)
        if verify and sha and _sha256(got) != sha:
            os.remove(got)
            raise remote.RemoteError(f"{name} does not match its sha256 on Hugging Face "
                                     "after the download; pull again")
    except BaseException:
        if old is not None and not os.path.exists(dest):
            os.replace(old, dest)
        raise
    if os.path.exists(mark):
        os.remove(mark)
    if old is not None:
        os.remove(old)
        _replaced.add(got)
    return got


def _download_ref(ref: remote.Ref, dest_dir: str, *, files: dict | None = None,
                  verify: bool = False) -> list[str]:
    """Download every shard of ``ref`` into ``dest_dir``. ``files`` is the
    repo listing, ``{path: (bytes, sha256)}``: a copy on disk whose size
    differs is downloaded again, and ``verify`` also checks each file's
    sha256. Without a listing a file on disk is kept."""
    os.makedirs(dest_dir, exist_ok=True)
    out: list[str] = []
    if ref.kind == "hf":
        for name in _shard_names(ref.path_in_repo):
            size, sha = (files or {}).get(name, (None, None))
            out.append(_fetch_hf_file(ref.repo, name, ref.revision, dest_dir,
                                      size, sha, verify))
    elif ref.kind == "url":
        names = _shard_names(ref.filename)
        if len(names) == 1:                  # keep the original URL (query intact)
            out.append(_url_download(ref.url,
                                     os.path.join(dest_dir, ref.filename)))
        else:
            base = ref.url.rsplit("/", 1)[0]
            for name in names:
                out.append(_url_download(f"{base}/{name}",
                                         os.path.join(dest_dir, name)))
    else:
        raise remote.RemoteError(
            "pull needs an hf: ref or an http(s):// URL "
            "(a local path is already on disk)")
    return out


def _expand_refs(raw_refs: list[str]) -> list[remote.Ref]:
    """Expand a pull's positional refs into concrete :class:`remote.Ref` targets.

    The first scheme ref (``hf:`` / ``http(s)://``) or existing local path is parsed
    normally; any following **bare filename** (no scheme, not a local path) is taken
    as a sibling in the most recent hf repo - so a model and its mmproj (or a second
    quant) download in one go::

        gmlx pull hf:org/repo/model-Q4_K_M.gguf mmproj-F16.gguf model-Q6_K.gguf
        gmlx pull hf:org/repo/ model-Q4_K_M.gguf mmproj-F16.gguf

    A bare name inherits the anchor's revision and subfolder. When bare names are
    attached to a directory/repo ref, that ref is dropped (it served only as the
    anchor - its files are named explicitly). A bare name with no preceding hf
    anchor is an error."""
    out: list[remote.Ref] = []
    anchor = None                        # (repo, revision, subdir, dir_ref_index|None)
    anchored_dirs: set[int] = set()
    for raw in raw_refs:
        # A plain filename (no scheme, no path separator, not on disk) is a sibling
        # in the most recent hf repo; everything else parses as a normal ref.
        bare = ("/" not in raw and not raw.startswith(("~", "hf:", "http://",
                "https://")) and not os.path.exists(os.path.expanduser(raw)))
        if not bare and "/" not in raw \
                and not raw.startswith(("~", "hf:", "http://", "https://")):
            # A would-be sibling name that happens to match a file in CWD: it
            # parses as a local ref, and pull skips it (already on disk). Say
            # so - silence here flips behavior with the working directory.
            # (No anchor - e.g. after an http(s) ref - still deserves the note.)
            hint = (f"; write hf:{anchor[0]}/{raw} to fetch the repo sibling "
                    "instead" if anchor is not None else "")
            print(f"note: {raw!r} matches a local file - skipping it{hint}",
                  file=sys.stderr)
        if bare:
            if anchor is None:
                raise remote.RemoteError(
                    f"{raw!r} is not a model ref - use "
                    "hf:<org>/<repo>/<file.gguf> or an http(s):// URL (bare "
                    "filenames only name siblings after an hf: ref)")
            repo, rev, subdir, dir_idx = anchor
            path = f"{subdir}/{raw}" if subdir else raw
            out.append(remote._make_hf_ref(repo, path, rev, f"hf:{repo}/{path}"))
            if dir_idx is not None:
                anchored_dirs.add(dir_idx)
            continue
        ref = remote.parse_ref(raw)
        out.append(ref)
        if ref.kind == "hf":
            pir = ref.path_in_repo or ""
            if ref.is_dir:
                anchor = (ref.repo, ref.revision, pir.rstrip("/"), len(out) - 1)
            else:
                parent = pir.rsplit("/", 1)[0] if "/" in pir else ""
                anchor = (ref.repo, ref.revision, parent, None)
        else:
            anchor = None
    return [r for i, r in enumerate(out) if i not in anchored_dirs]


def _repo_subdir(ref: remote.Ref) -> str | None:
    """``<org>__<repo>`` for an hf ref (a filesystem-safe repo name), else ``None``."""
    if ref.kind == "hf" and ref.repo:
        return ref.repo.replace("/", "__")
    return None


def _dest_for_ref(ref: remote.Ref, base_dir: str, nest: bool) -> str:
    """The directory ``ref`` downloads into. With ``nest`` (the model-dir default),
    an hf file lands under ``<base_dir>/<org>__<repo>/`` so siblings group and
    discovery's recursive scan finds them; ``--to`` (``nest=False``) writes straight
    into ``base_dir``."""
    sub = _repo_subdir(ref) if nest else None
    return os.path.join(base_dir, sub) if sub else base_dir


def _disk_free(path: str) -> int:
    """Free bytes on the volume holding ``path`` (nearest existing ancestor).
    Module-level seam: monkeypatched in tests."""
    p = os.path.abspath(os.path.expanduser(path))
    while not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    return shutil.disk_usage(p).free


def _planned_download_bytes(ref: remote.Ref, dest_dir: str,
                            listing_cache: dict) -> tuple:
    """``(need, old)``: the bytes still needed to land ``ref`` (all shards)
    in ``dest_dir``, ``None`` when unknown (non-hf ref, listing failed, or a
    shard is missing from the listing), and the bytes of the out of date
    copies an update keeps on disk until its new copies are complete. A
    current file needs nothing, and a ``.part`` resume file is subtracted,
    so a re-pull or resume needs only the remainder; an out of date copy
    needs the whole new file beside it."""
    sizes = _repo_file_sizes(ref, listing_cache)
    if sizes is None:
        return None, 0
    total = old = 0
    for name in _shard_names(ref.path_in_repo):
        size = sizes.get(name)
        if not isinstance(size, int) or size <= 0:
            return None, 0
        dest = os.path.join(dest_dir, name)
        if os.path.exists(dest):
            have = os.path.getsize(dest)
            if have == size:
                continue
            old += have
        if os.path.exists(dest + ".part"):
            size -= os.path.getsize(dest + ".part")
        total += max(0, size)
    return total, old


def _rm_hint(name: str | None, paths: list, config_path: str | None) -> str:
    """How to delete the old copy of a model before its update: ``gmlx rm``
    with ``name``, else with the config id or the discovered id of one of
    ``paths``, else the files to delete."""
    if name is None and config_path:
        import gmlx.config as cfgmod

        want = {os.path.abspath(p) for p in paths}
        try:
            cfg = cfgmod.load_config(config_path)
        except cfgmod.ConfigError:
            cfg = None
        if cfg is not None:
            import gmlx.load.discovery as discovery

            entries = list(cfg.models.items())
            for mid, mc in entries:
                rp = _try_resolve(mc.path, cfg.model_dirs, cwd=False)
                if rp and os.path.abspath(rp) in want:
                    name = mid
                    break
            else:
                for d in discovery.discovered_models(cfg):
                    rp = _try_resolve(d.path, cfg.model_dirs, cwd=False)
                    if rp and os.path.abspath(rp) in want:
                        name = d.id
                        break
    if name is not None:
        return f"to delete the old model first, run `gmlx rm {name}`, then pull again"
    return (f"to delete the old copy first, delete {' '.join(paths)}, then "
            "pull again")


def _update_refusal(what: str, need: int, free: int, where: str, hint: str) -> str:
    """The refusal of an update whose new copy does not fit beside the old
    one, before any byte is fetched."""
    return (f"error: not enough disk space to update {what}: the new copy needs "
            f"{_human_gb(need)} beside the old one until it is complete, and "
            f"{_human_gb(free)} is free at {where}, {_human_gb(need - free)} "
            f"short; nothing was downloaded or deleted. {hint[0].upper()}"
            f"{hint[1:]} (or pass --to DIR on another volume, or --force)")


_PULL_DESCRIPTION = """\
Download a model. With no REF, pick one of the recommended models for this
Mac. With a model name, pull it at the quality tier for this Mac's memory,
with image input and faster replies where they fit, and register the name
so `gmlx chat <name>` runs it:

  gmlx pull                                  pick a recommended model for this Mac
  gmlx pull qwen3.8-27b                      pull one by name
  gmlx pull qwen3.8-27b --quant balanced --no-vision --no-drafter
  gmlx pull --list                           the recommendations as text
  gmlx chat qwen3.8-27b

Each quality tier shows how much context it leaves room for. Context is how
much text the model can keep in view. 1K tokens is roughly 750 words.

An hf: ref or a URL pulls any GGUF: its header is checked, then it downloads
(all shards) to your model dir - not the HF cache. By default it lands in the
server config's first model_dirs root, under <dir>/<org>__<repo>/. Pass
several files to fetch them together (extra bare names resolve in the first
ref's repo - e.g. an mmproj or a second quant). Files landing under a
model_dirs root are registered in the config and served immediately. Refuses
an unloadable GGUF unless --force.

An image model name (z-image-turbo, qwen-image, qwen-image-turbo,
krea-2-turbo, flux-2-klein, flux-2-klein-base, flux-2-klein-9b,
flux-2-klein-base-9b, flux-2-klein-9b-kv, flux-3-klein, flux-3-klein-base,
moss-image, moss-image-base, minimax-h3-image) pulls the DiT, its text
encoder and its VAE, uses the parts your model folders already hold, and
adds the model under image_models: in the config.
It prints the model's license before it downloads. The license of
flux-2-klein-9b, flux-2-klein-base-9b and flux-2-klein-9b-kv allows
non-commercial use only.
"""

_PULL_EXAMPLES = """\
examples:

  a recommended model, by name (gmlx pull --list shows them)
    gmlx pull qwen3.8-27b
    gmlx pull qwen3.8-27b --quant high --no-drafter
    gmlx pull qwen3.8-27b --list

  one file - every shard of a split set comes with it
    gmlx pull hf:unsloth/DeepSeek-V4-Flash-0731-GGUF/UD-IQ3_XXS/DeepSeek-V4-Flash-0731-UD-IQ3_XXS-00001-of-00006.gguf

  a quant folder - the sole model in it resolves, all shards download
    gmlx pull hf:unsloth/DeepSeek-V4-Flash-0731-GGUF/UD-IQ3_XXS

  the same folder as a pasted web link (/tree/ and /blob/ links work)
    gmlx pull https://huggingface.co/unsloth/DeepSeek-V4-Flash-0731-GGUF/tree/main/UD-IQ3_XXS

  a bare repo - one model downloads, several print a pick-one listing
    gmlx pull hf:unsloth/gemma-4-27b-it-GGUF

  a model plus siblings from the same repo (mmproj, a second quant)
    gmlx pull hf:unsloth/gemma-4-27b-it-GGUF/gemma-4-27b-it-Q4_K_M.gguf mmproj-F16.gguf

  pin a revision, or download somewhere other than the model dir
    gmlx pull hf:unsloth/gemma-4-27b-it-GGUF/UD-Q4_K_XL@a1b2c3d
    gmlx pull hf:unsloth/gemma-4-27b-it-GGUF/UD-Q4_K_XL --to /Volumes/ext/models

  a direct URL (non-HF hosts too) - shard sets expand the same way
    gmlx pull https://example.com/models/model-00001-of-00003.gguf

  an image model with its text encoder and VAE, at the quants for this Mac
    gmlx pull z-image-turbo
    gmlx pull qwen-image --quant Q8_0 --encoder-quant Q8_0
"""

# What a ref names, decided before dispatch and in this order.
_LOCAL, _IMAGE, _CATALOG, _REMOTE, _UNKNOWN = "local", "image", "catalog", "remote", "unknown"

# Under the Quality list, indented two: it has to fit an 80-column terminal.
CONTEXT_LINE = "Context is the text the model keeps in view. 1K tokens is about 750 words."
_SLOW_LINE = ("Larger than this Mac's memory. gmlx reads part of the model from "
              "the SSD for every token, so replies are much slower than for a "
              "model that fits.")
_PAGE_CACHE_LINE = ("This Mac has little memory left to cache it, so replies are "
                    "slower still.")
_MAY_NOT_LOAD = "Larger than this Mac's memory. It may not load."
_EMPTY_LINE = ("No catalog model fits this Mac. gmlx pull hf:<org>/<repo>/<file> "
               "pulls any GGUF by name.")
_SWAP_ROOM = 10 << 30


def _classify_ref(raw: str) -> str:
    """What ``raw`` names: a file on disk, an image model, a recommended
    model, an hf: ref or URL, or none of these."""
    if os.path.exists(os.path.expanduser(raw)):
        return _LOCAL
    from gmlx.image import catalog as image_catalog
    if image_catalog.recipe(raw) is not None:
        return _IMAGE
    from gmlx.load import catalog
    if catalog.model(raw) is not None:
        return _CATALOG
    if raw.startswith(("hf:", "http://", "https://", "~")) or "/" in raw:
        return _REMOTE
    return _UNKNOWN


def _check_pull_flags(a, kind: str) -> str | None:
    """The error for a flag that does not go with this form of pull, or
    None. ``kind`` is picker (no refs), listing (no refs with --list or
    --json), catalog, catalog-list, image or remote."""
    from gmlx.image import catalog as image_catalog

    def shown(attr, flag):
        return f"--no-{flag[2:]}" if getattr(a, attr) is False else flag

    image_only = [f for attr, f in (("encoder_quant", "--encoder-quant"),
                                    ("only", "--only"), ("keep_source", "--keep-source"))
                  if getattr(a, attr)]
    catalog_only = [shown(attr, f) for attr, f in (("vision", "--vision"),
                                                   ("drafter", "--drafter"))
                    if getattr(a, attr) is not None]
    remote_only = [f for attr, f in (("hf_source", "--hf-source"), ("max_mb", "--max-mb"))
                   if getattr(a, attr) is not None]
    downloads = [f for attr, f in (("to", "--to"), ("force", "--force"),
                                   ("no_register", "--no-register"), ("verify", "--verify"))
                 if getattr(a, attr, False)]
    quant = ["--quant"] if a.quant else []

    def join(flags):
        return ", ".join(flags)

    def verb(flags):
        return "goes" if len(flags) == 1 else "go"

    if image_only and kind != "image":
        return (f"{join(image_only)} {verb(image_only)} with an image model name "
                f"({', '.join(image_catalog.RECIPES)})")
    if a.verbose and not a.list:
        return "--verbose goes with --list"
    if kind in ("picker", "listing"):
        bad = quant + catalog_only
        if bad:
            return f"{join(bad)} {verb(bad)} with a model name; gmlx pull --list shows the names"
        if remote_only:
            return f"{join(remote_only)} {verb(remote_only)} with an hf: ref or a URL"
        if kind == "listing" and downloads:
            return f"--list downloads nothing, so {join(downloads)} {'does' if len(downloads) == 1 else 'do'} not go with it"
        return None
    if kind == "catalog-list":
        bad = quant + catalog_only + downloads
        if bad:
            return (f"--list prints the quality tiers and downloads nothing, so "
                    f"{join(bad)} {'does' if len(bad) == 1 else 'do'} not go with it")
        return None
    if kind == "image":
        if catalog_only:
            return f"{join(catalog_only)} {verb(catalog_only)} with a model name, not an image model name"
        if getattr(a, "verify", False) and not a.list:
            return "--verify goes with a model name or an hf: ref, not an image model name"
        if a.list:
            bad = quant + image_only + downloads
            if bad:
                return (f"--list prints the quants and downloads nothing, so "
                        f"{join(bad)} {'does' if len(bad) == 1 else 'do'} not go with it")
        return None
    if kind == "remote":
        if a.list:
            return "--list goes alone or with a model name, not an hf: ref"
        if quant:
            return "--quant goes with a model name or an image model name, not an hf: ref"
        if catalog_only:
            return f"{join(catalog_only)} {verb(catalog_only)} with a model name, not an hf: ref"
    return None


def _unknown_ref_error(raw: str) -> str:
    from gmlx.load import catalog
    lines = [f"error: {raw!r} is not a model name, an image model name, an hf: ref "
             "or a URL; gmlx pull --list shows the names"]
    near = catalog.closest_name(raw)
    if near:
        lines.append(f"Did you mean {near}?")
    return "\n".join(lines)


def _want_interactive() -> bool:
    """Whether pull may ask or draw: stdin and stdout are terminals."""
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except Exception:  # noqa: BLE001 - a closed stream is not a terminal
        return False


def _pick(*args, **kwargs):
    """The picker widget; a seam for tests."""
    from gmlx.tui.pick import pick
    return pick(*args, **kwargs)


def _on_startup_volume(path: str) -> bool:
    """Whether ``path``, or its nearest existing ancestor, is on the volume
    macOS swaps to."""
    p = os.path.abspath(os.path.expanduser(path))
    while not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    try:
        return os.stat(p).st_dev == os.stat("/System/Volumes/Data").st_dev
    except OSError:
        return False


def _existing_config(a) -> str | None:
    """The config a pull registers into: ``--config`` when that file
    exists, else the first default config that does; None when neither."""
    import gmlx.config as cfgmod

    if a.config:
        p = os.path.expanduser(a.config)
        return p if os.path.exists(p) else None
    return next((str(c) for c in cfgmod.default_config_paths()
                 if os.path.exists(c)), None)


def _refusal(v: dict, force: bool) -> str | None:
    """The lines that refuse a header verdict, or None when the download
    proceeds: a usable file, or --force."""
    if v["usable"] or force:
        return None
    reasons = []
    if not v["codecs_loadable"] and v["unsupported_codecs"]:
        reasons.append(
            "no kernel for codec(s): " + ", ".join(v["unsupported_codecs"]))
    if not v["arch_supported"] and not (v.get("mmproj") or v.get("adapter")
                                        or v.get("controlvector")
                                        or v.get("drafter") or v.get("image")):
        reasons.append(f"unsupported arch: {v['arch'] or '?'}")
    if v.get("chip_error") and not reasons:
        return f"\nerror: {v['chip_error']}. Pass --force to download it anyway"
    if v.get("chip_error"):
        reasons.append(v["chip_error"])
    why = f" - {'; '.join(reasons)}" if reasons else ""
    return (f"\nrefusing to download an unloadable GGUF{why}. Pass --force to "
            "override, or pick a different quant.")


def _pull_refs(refs: list, a, base_dir: str, nest: bool, *, prechecked=None,
               report: bool = True, disk_checked: bool = False,
               listing_cache: dict | None = None) -> tuple:
    """Check each ref's header, then download it into its folder under
    ``base_dir``. ``prechecked`` maps a ref's text to the ``(ref, report,
    n_shards, scans)`` an earlier header read gave, which skips the read
    and the report print; ``report=False`` prints no report (a refusal
    still prints its verdict); ``disk_checked`` skips the per-file disk
    check. Returns ``(all_ok, downloaded paths)``."""
    all_ok = True
    downloaded: list[str] = []
    listing_cache = {} if listing_cache is None else listing_cache
    prechecked = prechecked or {}
    _replaced.clear()
    for raw_ref in refs:
        fresh = raw_ref.raw not in prechecked
        try:
            if fresh:
                ref = _resolve_to_file(raw_ref)
                hdr, n_shards, scans = _build_report(ref, max_mb=a.max_mb)
            else:
                ref, hdr, n_shards, scans = prechecked[raw_ref.raw]
        except remote.RemoteError as e:
            print(f"error: {e}", file=sys.stderr)
            all_ok = False
            continue
        v = _verdict(ref, hdr, hf_source=a.hf_source, n_shards=n_shards,
                     size_bytes=_ref_size_bytes(ref, hdr), scans=scans)
        shown = fresh and (a.json or report)
        if shown and a.json:
            print(json.dumps(v, indent=2))
        elif shown:
            _print_report(v)
            if v.get("fit") in ("tight", "over"):
                # Advisory only - the file may be destined for another machine
                # or a streaming setup, so the pull itself proceeds.
                note = _fit_note(v)
                if note:
                    print(f"note: {note}", file=sys.stderr)
        refusal = _refusal(v, a.force)
        if refusal is not None:
            if not shown:
                _print_report(v)
            print(refusal, file=sys.stderr)
            all_ok = False
            continue
        dest_dir = _dest_for_ref(ref, base_dir, nest)
        if ref.kind == "hf":
            for name in _shard_names(ref.path_in_repo):
                _restore_old(os.path.join(dest_dir, name))
        if not disk_checked and not a.force:
            need, old = _planned_download_bytes(ref, dest_dir, listing_cache)
            if need:
                free = _disk_free(dest_dir)
                if free < need and old:
                    paths = [os.path.join(dest_dir, n)
                             for n in _shard_names(ref.path_in_repo)]
                    print(_update_refusal(
                        ref.filename, need, free, dest_dir,
                        _rm_hint(None, paths, _existing_config(a))),
                        file=sys.stderr)
                    all_ok = False
                    continue
                if free < need:
                    print(f"error: not enough disk space for {ref.filename}: need "
                          f"{_human_gb(need)}, {_human_gb(free)} free at {dest_dir} "
                          "(free space, pass --to DIR on another volume, or --force)",
                          file=sys.stderr)
                    all_ok = False
                    continue
        try:
            files = (_repo_files(ref.repo, ref.revision, listing_cache)
                     if ref.kind == "hf" else None)
            downloaded += _download_ref(ref, dest_dir, files=files,
                                        verify=bool(getattr(a, "verify", False)))
        except (remote.RemoteError, OSError) as e:
            print(f"error: download failed: {e}", file=sys.stderr)
            all_ok = False
            continue
    return all_ok, downloaded


def _finish_pull(downloaded: list, a, config_path: str | None, *, pairs=None, present=frozenset()):
    """Print the downloaded files and register them in ``config_path``
    (None registers nothing, as does --no-register). ``present`` names the
    files that were whole on disk before the pull, so the summary does not
    call them downloaded. Returns what registration did, a
    :class:`gmlx.serve.server.Registered`."""
    from gmlx.serve.server import Registered, register_downloads

    if not downloaded:
        return Registered()
    n_old = sum(p in present and p not in _replaced for p in downloaded)
    n_new = len(downloaded) - n_old
    if n_new == 0:
        print(f"\n{n_old} file{plural_s(n_old)} already on disk:")
    elif n_old:
        print(f"\ndownloaded {n_new} file{plural_s(n_new)} ({n_old} already on disk):")
    else:
        print(f"\ndownloaded {n_new} file{plural_s(n_new)}:")
    for p in downloaded:
        print(f"  {p}")
    if a.no_register or config_path is None:
        return Registered()
    # Close pull's own loop: a file that landed under a model_dirs root
    # becomes a served model without a separate sync-models run.
    return register_downloads(downloaded, config_path, pairs=pairs)


class Destination:
    """Where a pull lands and where it registers. ``pending`` is a model
    folder the user named for a config that does not exist yet
    (``new_config``) or has no ``model_dirs``; :func:`_commit_destination`
    writes it once a plan is chosen, into ``config_path``."""

    def __init__(self, base_dir: str, nest: bool, config_path: str | None, *,
                 pending: str | None = None, new_config: bool = False):
        self.base_dir = base_dir
        self.nest = nest
        self.config_path = config_path
        self.pending = pending
        self.new_config = new_config


def _config_writable(path: str) -> bool:
    """Print the error and give False when gmlx will not write ``path``."""
    import gmlx.config as cfgmod

    try:
        cfgmod.config_write_target(path, "--config")
        if os.path.exists(path) and not os.path.isfile(path):
            raise cfgmod._not_a_file(path, "--config")
    except cfgmod.ConfigWriteError as e:
        print(f"error: {e}", file=sys.stderr)
        return False
    return True


def _destination(a) -> Destination | None:
    """Settle where a pull lands before anything is chosen; None after an
    error. --to sets the folder alone and nests nothing. Otherwise the
    config's first model_dirs root. When there is no config, or it has no
    model folder, an interactive pull asks for one and records it,
    writing nothing yet; off a terminal the usual error stands."""
    import gmlx.config as cfgmod

    config = _existing_config(a)
    if a.to:
        return Destination(os.path.expanduser(os.path.expandvars(a.to)), False, config)
    try:
        return Destination(_model_dir_dest(a.config), True, config)
    except remote.RemoteError as e:
        can_ask = config is None
        if config is not None:
            try:
                can_ask = not cfgmod.load_config(config).model_dirs
            except cfgmod.ConfigError:
                can_ask = False
        if not can_ask or not _want_interactive():
            print(f"error: {e}", file=sys.stderr)
            return None
    import gmlx.commands.wizard as wizard

    target = (os.path.expanduser(a.config) if a.config
              else str(cfgmod.default_config_write_path()))
    if config is not None:
        target = config
    if not _config_writable(target):
        return None
    io = wizard.make_io()
    folder = io.text("No model folder is set. Folder for your models?",
                     default=wizard._suggested_dir())
    folder = os.path.expanduser(os.path.expandvars(folder.strip() or wizard._suggested_dir()))
    return Destination(folder, True, None if a.no_register else target,
                       pending=folder, new_config=config is None)


def _commit_destination(dest: Destination) -> bool:
    """Write what a pending destination needs: a config with the folder as
    its model_dirs, or ``server.model_dirs`` on a config that has none.
    Nothing when nothing registers."""
    if not dest.pending or dest.config_path is None:
        return True
    import gmlx.config as cfgmod
    from gmlx.load import discovery

    path = dest.config_path
    try:
        if dest.new_config:
            text = discovery.scaffold_yaml([], model_dirs=[dest.pending])
            real = cfgmod.config_write_target(path, "--config")
            os.makedirs(os.path.dirname(real), exist_ok=True)
            cfgmod.replace_config_text(real, text, "--config")
            print(f"wrote {path}")
        else:
            def mutate(doc):
                from ruamel.yaml.comments import CommentedMap
                srv = doc.get("server")
                if not isinstance(srv, dict):
                    srv = CommentedMap()
                    doc.insert(0, "server", srv)
                srv["model_dirs"] = [dest.pending]
            cfgmod.edit_config_yaml(path, mutate, "--config")
            print(f"set server.model_dirs in {path}")
    except (cfgmod.ConfigWriteError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return False
    return True


def _confirm_lines(plan, state: str, stream_verdict: str | None, box, *,
                   remaining: int, on_disk: int, free: int, base_dir: str) -> list:
    """What a named pull prints about the chosen file before it downloads."""
    from gmlx.load import catalog as pc

    m = plan.model
    lines = []
    if plan.streaming:
        lines.append(_SLOW_LINE)
        if stream_verdict == "page_cache":
            lines.append(_PAGE_CACHE_LINE)
    elif state == pc.OVER:
        lines.append(_MAY_NOT_LOAD)
    else:
        ctx = pc.context_text(m, plan.rung, box, pc.plan_addon_bytes(plan),
                              pc.plan_speculates(plan))
        lines.append(f"Fits in memory. {ctx}".rstrip())
    if plan.mmproj and m.mmproj:
        lines.append(f"{pc.projector_label(m)}  {pc.human_gb(m.mmproj_bytes)}")
    elif pc.projector_dropped_text(m):
        lines.append(pc.projector_dropped_text(m))
    if plan.drafter and m.drafter is not None:
        lines.append(f"faster replies  {pc.human_gb(m.drafter.bytes)}")
    if m.asr is not None:
        lines.append(f"audio input  {pc.human_gb(m.asr.bytes)}")
    lines.append(_download_line(remaining, on_disk, free, base_dir))
    return lines


def _download_line(remaining: int, on_disk: int, free: int, base_dir: str) -> str:
    from gmlx.load.catalog import human_gb

    disk = f"Download {human_gb(remaining)}"
    if on_disk:
        disk += f" ({human_gb(on_disk)} already on disk)"
    home = os.path.expanduser("~")
    if base_dir == home or base_dir.startswith(home + os.sep):
        base_dir = "~" + base_dir[len(home):]
    return f"{disk}   free disk {human_gb(free)} at {base_dir}"


def _confirm_plan(plan, a, dest: Destination, box) -> tuple:
    """Read the model file's header and decide: ``(None, prechecked)`` to
    proceed, ``(1, ...)`` for a refusal, ``(130, ...)`` for a decline.
    ``prechecked`` hands the header read to :func:`_pull_refs`. The lines
    say what the user needs in plain words; --json prints the verdict
    once, box lines included, and never asks."""
    from gmlx.load import catalog as pc
    from gmlx.spinner import Spinner
    from gmlx.stream import plan as sp

    m = plan.model
    raw = pc.rung_ref(m, plan.rung)
    try:
        with Spinner(f"checking the header of {os.path.basename(plan.rung.path)}"):
            ref = _resolve_to_file(remote.parse_ref(raw))
            hdr, n_shards, scans = _build_report(ref, max_mb=a.max_mb)
    except remote.RemoteError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1, {}
    v = _verdict(ref, hdr, hf_source=a.hf_source, n_shards=n_shards,
                 size_bytes=_ref_size_bytes(ref, hdr), scans=scans)
    prechecked = {raw: (ref, hdr, n_shards, scans)}
    stream = v.get("stream") or {}
    sv = (stream.get("box") or {}).get("verdict")
    state = pc.rung_state(m, plan.rung, box)
    for p in pc.plan_paths(plan, dest.base_dir, dest.nest):
        _restore_old(p)
    on_disk, remaining, _per = pc.local_state(plan, dest.base_dir, dest.nest)
    free = _disk_free(dest.base_dir)
    out = dict(v)
    out["plan"] = {"name": m.name, "quant": plan.rung.quant,
                   "tier": plan.rung.tier or None, "vision": plan.mmproj,
                   "drafter": plan.drafter, "streaming": plan.streaming,
                   "remaining_bytes": remaining, "on_disk_bytes": on_disk,
                   "command": pc.plan_command(plan, box)}

    def fail(msg: str, *, report: bool = False):
        if a.json:
            out["error"] = msg.strip()
            print(json.dumps(out, indent=2))
        else:
            if report:
                _print_report(v)
            print(msg, file=sys.stderr)
        return 1, prechecked

    refusal = _refusal(v, a.force)
    if refusal is not None:
        return fail(refusal, report=True)
    if plan.streaming and sv == sp.VERDICT_TOO_BIG and not a.force:
        cannot = next((ln for ln in stream.get("lines", ()) if "cannot stream" in ln),
                      "this Mac cannot stream this file")
        return fail(f"error: {cannot}; pick a smaller quant")
    if remaining > free and not a.force and pc.replaced_bytes(
            plan, dest.base_dir, dest.nest):
        return fail(_update_refusal(m.name, remaining, free, dest.base_dir,
                                    _rm_hint(m.name, [], None)))
    if remaining > free and not a.force:
        return fail(f"error: not enough disk space: need {_human_gb(remaining)}, "
                    f"{_human_gb(free)} free at {dest.base_dir} (free space, pass "
                    "--to DIR on another volume, or --force)")
    question = None
    if plan.streaming and sv == sp.VERDICT_PAGE_CACHE:
        question, default, why = "Download anyway?", True, _PAGE_CACHE_LINE
    elif not plan.streaming and state == pc.OVER:
        question, default, why = "Download anyway?", False, _MAY_NOT_LOAD
    if a.json:
        if question and not a.force:
            return fail(f"{why} Pass --force to download it anyway.")
        print(json.dumps(out, indent=2))
    else:
        for line in _confirm_lines(plan, state, sv, box, remaining=remaining,
                                   on_disk=on_disk, free=free, base_dir=dest.base_dir):
            print(line)
    left = free - remaining
    if left < _SWAP_ROOM and _on_startup_volume(dest.base_dir):
        print(f"Leaves {_human_gb(max(0, left))} free. macOS needs room for swap, "
              "which a memory-tight model uses.")
    if question and not a.json and not a.force:
        if not _want_interactive():
            print(f"error: {why} Pass --force to download it anyway.", file=sys.stderr)
            return 1, prechecked
        import gmlx.commands.wizard as wizard
        if not wizard.make_io().yesno(question, default):
            print("nothing downloaded", file=sys.stderr)
            return 130, prechecked
    return None, prechecked


def _print_run_hint(plan, dest: Destination, reg, box) -> None:
    """How to run what was pulled: the catalog name when registration wrote
    it, else the id, else the file with the flags the plan needs. A dense
    file over the memory bar gets no hint; its warning already printed."""
    import shlex

    from gmlx.load import catalog as pc
    from gmlx.serve.lifecycle import pull_config_flag

    m = plan.model
    if not plan.streaming and pc.rung_state(m, plan.rung, box) == pc.OVER:
        return
    pairs = pc.plan_pairs(plan, dest.base_dir, dest.nest)
    model_path = next(iter(pairs))
    flag = pull_config_flag(os.path.abspath(dest.config_path)) if dest.config_path else ""
    name = reg.alias or reg.ids.get(os.path.abspath(model_path))
    if name:
        print(f"\nrun it:  gmlx chat {name}{flag}")
        if reg.moved_from:
            old_id, old_path = reg.moved_from
            print(f"{old_path} stays on disk; gmlx rm {old_id} removes it.")
        return
    companions = pairs[model_path]
    extra = ""
    if companions.get("mmproj"):
        extra += f" --mmproj {shlex.quote(companions['mmproj'])}"
    if companions.get("draft_gguf"):
        extra += f" --draft-gguf {shlex.quote(companions['draft_gguf'])}"
    if plan.streaming:
        extra += " --stream-experts"
    print(f"\nrun it:  gmlx chat {shlex.quote(model_path)}{extra}")


def _run_plan(plan, a, dest: Destination, box) -> int:
    """Confirm, download and register one catalog plan; shared by the
    named and picker paths."""
    from gmlx.load import catalog as pc

    m = plan.model
    if not a.json:
        print(f"{m.title}  {m.params}  {pc.license_text(m)}")
        if m.license_detail:
            print(m.license_detail)
        print(pc.plan_command(plan, box))
    listing_cache: dict = {}

    def listing(repo, revision="main"):
        files = _repo_files(repo, revision, listing_cache)
        return None if files is None else {p: size for p, (size, _sha) in files.items()}

    try:
        plan = pc.live_plan(plan, listing)
    except pc.GoneFromRepo as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    status, prechecked = _confirm_plan(plan, a, dest, box)
    if status is not None:
        return status
    if not _commit_destination(dest):
        return 1
    try:
        refs = _expand_refs(pc.plan_refs(plan))
    except remote.RemoteError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    pairs = pc.plan_pairs(plan, dest.base_dir, dest.nest)
    wanted = [p for p in pairs] + [v for d in pairs.values() for k, v in d.items() if k != "alias"]
    present = frozenset(p for p in wanted if os.path.isfile(p))
    ok, downloaded = _pull_refs(refs, a, dest.base_dir, dest.nest, prechecked=prechecked,
                                report=False, disk_checked=True, listing_cache=listing_cache)
    reg = _finish_pull(downloaded, a, dest.config_path, pairs=pairs, present=present)
    if ok:
        _print_run_hint(plan, dest, reg, box)
    return 0 if ok else 1


def _rung_json(m, r, box, addon: int, drafter_on: bool) -> dict:
    from gmlx.load import catalog as pc

    state = pc.rung_state(m, r, box)
    spec = pc.speculates(m, r, drafter_on, head=pc.head_on(m, box))
    ctx = (pc.context_estimate(m, r, box, addon, spec)
           if state == pc.RESIDENT else None)
    return {"quant": r.quant, "tier": r.tier or None, "bytes": r.bytes, "state": state,
            "needs_gb": pc.needs_class(m, r) if state == pc.OVER else None,
            "context_tokens": ctx}


def _model_json(m, box, group: str | None = None) -> dict:
    """One catalog entry for --json: its rungs with their state and room
    for context here, and its default plan."""
    from gmlx.load import catalog as pc

    dp = pc.default_plan(m, box)
    mm, dr = (dp.mmproj, dp.drafter) if dp is not None else (False, False)
    addon = pc.addon_bytes(m, mm, dr)
    out = {"name": m.name, "title": m.title, "params": m.params, "repo": m.repo,
           "license": m.license, "license_url": m.license_url,
           "license_note": m.license_note, "tags": pc.tags(m), "blurb": m.blurb,
           "speed": m.speed, "use": m.use,
           "rungs": [_rung_json(m, r, box, addon, dr) for r in m.rungs]}
    if group is not None:
        out["group"] = group
        out["recommended"] = group == "recommended"
    if dp is None:
        out["default"] = None
        out["needs_gb"] = pc.needs_class_model(m)
    else:
        out["default"] = {
            "quant": dp.rung.quant, "tier": dp.rung.tier or None, "vision": dp.mmproj,
            "drafter": dp.drafter, "streaming": dp.streaming, "bytes": pc.plan_bytes(dp),
            "command": pc.plan_command(dp, box),
            "context_tokens": (None if dp.streaming else pc.context_estimate(
                m, dp.rung, box, addon, pc.plan_speculates(dp)))}
    return out


def _image_json(e, group: str) -> dict:
    """One image model for --json: its DiT quants with their downloads
    here and its default."""
    from gmlx.load import catalog as pc

    return {"name": e.name, "title": e.title, "use": e.use, "blurb": e.blurb,
            "speed": e.speed, "license": e.license, "license_detail": e.license_detail,
            "image_size": e.size, "group": group, "needs_gb": e.needs_class,
            "default": None if e.needs_class is not None else {
                "quant": e.default_quant, "bytes": e.download, "command": pc.image_command(e)},
            "quants": [{"quant": q, "bytes": n} for q, n in e.quants]}


def _groups_json(groups: tuple, box, images=((), ())) -> dict:
    models = []
    for name, group in zip(("recommended", "fits", "streams", "too_big"), groups):
        models += [_model_json(m, box, name) for m in group]
    runs, big = images
    return {"ram_bytes": box.ram, "budget_bytes": box.budget,
            "ceiling_bytes": box.ceiling, "models": models,
            "image_models": [_image_json(e, "image") for e in runs]
            + [_image_json(e, "too_big") for e in big]}


def _complete_on_disk(plan, dest: Destination) -> dict:
    """ref -> whether every shard of that file is at the destination."""
    from gmlx.load import catalog as pc

    _on, _rem, per_ref = pc.local_state(plan, dest.base_dir, dest.nest)
    return {ref: complete for ref, (_have, _total, complete) in per_ref.items()}


def _pick_row(m, dp, box, dest: Destination, free: int):
    """One picker row from a catalog entry and its default plan."""
    from gmlx.load import catalog as pc
    from gmlx.tui import pick

    tiered = pc.has_tiers(m)
    rungs = []
    for r in pc.shown_rungs(m, box):
        resident = pc.rung_state(m, r, box) == pc.RESIDENT
        done = _complete_on_disk(pc.PullPlan(m, r, False, False, not resident), dest)
        rungs.append(pick.Rung(
            id=r.quant, tier=(r.tier or "compact") if tiered else r.quant,
            quant=r.quant if tiered else "", size_label=pc.human_gb(r.bytes),
            state=pick.RESIDENT if resident else pick.STREAMS,
            on_disk=done[pc.rung_ref(m, r)], default=r == dp.rung))
    base = dp if not dp.streaming else None
    toggles = []
    if m.mmproj and not m.hears:
        done = _complete_on_disk(pc.PullPlan(m, dp.rung, True, False, False), dest)
        short, full = pc.projector_short_label(m), pc.projector_label(m)
        toggles.append(pick.Toggle(
            id="vision", label=short, note=full if full != short else "",
            size_label=pc.human_gb(m.mmproj_bytes),
            on=bool(base and base.mmproj), on_when_streaming=pc.keeps_projector(m),
            streaming_note="Images work only with gmlx serve when the model runs from the SSD.",
            on_disk=done[f"hf:{m.repo}/{pc.mmproj_file(m)}"]))
    if m.drafter is not None:
        d = m.drafter
        done = _complete_on_disk(pc.PullPlan(m, dp.rung, False, True, False), dest)
        toggles.append(pick.Toggle(
            id="drafter", label="faster replies", size_label=pc.human_gb(d.bytes),
            on=bool(base and base.drafter), hide_when_streaming=True,
            on_disk=done[pc.drafter_ref(d)]))
    _on, remaining, _per = pc.local_state(dp, dest.base_dir, dest.nest)
    return pick.Row(
        id=m.name, title=m.title, params=m.params, tags=tuple(pc.tags(m)),
        size_label=pc.human_gb(pc.plan_bytes(dp)), blurb=m.blurb, speed=m.speed,
        note="", license=pc.license_text(m),
        dim_note=f"needs {pc.human_gb(remaining)} free" if remaining > free else "",
        rungs=tuple(rungs), default_rung=dp.rung.quant, toggles=tuple(toggles), use=m.use)


def _image_pick_row(e, dest: Destination, free: int):
    """One picker row from an image model: its DiT quants are the quality
    list, with no extras and no context line."""
    from gmlx.commands.image_pull import _dest
    from gmlx.image import catalog as ic
    from gmlx.load import catalog as pc
    from gmlx.tui import pick

    r = ic.recipe(e.name)
    folder = _dest(r.dit_repo, dest.base_dir, dest.nest)
    rungs = tuple(pick.Rung(
        id=q, tier=q, quant="", size_label=pc.human_gb(n), state=pick.RESIDENT,
        on_disk=os.path.isfile(os.path.join(folder, r.dit_name(q))),
        default=q == e.default_quant) for q, n in e.quants)
    return pick.Row(
        id=e.name, title=e.title, params=e.size, tags=(), size_label=pc.human_gb(e.download),
        blurb=e.blurb, speed=e.speed, note="", license=e.license,
        dim_note=f"needs {pc.human_gb(e.download)} free" if e.download > free else "",
        rungs=rungs, default_rung=e.default_quant, toggles=(), use=e.use, explain="")


def _pick_groups(groups: tuple, box, dest: Destination, free: int, images=()) -> list:
    """The picker's groups: the first three catalog groups, rows built from
    each entry's default plan, then the image models that run here."""
    from gmlx.load import catalog as pc
    from gmlx.tui import pick

    out = []
    for title, models in zip(pc.group_titles(groups)[:3], groups[:3]):
        rows = []
        for m in models:
            dp = pc.default_plan(m, box)
            if dp is not None:
                rows.append(_pick_row(m, dp, box, dest, free))
        if rows:
            out.append(pick.Group(title, tuple(rows)))
    if images:
        out.append(pick.Group(pc.IMAGE_GROUP_TITLE,
                              tuple(_image_pick_row(e, dest, free) for e in images)))
    return out


def _plan_from_pick(row, rung, on_ids, box):
    """The catalog plan a picker state names."""
    from gmlx.load import catalog as pc

    m = pc.model(row.id)
    on = set(on_ids)
    return pc.plan_for(m, box, quant=rung.id,
                       mmproj=("vision" in on) if m.mmproj and not m.hears else None,
                       drafter=("drafter" in on) if m.drafter is not None else None)


def _this_box(pc):
    """This Mac's Box, or None after the error when GMLX_PULL_RAM_GB is garbage."""
    try:
        return pc.box_for_this_mac()
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return None


def _pull_recommended(a) -> int:
    """``gmlx pull`` with no ref: the picker on a terminal, else the list."""
    from gmlx.load import catalog as pc

    box = _this_box(pc)
    if box is None:
        return 2
    groups = pc.groups_for(box)
    images = pc.image_entries(box)
    if a.list or a.json or not _want_interactive():
        if a.json:
            print(json.dumps(_groups_json(groups, box, images), indent=2))
        else:
            print(pc.recommendation_text(groups, box, images=images, verbose=a.verbose),
                  end="")
        return 0
    dest = _destination(a)
    if dest is None:
        return 2
    free = _disk_free(dest.base_dir)

    def rung_label(row, rung, on_ids):
        m = pc.model(row.id)
        if m is None:                      # an image model: the pull checks the fit
            return "", ""
        r = pc.find_rung(m, rung.id)
        streaming = pc.rung_state(m, r, box) != pc.RESIDENT
        mm, dr = "vision" in on_ids, "drafter" in on_ids and not streaming
        return pc.rung_label(m, r, box, pc.addon_bytes(m, mm, dr),
                             pc.speculates(m, r, dr, streaming, pc.head_on(m, box)))

    def footer(row, rung, on_ids):
        if pc.model(row.id) is None:
            from gmlx.image import catalog as ic
            e = next(x for x in images[0] if x.name == row.id)
            total = dict(e.quants)[rung.id]
            have = ic.dit_bytes(ic.recipe(row.id), rung.id) if rung.on_disk else 0
            return [_download_line(total - have, have, free, dest.base_dir),
                    pc.image_command(e, rung.id)]
        plan = _plan_from_pick(row, rung, on_ids, box)
        on_disk, remaining, _per = pc.local_state(plan, dest.base_dir, dest.nest)
        return [_download_line(remaining, on_disk, free, dest.base_dir),
                pc.plan_command(plan, box)]

    from gmlx.tui.pick import PickerUnavailable
    try:
        chosen = _pick(_pick_groups(groups, box, dest, free, images[0]),
                       ram_label=f"This Mac has {box.ram // (1 << 30)} GB of memory.",
                       footer=footer, rung_label=rung_label, explain_line=CONTEXT_LINE,
                       empty_line=_EMPTY_LINE, no_match_line="No model matches '{filter}'",
                       other_line=pc.OTHER_MODELS_LINE)
    except PickerUnavailable as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if chosen is None:
        print("nothing downloaded", file=sys.stderr)
        return 130
    if pc.model(chosen.row.id) is None:
        return _run_image_pick(chosen.row.id, chosen.rung.id, a, dest, box)
    plan = _plan_from_pick(chosen.row, chosen.rung, chosen.toggles, box)
    return _run_plan(plan, a, dest, box)


def _pull_recipe(a, r) -> int:
    """The image pull path; a seam for tests."""
    from gmlx.commands.image_pull import pull_recipe

    return pull_recipe(a, r)


def _image_entry(name: str, box):
    from gmlx.load import catalog as pc

    runs, big = pc.image_entries(box)
    return next(e for e in runs + big if e.name == name)


def _image_list(a, r) -> int:
    """``gmlx pull <image name> --list``: its DiT quants with their
    downloads here, and nothing downloaded."""
    from gmlx.load import catalog as pc

    box = _this_box(pc)
    if box is None:
        return 2
    e = _image_entry(r.name, box)
    if a.json:
        print(json.dumps(_image_json(e, "image" if e.needs_class is None else "too_big"),
                         indent=2))
    else:
        print(pc.image_entry_text(e))
    return 0


def _run_image_pick(name: str, quant: str, a, dest: Destination, box) -> int:
    """The image pull path for a picked image model. The destination is
    committed first; ``--quant`` is passed only off this Mac's default,
    so the pull plans, checks the fit and registers as a named image
    pull does."""
    from gmlx.image import catalog as ic

    r = ic.recipe(name)
    if not _commit_destination(dest):
        return 1
    a.refs = [name]
    a.quant = None if quant == ic.default_quants(r, box.ram)[0] else quant
    return _pull_recipe(a, r)


def _pull_named(a, m) -> int:
    """``gmlx pull <name>``: the entry's plan for this Mac, or with --list
    its quality tiers and nothing downloaded."""
    from gmlx.load import catalog as pc

    box = _this_box(pc)
    if box is None:
        return 2
    if a.list:
        if a.json:
            print(json.dumps(_model_json(m, box), indent=2))
        else:
            print(pc.entry_text(m, box))
        return 0
    try:
        plan = pc.plan_for(m, box, quant=a.quant, mmproj=a.vision, drafter=a.drafter)
    except (pc.NoResidentRung, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    dest = _destination(a)
    if dest is None:
        return 2
    return _run_plan(plan, a, dest, box)


def cmd_pull(argv: list | None = None, prog: str = "gmlx pull") -> int:
    ap = argparse.ArgumentParser(
        prog=prog,
        description=_PULL_DESCRIPTION,
        epilog=_PULL_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("refs", nargs="*", metavar="REF",
                    help="Nothing (pick a recommended model), a model name from "
                         "`gmlx pull --list`, an image model name (z-image-turbo, "
                         "qwen-image, qwen-image-turbo, krea-2-turbo, flux-2-klein, "
                         "flux-2-klein-base, flux-2-klein-9b, flux-2-klein-base-9b, "
                         "flux-2-klein-9b-kv, flux-3-klein, flux-3-klein-base, "
                         "moss-image, moss-image-base, minimax-h3-image), or "
                         "hf:<org>/<repo>[/<path>][@rev] naming a .gguf, a quant "
                         "folder, or the bare repo (the last two resolve by "
                         "listing), or an http(s):// URL - a huggingface.co "
                         "/tree/ or /blob/ link resolves the same way. "
                         "Additional bare filenames are fetched from the first "
                         "ref's repo. See the examples below.")
    ap.add_argument("--list", action="store_true",
                    help="Print the recommended models and the image models for "
                         "this Mac as a table and download nothing. With a model "
                         "name, print its quality tiers; with an image model name, "
                         "its quants.")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="With --list, add each model's quality tiers, their sizes and "
                         "room for context, and its extras.")
    ap.add_argument("--quant", default=None, metavar="QUANT",
                    help="For a model name, a quality tier (fastest, balanced, "
                         "high, xhigh) or a quant name such as Q6_K; for an image "
                         "model name, the DiT quant such as Q4_K_M or Q8_0 "
                         "(default: the one for this Mac's memory).")
    ap.add_argument("--vision", action=argparse.BooleanOptionalAction, default=None,
                    help="Download the model's projector file for image input, or "
                         "--no-vision to leave it out (default: on where it fits). "
                         "On a model that hears or speaks, the same file carries "
                         "audio input and speech output, and the default is on.")
    ap.add_argument("--drafter", action=argparse.BooleanOptionalAction, default=None,
                    help="Download the model's companion file for faster replies, "
                         "or --no-drafter to leave it out (default: on where it "
                         "fits).")
    ap.add_argument("--to", "--out", default=None, metavar="DIR",
                    help="Download into DIR exactly (default: the server config's "
                         "first model_dirs root, nesting hf files under "
                         "<dir>/<org>__<repo>/).")
    ap.add_argument("--config", default=None, metavar="FILE",
                    help="Config to read model_dirs from for the default "
                         "destination (default: search the standard config "
                         "locations).")
    ap.add_argument("--force", action="store_true",
                    help="Download even if the header check says it won't load, "
                         "the disk-space check fails, or this chip does not "
                         "run the image model.")
    ap.add_argument("--verify", action="store_true",
                    help="Check each file's sha256 against Hugging Face, the files "
                         "already on disk too, and download again any that differ. "
                         "Without it, a file on disk is downloaded again only when "
                         "its size changed.")
    ap.add_argument("--hf-source", default=None,
                    help="Treat the arch as loadable with this config override.")
    ap.add_argument("--max-mb", type=int, default=None,
                    help="Cap the remote header range-read (MB; default 128).")
    ap.add_argument("--json", action="store_true",
                    help="Emit each verdict as JSON before downloading; with no "
                         "ref, the recommendations as JSON.")
    ap.add_argument("--no-register", action="store_true",
                    help="Don't add the downloaded file(s) to the server "
                         "config's models.")
    img = ap.add_argument_group("image models")
    img.add_argument("--encoder-quant", default=None, metavar="QUANT",
                     help="The text encoder quant (default: the one for this "
                          "Mac's memory). A matching encoder on disk is used "
                          "at any quant unless this is given.")
    img.add_argument("--only", default=None, metavar="PARTS",
                     help="Pull only these parts, a comma list of dit, "
                          "encoder and vae.")
    img.add_argument("--keep-source", action="store_true",
                     help="Keep the safetensors VAE after packing it to "
                          "GGUF.")
    a = ap.parse_args(argv)

    kinds = [(r, _classify_ref(r)) for r in a.refs]
    if not kinds:
        kind = "listing" if (a.list or a.json) else "picker"
    elif len(kinds) == 1 and kinds[0][1] == _IMAGE:
        kind = "image"
    elif len(kinds) == 1 and kinds[0][1] == _CATALOG:
        kind = "catalog-list" if a.list else "catalog"
    elif any(k == _CATALOG for _r, k in kinds):
        name = next(r for r, k in kinds if k == _CATALOG)
        print(f"error: a model name goes alone; `gmlx pull {name}` pulls it with "
              "its companions", file=sys.stderr)
        return 2
    elif kinds[0][1] == _UNKNOWN and not kinds[0][0].endswith(".gguf"):
        from gmlx.video import catalog as video_catalog
        if video_catalog.recipe(kinds[0][0]) is not None:
            print(f"error: {kinds[0][0]} is a video recipe; run `gmlx video "
                  f"pull {kinds[0][0]}`", file=sys.stderr)
            return 2
        print(_unknown_ref_error(kinds[0][0]), file=sys.stderr)
        return 2
    else:
        kind = "remote"
    err = _check_pull_flags(a, kind)
    if err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    if kind in ("picker", "listing"):
        return _pull_recommended(a)
    if kind == "image":
        from gmlx.image import catalog as image_catalog
        r = image_catalog.recipe(a.refs[0])
        return _image_list(a, r) if a.list else _pull_recipe(a, r)
    if kind in ("catalog", "catalog-list"):
        from gmlx.load import catalog
        return _pull_named(a, catalog.model(a.refs[0]))

    try:
        refs = _expand_refs(a.refs)
    except remote.RemoteError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    # A local ref is already on disk: skip it and pull the rest (a bare sibling
    # name colliding with a CWD file already printed its own note upstream).
    for ref in refs:
        if ref.kind == "local" and ("/" in ref.raw or ref.raw.startswith("~")):
            print(f"note: {ref.raw!r} is already on disk - skipping",
                  file=sys.stderr)
    refs = [ref for ref in refs if ref.kind != "local"]
    if not refs:
        print("error: pull needs an hf: ref or an http(s):// URL "
              "(a local path is already on disk)", file=sys.stderr)
        return 2

    # Resolve the destination base once (model-dir default nests; --to is literal).
    try:
        base_dir = (os.path.expanduser(os.path.expandvars(a.to)) if a.to
                    else _model_dir_dest(a.config))
    except remote.RemoteError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    all_ok, downloaded = _pull_refs(refs, a, base_dir, a.to is None)
    _finish_pull(downloaded, a, _existing_config(a))
    return 0 if all_ok else 1


# rm - delete a model's files and its config entry
def _try_resolve(p, model_dirs, *, cwd: bool = True) -> str | None:
    """resolve_path that returns None instead of raising on a miss. A
    file rm deletes resolves with ``cwd`` False: a relative path whose
    file is gone from model_dirs is missing, never a file of its name in
    the folder rm runs from."""
    if not p:
        return None
    from gmlx.config import resolve_path
    try:
        return resolve_path(p, model_dirs, cwd=cwd)
    except Exception:                        # noqa: BLE001 - missing is fine here
        return None


def _file_key(path: str) -> tuple:
    """What makes two paths one file for rm: its device and inode, which
    a symlink or a case the volume folds still reach, or for a path that
    does not stat, its real path."""
    try:
        st = os.stat(path)
    except OSError:
        return ("path", os.path.realpath(path))
    return ("inode", st.st_dev, st.st_ino)


def _shard_files(path: str) -> list[str]:
    """Every existing shard of ``path``'s split set (tolerant of gaps, unlike
    preflight), plus what a pull stopped part way left beside each: the
    ``.part`` resume file, its ``.part.sha256`` mark, and the ``.old`` copy
    an update was replacing."""
    d, base = os.path.split(path)
    out = []
    for name in _shard_names(base):
        p = os.path.join(d, name)
        for cand in (p, p + ".part", p + ".part.sha256", p + ".old"):
            if os.path.exists(cand):
                out.append(cand)
    return out


def _would_be(p, model_dirs) -> list[str]:
    """Where model path ``p`` would be once it does not resolve: itself
    when absolute, else under each model_dirs root, never in the folder
    rm runs from. An ``hf:`` ref has no such place."""
    if not p or str(p).startswith("hf:"):
        return []
    expanded = os.path.expanduser(os.path.expandvars(str(p)))
    if os.path.isabs(expanded):
        return [expanded]
    return [os.path.abspath(os.path.join(
        os.path.expanduser(os.path.expandvars(d)), expanded))
        for d in model_dirs]


def _rm_keys(p, model_dirs) -> set:
    """The files (:func:`_file_key`) model path ``p`` holds for rm: its
    file, or where it would be when it does not resolve, so a missing
    path another model names keeps what a pull left of it."""
    rp = _try_resolve(p, model_dirs)
    if rp:
        return {_file_key(rp)}
    return {_file_key(c) for c in _would_be(p, model_dirs)}


def _rm_files(p, model_dirs, refs) -> tuple[str, list[str]]:
    """``(state, files)`` of model path ``p`` for rm: "kept" when another
    model holds it (``refs``), "found" with its files, else "missing" with
    what a pull stopped part way left where it would be, maybe none."""
    rp = _try_resolve(p, model_dirs, cwd=False)
    if rp is not None and os.path.exists(rp):
        if _file_key(rp) in refs:
            return "kept", []
        return "found", _shard_files(rp)
    kept, out = False, []
    for cand in [rp] if rp is not None else _would_be(p, model_dirs):
        files = _shard_files(cand)
        if _file_key(cand) in refs:
            kept = kept or bool(files)
        else:
            out += files
    return ("kept" if kept and not out else "missing"), out


def _rm_resolve_target(cfg, requested):
    """Resolve a requested id against aliases, config entries, and the
    discovery scan. Returns (target, model, is_configured, disc, notes);
    model is None when the id is unknown."""
    notes: list[str] = []
    target = requested
    if target in cfg.aliases and target not in cfg.models:
        real = cfg.aliases[target].split("@", 1)[0]
        notes.append(f"alias {target} -> {real}")
        target = real

    entry = cfg.models.get(target)
    import gmlx.load.discovery as discovery
    disc = discovery.discovered_models(cfg)
    m = entry or next((d for d in disc if d.id == target), None)
    return target, m, entry is not None, disc, notes


def _chat_files(mc) -> tuple:
    """The files a chat model entry names: its GGUF, mmproj, draft,
    adapters, control vectors, and the speech companion ``asr`` names as a path."""
    asr = mc.asr if isinstance(mc.asr, str) else None
    return (mc.path, mc.mmproj, mc.draft_gguf, *mc.adapter_paths(),
            *mc.cvec_paths(), asr)


def _rm_deletion_plan(cfg, target, m, disc, *, keep_files, notes,
                      images=()):
    """Files to delete (all shards + companions no other model references)
    and their sizes; explanatory notes append to ``notes``. ``images`` are
    the discovered image models."""
    # Files any other model (configured or discovered) still resolves to,
    # by inode (_file_key), so a file one model reaches by a link stays.
    others = [mc for mid, mc in cfg.models.items() if mid != target]
    others += [mc for mc in disc if mc.id != target]
    ref_paths = set()
    for mc in others:
        for p in _chat_files(mc):
            ref_paths |= _rm_keys(p, cfg.model_dirs)
    # An image model that names this model's GGUF as its encoder keeps it.
    for im in _all_images(cfg, images):
        for p in (im.encoder, im.encoder_mmproj):
            ref_paths |= _rm_keys(p, cfg.model_dirs)
    ref_paths |= _video_refs(cfg)

    to_delete: list[str] = []
    if not keep_files:
        if str(m.path).startswith("hf:"):
            notes.append("path is an hf: cache ref - the cached file stays "
                         "(the HF cache manages its own blobs)")
        else:
            # A file missing after a pull was killed part way still has
            # what the pull left where it would be.
            state, files = _rm_files(m.path, cfg.model_dirs, ref_paths)
            if state == "kept":
                notes.append("model file kept: another model references it")
            elif state == "missing" and not files:
                notes.append(f"model file not found ({m.path}) - removing "
                             "the config entry only")
            elif state == "missing":
                notes.append(f"model file not found ({m.path}) - removing "
                             "what an interrupted pull left of it")
            to_delete += files
        for label, comp in (("mmproj", m.mmproj), ("draft", m.draft_gguf),
                            *(("adapter", a) for a, _st in m.adapters),
                            *(("control vector", c) for c in m.cvec_paths())):
            if not comp or str(comp).startswith("hf:"):
                continue
            state, files = _rm_files(comp, cfg.model_dirs, ref_paths)
            if state == "kept":
                notes.append(f"{label} kept: another model references it")
            to_delete += files
    to_delete = list(dict.fromkeys(to_delete))
    sizes = {p: os.path.getsize(p) for p in to_delete if os.path.exists(p)}
    return to_delete, sizes


def _rm_print_plan(target, cfg_path, *, to_delete, sizes, keep_files,
                   is_configured, aliases_to_drop, default_cleared,
                   notes) -> None:
    print(f"removing {target}:")
    for p in to_delete:
        print(f"  {p}  ({_human_gb(sizes.get(p, 0))})")
    if to_delete:
        print(f"  total {_human_gb(sum(sizes.values()))}")
    elif not keep_files:
        print("  (no files to delete)")
    if is_configured:
        print(f"  config entry: {target} (removed from {cfg_path})")
    else:
        print("  discovered model - no config entry; it leaves "
              "`gmlx list` once the file is gone")
    for name in aliases_to_drop:
        print(f"  note: dropping alias {name}")
    if default_cleared:
        print(f"  note: clearing server.defaults.model ({target})")
    for n in notes:
        print(f"  note: {n}")


def _rm_confirm() -> int | None:
    """Interactive confirmation; returns an exit code to bail with, else
    None."""
    if not sys.stdin.isatty():
        print("error: refusing to prompt without a tty; pass --yes",
              file=sys.stderr)
        return 2
    try:
        ans = input("remove? [y/N] ")
    except (EOFError, KeyboardInterrupt):
        ans = ""
    if ans.strip().lower() not in ("y", "yes"):
        print("aborted", file=sys.stderr)
        return 1
    return None


def _rm_delete_files(to_delete):
    """Unlink the planned files. Returns (deleted paths, exit code)."""
    rc = 0
    deleted: list[str] = []
    for p in to_delete:
        try:
            os.remove(p)
            deleted.append(p)
        except FileNotFoundError:
            pass
        except OSError as e:
            print(f"error: could not delete {p}: {e}", file=sys.stderr)
            rc = 1
    return deleted, rc


def _rm_update_config(cfg_path, target, aliases_to_drop, default_cleared, *,
                      skip_reload) -> None:
    """Drop the model entry, dead aliases, dangling assistants, and the
    cleared default from the YAML, then live-reload a running server."""
    import gmlx.config as cfgmod

    assistants_dropped: list[str] = []

    def mutate(doc):
        models = doc.get("models")
        if isinstance(models, dict) and target in models:
            del models[target]
        al = doc.get("aliases")
        if isinstance(al, dict):
            for name in aliases_to_drop:
                if name in al:
                    del al[name]
        srv = doc.get("server")
        if isinstance(srv, dict):
            # An assistants entry whose model points at the removed id
            # (or a dropped alias) would fail validation on next load.
            gone = {target, *aliases_to_drop}
            asst = srv.get("assistants")
            if isinstance(asst, dict):
                for name in [k for k, v in asst.items()
                             if isinstance(v, dict)
                             and v.get("model") in gone]:
                    del asst[name]
                    assistants_dropped.append(name)
            if default_cleared:
                d = srv.get("defaults")
                if isinstance(d, dict) and d.get("model") == target:
                    del d["model"]

    cfgmod.edit_config_yaml(cfg_path, mutate)
    if assistants_dropped:
        print("removed dangling assistant alias(es): "
              + ", ".join(sorted(assistants_dropped)), file=sys.stderr)
    # Same live-reload as init/sync-models/pull: without it, a running
    # server keeps advertising the removed id until the next restart.
    from gmlx.serve.server import _reload_running
    _reload_running(cfg_path, skip=skip_reload)


def _resolve_config_path(a, cfgmod) -> str | None:
    """The config path for a manage subcommand: an explicit ``--config`` (which
    must exist) else the first existing default. Prints the error and returns
    ``None`` on failure, so the caller can ``return 2``. (``cmd_profiles``
    deliberately tolerates a missing config and does not use this.)"""
    if a.config:
        cfg_path = os.path.abspath(os.path.expanduser(a.config))
        if not os.path.exists(cfg_path):
            print(f"error: no config file at {cfg_path}", file=sys.stderr)
            return None
        return cfg_path
    cfg_path = next((str(p) for p in cfgmod.default_config_paths()
                     if p.exists()), None)
    if cfg_path is None:
        searched = ", ".join(str(p) for p in cfgmod.default_config_paths())
        print(f"error: no server config found (looked at: {searched}).\n"
              "  create one with `gmlx init`, or pass `--config FILE`.",
              file=sys.stderr)
    return cfg_path


def cmd_rm(argv: list | None = None, prog: str = "gmlx rm") -> int:
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Delete a model's GGUF file(s) from disk and remove its "
                    "entry from the server config. All shards are included, "
                    "plus mmproj/draft/adapter companions no other model "
                    "references. An image model takes its VAE, text encoder "
                    "and vision tower with it unless another model uses "
                    "them, a video model its encoder, VAEs and preview "
                    "decoder, and a chat model that is an image model's "
                    "encoder or an image or video model's upsampler is "
                    "never removed. Never touches the Hugging Face cache.")
    ap.add_argument("id", metavar="ID",
                    help="Model id (or alias) from the config, or a discovered "
                         "model's id (see `gmlx list`).")
    ap.add_argument("--config", default=None, metavar="FILE",
                    help="Config to read (default: the bare-start search path, "
                         "e.g. ~/.config/gmlx/gmlx.yaml).")
    ap.add_argument("--keep-files", action="store_true",
                    help="Remove only the config entry; leave files on disk.")
    ap.add_argument("--yes", action="store_true",
                    help="Skip the confirmation prompt.")
    ap.add_argument("--json", action="store_true",
                    help="Emit the removal result as JSON (requires --yes).")
    ap.add_argument("--no-reload", action="store_true",
                    help="Don't SIGHUP a server already running this config to "
                         "pick up the removal.")
    a = ap.parse_args(argv)

    if a.json and not a.yes:
        print("error: --json requires --yes (no prompt in JSON mode)",
              file=sys.stderr)
        return 2

    import gmlx.config as cfgmod

    cfg_path = _resolve_config_path(a, cfgmod)
    if cfg_path is None:
        return 2

    try:
        cfg = cfgmod.load_config(cfg_path)
    except cfgmod.ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    target, m, is_configured, disc, notes = _rm_resolve_target(cfg, a.id)
    # The image models discovery pairs load files too, so rm keeps them.
    images: list = []
    if cfg.discover:
        import gmlx.load.discovery as discovery
        discovery.discovered_models(cfg, images=images)
    if m is None:
        im = cfg.image_models.get(a.id) or next(
            (i for i in images if i.id == a.id), None)
        if im is not None:
            return _rm_image(a, cfg, cfg_path, im, disc, images,
                             configured=a.id in cfg.image_models)
        if a.id in cfg.video_models:
            return _rm_video(a, cfg, cfg_path, cfg.video_models[a.id], disc,
                             images)
        print(f"error: unknown model id {a.id!r} (see: gmlx list)",
              file=sys.stderr)
        return 2
    users = sorted(im.id for im in _all_images(cfg, images)
                   if im.encoder == target)
    if users:
        # A discovered image model has no entry to point at another
        # encoder, and a configured one has.
        if all(u in cfg.image_models for u in users):
            other = "point `encoder:` at another model"
        elif len(users) == 1:
            other = "add an `image_models:` entry with another `encoder:`"
        else:
            other = ("set another `encoder:` in an `image_models:` entry "
                     "for each")
        print(f"error: {target} is the text encoder of image model"
              f"{plural_s(len(users))} {', '.join(users)}; remove "
              f"{'it' if len(users) == 1 else 'them'} first, or {other}",
              file=sys.stderr)
        return 2
    # An entry whose upsampler is gone fails the config's next load.
    rewrites = [f"image model {i}" for i, im in cfg.image_models.items()
                if im.upsampler == target]
    rewrites += [f"video model {v}" for v, vm in cfg.video_models.items()
                 if vm.upsampler == target]
    if rewrites:
        print(f"error: {target} is the prompt upsampler of "
              f"{', '.join(rewrites)}; remove "
              f"{'it' if len(rewrites) == 1 else 'them'} first, or point "
              "`upsampler:` at another model", file=sys.stderr)
        return 2

    to_delete, sizes = _rm_deletion_plan(
        cfg, target, m, disc, keep_files=a.keep_files, notes=notes,
        images=images)
    aliases_to_drop = [name for name, tgt in cfg.aliases.items()
                       if tgt == target or tgt.startswith(target + "@")]
    default_model = cfg.defaults.model if cfg.defaults else None
    default_cleared = default_model == target
    edits_config = is_configured or bool(aliases_to_drop) or default_cleared
    if edits_config:
        # Before any file is deleted, so a config that gmlx cannot write
        # never leaves an entry that names a deleted file.
        try:
            cfgmod.config_write_target(cfg_path)
        except cfgmod.ConfigWriteError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    if not a.json:
        _rm_print_plan(target, cfg_path, to_delete=to_delete, sizes=sizes,
                       keep_files=a.keep_files, is_configured=is_configured,
                       aliases_to_drop=aliases_to_drop,
                       default_cleared=default_cleared, notes=notes)

    if not a.yes:
        bail = _rm_confirm()
        if bail is not None:
            return bail

    deleted, rc = _rm_delete_files(to_delete)

    if edits_config:
        try:
            _rm_update_config(cfg_path, target, aliases_to_drop, default_cleared,
                              skip_reload=a.no_reload)
        except cfgmod.ConfigWriteError as e:
            gone = "The model files are deleted, but" if deleted else "So"
            print(f"error: {e.reason} {gone} the config still names {target}. Remove "
                  f"{target} from the config by hand.", file=sys.stderr)
            return 1

    freed = sum(sizes[p] for p in deleted if p in sizes)
    if a.json:
        print(json.dumps({
            "id": target, "config": cfg_path,
            "files_deleted": deleted, "bytes_freed": freed,
            "config_entry_removed": is_configured,
            "aliases_removed": aliases_to_drop,
            "default_cleared": default_cleared, "notes": notes}, indent=2))
    elif deleted or is_configured:
        what = ([f"{len(deleted)} file{plural_s(len(deleted))}, "
                 f"{_human_gb(freed)}"] if deleted else [])
        if is_configured:
            what.append("config entry")
        print(f"removed {', '.join(what)}")
    return rc


def _all_images(cfg, images=()) -> list:
    """The configured image entries, then the discovered ones."""
    return list(cfg.image_models.values()) + [
        i for i in images if i.id not in cfg.image_models]


def _image_refs(cfg, disc, skip: str | None, images=(),
                skip_video: str | None = None) -> set:
    """The files (:func:`_file_key`) every model but the image entry
    ``skip`` and the video entry ``skip_video`` loads: chat models
    (configured and discovered), the image entries, configured and
    discovered (``images``), and the video entries."""
    refs: set = set()
    for mc in list(cfg.models.values()) + list(disc):
        for p in _chat_files(mc):
            refs |= _rm_keys(p, cfg.model_dirs)
    for im in _all_images(cfg, images):
        if im.id == skip:
            continue
        for p in (im.path, im.vae, im.encoder, im.encoder_mmproj,
                  *(a for a, _st in im.adapters)):
            refs |= _rm_keys(p, cfg.model_dirs)
    return refs | _video_refs(cfg, skip_video)


def _video_refs(cfg, skip: str | None = None) -> set:
    """The files (:func:`_file_key`) the ``video_models:`` entries but
    ``skip`` load."""
    refs: set = set()
    for v in cfg.video_models.values():
        if v.id == skip:
            continue
        for p in (v.path, v.encoder, v.encoder_mmproj, v.vae, v.audio_vae,
                  v.tiny_vae, *(a for a, _st in v.adapters)):
            refs |= _rm_keys(p, cfg.model_dirs)
    return refs


def _rm_image(a, cfg, cfg_path, im, disc, images=(), *,
              configured: bool) -> int:
    """``gmlx rm`` of an image model: its DiT, and its VAE, encoder and
    vision tower unless another model loads them. A shared chat model
    encoder always stays."""
    import gmlx.config as cfgmod

    notes: list[str] = []
    refs = _image_refs(cfg, disc, im.id, images)
    to_delete: list[str] = []
    if not a.keep_files:
        chat = im.encoder in cfg.models or any(
            d.id == im.encoder for d in disc)
        parts = [("model file", im.path), ("vae", im.vae),
                 ("encoder", None if chat else im.encoder),
                 ("encoder_mmproj", im.encoder_mmproj)]
        if chat:
            notes.append(f"encoder {im.encoder} is a chat model; it stays")
        for label, p in parts:
            # A file missing after a pull was killed part way still has
            # what the pull left where it would be.
            state, files = _rm_files(p, cfg.model_dirs, refs)
            if state == "kept":
                notes.append(f"{label} kept: another model uses it")
            to_delete += files
    to_delete = list(dict.fromkeys(to_delete))
    sizes = {p: os.path.getsize(p) for p in to_delete if os.path.exists(p)}
    default_cleared = cfg.defaults.image_model == im.id
    if configured or default_cleared:
        try:
            cfgmod.config_write_target(cfg_path)
        except cfgmod.ConfigWriteError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    if not a.json:
        _rm_print_plan(im.id, cfg_path, to_delete=to_delete, sizes=sizes,
                       keep_files=a.keep_files, is_configured=configured,
                       aliases_to_drop=[], default_cleared=False, notes=notes)
        if default_cleared:
            print(f"  note: clearing server.defaults.image_model ({im.id})")
    if not a.yes:
        bail = _rm_confirm()
        if bail is not None:
            return bail
    deleted, rc = _rm_delete_files(to_delete)
    if configured or default_cleared:
        def mutate(doc):
            block = doc.get("image_models")
            if isinstance(block, dict) and im.id in block:
                del block[im.id]
            srv = doc.get("server")
            d = srv.get("defaults") if isinstance(srv, dict) else None
            if isinstance(d, dict) and d.get("image_model") == im.id:
                del d["image_model"]
        try:
            cfgmod.edit_config_yaml(cfg_path, mutate)
        except cfgmod.ConfigWriteError as e:
            print(f"error: {e.reason} The config still names {im.id}. "
                  f"Remove {im.id} from the config by hand.", file=sys.stderr)
            return 1
        from gmlx.serve.server import _reload_running
        _reload_running(cfg_path, skip=a.no_reload)
    freed = sum(sizes[p] for p in deleted if p in sizes)
    if a.json:
        print(json.dumps({
            "id": im.id, "kind": "image", "config": cfg_path,
            "files_deleted": deleted, "bytes_freed": freed,
            "config_entry_removed": configured,
            "default_cleared": default_cleared, "notes": notes}, indent=2))
    elif deleted or configured:
        what = ([f"{len(deleted)} file{plural_s(len(deleted))}, "
                 f"{_human_gb(freed)}"] if deleted else [])
        if configured:
            what.append("config entry")
        print(f"removed {', '.join(what)}")
    return rc


def _rm_video(a, cfg, cfg_path, vm, disc, images=()) -> int:
    """``gmlx rm`` of a video model: its DiT, and its text encoder, vision
    tower, VAEs and preview decoder unless another model loads them. Its
    LoRAs stay, as an image model's do."""
    import gmlx.config as cfgmod

    notes: list[str] = []
    to_delete: list[str] = []
    if not a.keep_files:
        refs = _image_refs(cfg, disc, None, images, skip_video=vm.id)
        for label, p in (("model file", vm.path), ("encoder", vm.encoder),
                         ("encoder_mmproj", vm.encoder_mmproj),
                         ("vae", vm.vae), ("audio_vae", vm.audio_vae),
                         ("tiny_vae", vm.tiny_vae)):
            # A file missing after a pull was killed part way still has
            # what the pull left where it would be.
            state, files = _rm_files(p, cfg.model_dirs, refs)
            if state == "kept":
                notes.append(f"{label} kept: another model uses it")
            to_delete += files
    to_delete = list(dict.fromkeys(to_delete))
    sizes = {p: os.path.getsize(p) for p in to_delete if os.path.exists(p)}
    try:
        cfgmod.config_write_target(cfg_path)
    except cfgmod.ConfigWriteError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if not a.json:
        _rm_print_plan(vm.id, cfg_path, to_delete=to_delete, sizes=sizes,
                       keep_files=a.keep_files, is_configured=True,
                       aliases_to_drop=[], default_cleared=False, notes=notes)
    if not a.yes:
        bail = _rm_confirm()
        if bail is not None:
            return bail
    deleted, rc = _rm_delete_files(to_delete)

    def mutate(doc):
        block = doc.get("video_models")
        if isinstance(block, dict) and vm.id in block:
            del block[vm.id]
    try:
        cfgmod.edit_config_yaml(cfg_path, mutate)
    except cfgmod.ConfigWriteError as e:
        print(f"error: {e.reason} The config still names {vm.id}. "
              f"Remove {vm.id} from the config by hand.", file=sys.stderr)
        return 1
    from gmlx.serve.server import _reload_running
    _reload_running(cfg_path, skip=a.no_reload)
    freed = sum(sizes[p] for p in deleted if p in sizes)
    if a.json:
        print(json.dumps({
            "id": vm.id, "kind": "video", "config": cfg_path,
            "files_deleted": deleted, "bytes_freed": freed,
            "config_entry_removed": True, "notes": notes}, indent=2))
    else:
        what = ([f"{len(deleted)} file{plural_s(len(deleted))}, "
                 f"{_human_gb(freed)}"] if deleted else [])
        print(f"removed {', '.join(what + ['config entry'])}")
    return rc


# list - the server's discovery scan, as a table
def _human_gb(n_bytes: int, decimals: int = 1) -> str:
    from gmlx.serve.lifecycle import human_gb
    return human_gb(n_bytes, decimals)


def _model_size_bytes(path: str, model_dirs: list[str]) -> int | None:
    """Total on-disk bytes for a model's GGUF (all shards for a split file)."""
    import gmlx.config as cfgmod
    from gmlx.load.preflight import find_split_shards
    try:
        resolved = cfgmod.resolve_path(path, model_dirs)
        return sum(os.path.getsize(p) for p in find_split_shards(resolved))
    except Exception:                                  # noqa: BLE001 - unresolvable
        return None


def _human_size(n: int | None) -> str:
    if n is None:
        return "missing"
    if n >= 1e9:
        return f"{n / 1e9:.1f} GB"
    return f"{n / 1e6:.0f} MB"


def _model_flags(m) -> list[str]:
    """The one-line tags for a configured/discovered model (id-addressing aside)."""
    flags = []
    if getattr(m, "mmproj", None):
        flags.append("vlm")
    if getattr(m, "speculative", False) or getattr(m, "draft_gguf", None):
        flags.append("mtp")
    if getattr(m, "adapters", None):
        flags.append("lora")
    if getattr(m, "control_vectors", None):
        flags.append("cvec")
    stream = getattr(m, "stream", None)
    if stream == "cpu":
        flags.append("stream-cpu")
    elif stream == "experts":
        flags.append("stream-experts")
    if getattr(m, "pin", False):
        flags.append("pinned")
    return flags


def cmd_list(argv: list | None = None, prog: str = "gmlx list") -> int:
    ap = argparse.ArgumentParser(
        prog=prog,
        description="List the models your server config defines - the ids you can "
                    "address in a request: the explicit `models:` entries plus any "
                    "`discover:` scan, with their source paths, aliases, and the "
                    "default model. (To list GGUF files on disk, use your shell or "
                    "`gmlx init`/`sync-models` to fold them into a config.)")
    ap.add_argument("--config", default=None, metavar="FILE",
                    help="Config to read (default: the bare-start search path, "
                         "e.g. ~/.config/gmlx/gmlx.yaml).")
    ap.add_argument("--json", action="store_true",
                    help="Emit the listing as JSON.")
    ap.add_argument("-v", "--paths", action="store_true", dest="paths",
                    help="Also show each model's GGUF path.")
    img = ap.add_argument_group("image models")
    img.add_argument("--image", action="store_true",
                     help="List only the image models.")
    img.add_argument("--family", default=None, metavar="NAME",
                     help="List only the image models of this family, such "
                          "as z-image, qwen-image-2.1 or flux-3-klein.")
    img.add_argument("--edit", action="store_true",
                     help="List only the image models that edit from "
                          "reference images.")
    img.add_argument("--shared-encoder", action="store_true",
                     help="List only the image models whose text encoder is "
                          "a chat model they share.")
    a = ap.parse_args(argv)

    import gmlx.config as cfgmod

    cfg_path = _resolve_config_path(a, cfgmod)
    if cfg_path is None:
        return 2

    try:
        cfg = cfgmod.load_config(cfg_path)
    except cfgmod.ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    default_model = cfg.defaults.model if cfg.defaults else None
    default_image = cfg.defaults.image_model if cfg.defaults else None
    rows = []
    for mid, m in cfg.models.items():
        rows.append({"id": mid, "kind": "chat", "path": m.path,
                     "profile": m.profile, "source": "config",
                     "default": mid == default_model,
                     "flags": _model_flags(m)})
    images: list = []
    if cfg.discover:
        import gmlx.load.discovery as discovery
        found = discovery.discovered_models(cfg, images=images)
        for m in found:
            rows.append({"id": m.id, "kind": "chat", "path": m.path,
                         "profile": m.profile, "source": "discovered",
                         "default": m.id == default_model,
                         "flags": _model_flags(m)})
        cfg.models.update({m.id: m for m in found if m.id not in cfg.models})
    for src, entries in (("config", cfg.image_models.values()),
                         ("discovered", images)):
        for im in entries:
            rows.append(_image_row(cfg, im, src, default_image))
    for vm in cfg.video_models.values():
        rows.append(_video_row(cfg, vm))

    images_only = a.image or a.family or a.edit or a.shared_encoder
    if images_only:
        want = _family_key(a.family) if a.family else None
        rows = [r for r in rows if r["kind"] == "image"
                and (want is None or _family_key(r["family"] or "") == want
                     or _family_key(r["family_title"] or "") == want)
                and (not a.edit or r["edit"])
                and (not a.shared_encoder or r["shared_encoder"])]
    order = {"chat": 0, "image": 1, "video": 2}
    rows.sort(key=lambda r: (order[r["kind"]], r["id"]))
    aliases = dict(cfg.aliases)
    for r in rows:
        if r["kind"] == "chat":
            r["size_bytes"] = _model_size_bytes(r["path"], cfg.model_dirs)

    if a.json:
        print(json.dumps({"config": cfg_path, "models": rows, "aliases": aliases,
                          "default_model": default_model,
                          "default_image_model": default_image}, indent=2))
        return 0

    n_disc = sum(1 for r in rows if r["source"] == "discovered")
    summ = f"{len(rows)} model{plural_s(len(rows))}"
    if n_disc:
        summ += f" ({len(rows) - n_disc} configured + {n_disc} discovered)"
    if aliases:
        summ += f", {len(aliases)} alias(es)"
    print(f"config: {cfg_path}   {summ}")
    if not rows:
        if images_only:
            print("\n  (no image models match) - `gmlx pull z-image-turbo` "
                  "adds one.")
            return 0
        print("\n  (no models) - add entries under `models:` or a `discover:` scan, "
              "then `gmlx sync-models`.")
        return 0
    print()

    def _cells(r):
        feats = list(r["flags"])
        if r["source"] == "discovered":
            feats.append("discovered")
        mark = "*" if r["default"] else " "
        return (f"{mark} {r['id']}", r["kind"], ", ".join(feats),
                f"@{r['profile']}" if r["profile"] else "",
                _human_size(r["size_bytes"]))

    table = [_cells(r) for r in rows]
    header = ("  NAME", "KIND", "FEATURES", "PROFILE", "SIZE")
    keep = [i for i in range(len(header))
            if i in (0, 1, 4) or any(t[i] for t in table)]
    widths = [max(len(header[i]), max(len(t[i]) for t in table)) for i in keep]

    def _line(cells):
        picked = (cells[i] for i in keep)
        return "    ".join(c.ljust(w) for c, w in zip(picked, widths)).rstrip()

    print(_line(header))
    for r, t in zip(rows, table):
        print(_line(t))
        if a.paths:
            print(f"      {r['path']}")
    if aliases:
        print("\naliases:")
        wa = max(len(k) for k in aliases)
        for name, target in sorted(aliases.items()):
            print(f"  {name:<{wa}}  ->  {target}")
    if default_model:
        print(f"\ndefault model (when a request omits `model`): {default_model}  "
              "(* above)")
    if default_image:
        print(f"default image model: {default_image}  (* above)")
    return 0


def _family_key(name: str) -> str:
    """A family name or title folded for a match: z_image, Z-Image and
    z-image are one key."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _image_row(cfg, im, source: str, default_image: str | None) -> dict:
    """The ``gmlx list`` row of an image_models entry: its family (its
    DiT's fingerprint, as /v1/models reads it, else the family the entry
    names), whether it edits, the chat model it shares as its encoder, and
    the size of the files it loads."""
    family, title, edit, text_only = im.family, None, False, False
    path = _try_resolve(im.path, cfg.model_dirs)
    try:
        from gmlx.image import catalog
        from gmlx.image.registry import family_named, get_family
        got = catalog.dit_identity(path) if path else None
        # A configured family is matched on letters and digits, as the
        # server matches it, so flux-3-klein names flux3_klein.
        fam = get_family(got[0]) if got else (family_named(family)
                                               if family else None)
        if fam:
            family, title, edit = fam.name, fam.title, fam.edit is not None
            text_only = edit and fam.edit.text_only
    except (ValueError, OSError):
        pass
    shared = im.encoder if im.encoder in cfg.models else None
    # An edit runs the encoder's vision tower, the entry's own or that of
    # the chat model it shares, as /v1/models says, unless the encoder
    # reads the prompt alone.
    edit = edit and bool(text_only or im.encoder_mmproj
                         or (shared and cfg.models[shared].mmproj))
    files = [im.path, im.vae, im.encoder_mmproj]
    if shared is None:
        files.append(im.encoder)
    sizes = [_model_size_bytes(p, cfg.model_dirs) for p in files if p]
    flags = [title or "image"]
    if edit:
        flags.append("edit")
    if shared:
        flags.append(f"encoder {shared}")
    if im.pin:
        flags.append("pinned")
    return {"id": im.id, "kind": "image", "path": im.path, "profile": None,
            "source": source, "default": im.id == default_image,
            "flags": flags, "family": family, "family_title": title,
            "edit": edit, "shared_encoder": shared, "encoder": im.encoder,
            "vae": im.vae,
            "size_bytes": (None if any(x is None for x in sizes)
                           else sum(sizes))}


def _video_row(cfg, vm) -> dict:
    """The ``gmlx list`` row of a video_models entry, sized by the files it
    loads: its DiT, text encoder, vision tower, VAEs, preview decoder and
    LoRAs."""
    files = [vm.path, vm.encoder, vm.encoder_mmproj, vm.vae, vm.audio_vae,
             vm.tiny_vae, *(a[0] for a in vm.adapters)]
    sizes = [_model_size_bytes(p, cfg.model_dirs) for p in files if p]
    known = [x for x in sizes if x is not None]
    flags = [vm.variant or "video"]
    if vm.upsampler:
        flags.append(f"upsampler {vm.upsampler}")
    return {"id": vm.id, "kind": "video", "path": vm.path, "profile": None,
            "source": "config", "default": False, "flags": flags,
            "size_bytes": sum(known) if len(known) == len(sizes) else None}


# ps - the residency view of a running server
def cmd_ps(argv: list | None = None, prog: str = "gmlx ps") -> int:
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Show the models resident in a running gmlx server "
                    "(reads /v1/metrics).")
    ap.add_argument("--url", default=None, metavar="URL",
                    help="Server base URL (default: the single managed server "
                         "if there's one, else the config's host/port, else "
                         "http://127.0.0.1:8080).")
    ap.add_argument("--host", default=None, help="Server host (alternative to "
                    "--url).")
    ap.add_argument("--port", type=int, default=None, help="Server port "
                    "(alternative to --url).")
    ap.add_argument("--api-key", default=None, metavar="KEY",
                    help="API key for a key-protected server (default: the "
                         "GMLX_API_KEY env var).")
    ap.add_argument("--json", action="store_true",
                    help="Emit the resident-model list as JSON.")
    ap.add_argument("--image", action="store_true",
                    help="Show only the resident image models.")
    a = ap.parse_args(argv)

    if a.url:
        root = a.url.rstrip("/")
        if root.endswith("/v1"):
            root = root[: -len("/v1")]
    else:
        # Same target resolution as status/stop/logs, so every bare lifecycle
        # verb reports on the same server.
        import gmlx.serve.lifecycle as lifecycle
        host, port = lifecycle.auto_target(a.host, a.port)
        root = f"http://{host}:{port}"
    api_key = a.api_key or os.environ.get("GMLX_API_KEY")
    req = urllib.request.Request(
        root + "/v1/metrics",
        headers={"Authorization": f"Bearer {api_key}"} if api_key else {})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:  # noqa: S310
            payload = json.loads(r.read())
    except urllib.error.HTTPError as e:
        if e.code == 401:
            print("error: the server requires an API key - pass --api-key "
                  "(or set GMLX_API_KEY)", file=sys.stderr)
            return 1
        print(f"error: {root}/v1/metrics returned HTTP {e.code}",
              file=sys.stderr)
        return 1
    except (urllib.error.URLError, OSError, ValueError) as e:
        reason = getattr(e, "reason", None) or e
        print(f"error: no gmlx server reachable at {root} ({reason}) - "
              f"start one with `gmlx serve`", file=sys.stderr)
        return 3   # not-running is a status, like `gmlx status` (actions use 1)

    srv = payload.get("server") if isinstance(payload, dict) else None
    if not isinstance(srv, dict):
        # Valid JSON that isn't our metrics shape: some other service answered.
        print(f"error: {root}/v1/metrics did not return gmlx metrics - "
              f"is something else listening there?", file=sys.stderr)
        return 1
    resident = srv.get("resident_models") or []
    resident = ([e for e in resident if isinstance(e, dict)]
                if isinstance(resident, list) else [])
    if a.image:
        resident = [e for e in resident if e.get("kind") == "image"]
    if a.json:
        print(json.dumps(resident, indent=2))
        return 0
    if not resident:
        what = "image models" if a.image else "models"
        print(f"server at {root} is up; no {what} resident")
        return 0
    print(f"server at {root}:")
    names = [", ".join(e.get("ids") or [])
             or os.path.basename(e.get("model_path") or "?")
             for e in resident]
    wid = max(len(n) for n in names)
    print(f"{'ID':<{wid}}  {'KIND':<5}  {'SIZE':>8}  {'IDLE':>7}  {'TTL':>6}  "
          "PINNED  KEPT")
    for name, e in zip(names, resident):
        ttl = e.get("ttl_s")
        ttl_str = "-" if not ttl else f"{int(ttl)}s"
        pin = "yes" if e.get("pinned") else "no"
        kept = "yes" if e.get("kept") else "no"
        kind = str(e.get("kind") or "chat")
        print(f"{name:<{wid}}  {kind:<5}  "
              f"{_human_gb(e.get('footprint_bytes') or 0):>8}  "
              f"{e.get('idle_s', 0):>6.0f}s  {ttl_str:>6}  {pin:>6}  {kept}")
        print(f"{'':<{wid}}  {e.get('model_path') or '?'}")
    return 0


# profiles - the built-in family sampling table + per-model resolution
def _fmt_pairs(sampling: dict | None, ctk: dict | None = None) -> str:
    """One-line `k=v` render of a sampling group (+ chat_template_kwargs)."""
    parts = [f"{k}={v}" for k, v in (sampling or {}).items()]
    parts += [f"{k}={v}" for k, v in (ctk or {}).items()]
    return " ".join(parts) if parts else "(none)"


def _profiles_for_model(a, cfg, cfg_path: str) -> int:
    """The `gmlx profiles <id>` body: every addressable profile resolved for
    one configured model, plus the config layers that shape the merge."""
    import gmlx.config as cfgmod
    import gmlx.gen.profiles as fam_profiles

    names = cfgmod.profile_names(cfg)
    head, _req = cfgmod.split_address(a.model, names)
    head = cfg.aliases.get(head, head)
    head, _alias_req = cfgmod.split_address(head, names)
    if head not in cfg.models:
        print(f"error: unknown model {head!r} (known: {sorted(cfg.models)})",
              file=sys.stderr)
        return 2
    mc = cfg.models[head]
    fam = mc.family or "default"

    addr = (sorted(fam_profiles.BUILTIN_INTENTS | set(cfg.profiles))
            if cfg.family_defaults else sorted(cfg.profiles))
    rows = [("base", None)] + [(f"@{n}", n) for n in addr]
    resolved = {}
    for label, req in rows:
        rm = cfgmod.resolve_model(head, cfg, request_profile=req)
        resolved[label] = {"sampling": rm.sampling,
                           "chat_template_kwargs": rm.chat_template_kwargs}

    if a.json:
        print(json.dumps({"config": cfg_path, "model": head, "family": fam,
                          "resolved": resolved}, indent=2))
        return 0

    print(f"{head} - family {fam}   ({mc.path})")
    # The layers shaping the merge, so a surprising value is traceable.
    if not cfg.family_defaults:
        print("  family_defaults: false - family base + built-in intents disabled")
    if cfg.defaults.profile:
        print(f"  server default profile:  {cfg.defaults.profile}")
    ruled = cfgmod._matched_rule_profile(head, cfg.rules)
    if ruled:
        print(f"  matched rule profile:    {ruled}")
    if mc.profile:
        print(f"  model profile:           {mc.profile}")
    if mc.profiles:
        print(f"  per-model profile tweaks: {', '.join(sorted(mc.profiles))}")
    ov = (mc.overrides or {}).get("sampling") or {}
    if ov:
        print(f"  model overrides:         {_fmt_pairs(ov)}")
    print()
    wid = max(len(label) for label, _r in rows)
    for label, _r in rows:
        g = resolved[label]
        print(f"  {label:<{wid}}  "
              f"{_fmt_pairs(g['sampling'], g['chat_template_kwargs'])}")
    return 0


def cmd_profiles(argv: list | None = None, prog: str = "gmlx profiles") -> int:
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Show the built-in per-family sampling table (model-card "
                    "defaults plus the addressable @intents), your config's "
                    "user profiles, and each configured model's family. With a "
                    "model id: that model's fully resolved sampling for its "
                    "base and every addressable profile.")
    ap.add_argument("model", nargs="?", default=None,
                    help="A configured model id or alias - print its resolved "
                         "sampling per profile (needs a config).")
    ap.add_argument("--config", default=None, metavar="FILE",
                    help="Config to read (default: the bare-start search path, "
                         "e.g. ~/.config/gmlx/gmlx.yaml).")
    ap.add_argument("--json", action="store_true",
                    help="Emit the table / resolution as JSON.")
    a = ap.parse_args(argv)

    import gmlx.config as cfgmod
    import gmlx.gen.profiles as fam_profiles

    # The table form works with no config; the per-model form needs one.
    cfg, cfg_path = None, None
    if a.config:
        cfg_path = os.path.abspath(os.path.expanduser(a.config))
        if not os.path.exists(cfg_path):
            print(f"error: no config file at {cfg_path}", file=sys.stderr)
            return 2
    else:
        cfg_path = next((str(p) for p in cfgmod.default_config_paths()
                         if p.exists()), None)
    if cfg_path:
        try:
            cfg = cfgmod.load_config(cfg_path)
        except cfgmod.ConfigError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        import gmlx.load.discovery as discovery
        discovery.fill_families(cfg)         # header-only reads; silent on misses

    if a.model:
        if cfg is None:
            print("error: `profiles <id>` needs a server config (none found - "
                  "pass --config FILE, or `gmlx init`)", file=sys.stderr)
            return 2
        return _profiles_for_model(a, cfg, cfg_path)

    if a.json:
        doc: dict = {"families": fam_profiles.describe(),
                     "intents": sorted(fam_profiles.BUILTIN_INTENTS)}
        if cfg is not None:
            doc["config"] = cfg_path
            doc["profiles"] = {
                n: {k: v for k, v in vars(p).items() if k != "name" and v}
                for n, p in cfg.profiles.items()}
            doc["models"] = {mid: (m.family or "default")
                             for mid, m in cfg.models.items()}
        print(json.dumps(doc, indent=2))
        return 0

    print("built-in sampling: model-card defaults, applied per model family")
    print("an intent a family doesn't list resolves to its base; every intent "
          "is\naddressable on every model (`<id>@coding`, a request `profile` "
          "field,\nor `run/chat --profile coding`)")
    for row in fam_profiles.describe():
        fam = row["family"]
        arches = ", ".join(row["arches"]) or "any other architecture"
        print(f"\n{fam} - {row['label']}  ({arches})")
        labels = ["base"] + [f"@{n}" for n in
                             sorted(fam_profiles.FAMILIES[fam]["intents"])]
        wid = max(len(lb) for lb in labels)
        base = row["base"]
        print(f"  {'base':<{wid}}  "
              f"{_fmt_pairs(base.get('sampling'), base.get('chat_template_kwargs'))}")
        for lb in labels[1:]:
            g = row["intents"][lb[1:]]
            print(f"  {lb:<{wid}}  "
                  f"{_fmt_pairs(g.get('sampling'), g.get('chat_template_kwargs'))}")

    if cfg is None:
        print("\n(no server config found - user profiles / model families "
              "omitted; `gmlx init` creates one)")
        return 0
    print(f"\nconfig: {cfg_path}")
    if not cfg.family_defaults:
        print("  family_defaults: false - the table above is disabled for "
              "this config")
    if cfg.profiles:
        print("user profiles:")
        for n, p in cfg.profiles.items():
            bits = []
            if p.extends:
                bits.append(f"extends {p.extends}")
            s = _fmt_pairs(p.sampling, p.chat_template_kwargs)
            if s != "(none)":
                bits.append(s)
            if p.load:
                bits.append("load: " + " ".join(f"{k}={v}"
                                                for k, v in p.load.items()))
            shadow = ("   (replaces the built-in intent)"
                      if cfg.family_defaults and n in fam_profiles.BUILTIN_INTENTS
                      else "")
            print(f"  {n}: {' | '.join(bits) or '(empty)'}{shadow}")
    if cfg.models:
        wid = max(len(mid) for mid in cfg.models)
        print("models:")
        for mid, m in sorted(cfg.models.items()):
            prof = f"   profile: {m.profile}" if m.profile else ""
            print(f"  {mid:<{wid}}  {m.family or 'default'}{prof}")
    return 0
