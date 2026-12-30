"""``gmlx capture``: the residual stream after each block, over prompt files.

Each prompt renders as an optional system message and one user message,
with a generation prompt, through the serve path's own render
(``prompt_utils.apply_chat_template``) and tokenize step
(``ResponseGenerator._cpu_preprocess``). Each forward runs one prompt
with a fresh cache. The output is safetensors: ``<set>.mean``
``[n_layer, n_embd]`` f32 for every set, and ``<set>.rows``
``[n_layer, n_prompts, n_embd]`` f16 for the sets named in ``--rows``.

``--adapter PATH[:STRENGTH]`` loads each adapter into its own row-channel
slot, as serve does, and every forward publishes the strengths by uid.
The metadata names each adapter's file, strength and sha256.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import mmap
import os
import re
import shutil
import struct
import sys
import types

import numpy as np

from .adapter_flag import add_adapter_flag, adapter_paths, duplicate_adapter
from .cvec_flag import (add_cvec_flags, cvec_paths, duplicate_cvec,
                        resolve_layer_range)

_SET_NAME = re.compile(r"[A-Za-z0-9_-]+")
# Config entry settings that capture takes in and does not apply: the KV
# cache options and the MoE and decode options that capture leaves out.
_IGNORED = ("kv_bits", "kv_group_size", "kv_quant_scheme", "kv_tail_tokens",
            "max_kv_size", "quantized_kv_start", "moe_experts",
            "moe_expert_mass", "moe_miss_shed", "moe_layer_shed",
            "moe_prestage", "stream_fast_disk")
_F16_MAX = 65504.0


def _build_parser(prog: str) -> argparse.ArgumentParser:
    from .cli import _DtypeAction, add_rope_args

    ap = argparse.ArgumentParser(
        prog=prog,
        description="Record the residual stream after each decoder block, "
                    "averaged over the last prompt tokens, for named sets of "
                    "prompts, into a safetensors file.")
    ap.add_argument("gguf", metavar="MODEL",
                    help="GGUF path, or a model id or alias from the config.")
    ap.add_argument("--prompts", action="append", required=True,
                    metavar="NAME=FILE",
                    help="A named prompt set: a JSONL file of one JSON string "
                         "per line. Repeat for more sets; all run in one "
                         "model load.")
    ap.add_argument("--out", required=True, metavar="FILE",
                    help="Write the safetensors file here.")
    ap.add_argument("--positions", type=int, default=1, metavar="N",
                    help="Average the block outputs over the last N prompt "
                         "tokens (default 1).")
    ap.add_argument("--rows", action="append", default=[], metavar="SET",
                    help="Also write the per-prompt rows of this set, as "
                         "<set>.rows. Repeatable, or a comma list.")
    ap.add_argument("--sites", action="append", default=[],
                    metavar="KIND[,KIND...]",
                    help="Also record input and output pairs of named linear "
                         "and routed-expert down_proj modules by GGUF tensor "
                         "suffix, such as ffn_down,ffn_down_exps,attn_output,"
                         "ssm_out. Repeat or give a comma list.")
    ap.add_argument("--layers", default=None, metavar="SPEC",
                    help="With --sites, restrict block indices to these "
                         "layers or inclusive ranges, such as 20-60 or "
                         "0,4-8 (default: every trunk layer).")
    ap.add_argument("--f32", action="store_true",
                    help="With --sites, store site inputs and outputs in "
                         "float32 instead of float16.")
    ap.add_argument("--limit", type=int, default=None, metavar="N",
                    help="Use only the first N prompts of each set.")
    ap.add_argument("--system", default=None, metavar="TEXT",
                    help="Render each prompt after this system message.")
    ap.add_argument("--think", action=argparse.BooleanOptionalAction,
                    default=None,
                    help="Render with thinking on (--think) or off "
                         "(--no-think), set through the variable this "
                         "model's template reads (default: the template's "
                         "default).")
    ap.add_argument("--chat-template", default=None, metavar="STR|PATH",
                    help="Inline Jinja chat template, or a path to a "
                         ".jinja/.txt file, replacing the GGUF's template.")
    ap.add_argument("--config", default=None, metavar="FILE",
                    help="Server config to resolve a model id against when "
                         "the positional is not a file (default: the first "
                         "existing default config).")
    add_adapter_flag(ap, help="Capture with this GGUF LoRA adapter applied at "
                              "this strength (default 1). Repeat for more "
                              "adapters.")
    add_cvec_flags(ap, help="Capture with this GGUF control vector applied at "
                            "this strength (default 1). Repeat for more "
                            "control vectors.")
    ap.add_argument("--json", action="store_true",
                    help="Print one JSON line per prompt and a last result "
                         "line on stdout, each with an \"event\" key of "
                         "\"progress\" or \"result\".")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="Full load diagnostics instead of the progress "
                         "spinner.")
    grp = ap.add_argument_group("model placement")
    placement = grp.add_mutually_exclusive_group()
    placement.add_argument("--stream-experts", action="store_true",
                           help="Stream a MoE model's routed-expert stacks "
                                "from disk while the every-token layers stay "
                                "on the GPU, as in serve.")
    placement.add_argument("--stream-cpu", action="store_true",
                           help="Run the whole model on the CPU device with "
                                "every weight streamed from the page cache, "
                                "as in serve.")
    grp.add_argument("--prefill-feeder", action=argparse.BooleanOptionalAction,
                     default=None,
                     help="Stage each layer's expert stacks straight from "
                          "the GGUF for a streamed model (default on).")
    grp.add_argument("--dtype", choices=("auto", "bfloat16", "float16"),
                     default=None, action=_DtypeAction, metavar="DTYPE",
                     help="Activation dtype (default auto: float16 on M1 "
                          "and M2, bfloat16 elsewhere).")
    add_rope_args(ap)
    # No drafter loads, which the preload wire check reads. An entry's
    # adapters, system message and thinking controls land in their own
    # dests, and the flags win over them. Capture names the settings it does
    # not apply.
    ap.set_defaults(no_speculative=True, system_prompt=None,
                    thinking=None, reasoning_effort=None,
                    chat_template_config=None,
                    **dict.fromkeys(_IGNORED, None))
    return ap


def _parse_sets(ap, specs: list[str]) -> list[tuple[str, str]]:
    sets: list[tuple[str, str]] = []
    for spec in specs:
        name, eq, path = spec.partition("=")
        if not eq or not path:
            ap.error(f"--prompts takes NAME=FILE, got {spec!r}")
        if not _SET_NAME.fullmatch(name):
            ap.error(f"--prompts: set name {name!r} may hold only letters, "
                     "digits, '_' and '-'")
        if any(name == n for n, _ in sets):
            ap.error(f"--prompts: set {name!r} is named twice")
        sets.append((name, os.path.expanduser(path)))
    return sets


def read_prompts(path: str, limit: int | None = None) -> list[str]:
    """The prompts of a JSONL file: one JSON string per line, blank lines
    skipped. Raises ValueError naming the line of a bad entry."""
    out: list[str] = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except ValueError as e:
                raise ValueError(f"{path}:{n}: not JSON: {e}") from None
            if not isinstance(value, str):
                raise ValueError(f"{path}:{n}: expected a JSON string, got "
                                 f"{type(value).__name__}")
            out.append(value)
            if limit is not None and len(out) >= limit:
                break
    if not out:
        raise ValueError(f"{path}: holds no prompts")
    return out


def template_kwargs(processor, think, effort=None, base: dict | None = None) -> dict:
    """The template variables for ``think`` (True, False, None, or a
    config ``thinking`` value) and ``effort`` over ``base``, spelled as this
    model's template reads them."""
    from gmlx.serve.patches.chat_behavior import _model_template_text
    from gmlx.tui.reasoning import map_thinking_controls

    mode = ("on" if think else "off") if isinstance(think, bool) else think
    return map_thinking_controls(
        dict(base or {}), mode, effort, _model_template_text(processor),
        warn=lambda msg: print(f"[thinking] {msg}", file=sys.stderr))


def think_label(think) -> str:
    """The ``think`` metadata value: ``on``, ``off``, another mode name,
    or ``default``."""
    if think is None:
        return "default"
    if isinstance(think, bool):
        return "on" if think else "off"
    return think if isinstance(think, str) else json.dumps(think)


def parse_layers(spec: str | None) -> set[int] | None:
    """Inclusive layer indices from ``20-60`` or ``0,4-8``, or None."""
    if spec is None:
        return None
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, sep, hi_s = part.partition("-")
            if not sep or "-" in hi_s or not lo_s.isdigit() or not hi_s.isdigit():
                raise ValueError(f"--layers: bad range {part!r}; use N or A-B")
            lo, hi = int(lo_s), int(hi_s)
            if lo > hi:
                raise ValueError(f"--layers: range {part!r} has start > end")
            out.update(range(lo, hi + 1))
        else:
            if not part.isdigit():
                raise ValueError(f"--layers: bad layer index {part!r}")
            out.add(int(part))
    if not out:
        raise ValueError("--layers: empty layer specification")
    return out


def _site_text_root(model):
    """Unwrap ``TextOnlyModel`` / ``LanguageModel`` and multimodal
    ``language_model`` containers to the module whose paths match
    ``parse_gguf_name``."""
    from gmlx.models.vlm_text_only import LanguageModel

    cur = model
    lm = getattr(cur, "language_model", None)
    if isinstance(lm, LanguageModel):
        cur = lm._model
    inner = getattr(cur, "language_model", None)
    if inner is not None:
        cur = inner
    return cur


def _split_block_tensor(stem: str) -> tuple[int | None, str]:
    """``(layer_idx, kind)`` for ``blk.N.kind``, or ``(None, stem)``."""
    if stem.startswith("blk."):
        parts = stem.split(".", 2)
        if len(parts) == 3 and parts[1].isdigit():
            return int(parts[1]), parts[2]
    return None, stem


def plan_sites(gguf_path: str, arch: str, kinds: list[str],
               layers: set[int] | None = None,
               n_layer: int | None = None) -> list[tuple[str, str, str]]:
    """Validate requested ``--sites`` against GGUF headers before loading the
    model. Returns sorted ``[(stem, tensor_name, mod_path), ...]``."""
    from gmlx.load.adapter import _FACTOR_PASSTHROUGH, base_tensor_names
    from gmlx.load.gguf_layout import shared_input_parts
    from gmlx.load.remap import RemapDecision, parse_gguf_name

    if arch == "sensenova_loop":
        raise ValueError(
            "--sites: looped architectures (sensenova_loop) run physical "
            "layers multiple times and are not supported")
    base_names = base_tensor_names(gguf_path)
    if any(loaded != file_name for file_name, parts in base_names.items()
           for loaded, _ in parts if shared_input_parts(file_name) is None):
        raise ValueError(
            "--sites: looped or rewritten layer layouts are not supported")

    kind_set = set(kinds)
    found_anywhere: set[str] = set()
    matched: list[tuple[int, str, str, str]] = []
    for name in base_names:
        if not name.endswith(".weight"):
            continue
        stem = name[: -len(".weight")]
        layer_idx, kind = _split_block_tensor(stem)
        if layer_idx is not None and n_layer is not None and layer_idx >= n_layer:
            continue
        if kind not in kind_set:
            continue
        if layer_idx is None:
            raise ValueError(
                f"--sites: {stem} is not a block tensor; only blk.<N>.<kind> "
                "sites are supported")
        found_anywhere.add(kind)
        if layers is not None and layer_idx not in layers:
            continue
        matched.append((layer_idx, kind, name, stem))

    missing = [k for k in kinds if k not in found_anywhere]
    if missing:
        raise ValueError(
            f"--sites: no tensor of kind {', '.join(repr(k) for k in missing)} "
            f"in {os.path.basename(gguf_path)}")
    if not matched:
        raise ValueError("--sites: no tensors matched in the selected --layers")
    matched.sort(key=lambda item: (item[0], item[1], item[3]))

    planned: list[tuple[str, str, str]] = []
    for _layer_idx, _kind, name, stem in matched:
        if shared_input_parts(name) is not None:
            raise ValueError(
                f"--sites: {name} is a merged tensor, which --sites does not "
                "support")
        dec = parse_gguf_name(arch, name)
        if dec.kind != RemapDecision.KIND_MAP or not (dec.hf_name or "").endswith(".weight"):
            raise ValueError(
                f"--sites: {name} does not map to a module "
                f"(arch {arch!r}, {dec.kind}: {dec.reason})")
        if dec.transform not in _FACTOR_PASSTHROUGH:
            raise ValueError(
                f"--sites: {name} uses transform {dec.transform!r}; only "
                "passthrough sites are supported")
        planned.append((stem, name, dec.hf_name[: -len(".weight")]))
    return planned


def resolve_sites(model, gguf_path: str, arch: str, kinds: list[str],
                  layers: set[int] | None = None,
                  n_layer: int | None = None,
                  planned: list[tuple[str, str, str]] | None = None) -> dict[str, object]:
    """``{gguf_site_stem: module | ExpertSite}`` for linear and routed-expert
    ``down_proj`` sites matching ``kinds`` and ``layers``. Refuses missing
    kinds, non-block tensors, merged tensors, non-passthrough transforms,
    Hadamard-folded weights, and non-``down_proj`` routed expert stacks."""
    import mlx.nn as nn
    from mlx_kquant.nn import KQuantLinear, KQuantSwitchLinear

    from gmlx.load.modules import NativeFPSwitchLinear, switch_layer_types
    from gmlx.tune.capture import ExpertSite

    if planned is None:
        planned = plan_sites(gguf_path, arch, kinds, layers=layers, n_layer=n_layer)

    root = _site_text_root(model)
    by_path = dict(root.named_modules())
    switch_types, glu_types = switch_layer_types()
    routed_types = tuple(switch_types) + (KQuantSwitchLinear, NativeFPSwitchLinear)
    linear_types = (nn.Linear, nn.QuantizedLinear, KQuantLinear)

    sites: dict[str, object] = {}
    for stem, name, mod_path in planned:
        resolved_path = mod_path
        mod = by_path.get(resolved_path)
        if mod is None and resolved_path.startswith("language_model."):
            resolved_path = resolved_path[len("language_model."):]
            mod = by_path.get(resolved_path)
        if mod is None:
            raise ValueError(
                f"--sites: {name} maps to {mod_path!r}, which was not found "
                "in the loaded model")
        inner = getattr(mod, "base", mod)
        if getattr(mod, "_hadamard", None) is not None or getattr(inner, "_hadamard", None) is not None:
            raise ValueError(
                f"--sites: {stem} is Hadamard-folded, which --sites does not "
                "support")
        if isinstance(inner, routed_types):
            cpath, _, proj = resolved_path.rpartition(".")
            if proj != "down_proj":
                raise ValueError(
                    f"--sites: {stem} is a routed expert stack ({resolved_path}); "
                    "only down_proj routed expert sites are supported")
            container = by_path.get(cpath)
            if container is None or not isinstance(container, glu_types):
                raise ValueError(
                    f"--sites: {stem} is a routed expert stack whose owner "
                    f"{type(container).__name__} is not a SwitchGLU")
            sites[stem] = ExpertSite(container, mod, int(inner.weight.shape[0]))
            continue
        if not isinstance(inner, linear_types):
            raise ValueError(
                f"--sites: {stem} ({type(inner).__name__}) is not a supported "
                "linear module")
        sites[stem] = mod
    return sites


def _check_site_f16(arr: np.ndarray, set_name: str, prompt: int,
                    site: str, side: str) -> np.ndarray:
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if not np.isfinite(peak) or peak > _F16_MAX:
        raise RuntimeError(
            f"set {set_name}, prompt {prompt}, site {site}.{side} holds "
            f"value {peak:g} past the float16 range; pass --f32")
    return arr.astype(np.float16)


class _MmapSafetensors:
    """Pre-sized safetensors writer backed by a memory-mapped temporary file,
    so large site captures stream row by row without holding all arrays in
    RAM."""

    _NP_DTYPE = {"F32": np.dtype("<f4"), "F16": np.dtype("<f2"), "I32": np.dtype("<i4")}

    def __init__(self, path: str, specs: dict[str, tuple[str, tuple[int, ...]]],
                 metadata: dict[str, str]):
        self.path = path
        self.tmp = os.path.join(
            os.path.dirname(os.path.abspath(path)),
            f".{os.path.basename(path)}.{os.getpid()}.safetensors")
        self._fh = None
        self._mm = None
        self._layout: dict[str, tuple[int, np.dtype, tuple[int, ...]]] = {}

        header: dict[str, object] = {}
        if metadata:
            header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
        offset = 0
        for name in sorted(specs):
            dtype_tag, shape = specs[name]
            dt = self._NP_DTYPE[dtype_tag]
            nbytes = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
            header[name] = {
                "dtype": dtype_tag,
                "shape": [int(d) for d in shape],
                "data_offsets": [offset, offset + nbytes],
            }
            self._layout[name] = (offset, dt, tuple(int(d) for d in shape))
            offset += nbytes

        raw_header = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (-len(raw_header)) % 8
        header_bytes = raw_header + b" " * pad
        self._data_start = 8 + len(header_bytes)
        total_size = self._data_start + offset

        parent = os.path.dirname(self.tmp) or "."
        free = shutil.disk_usage(parent).free
        need = total_size + (16 << 20)
        if free < need:
            raise RuntimeError(
                f"not enough free space in {parent} for {os.path.basename(path)}: "
                f"need {need / 1e9:.2f} GB, have {free / 1e9:.2f} GB")

        try:
            self._fh = open(self.tmp, "w+b")
            self._fh.write(struct.pack("<Q", len(header_bytes)))
            self._fh.write(header_bytes)
            self._fh.truncate(total_size)
            self._fh.flush()
            if total_size > 0:
                self._mm = mmap.mmap(self._fh.fileno(), 0)
        except BaseException:
            self.abort()
            raise

    def write_array(self, name: str, arr: np.ndarray) -> None:
        off, dt, shape = self._layout[name]
        buf = np.ascontiguousarray(arr, dtype=dt)
        if buf.shape != shape:
            raise ValueError(f"{name}: shape {buf.shape} != expected {shape}")
        start = self._data_start + off
        raw = buf.tobytes()
        assert self._mm is not None
        self._mm[start:start + len(raw)] = raw

    def write_row(self, name: str, index: int, row: np.ndarray) -> None:
        off, dt, shape = self._layout[name]
        if not 0 <= index < shape[0]:
            raise IndexError(f"{name}: row index {index} out of range 0..{shape[0] - 1}")
        buf = np.ascontiguousarray(row, dtype=dt)
        if buf.shape != shape[1:]:
            raise ValueError(f"{name}[{index}]: shape {buf.shape} != expected {shape[1:]}")
        row_bytes = buf.nbytes
        start = self._data_start + off + index * row_bytes
        assert self._mm is not None
        self._mm[start:start + row_bytes] = buf.tobytes()

    def write_layer_row(self, name: str, prompt_idx: int,
                        layers_row: np.ndarray) -> None:
        """Write ``[n_layer, n_embd]`` into ``<set>.rows`` of shape
        ``[n_layer, n_prompts, n_embd]`` at column ``prompt_idx``."""
        off, dt, shape = self._layout[name]
        n_layer, n_prompts, n_embd = shape
        if not 0 <= prompt_idx < n_prompts:
            raise IndexError(
                f"{name}: prompt index {prompt_idx} out of range 0..{n_prompts - 1}")
        buf = np.ascontiguousarray(layers_row, dtype=dt)
        if buf.shape != (n_layer, n_embd):
            raise ValueError(
                f"{name}[:, {prompt_idx}]: shape {buf.shape} != {(n_layer, n_embd)}")
        row_bytes = n_embd * dt.itemsize
        stride = n_prompts * row_bytes
        assert self._mm is not None
        for layer_i in range(n_layer):
            start = self._data_start + off + layer_i * stride + prompt_idx * row_bytes
            self._mm[start:start + row_bytes] = buf[layer_i].tobytes()

    def commit(self) -> None:
        if self._mm is not None:
            self._mm.flush()
            self._mm.close()
            self._mm = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        os.replace(self.tmp, self.path)

    def abort(self) -> None:
        if self._mm is not None:
            with contextlib.suppress(Exception):
                self._mm.close()
            self._mm = None
        if self._fh is not None:
            with contextlib.suppress(Exception):
                self._fh.close()
            self._fh = None
        if os.path.exists(self.tmp):
            with contextlib.suppress(OSError):
                os.unlink(self.tmp)


def f16_rows(out, name: str, prompt: int):
    """``out`` cast to f16 for ``<set>.rows``. Raises RuntimeError when a
    layer holds a value past the f16 range."""
    import mlx.core as mx

    peak = mx.abs(out).max(axis=1)
    if bool((peak > _F16_MAX).any()):
        layers = [i for i in range(peak.shape[0]) if float(peak[i]) > _F16_MAX][:8]
        raise RuntimeError(
            f"set {name}, prompt {prompt}: layers {layers} hold values past the "
            f"float16 range of {name}.rows; capture without --rows {name}")
    return out.astype(mx.float16)


def prompt_ids(model, processor, config, user: str, system: str | None,
               kwargs: dict) -> list[int]:
    """One prompt's token ids, rendered and tokenized as serve does for a
    chat request with these messages."""
    from gmlx._vendor.mlx_vlm import prompt_utils

    gen = importlib.import_module("gmlx._vendor.mlx_vlm.server.generation")
    messages = ([{"role": "system", "content": system}] if system is not None else [])
    messages.append({"role": "user", "content": user})
    text = prompt_utils.apply_chat_template(
        processor, config, messages, add_generation_prompt=True,
        num_images=0, num_audios=0, **kwargs)
    inputs = gen.ResponseGenerator._cpu_preprocess(
        types.SimpleNamespace(processor=processor, model=model), text)
    return [int(t) for t in inputs["input_ids"].reshape(-1).tolist()]


def install_render_fixes() -> None:
    """The serve install that changes how a plain chat prompt encodes: one
    BOS."""
    from gmlx.upstream.single_bos_fix import install_single_bos_fix

    install_single_bos_fix()


def gguf_facts(path: str) -> dict:
    """``arch`` (the GGUF's general.architecture), ``n_layer`` (blocks
    without the nextn ones, or None), ``file`` and ``file_size`` (every
    shard)."""
    from gmlx.load.headerscan import scan_gguf
    from gmlx.load.preflight import find_split_shards

    kv = scan_gguf(path, include_tensors=False).kv
    arch = kv.get("general.architecture")
    blocks = kv.get(f"{arch}.block_count")
    nextn = kv.get(f"{arch}.nextn_predict_layers") or 0
    n_layer = int(blocks) - int(nextn) if isinstance(blocks, int) else None
    size = sum(os.path.getsize(p) for p in find_split_shards(path))
    return {"arch": arch, "n_layer": n_layer, "file": os.path.basename(path),
            "file_size": size}


def load(args):
    """``(model, processor, config)`` through serve's text load, with the
    placement the flags ask for."""
    import gmlx.load.loadlog as loadlog
    from gmlx.serve.bridge_vlm import load_serveable_model

    from .cli import rope_override_from_args

    stream = "cpu" if args.stream_cpu else ("experts" if args.stream_experts else None)
    adapters = tuple(os.path.abspath(os.path.expanduser(p))
                     for p in adapter_paths(args.adapter))
    with loadlog.load_ui(args.verbose, args.gguf):
        model, processor, config = load_serveable_model(
            args.gguf, chat_template=args.chat_template, stream=stream,
            feeder_prefill=args.prefill_feeder,
            adapter_gguf=adapters or None,
            rope_override=rope_override_from_args(args))
    from gmlx.gen.diffusion import is_diffusion_model

    if is_diffusion_model(model):
        raise ValueError("gmlx capture runs causal text models, and "
                         f"{os.path.basename(args.gguf)} is a diffusion model")
    cvecs = getattr(args, "control_vector", None)
    if cvecs:
        from gmlx.load.cvec_runtime import apply_gguf_control_vectors
        from gmlx.load.discovery import header_meta

        arch = (header_meta(args.gguf) or {}).get("arch")
        lr = resolve_layer_range(getattr(args, "control_vector_layer_range", None))
        per_ranges = getattr(args, "_cvec_ranges", None)
        per_modes = getattr(args, "_cvec_modes", None)
        cli_mode = getattr(args, "control_vector_mode", None) or "add"
        trunk = getattr(model, "language_model", model)
        apply_gguf_control_vectors(
            trunk,
            config,
            [(os.path.abspath(os.path.expanduser(p)), float(st)) for p, st in cvecs],
            base_arch=str(arch or ""),
            layer_range=lr,
            layer_ranges=per_ranges,
            mode="rows",
            slot_offset=len(adapters),
            apply_mode=cli_mode,
            apply_modes=per_modes,
        )
    return model, processor, config


class _Emitter:
    """Progress and result output. With --json each event is one JSON line
    on the real stdout, and everything else printed goes to stderr."""

    def __init__(self, as_json: bool):
        self.as_json = as_json
        self.out = sys.stdout
        self.tty = sys.stderr.isatty()

    def quiet_stdout(self):
        if self.as_json:
            return contextlib.redirect_stdout(sys.stderr)
        return contextlib.nullcontext()

    def progress(self, name: str, done: int, total: int, tokens: int) -> None:
        if self.as_json:
            self._line({"event": "progress", "set": name, "done": done,
                        "total": total, "tokens": tokens})
        elif self.tty:
            end = "\n" if done == total else ""
            print(f"\r[capture] {name}: {done}/{total}", end=end,
                  file=sys.stderr, flush=True)

    def result(self, body: dict) -> None:
        if self.as_json:
            self._line({"event": "result", **body})
            return
        sets = ", ".join(f"{k} ({v})" for k, v in body["sets"].items())
        print(f"[capture] wrote {body['out']}: {body['n_layer']} layers x "
              f"{body['n_embd']}, sets {sets}", file=self.out)

    def _line(self, obj: dict) -> None:
        self.out.write(json.dumps(obj) + "\n")
        self.out.flush()


def adapter_scope(strengths):
    """The adapter strengths of every forward in the scope, by slot, as a
    row of a bound uid registry; ``published(rows)`` publishes it for one
    forward. A no-op without strengths."""
    from gmlx import lora_rows

    if not strengths:
        return contextlib.nullcontext(None)
    reg = lora_rows.UidRegistry()
    reg.register(0, tuple(float(s) for s in strengths))
    return lora_rows.bind(reg)


def run_capture(model, processor, config, sets, *, positions: int,
                rows: set, system: str | None, think, n_layer: int | None,
                emit: _Emitter, effort=None, template_extra: dict | None = None,
                strengths: tuple = ()):
    """Capture every set. Returns ``(arrays, sizes, n_embd, n_layer)``.
    Each prompt runs in chunks of the stock prefill step, the step the
    preload wire check prices. ``strengths`` are the loaded adapters'
    strengths in slot order; each forward publishes them."""
    import mlx.core as mx

    from gmlx import lora_rows
    from gmlx.gen.prefill_decay import _STOCK_BASE
    from gmlx.serve import cb_phase
    from gmlx.tune.capture import block_outputs, capture_layers, layer_capture

    layers = capture_layers(model, n_layer)
    if not layers:
        raise RuntimeError("found no decoder layers to capture in this model")
    if n_layer is not None and len(layers) != n_layer:
        print(f"[capture] note: the model captures {len(layers)} layers, and the "
              f"GGUF has {n_layer} without its nextn blocks; layer indices may not "
              "match llama.cpp's", file=sys.stderr)
    kwargs = template_kwargs(processor, think, effort, template_extra)
    arrays: dict = {}
    sizes: dict = {}
    # As serve's engine jobs run a forward: the prefill caps, and the wired
    # limit for a model on the GPU (a streamed load leaves it at 0).
    wired = contextlib.nullcontext()
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        wired = importlib.import_module("gmlx._vendor.mlx_lm.generate").wired_limit(model)
    before = cb_phase.snapshot()
    cb_phase.flip("prefill", model)
    try:
        with wired, layer_capture(layers, positions) as rec, \
                adapter_scope(strengths) as reg:
            for name, prompts in sets:
                total = None
                per_prompt = []
                for i, text in enumerate(prompts):
                    ids = prompt_ids(model, processor, config, text, system, kwargs)
                    with lora_rows.published([0] if reg is not None else []):
                        out = block_outputs(model, ids, rec, step=_STOCK_BASE)
                    total = out if total is None else total + out
                    if name in rows:
                        per_prompt.append(f16_rows(out, name, i + 1))
                    mx.eval(total, *per_prompt[-1:])
                    emit.progress(name, i + 1, len(prompts), len(ids))
                arrays[f"{name}.mean"] = total / len(prompts)
                if name in rows:
                    arrays[f"{name}.rows"] = mx.stack(per_prompt, axis=1)
                sizes[name] = len(prompts)
                mx.eval(*arrays.values())
    finally:
        cb_phase.restore(before)
    n_embd = int(arrays[f"{sets[0][0]}.mean"].shape[1])
    return arrays, sizes, n_embd, len(layers)


def run_site_capture(model, processor, config, sets, *, positions: int,
                     rows: set, system: str | None, think, n_layer: int | None,
                     emit: _Emitter, site_mods: dict[str, object],
                     out_path: str, metadata: dict[str, str],
                     f32: bool = False, effort=None,
                     template_extra: dict | None = None,
                     strengths: tuple = ()):
    """Stream residual means, optional rows, and per-site input/output pairs
    into a memory-mapped safetensors file at ``out_path``. Returns
    ``(sizes, n_embd, n_layer)``."""
    import mlx.core as mx

    from gmlx import lora_rows
    from gmlx.gen.prefill_decay import _STOCK_BASE
    from gmlx.serve import cb_phase
    from gmlx.tune.capture import (block_outputs, capture_layers,
                                   layer_capture, site_capture)

    layers = capture_layers(model, n_layer)
    if not layers:
        raise RuntimeError("found no decoder layers to capture in this model")
    if n_layer is not None and len(layers) != n_layer:
        print(f"[capture] note: the model captures {len(layers)} layers, and the "
              f"GGUF has {n_layer} without its nextn blocks; layer indices may not "
              "match llama.cpp's", file=sys.stderr)
    kwargs = template_kwargs(processor, think, effort, template_extra)
    sizes = {name: len(prompts) for name, prompts in sets}
    site_dtype = "F32" if f32 else "F16"
    wired = contextlib.nullcontext()
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        wired = importlib.import_module("gmlx._vendor.mlx_lm.generate").wired_limit(model)
    before = cb_phase.snapshot()
    cb_phase.flip("prefill", model)
    writer: _MmapSafetensors | None = None
    committed = False
    n_embd = 0
    try:
        with wired, layer_capture(layers, positions) as rec, \
                site_capture(site_mods, positions, model=model) as srec, \
                adapter_scope(strengths) as reg:
            for name, prompts in sets:
                total = None
                for i, text in enumerate(prompts):
                    ids = prompt_ids(model, processor, config, text, system, kwargs)
                    with lora_rows.published([0] if reg is not None else []):
                        out = block_outputs(model, ids, rec, step=_STOCK_BASE)
                    srows = srec.rows
                    erows = srec.expert_rows
                    if writer is None:
                        n_embd = int(out.shape[1])
                        specs: dict[str, tuple[str, tuple[int, ...]]] = {}
                        for sname, sprompts in sets:
                            cnt = len(sprompts)
                            specs[f"{sname}.mean"] = ("F32", (len(layers), n_embd))
                            if sname in rows:
                                specs[f"{sname}.rows"] = ("F16", (len(layers), cnt, n_embd))
                            for site, (sx, sy) in srows.items():
                                specs[f"{sname}.{site}.in"] = (site_dtype, (cnt, int(sx.shape[0])))
                                specs[f"{sname}.{site}.out"] = (site_dtype, (cnt, int(sy.shape[0])))
                            for site, (hx, hy, eids) in erows.items():
                                specs[f"{sname}.{site}.in"] = (
                                    site_dtype, (cnt, int(hx.shape[0]), int(hx.shape[1])))
                                specs[f"{sname}.{site}.out"] = (
                                    site_dtype, (cnt, int(hy.shape[0]), int(hy.shape[1])))
                                specs[f"{sname}.{site}.experts"] = ("I32", (cnt, int(eids.shape[0])))
                        writer = _MmapSafetensors(out_path, specs, metadata)
                    total = out if total is None else total + out
                    if name in rows:
                        r16 = f16_rows(out, name, i + 1)
                        mx.eval(r16)
                        writer.write_layer_row(f"{name}.rows", i, np.array(r16))
                    for site, (sx, sy) in srows.items():
                        nx = np.array(sx, dtype=np.float32)
                        ny = np.array(sy, dtype=np.float32)
                        if not f32:
                            nx = _check_site_f16(nx, name, i + 1, site, "in")
                            ny = _check_site_f16(ny, name, i + 1, site, "out")
                        writer.write_row(f"{name}.{site}.in", i, nx)
                        writer.write_row(f"{name}.{site}.out", i, ny)
                    for site, (hx, hy, eids) in erows.items():
                        nx = np.array(hx, dtype=np.float32)
                        ny = np.array(hy, dtype=np.float32)
                        if not f32:
                            nx = _check_site_f16(nx, name, i + 1, site, "in")
                            ny = _check_site_f16(ny, name, i + 1, site, "out")
                        writer.write_row(f"{name}.{site}.in", i, nx)
                        writer.write_row(f"{name}.{site}.out", i, ny)
                        writer.write_row(f"{name}.{site}.experts", i, np.array(eids, dtype=np.int32))
                    mx.eval(total)
                    emit.progress(name, i + 1, len(prompts), len(ids))
                assert writer is not None and total is not None
                mean_arr = total / len(prompts)
                mx.eval(mean_arr)
                writer.write_array(f"{name}.mean", np.array(mean_arr, dtype=np.float32))
        if writer is not None:
            writer.commit()
            committed = True
    finally:
        if writer is not None and not committed:
            writer.abort()
        cb_phase.restore(before)
    return sizes, n_embd, len(layers)


def adapter_metadata(model, items: list[tuple[str, float]] | None) -> list:
    """``file``, ``strength`` and the ``sha256`` of the bytes loaded, for
    each adapter in slot order."""
    ids = tuple(getattr(model, "gmlx_adapter_identities", ()) or ())
    out = []
    for i, (path, strength) in enumerate(items or ()):
        out.append({"file": os.path.basename(path), "strength": float(strength),
                    "sha256": ids[i].sha256 if i < len(ids) else None})
    return out


def cvec_metadata(model, cvecs: list[tuple[str, float]] | None) -> list[dict]:
    """Metadata entries for applied control vectors on ``model``."""
    from gmlx.load.cvec_runtime import cvec_state

    cv_st = cvec_state(getattr(model, "language_model", model))
    identities = tuple(cv_st.identities) if cv_st is not None else ()
    items = list(cvecs or ())
    out = []
    for ident, (_p, st) in zip(identities, items):
        entry: dict = {
            "file": os.path.basename(ident.path),
            "strength": float(st),
            "sha256": ident.sha256,
            "layers": list(ident.active_layers),
        }
        if getattr(ident, "apply_mode", "add") != "add":
            entry["mode"] = ident.apply_mode
        out.append(entry)
    return out


def save(path: str, arrays: dict, metadata: dict) -> None:
    """Write ``arrays`` as safetensors at ``path``, through a temporary file
    in the same folder (mlx adds the suffix to a name without one)."""
    import mlx.core as mx

    tmp = os.path.join(os.path.dirname(os.path.abspath(path)),
                       f".{os.path.basename(path)}.{os.getpid()}.safetensors")
    try:
        mx.save_safetensors(tmp, arrays, metadata=metadata)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def cmd_capture(argv: list | None = None, prog: str = "gmlx capture") -> int:
    ap = _build_parser(prog)
    argv = list(sys.argv[1:] if argv is None else argv)
    args = ap.parse_args(argv)
    sets_spec = _parse_sets(ap, args.prompts)
    names = [n for n, _ in sets_spec]
    rows = {r.strip() for spec in args.rows for r in spec.split(",") if r.strip()}
    unknown = sorted(rows - set(names))
    if unknown:
        ap.error(f"--rows names no --prompts set: {', '.join(unknown)}")
    site_kinds: list[str] = []
    for spec in args.sites:
        for item in spec.split(","):
            item = item.strip()
            if item and item not in site_kinds:
                site_kinds.append(item)
    if args.sites and not site_kinds:
        ap.error("--sites names no tensor kind")
    if args.layers is not None and not site_kinds:
        ap.error("--layers requires --sites")
    if args.f32 and not site_kinds:
        ap.error("--f32 requires --sites")
    try:
        layer_filter = parse_layers(args.layers)
    except ValueError as e:
        ap.error(str(e))
    if args.positions < 1:
        ap.error("--positions must be at least 1")
    if args.limit is not None and args.limit < 1:
        ap.error("--limit must be at least 1")
    out_dir = os.path.dirname(os.path.abspath(os.path.expanduser(args.out)))
    if not os.path.isdir(out_dir):
        ap.error(f"--out: no folder {out_dir}")

    emit = _Emitter(args.json)
    with emit.quiet_stdout():
        from .cli import (_TEMPLATE_TOKENS, _decide_table_cap,
                          _ensure_stream_cb_caps, maybe_load_from_config,
                          preload_wire_check)

        rc = maybe_load_from_config(args, ap, argv)
        if rc is not None:
            return rc
        for p in adapter_paths(args.adapter):
            if not os.path.isfile(os.path.expanduser(p)):
                print(f"error: --adapter: no such file: {p}", file=sys.stderr)
                return 2
        twice = duplicate_adapter(args.adapter)
        if twice is not None:
            print(f"error: --adapter: {twice} is given twice", file=sys.stderr)
            return 2
        cvecs: list[tuple[str, float]] = list(
            getattr(args, "control_vector", None) or ()
        )
        for p in cvec_paths(cvecs):
            if not os.path.isfile(os.path.expanduser(p)):
                print(f"error: --control-vector: no such file: {p}",
                      file=sys.stderr)
                return 2
        twice_cv = duplicate_cvec(cvecs)
        if twice_cv is not None:
            print(f"error: --control-vector: {twice_cv} is given twice",
                  file=sys.stderr)
            return 2
        if getattr(args, "control_vector_layer_range", None) is not None and not cvecs:
            print("error: --control-vector-layer-range requires --control-vector",
                  file=sys.stderr)
            return 2
        if getattr(args, "control_vector_mode", None) is not None and not cvecs:
            print("error: --control-vector-mode requires --control-vector",
                  file=sys.stderr)
            return 2
        ignored = [k for k in _IGNORED if getattr(args, k) is not None]
        if ignored:
            print(f"[config] gmlx capture does not apply: {', '.join(ignored)}",
                  file=sys.stderr)
        system = args.system if args.system is not None else args.system_prompt
        think = args.think if args.think is not None else args.thinking
        # The overlay writes the entry's chat_template_kwargs as JSON.
        extra = json.loads(args.chat_template_config or "{}")
        path = os.path.expanduser(args.gguf)
        if not os.path.isfile(path):
            print(f"error: no GGUF file or configured model {args.gguf!r}",
                  file=sys.stderr)
            return 2
        args.gguf = path
        try:
            sets = [(name, read_prompts(p, args.limit)) for name, p in sets_spec]
        except (OSError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        facts = gguf_facts(path)
        if cvecs:
            from gmlx.load.cvec import cvec_load_refusal

            per_ranges = getattr(args, "_cvec_ranges", None)
            try:
                lr = resolve_layer_range(
                    getattr(args, "control_vector_layer_range", None),
                    facts["n_layer"],
                )
                specs = [
                    (p, per_ranges[i] if per_ranges is not None else lr)
                    for i, (p, _st) in enumerate(cvecs)
                ]
                cvec_load_refusal(path, specs)
            except (OSError, ValueError) as e:
                print(f"error: {e}", file=sys.stderr)
                return 2
        planned_sites: list[tuple[str, str, str]] | None = None
        if site_kinds:
            try:
                planned_sites = plan_sites(
                    path, str(facts["arch"]), site_kinds,
                    layers=layer_filter, n_layer=facts["n_layer"])
            except ValueError as e:
                print(f"error: {e}", file=sys.stderr)
                return 2
        # The KV room is priced at the longest prompt, a token for each byte.
        longest = max(len(p.encode()) for _, ps in sets for p in ps)
        # Decided before the first fit, as run decides it.
        _decide_table_cap(args)
        preload_wire_check(args, depth=longest + len((system or "").encode())
                           + _TEMPLATE_TOKENS)
        _ensure_stream_cb_caps(args)
        install_render_fixes()
        if site_kinds:
            from gmlx.load import expert_store

            with expert_store.off("site capture"):
                model, processor, config = load(args)
        else:
            model, processor, config = load(args)
        import gmlx

        out = os.path.expanduser(args.out)
        sizes_map = {name: len(prompts) for name, prompts in sets}
        cvec_meta = cvec_metadata(model, cvecs)
        all_strengths = tuple(st for _p, st in args.adapter or ()) + tuple(
            st for _p, st in cvecs or ()
        )
        metadata = {
            "format": "gmlx.capture",
            "arch": str(facts["arch"]),
            "file": facts["file"],
            "file_size": str(facts["file_size"]),
            "sets": json.dumps(sizes_map),
            "positions": str(args.positions),
            "think": think_label(think),
            "adapters": json.dumps(adapter_metadata(model, args.adapter)),
            "gmlx_version": gmlx.__version__,
        }
        if cvec_meta:
            metadata["control_vectors"] = json.dumps(cvec_meta)
        site_names: list[str] = []
        if site_kinds:
            try:
                site_mods = resolve_sites(
                    model, path, str(facts["arch"]), site_kinds,
                    layers=layer_filter, n_layer=facts["n_layer"],
                    planned=planned_sites)
            except ValueError as e:
                print(f"error: {e}", file=sys.stderr)
                return 2
            from gmlx.tune.capture import ExpertSite

            site_names = list(site_mods)
            metadata["sites"] = json.dumps(site_names)
            metadata["site_dtype"] = "F32" if args.f32 else "F16"
            expert_meta = {k: v.num_experts for k, v in site_mods.items() if isinstance(v, ExpertSite)}
            if expert_meta:
                metadata["expert_sites"] = json.dumps(expert_meta)
            sizes, n_embd, n_layer = run_site_capture(
                model, processor, config, sets, positions=args.positions,
                rows=rows, system=system, think=think,
                n_layer=facts["n_layer"], emit=emit, site_mods=site_mods,
                out_path=out, metadata=metadata, f32=args.f32,
                effort=args.reasoning_effort, template_extra=extra,
                strengths=all_strengths)
        else:
            arrays, sizes, n_embd, n_layer = run_capture(
                model, processor, config, sets, positions=args.positions,
                rows=rows, system=system, think=think,
                n_layer=facts["n_layer"], emit=emit,
                effort=args.reasoning_effort, template_extra=extra,
                strengths=all_strengths)
            metadata["sets"] = json.dumps(sizes)
            save(out, arrays, metadata)
    result_body = {"out": out, "n_layer": n_layer, "n_embd": n_embd,
                   "sets": sizes, "rows": sorted(rows)}
    if site_names:
        result_body["sites"] = site_names
    emit.result(result_body)
    return 0
