"""``gmlx kld``: the KL divergence over a text from a reference model to
MODEL, as llama.cpp's ``llama-perplexity --kl-divergence`` computes it.

The reference scores the text into a temporary file of uint16 log-prob
records, then MODEL scores against that file. With ``--reference`` the
reference loads first, alone, and unloads before MODEL loads; MODEL bare
is a scored point, and so is MODEL with each ``--adapter``. Without it,
MODEL bare is the reference, and only the adapter points are scored, in
the same load. Each ``--adapter`` flag is one point and each distinct
file one row-channel slot; every forward publishes its rows' strengths by
uid, so the rows of one forward can hold several points. The loop runs
chunk-major. ``gmlx.gen.kld`` holds the arithmetic.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from gmlx.gen import kld as K

from .adapter_flag import add_adapter_flag
from .cvec_flag import add_cvec_flags, resolve_layer_range

# The float32 logits of one head pass stay under this budget.
ROW_BUDGET_BYTES = 1 << 30
# Vocabulary rows per float32 head block.
HEAD_BLOCK = 16384
# Free disk the reference file leaves on its volume.
DISK_MARGIN_BYTES = 1 << 30
# The row uid of MODEL without its adapters.
BARE = 0


class Refusal(Exception):
    """A run the command refuses, with the reason."""


def build_parser(prog: str = "gmlx kld") -> argparse.ArgumentParser:
    from .cli import add_placement_args, add_verbosity_arg

    ap = argparse.ArgumentParser(
        prog=prog,
        description="Report the KL divergence over a text from a reference "
        "GGUF to MODEL, as llama-perplexity --kl-divergence computes it: "
        "Mean KLD and Same top p.",
    )
    ap.add_argument("model", metavar="MODEL",
                    help="The GGUF to score, or a model id or alias from "
                    "your server config.")
    ap.add_argument("--reference", metavar="FILE", default=None,
                    help="The GGUF to score MODEL against, such as the BF16 "
                    "file of the same model. Without it, MODEL is the "
                    "reference and only the --adapter or --control-vector "
                    "points are scored.")
    ap.add_argument("--text", action="append", metavar="FILE", required=True,
                    help="A UTF-8 text to score. Each text must hold at least "
                    "2 x --ctx tokens. Repeat to score several texts in one "
                    "model load.")
    ap.add_argument("--ctx", type=int, default=512, metavar="N",
                    help="Tokens per chunk (default: 512). Each chunk scores "
                    "its positions from N/2 to N-2.")
    ap.add_argument("--chunks", type=int, default=None, metavar="N",
                    help="Score at most N chunks (default: every whole chunk "
                    "of the text).")
    ap.add_argument("--json", action="store_true",
                    help="Print JSON lines: one progress line per chunk and "
                    "one result line, each with an \"event\" key.")
    ap.add_argument("--config", default=None, metavar="FILE",
                    help="Server config to resolve a model name against when "
                    "MODEL or --reference is not a file (default: the first "
                    "existing default config).")
    add_adapter_flag(ap, help="Score MODEL with this GGUF LoRA adapter at this "
                              "strength (default 1). Repeat the flag for more "
                              "points; each flag is one point.")
    add_cvec_flags(ap, help="Score MODEL with this GGUF control vector at this "
                            "strength (default 1). Repeat the flag for more "
                            "points. Each flag is one point.")
    add_placement_args(ap)
    add_verbosity_arg(ap)
    return ap


@dataclass
class Source:
    """A model to load: its GGUF and the server-config entry it came from,
    if any."""

    path: str
    entry: Any = None


def resolve_model(raw: str, config: str | None) -> Source | None:
    """The GGUF for ``raw``: the file itself, or a server-config model id
    or alias. None when neither matches. Refuses an entry that sets what
    gmlx kld does not apply."""
    path = os.path.expanduser(raw)
    if os.path.exists(path):
        return Source(os.path.abspath(path))
    if "/" in raw or os.sep in raw or raw.lower().endswith(".gguf"):
        return None
    import gmlx.config as cfgmod
    from gmlx.load.discovery import fill_families, merge_discovered

    try:
        cfg, _ = cfgmod.load_cli_config(config)
        if cfg is None:
            return None
        if raw.split("@", 1)[0] not in cfg.models and raw not in cfg.aliases:
            merge_discovered(cfg)
        fill_families(cfg)
        rm = cfgmod.resolve_cli_model(raw, cfg)
    except cfgmod.ConfigError as e:
        raise Refusal(str(e)) from None
    if rm is None:
        return None
    unsupported = [k for k, v in (("adapter", getattr(rm, "adapter_list", ()) or None),
                                  ("control_vectors", getattr(rm, "cvec_list", ()) or None),
                                  ("rope_scaling", getattr(rm, "rope_scaling", None)))
                   if v is not None]
    if unsupported:
        raise Refusal(f"{raw}: the config entry sets {' and '.join(unsupported)}, "
                      "which gmlx kld does not apply; pass the GGUF path, "
                      "with --adapter or --control-vector for each point")
    return Source(rm.path, rm)


@dataclass
class Point:
    """One scored row kind: MODEL bare (``adapter`` and ``control_vector``
    both None), with one adapter at a strength, or with one control vector
    at a strength. ``scales`` holds the strength of every slot."""

    uid: int
    adapter: str | None
    strength: float | None
    scales: tuple
    control_vector: str | None = None


def adapter_points(items: list[tuple[str, float]] | None, model_path: str,
                   with_bare: bool,
                   cvec_items: list[tuple[str, float]] | None = None,
                   cvec_layer_range: tuple[int, int] | None = None):
    """``(adapter_slots, cvec_slots, points)`` for ``--adapter`` and
    ``--control-vector`` flags: ``adapter_slots`` holds ``(path, sha256)``
    for each distinct LoRA adapter; ``cvec_slots`` holds ``(path, sha256)``
    for each distinct control vector; ``points`` holds MODEL bare when
    ``with_bare``, then one point per ``--adapter`` flag, then one point per
    ``--control-vector`` flag. Raises Refusal."""
    from gmlx.load.adapter import load_lora_adapter
    from gmlx.load.cvec import load_control_vector
    from gmlx.load.discovery import header_meta
    from gmlx.load.headerscan import scan_gguf

    arch = (header_meta(model_path) or {}).get("arch")
    order: list[str] = []
    for raw, _st in items or ():
        path = os.path.abspath(os.path.expanduser(raw))
        if not os.path.isfile(path):
            raise Refusal(f"--adapter: no such file: {raw}")
        if path not in order:
            order.append(path)
    slots = []
    for path in order:
        try:
            plan = load_lora_adapter(path, base_arch=arch)
        except (OSError, ValueError) as e:
            raise Refusal(f"--adapter {path}: {e}") from None
        heads = [m for m in plan.modules if m.rsplit(".", 1)[-1] == "lm_head"]
        if heads:
            raise Refusal(f"--adapter {path}: it adapts the output head, which "
                          "gmlx kld scores in float32 without adapters")
        slots.append((path, plan.sha256))

    cvec_order: list[str] = []
    for raw, _st in cvec_items or ():
        path = os.path.abspath(os.path.expanduser(raw))
        if not os.path.isfile(path):
            raise Refusal(f"--control-vector: no such file: {raw}")
        if path not in cvec_order:
            cvec_order.append(path)
    cvec_slots = []
    if cvec_order:
        kv = scan_gguf(model_path, include_tensors=False).kv
        blocks = kv.get(f"{arch}.block_count") if arch else None
        nextn = (kv.get(f"{arch}.nextn_predict_layers") or 0) if arch else 0
        n_layer = int(blocks) - int(nextn) if isinstance(blocks, int) else None
        n_embd = kv.get(f"{arch}.embedding_length") if arch else None
        for path in cvec_order:
            try:
                cv = load_control_vector(
                    path,
                    base_arch=arch,
                    n_layer=n_layer,
                    n_embd=int(n_embd) if isinstance(n_embd, int) else None,
                    layer_range=cvec_layer_range,
                )
            except (OSError, ValueError) as e:
                raise Refusal(f"--control-vector {path}: {e}") from None
            cvec_slots.append((path, cv.sha256))

    total_slots = len(order) + len(cvec_order)
    points = [Point(BARE, None, None, ())] if with_bare else []
    next_uid = BARE + 1
    for raw, st in items or ():
        path = os.path.abspath(os.path.expanduser(raw))
        scales = [0.0] * total_slots
        scales[order.index(path)] = float(st)
        points.append(Point(next_uid, path, float(st), tuple(scales)))
        next_uid += 1
    for raw, st in cvec_items or ():
        path = os.path.abspath(os.path.expanduser(raw))
        scales = [0.0] * total_slots
        scales[len(order) + cvec_order.index(path)] = float(st)
        points.append(Point(next_uid, None, float(st), tuple(scales),
                            control_vector=path))
        next_uid += 1
    if cvec_items is None and cvec_layer_range is None:
        return slots, points
    return slots, cvec_slots, points


def point_registry(points):
    """A uid registry that holds MODEL bare and every point."""
    from gmlx import lora_rows

    reg = lora_rows.UidRegistry()
    reg.register(BARE, ())
    for p in points:
        reg.register(p.uid, p.scales)
    return reg


def tokenize(tokenizer, text: str) -> tuple[np.ndarray, int | None]:
    """(ids, bos) for the text, as llama.cpp tokenizes it for
    llama-perplexity: control tokens written in the text stay text, and
    BOS goes in front only when the vocabulary adds it. ``bos`` is the id
    each chunk starts with, or None."""
    from gmlx.distill.tokens import adds_bos, bos_id
    from gmlx.load.tokenizer import backend

    b = backend(tokenizer)
    prev = b.encode_special_tokens
    b.encode_special_tokens = True
    try:
        ids = b.encode(text, add_special_tokens=False).ids
    finally:
        b.encode_special_tokens = prev
    bos = bos_id(tokenizer) if adds_bos(tokenizer) else None
    if bos is not None:
        ids = [bos, *ids]
    return np.asarray(ids, dtype=np.int32), bos


def _vocab_mismatch(ref_tok, tok, ref_width: int, width: int) -> str | None:
    """Why two tokenizers cannot be compared, independent of text, or None."""
    from gmlx.load.tokenizer import hf_inner

    if ref_width != width:
        return f"the output widths differ ({ref_width} vs {width})"
    ref_inner, inner = hf_inner(ref_tok), hf_inner(tok)
    if len(ref_inner) != len(inner):
        return (f"the vocabulary sizes differ ({len(ref_inner)} vs "
                f"{len(inner)})")
    # Every id, specials included: files may name different pad tokens.
    every = list(range(len(inner)))
    ref_map = ref_inner.convert_ids_to_tokens(every)
    for tid, (a, b) in enumerate(zip(ref_map, inner.convert_ids_to_tokens(every))):
        if a != b:
            return f"the vocabularies differ at id {tid} ({a!r} vs {b!r})"
    return None


def tokenizer_mismatch(ref_tok, tok, ref_width: int, width: int,
                       ref_ids: np.ndarray, ids: np.ndarray) -> str | None:
    """Why two tokenizers cannot be compared on this text, or None."""
    why = _vocab_mismatch(ref_tok, tok, ref_width, width)
    if why is not None:
        return why
    if ref_ids.shape != ids.shape or not np.array_equal(ref_ids, ids):
        return "the text tokenizes differently"
    return None


def rows_per_forward(n_scored: int, width: int, n_items: int,
                     budget: int | None = None) -> int:
    """Chunks per forward: as many as keep the float32 logits under
    ``budget`` (default ROW_BUDGET_BYTES), at least one, at most
    ``n_items``."""
    if budget is None:
        budget = ROW_BUDGET_BYTES
    per_row = 4 * n_scored * width
    return max(1, min(n_items, budget // max(per_row, 1)))


def slice_rows(width: int, budget: int | None = None) -> int:
    """Scored positions per head pass: as many as keep their float32
    logits under ``budget`` (default ROW_BUDGET_BYTES), at least one."""
    if budget is None:
        budget = ROW_BUDGET_BYTES
    return max(1, budget // (4 * width))


def _weight_block(mod, r0: int, r1: int):
    """Rows ``r0:r1`` of the head weight in float32, times its weight
    scale."""
    import mlx.core as mx

    from gmlx.distill.head import head_weight_rows
    from gmlx.load.out_scale import weight_scale

    if "scales" in mod:
        return head_weight_rows(mod, r0, r1, mx.float32)
    blk = mod["weight"][r0:r1].astype(mx.float32)
    s = weight_scale(mod)
    return blk if s is None else blk * s.astype(mx.float32)


class Scorer:
    """Float32 logits of a loaded text model at the scored positions of
    whole chunks. The trunk runs in the model's dtype; the head runs in
    float32 on the scored positions only."""

    def __init__(self, model, n_ctx: int):
        from gmlx.distill.head import head_spec_from_model

        self.inner = getattr(model, "language_model", model)
        self.spec = head_spec_from_model(self.inner)
        self.mod = self.spec.module
        self.width = int(self.spec.V)
        self.n_ctx = n_ctx
        self.first, self.n_scored = K.scored_span(n_ctx)

    @staticmethod
    def _published(uids):
        from gmlx import lora_rows

        return lora_rows.published(list(uids))

    def _project(self, h, out: np.ndarray) -> None:
        import mlx.core as mx

        h = h.astype(mx.float32)
        if self.spec.pre is not None:
            h = self.spec.pre(h)
        mx.eval(h)
        has_bias = "bias" in self.mod
        for r0 in range(0, self.width, HEAD_BLOCK):
            r1 = min(r0 + HEAD_BLOCK, self.width)
            z = h @ _weight_block(self.mod, r0, r1).T
            if has_bias:
                z = z + self.mod["bias"][r0:r1].astype(mx.float32)
            if self.spec.scale != 1.0:
                z = z * self.spec.scale
            if self.spec.softcap:
                z = self.spec.softcap * mx.tanh(z / self.spec.softcap)
            mx.eval(z)
            out[:, r0:r1] = np.asarray(z)

    def slices(self, ids: np.ndarray, uids=None):
        """Float32 logits of the scored positions of chunk ids [rows, n_ctx],
        chunk-major, in slices [k, width] of at most slice_rows(width)
        positions. The trunk runs once, with row i at the adapter
        strengths of ``uids[i]`` (default: MODEL bare)."""
        import mlx.core as mx

        from gmlx.distill.student import trunk_hidden

        rows = int(ids.shape[0])
        with self._published([BARE] * rows if uids is None else uids):
            h = trunk_hidden(self.inner, mx.array(ids))
            h = h[:, self.first:self.first + self.n_scored, :]
            h = h.reshape(rows * self.n_scored, h.shape[-1])
            mx.eval(h)
        step = slice_rows(self.width)
        for p0 in range(0, int(h.shape[0]), step):
            hs = h[p0:p0 + step]
            out = np.empty((int(hs.shape[0]), self.width), dtype=np.float32)
            self._project(hs, out)
            yield out

    def parity_gap(self, ids: np.ndarray) -> float:
        """The largest gap between this head and the model's own logits
        on ``ids`` [T], as a share of the largest logit."""
        import mlx.core as mx

        from gmlx.distill.student import trunk_hidden

        x = mx.array(ids[None])
        with self._published([BARE]):
            ref = self.inner(x)
            ref = np.array(getattr(ref, "logits", ref)[0].astype(mx.float32))
            h = trunk_hidden(self.inner, x)[0]
            mx.eval(h)
        mine = np.empty((h.shape[0], self.width), dtype=np.float32)
        self._project(h, mine)
        if ref.shape != mine.shape:
            return float("inf")
        return float(np.abs(mine - ref).max() / max(np.abs(ref).max(), 1.0))


@dataclass
class TextPlan:
    """One text to score: its path, token ids, BOS and chunk count."""

    path: str
    tokens: np.ndarray
    bos: int | None
    n_chunk: int

    def groups(self, rows: int):
        for c0 in range(0, self.n_chunk, rows):
            yield list(range(c0, min(c0 + rows, self.n_chunk)))

    def ids(self, chunks: list[int], n_ctx: int) -> np.ndarray:
        return np.stack([K.chunk_ids(self.tokens, c, n_ctx, self.bos)
                         for c in chunks])


@dataclass
class Plan:
    """What both passes share: the texts, the chunk width, the output width,
    the adapter slots and the scored points."""

    texts: list[TextPlan]
    n_ctx: int
    width: int
    slots: list = field(default_factory=list)
    points: list = field(default_factory=list)
    cvec_slots: list = field(default_factory=list)
    cvec_layer_range: tuple[int, int] | None = None
    cvec_apply_mode: str = "add"

    @property
    def tokens(self) -> np.ndarray:
        return self.texts[0].tokens

    @property
    def bos(self) -> int | None:
        return self.texts[0].bos

    @property
    def n_chunk(self) -> int:
        return self.texts[0].n_chunk


Progress = Callable[[str, int, int], None]


def _slices(scorer: Scorer, text: TextPlan, plan: Plan, stage: str,
            progress: Progress):
    """Every scored position's logits in file order, in slices, with a
    progress call as each chunk completes."""
    rows = rows_per_forward(scorer.n_scored, plan.width, text.n_chunk)
    done = reported = 0
    for chunks in text.groups(rows):
        for z in scorer.slices(text.ids(chunks, plan.n_ctx)):
            yield z
            done += len(z)
            while reported < min(done // scorer.n_scored, text.n_chunk):
                reported += 1
                progress(stage, reported, text.n_chunk)


def score_reference(scorer: Scorer, text: TextPlan, plan: Plan, f,
                    progress: Progress) -> None:
    """Write the reference file for one text: the header, then each
    position's record."""
    K.write_reference_header(f, plan.n_ctx, plan.width, text.n_chunk,
                             text.tokens)
    for z in _slices(scorer, text, plan, "reference", progress):
        f.write(K.quantize_logprobs(z).tobytes())


def score_points(scorer: Scorer, text: TextPlan, plan: Plan, f,
                 progress: Progress) -> list[K.KldSums]:
    """KL sums of each point on one text against the reference file ``f``,
    in the order of ``plan.points``. Chunk-major: the rows of one forward
    are (chunk, point) pairs, chunk by chunk, as many as the budget holds."""
    n_ctx, width, n_chunk, tokens = K.read_reference_header(f)
    if (n_ctx, width, n_chunk) != (plan.n_ctx, plan.width, text.n_chunk) \
            or not np.array_equal(tokens, text.tokens[:n_ctx * n_chunk]):
        raise ValueError("the reference file does not match this run")
    points = plan.points
    n = scorer.n_scored
    sums = [K.KldSums() for _ in points]
    items = [(c, j) for c in range(n_chunk) for j in range(len(points))]
    rows = rows_per_forward(n, width, len(items))
    records: dict[int, np.ndarray] = {}
    reported = 0
    for g0 in range(0, len(items), rows):
        group = items[g0:g0 + rows]
        for c, _j in group:
            if c not in records:
                records[c] = K.read_reference_records(f, n, width)
        ids = np.stack([K.chunk_ids(text.tokens, c, n_ctx, text.bos)
                        for c, _j in group])
        pos = 0
        for z in scorer.slices(ids, [points[j].uid for _c, j in group]):
            z0 = 0
            while z0 < len(z):
                row, at = divmod(pos, n)
                take = min(len(z) - z0, n - at)
                c, j = group[row]
                sums[j].add(z[z0:z0 + take], records[c][at:at + take])
                z0 += take
                pos += take
        done = group[-1][0] + (group[-1][1] == len(points) - 1)
        for c in [c for c in records if c < done]:
            del records[c]
        while reported < done:
            reported += 1
            progress("model", reported, n_chunk)
    return sums


def check_disk(directory: str, need: int) -> str | None:
    """Why ``need`` bytes do not fit in ``directory``, or None."""
    free = shutil.disk_usage(directory).free
    if free < need + DISK_MARGIN_BYTES:
        return (f"the reference log-probs need {need / 1e9:.2f} GB in "
                f"{directory}, which has {free / 1e9:.2f} GB free; set "
                "TMPDIR to a volume with more room or pass --chunks")
    return None


def _streams(ns) -> bool:
    return bool(getattr(ns, "stream_experts", False)
                or getattr(ns, "stream_cpu", False))


def _model_args(src: Source, args) -> argparse.Namespace:
    """The flags one model loads under: the command's, with its config
    entry's placement where no flag was typed."""
    from .cli import _apply_resolved_to_args

    ns = argparse.Namespace(**vars(args))
    if src.entry is not None:
        _apply_resolved_to_args(ns, src.entry, getattr(args, "_explicit", set()))
    ns.gguf = src.path
    return ns


def _load(src: Source, args, slots=(), *, cvec_slots=(),
          cvec_layer_range=None,
          cvec_apply_mode: str = "add") -> tuple[object, argparse.Namespace]:
    """Load one model, with each adapter of ``slots`` and control vector of
    ``cvec_slots`` in its slot. Returns it and the flags it loaded under."""
    import gmlx.load.loadlog as loadlog
    from gmlx.load.loader import load_model
    from gmlx.serve.cb_phase import relift

    from .cli import _apply_placement, _ensure_stream_cb_caps

    ns = _model_args(src, args)
    if _streams(ns):
        relift()
    _ensure_stream_cb_caps(ns)
    from gmlx.load import expert_store

    # No store for the blocks the adapters take: the install gives it up.
    scope = expert_store.adapter_scope([path for path, _ in slots or ()])
    with loadlog.load_ui(args.verbose, src.path), scope:
        model, config, _tok = load_model(src.path)
    if slots or cvec_slots:
        from gmlx import lora_rows
        from gmlx.load import adapter as lora
        from gmlx.load.cvec import load_control_vector
        from gmlx.load.cvec_runtime import install_control_vectors
        from gmlx.load.discovery import header_meta

        arch = (header_meta(src.path) or {}).get("arch")
        # Before placement, as run installs its adapters.
        trunk = getattr(model, "language_model", model)
        for slot, (path, sha256) in enumerate(slots):
            try:
                plan = lora.load_lora_adapter(path, base_arch=arch)
            except (OSError, ValueError) as e:
                raise Refusal(f"--adapter {path}: {e}") from None
            if plan.sha256 != sha256:
                raise Refusal(f"--adapter {path}: the file changed after "
                              "the run started")
            lora.install_gguf_adapter(trunk, config, plan, slot=slot)
        if cvec_slots:
            from gmlx.load.cvec_runtime import _model_hidden_and_layers

            loaded_cvecs = []
            n_layer, n_embd = _model_hidden_and_layers(trunk, config)
            for path, sha256 in cvec_slots:
                try:
                    cv = load_control_vector(
                        path,
                        base_arch=arch,
                        n_layer=n_layer,
                        n_embd=n_embd,
                        layer_range=cvec_layer_range,
                    )
                except (OSError, ValueError) as e:
                    raise Refusal(f"--control-vector {path}: {e}") from None
                if cv.sha256 != sha256:
                    raise Refusal(f"--control-vector {path}: the file changed "
                                  "after the run started")
                loaded_cvecs.append((cv, 1.0))
            install_control_vectors(
                trunk,
                loaded_cvecs,
                base_arch=str(arch or ""),
                config=config,
                mode="rows",
                slot_offset=len(slots),
                apply_modes=(cvec_apply_mode,) * len(loaded_cvecs),
            )
        lora_rows.ensure_rows(len(slots) + len(cvec_slots))
    _apply_placement(ns, model)
    return model, ns


@contextlib.contextmanager
def _resident_wire(model, args):
    """The wired limit for a resident model on the GPU, put back after."""
    from gmlx.device import cpu_default_device
    from gmlx.distill.teacher import experts_streaming
    from gmlx.memory import ceiling as _ceiling
    from gmlx.memory import limits as _limits

    streamed = _streams(args) or experts_streaming(model)
    key = None
    if not streamed and not cpu_default_device():
        ws = _ceiling.working_set_bytes()
        if ws is not None:
            try:
                key = object()
                _limits.hold_wired_limit(key, int(ws), holder="kld")
            except Exception:  # noqa: BLE001 - no device limit to set
                key = None
    try:
        yield
    finally:
        if key is not None:
            _limits.release_wired_limit(key)


def _release(model, path: str) -> None:
    """Close the model's streaming install (prefetcher, feeders, arena,
    weight pin) and sweep its page cache, before the next model loads."""
    from gmlx.stream.installs import release
    from gmlx.stream.pagecache import release_streaming_for

    release(model)
    release_streaming_for(path)


def _unload() -> None:
    import mlx.core as mx

    gc.collect()
    mx.clear_cache()


def _check_head(scorer: Scorer, plan: Plan, label: str) -> None:
    from gmlx.distill.head import HEAD_PARITY_TOL

    if scorer.width != plan.width:
        raise Refusal(f"{label}: the model's output width {scorer.width} "
                      f"is not the header's {plan.width}")
    probe = K.chunk_ids(plan.tokens, 0, plan.n_ctx, plan.bos)[:16]
    gap = scorer.parity_gap(probe)
    if not gap <= HEAD_PARITY_TOL:
        raise Refusal(
            f"{label}: the float32 head does not reproduce the model's own "
            f"logits (relative gap {gap:.3f}); this model changes its logits "
            "after the projection in a way gmlx kld does not carry")


def prepare(args) -> tuple[Source, Source, Plan]:
    """(MODEL, reference, plan), from GGUF headers and the adapter files.
    The reference is MODEL without --reference. Raises Refusal before any
    model loads."""
    from gmlx.distill.tokens import logits_width_from_gguf, tokenizer_from_gguf
    from gmlx.load.tokenizer import hf_inner

    if args.ctx < 3:
        raise Refusal("--ctx must be at least 3")
    if args.chunks is not None and args.chunks < 1:
        raise Refusal("--chunks must be at least 1")
    cvecs = getattr(args, "control_vector", None)
    raw_lr = getattr(args, "control_vector_layer_range", None)
    if raw_lr is not None and not cvecs:
        raise Refusal("--control-vector-layer-range requires --control-vector")
    raw_mode = getattr(args, "control_vector_mode", None)
    if raw_mode is not None and not cvecs:
        raise Refusal("--control-vector-mode requires --control-vector")
    cvec_mode = raw_mode or "add"
    try:
        cvec_lr = resolve_layer_range(raw_lr)
    except ValueError as e:
        raise Refusal(str(e)) from None
    if not args.reference and not args.adapter and not cvecs:
        raise Refusal("give --reference FILE, the GGUF to score MODEL "
                      "against, or --adapter / --control-vector points to "
                      "score against MODEL, or both")
    model = resolve_model(args.model, args.config)
    if model is None:
        raise Refusal(f"no such file or config model: {args.model}")
    ref = model
    if args.reference:
        ref = resolve_model(args.reference, args.config)
        if ref is None:
            raise Refusal(f"--reference: no such file or config model: "
                          f"{args.reference}")
    model_path, ref_path = model.path, ref.path
    raw_texts = [args.text] if isinstance(args.text, str) else list(args.text)
    text_paths: list[str] = []
    seen_texts: set[str] = set()
    for raw in raw_texts:
        tp = os.path.abspath(os.path.expanduser(raw))
        if tp in seen_texts:
            raise Refusal(f"--text: {raw} is given twice")
        seen_texts.add(tp)
        text_paths.append(tp)
    loaded_texts: list[tuple[str, str]] = []
    for tp in text_paths:
        try:
            loaded_texts.append((tp, K.read_text(tp)))
        except (OSError, ValueError) as e:
            raise Refusal(f"--text: {e}") from None
    ref_tok = tokenizer_from_gguf(ref_path)
    tok = tokenizer_from_gguf(model_path)
    for label, t in (("--reference", ref_tok), ("MODEL", tok)):
        # llama-perplexity asserts the vocabulary adds no EOS.
        if getattr(hf_inner(t), "_gguf_add_eos_token", False) is True:
            raise Refusal(f"{label}: the vocabulary adds EOS to each text "
                          "(tokenizer.ggml.add_eos_token), which "
                          "llama-perplexity does not score")
    width = logits_width_from_gguf(ref_path)
    model_width = logits_width_from_gguf(model_path)
    text_plans: list[TextPlan] = []
    multi_text = len(loaded_texts) > 1
    for idx, (tp, content) in enumerate(loaded_texts):
        ref_ids, bos = tokenize(ref_tok, content)
        ids, model_bos = tokenize(tok, content)
        if idx == 0:
            why = tokenizer_mismatch(ref_tok, tok, width, model_width,
                                     ref_ids, ids)
            if why is None and bos != model_bos:
                why = f"the BOS tokens differ ({bos!r} vs {model_bos!r})"
        elif ref_ids.shape != ids.shape or not np.array_equal(ref_ids, ids):
            why = "the text tokenizes differently"
        elif bos != model_bos:
            why = f"the BOS tokens differ ({bos!r} vs {model_bos!r})"
        else:
            why = None
        if why:
            prefix = f"{os.path.basename(tp)}: " if multi_text else ""
            raise Refusal(f"{prefix}the reference and MODEL tokenizers do not match: "
                          f"{why}")
        try:
            n_chunk = K.chunk_count(len(ref_ids), args.ctx, args.chunks)
        except ValueError as e:
            prefix = f"{os.path.basename(tp)}: " if multi_text else ""
            raise Refusal(f"{prefix}{e}") from None
        text_plans.append(TextPlan(path=tp, tokens=ref_ids, bos=bos,
                                   n_chunk=n_chunk))
    if cvecs:
        slots, cvec_slots, points = adapter_points(
            args.adapter, model_path, with_bare=bool(args.reference),
            cvec_items=cvecs, cvec_layer_range=cvec_lr)
    else:
        slots, points = adapter_points(args.adapter, model_path,
                                       with_bare=bool(args.reference))
        cvec_slots = []
    plan = Plan(texts=text_plans, n_ctx=args.ctx, width=width, slots=slots,
                points=points, cvec_slots=cvec_slots,
                cvec_layer_range=cvec_lr, cvec_apply_mode=cvec_mode)
    need_list = [K.reference_bytes(args.ctx, width, tp.n_chunk)
                 for tp in text_plans]
    need = sum(need_list) if args.reference else max(need_list)
    why = check_disk(tempfile.gettempdir(), need)
    if why:
        raise Refusal(why)
    return model, ref, plan


def run(args, emit: Callable[[dict], None],
        log: Callable[[str], None]) -> list[dict]:
    """Both passes over every text. Returns one result record per (text,
    point); raises Refusal when the command refuses the run."""
    from gmlx import lora_rows

    model_src, ref_src, plan = prepare(args)
    model_path, ref_path = model_src.path, ref_src.path
    separate = bool(args.reference)
    tmpdir = tempfile.gettempdir()
    multi = len(plan.texts) > 1

    def progress_for(tp: TextPlan) -> Progress:
        def _progress(stage: str, chunk: int, total: int) -> None:
            rec: dict[str, Any] = {"event": "progress", "stage": stage,
                                   "chunk": chunk, "chunks": total}
            if multi:
                rec["text"] = tp.path
            emit(rec)
        return _progress

    ref_files: list[str] = []
    n_files = len(plan.texts) if separate else 1
    try:
        for _ in range(n_files):
            fd, path = tempfile.mkstemp(prefix="gmlx-kld-", suffix=".logp",
                                        dir=tmpdir)
            os.close(fd)
            ref_files.append(path)
        with lora_rows.bind(point_registry(plan.points)):
            all_sums = _passes(args, plan, model_src, ref_src, separate,
                               ref_files, progress_for, log)
    finally:
        for path in ref_files:
            with contextlib.suppress(OSError):
                os.unlink(path)
    out = []
    for tp, sums in zip(plan.texts, all_sums):
        for point, s in zip(plan.points, sums):
            mean, mean_unc = s.mean_kld()
            top, top_unc = s.same_top()
            rec = {"event": "result", "model": model_path,
                   "reference": ref_path, "text": tp.path,
                   "adapter": point.adapter, "strength": point.strength,
                   "mean_kld": mean, "mean_kld_unc": mean_unc,
                   "same_top_p": top, "same_top_p_unc": top_unc,
                   "positions": s.count, "chunks": tp.n_chunk,
                   "ctx": args.ctx}
            if point.control_vector is not None:
                rec["control_vector"] = point.control_vector
            out.append(rec)
    return out


def _passes(args, plan: Plan, model_src: Source, ref_src: Source,
            separate: bool, ref_files: list[str],
            progress_for: Callable[[TextPlan], Progress],
            log: Callable[[str], None]) -> list[list[K.KldSums]]:
    """The reference pass into ``ref_files``, then the points, across every
    text in ``plan.texts``. A separate reference unloads before MODEL loads;
    otherwise MODEL bare scores each text's reference and points in one load
    reusing one temporary file."""
    model_path, ref_path = model_src.path, ref_src.path
    if len(plan.texts) == 1:
        log(f"[kld] reference {os.path.basename(ref_path)}: "
            f"{plan.texts[0].n_chunk} chunks of {args.ctx} tokens")
    else:
        total_chunks = sum(tp.n_chunk for tp in plan.texts)
        log(f"[kld] reference {os.path.basename(ref_path)}: "
            f"{len(plan.texts)} texts, {total_chunks} chunks of {args.ctx} "
            "tokens")
    model = scorer = None
    try:
        if separate:
            model, ns = _load(ref_src, args)
            try:
                scorer = Scorer(model, args.ctx)
                _check_head(scorer, plan, "--reference")
                with _resident_wire(model, ns):
                    for tp, ref_file in zip(plan.texts, ref_files):
                        with open(ref_file, "wb") as f:
                            score_reference(scorer, tp, plan, f,
                                            progress_for(tp))
            finally:
                scorer = None
                _release(model, ref_path)
                model = None
                _unload()
        log(f"[kld] model {os.path.basename(model_path)}")
        if plan.cvec_slots:
            model, ns = _load(model_src, args, plan.slots,
                              cvec_slots=plan.cvec_slots,
                              cvec_layer_range=plan.cvec_layer_range,
                              cvec_apply_mode=plan.cvec_apply_mode)
        else:
            model, ns = _load(model_src, args, plan.slots)
        scorer = Scorer(model, args.ctx)
        _check_head(scorer, plan, "MODEL")
        out: list[list[K.KldSums]] = []
        with _resident_wire(model, ns):
            for i, tp in enumerate(plan.texts):
                ref_file = ref_files[i] if separate else ref_files[0]
                prog = progress_for(tp)
                if not separate:
                    with open(ref_file, "wb") as f:
                        score_reference(scorer, tp, plan, f, prog)
                with open(ref_file, "rb") as f:
                    out.append(score_points(scorer, tp, plan, f, prog))
        return out
    finally:
        scorer = None
        if model is not None:
            _release(model, model_path)
            model = None
            _unload()


def _label(result: dict) -> str:
    if result.get("control_vector") is not None:
        return f"{os.path.basename(result['control_vector'])}:{result['strength']:g}"
    if result.get("adapter") is None:
        return "MODEL"
    return f"{os.path.basename(result['adapter'])}:{result['strength']:g}"


def format_table(results: list[dict]) -> str:
    first = results[0]
    groups: list[tuple[str | None, list[dict]]] = []
    for r in results:
        t = r.get("text")
        if not groups or groups[-1][0] != t:
            groups.append((t, [r]))
        else:
            groups[-1][1].append(r)
    w = max(8, *(len(_label(r)) + 2 for r in results))
    lines = [
        f"model:      {first['model']}",
        f"reference:  {first['reference']}",
    ]
    multi = len(groups) > 1
    for idx, (text_path, rows) in enumerate(groups):
        head = rows[0]
        if multi:
            if idx:
                lines.append("")
            lines.append(f"text:       {text_path}")
        lines += [
            f"scored:     {head['positions']} positions in {head['chunks']} "
            f"chunks of {head['ctx']} tokens",
            "",
            f"{'point':<{w}}{'Mean KLD':<23}Same top p",
        ]
        for r in rows:
            lines.append(
                f"{_label(r):<{w}}{r['mean_kld']:.6f} +/- {r['mean_kld_unc']:.6f}"
                f"  {100 * r['same_top_p']:.3f} +/- "
                f"{100 * r['same_top_p_unc']:.3f} %")
    return "\n".join(lines)


def parse_args(argv: list[str], prog: str = "gmlx kld") -> argparse.Namespace:
    """The parsed flags, with the set the user passed in ``_explicit``, so
    a config entry never overrides a typed flag."""
    from .cli import _explicit_dests

    parser = build_parser(prog)
    args = parser.parse_args(argv)
    args._explicit = _explicit_dests(parser, argv)
    return args


def kld(
    model: str | os.PathLike[str],
    texts: str | os.PathLike[str] | list[str | os.PathLike[str]] | tuple[str | os.PathLike[str], ...],
    *,
    adapters: str | os.PathLike[str] | list[str | os.PathLike[str]] | tuple[str | os.PathLike[str], ...] | None = None,
    control_vectors: str | os.PathLike[str] | list[str | os.PathLike[str]] | tuple[str | os.PathLike[str], ...] | None = None,
    control_vector_layer_range: tuple[int, int] | None = None,
    control_vector_mode: str | None = None,
    reference: str | os.PathLike[str] | None = None,
    ctx: int = 512,
    chunks: int | None = None,
    config: str | os.PathLike[str] | None = None,
    log_fn: Callable[[str], None] | None = None,
    progress_fn: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Score KL divergence and same-top-p agreement in one model load.

    Matches ``gmlx kld`` and returns one result dict per ``(text, point)``
    with ``mean_kld``, ``mean_kld_unc``, ``same_top_p``, ``same_top_p_unc``,
    ``positions``, ``chunks``, ``ctx``, ``adapter``, ``strength``,
    ``reference``, and ``text``. Each adapter or control-vector entry accepts
    ``PATH`` or ``PATH:STRENGTH``. Raises ``Refusal`` on invalid inputs.
    """
    import io

    text_list = [texts] if isinstance(texts, (str, os.PathLike)) else list(texts)
    if not text_list:
        raise Refusal("at least one text path is required")
    argv: list[str] = []
    for t in text_list:
        argv.append(f"--text={os.fspath(t)}")
    if reference is not None:
        argv.append(f"--reference={os.fspath(reference)}")
    if ctx is not None:
        argv.append(f"--ctx={ctx}")
    if chunks is not None:
        argv.append(f"--chunks={chunks}")
    if config is not None:
        argv.append(f"--config={os.fspath(config)}")
    adapter_list = (
        ()
        if adapters is None
        else (
            [adapters]
            if isinstance(adapters, (str, os.PathLike))
            else list(adapters)
        )
    )
    for ad in adapter_list:
        argv.append(f"--adapter={os.fspath(ad)}")
    cvec_list = (
        ()
        if control_vectors is None
        else (
            [control_vectors]
            if isinstance(control_vectors, (str, os.PathLike))
            else list(control_vectors)
        )
    )
    for cv in cvec_list:
        argv.append(f"--control-vector={os.fspath(cv)}")
    if control_vector_layer_range is not None:
        if (
            isinstance(control_vector_layer_range, (str, bytes))
            or not isinstance(control_vector_layer_range, (list, tuple))
            or len(control_vector_layer_range) != 2
        ):
            raise Refusal(
                "control_vector_layer_range must be a 2-tuple of (lo, hi) integers"
            )
        lo, hi = control_vector_layer_range
        argv.extend(["--control-vector-layer-range", str(lo), str(hi)])
    if control_vector_mode is not None:
        argv.append(f"--control-vector-mode={control_vector_mode}")
    argv.extend(["--", os.fspath(model)])

    err_buf = io.StringIO()
    try:
        with contextlib.redirect_stderr(err_buf):
            args = parse_args(argv, prog="gmlx.kld")
    except SystemExit as exc:
        msg = err_buf.getvalue().strip() or f"invalid kld arguments (exit {exc.code})"
        raise Refusal(msg.splitlines()[-1].removeprefix("gmlx.kld: error: ")) from None
    emit = progress_fn or (lambda _rec: None)
    log = log_fn or (lambda _msg: None)
    return run(args, emit, log)


def cmd_kld(argv: list[str], prog: str = "gmlx kld") -> int:
    args = parse_args(argv, prog)
    out = sys.stdout

    def emit(rec: dict) -> None:
        if args.json:
            out.write(json.dumps(rec) + "\n")
            out.flush()
        elif rec["event"] == "progress":
            label = (f" ({os.path.basename(rec['text'])})"
                     if "text" in rec else "")
            print(f"[kld] {rec['stage']}{label}: chunk {rec['chunk']}/"
                  f"{rec['chunks']}", file=sys.stderr, flush=True)

    def log(msg: str) -> None:
        print(msg, file=sys.stderr, flush=True)

    # In JSON mode stdout carries only the JSON lines.
    redirect = (contextlib.redirect_stdout(sys.stderr) if args.json
                else contextlib.nullcontext())
    try:
        with redirect:
            results = run(args, emit, log)
    except Refusal as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.json:
        for r in results:
            emit(r)
    else:
        print(format_table(results))
    return 0
