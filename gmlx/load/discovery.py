"""GGUF directory discovery - header-only classification + id synthesis.

Walks one or more directories, reads each GGUF's *header* (architecture +
``nextn_predict_layers``, never tensor data), and classifies it as a servable
**model**, a VLM **mmproj** companion, or an assistant **drafter**. Synthesizes a
friendly, deterministic id from each model's filename, pairs sibling mmproj files
(or a parent folder's, over quant folders of one model) into VLM entries, and
emits a starter YAML config.

Classification (header-only):

- ``general.architecture == "clip"`` (or a ``mmproj*`` filename) -> **mmproj**:
  a VLM companion, not a standalone model.
- arch is an assistant shape (``gemma4_assistant`` / ``gemma4-assistant`` /
  ``gemma4_mtp``, or carries a target-backbone field) -> **drafter**: a
  speculative-decoding companion, never a standalone model. A drafter pairs
  into a sibling model as its ``draft_gguf`` (see :func:`_drafter_targets`).
- ``<arch>.nextn_predict_layers > 0`` -> a **native-head MTP** model (the drafter
  lives inside the target GGUF; ``speculative: auto`` enables it).
- otherwise -> a plain text **model**.

Reuses :func:`preflight.find_split_shards` (sharded-model collapse) and the
dual-mode GGUF KV readers from :mod:`config_synth`, so the same value access works
on a live ``GGUFReader`` or a plain metadata dict (the latter keeps this CPU-testable).
"""

from __future__ import annotations

import contextlib
import contextvars
import errno
import fnmatch
import os
import re
import sys
from dataclasses import dataclass

from gmlx import DOCS_URL
from gmlx.textfmt import plural_s
import gmlx.gen.profiles as _family_profiles
from gmlx.config import DiscoverSpec, ModelCfg
from .config_synth import GGUF_ARCH_TO_MODEL_TYPE, supported_arches
from .gguf_meta import read_int, read_string
from .preflight import find_split_shards
from .preflight import is_first_shard as _is_first_shard
from .preflight import shard_names as _shard_names
from .preflight import strip_shard_suffix as _strip_shard_suffix
from . import arch_table as _arch_table

# Set while a scan runs that prints none of its lines (``quiet``).
_QUIET = contextvars.ContextVar("gmlx_discover_quiet", default=False)


@contextlib.contextmanager
def quiet():
    """The scans run in this block, on this thread, print none of their
    ``[discover]`` lines."""
    token = _QUIET.set(True)
    try:
        yield
    finally:
        _QUIET.reset(token)


def _say(*args, **kw) -> None:
    """``print``, unless a ``quiet`` block runs."""
    if not _QUIET.get():
        print(*args, **kw)


# Set while the companion searches see files as if in place (``as_if``):
# their paths, and the file each header is read from.
_AS_IF: contextvars.ContextVar[dict | None] = contextvars.ContextVar(
    "gmlx_discover_as_if", default=None)
# Set while the scans and searches record the errors they meet (``recording``).
_MET: contextvars.ContextVar[list | None] = contextvars.ContextVar(
    "gmlx_discover_met", default=None)


@contextlib.contextmanager
def as_if(extra: dict):
    """The companion searches run in this block, on this thread, list each
    path of ``extra`` in its folder and read its header from the file the
    path maps to, as :func:`scan_dirs` lists its ``extra``. A path is
    known by its folder, matched as :func:`parts_below` matches one: by
    its real path (:func:`_placed`), so a search that reaches the folder
    through a link lists it too, or by file identity, as the folder named
    in another case on a volume that ignores case."""
    token = _AS_IF.set({_placed(p): src for p, src in (extra or {}).items()})
    try:
        yield
    finally:
        _AS_IF.reset(token)


def _placed(path: str) -> str:
    """``path`` in its folder's real path, with its own name kept: how
    :func:`as_if` knows a file that is not in its folder yet."""
    ap = os.path.abspath(os.path.expanduser(path))
    return os.path.join(os.path.realpath(os.path.dirname(ap)), os.path.basename(ap))


def _same_folder(a: str, b: str) -> bool:
    """Whether the real paths ``a`` and ``b`` name one folder: the same
    path, or one file identity."""
    if a == b:
        return True
    try:
        return os.path.samestat(os.stat(a), os.stat(b))
    except OSError:
        return False


def _as_if_names(folder: str) -> list[str]:
    """The names ``as_if`` lists in ``folder``."""
    extra = _AS_IF.get()
    if not extra:
        return []
    here = os.path.realpath(folder)
    return [os.path.basename(p) for p in extra if _same_folder(os.path.dirname(p), here)]


def _as_if_src(path: str) -> str | None:
    """The file ``as_if`` reads ``path`` from, or None when it lists no such
    path."""
    extra = _AS_IF.get()
    if not extra:
        return None
    placed = _placed(path)
    if placed in extra:
        return extra[placed]
    folder, name = os.path.split(placed)
    for p, src in extra.items():
        if os.path.basename(p) == name and _same_folder(os.path.dirname(p), folder):
            return src
    return None


@contextlib.contextmanager
def recording():
    """Yield a list that receives ``(path, OSError)`` for each error that
    the scans and companion searches run in this block, on this thread,
    meet in a folder or a file they list, which they skip as ever: each
    entry that could hold a model they find once it reads. An entry that
    never can is not recorded: a folder where a GGUF file is read, which
    no scan or search reads as one (a flat scan never lists what is in
    it, a recursive one walks it), and a folder other than a scan's root
    that this user can never list (:func:`_unlisted`). A search that
    looks into a folder that is not there meets none."""
    met: list = []
    token = _MET.set(met)
    try:
        yield met
    finally:
        _MET.reset(token)


def _met(path, e: OSError) -> None:
    met = _MET.get()
    if met is not None and e.errno != errno.EISDIR:
        met.append((os.fspath(path), e))


def _unlisted(folder, e: OSError) -> None:
    """Record that ``folder`` cannot be listed (``recording``), unless this
    user can never list it, so that no scan or search of the server ever
    finds a model in it: the system keeps it from every process of the
    user whatever its mode (EPERM: a volume's Spotlight index, a folder
    the privacy settings guard), or another user owns it and its mode
    keeps this one out (EACCES), which only its owner can change. A
    folder of this user's that its mode keeps out is recorded, as chmod
    opens it."""
    if e.errno == errno.EPERM:
        return
    if e.errno == errno.EACCES:
        try:
            if os.stat(folder).st_uid != os.geteuid():
                return
        except OSError:
            pass
    _met(folder, e)


def _names(folder: str, *, looked: bool = True) -> list[str] | None:
    """The sorted names in ``folder``, with those ``as_if`` lists there, or
    None when it cannot be read. The error is recorded (:func:`_unlisted`),
    unless the folder is not there and a search only ``looked`` into it."""
    try:
        names = os.listdir(folder)
    except OSError as e:
        if not (looked and e.errno in (errno.ENOENT, errno.ENOTDIR)):
            _unlisted(folder, e)
        names = None
    added = _as_if_names(folder)
    if added:
        names = list(dict.fromkeys((names or []) + added))
    return None if names is None else sorted(names)

# Assistant-shape drafter arches (a separate GGUF that drafts for a target whose
# hidden size it carries as a "backbone" field). The set is the fast path; the
# backbone-field probe in `_looks_like_drafter` catches future naming.
_DRAFTER_ARCHES = frozenset({"gemma4_assistant", "gemma4-assistant", "gemma4_mtp",
                             "deepseek4-dspark", "hy_v4_dfly2",
                             "dflash"})  # llama.cpp's arch name for DSpark
_BACKBONE_FIELDS = ("backbone_embedding_length", "embedding_length_out",
                    "n_embd_backbone")

# A trailing quant tag on a filename stem: optional UD- (Unsloth) prefix, then a
# K-quant / legacy / IQ / float codec name. Used to strip the tag from the id and
# to disambiguate two ids that collapse to the same base.
_QUANT_TRAILING = re.compile(
    r"[-._]"
    r"(?:UD[-_])?"
    r"(?P<q>"
    r"STQ\d+(?:_[A-Za-z0-9]+)*"
    r"|PTQ\d+(?:_[A-Za-z0-9]+)*"
    r"|PQ\d+(?:_[A-Za-z0-9]+)*"
    r"|IQ\d+(?:_[A-Za-z0-9]+)*"
    r"|Q\d+(?:_[A-Za-z0-9]+)*"
    r"|BF16|FP16|F16|FP32|F32|MXFP4|NVFP4"
    r")$",
    re.IGNORECASE,
)
# Markers stripped from a stem before slugifying the id: kind markers
# (mmproj/assistant/...) plus imatrix provenance (mradermacher `i1`, `imatrix`) -
# that's quant provenance, not part of the model name, and leaving it in splits
# one model's quants across two id prefixes (`...instruct.i1-*` vs `...instruct-*`).
_ID_MARKERS = ("mmproj", "assistant", "draft", "mtp", "dflash2", "dflash",
               "dspark", "gguf", "imatrix", "imat", "i1")
# A trailing parameter-count token (``-27B``, ``_30B-A3B``, `` 1.9B``): a
# basename carrying one needs no ``general.size_label`` appended.
_SIZE_TOKEN_RE = re.compile(r"(?i)[-_ ]\d+(\.\d+)?[bm](-a\d+(\.\d+)?[bm])?$")


# Encoder and embedding architectures, not generative decoders: llama.cpp's
# names, and the names other converters write. A GGUF on one of these, or one
# that sets a pooling type or has an embed, embedding or reranker token in its
# file name, is an embedder or a reranker, not a chat model, so it is never a
# servable model or an mmproj target. The embeddings server checks its GGUF
# with the same list (gmlx.serve.embeddings).
ENCODER_ARCHES = frozenset({
    "bert", "eurobert", "gte", "jina-bert-v2", "jina-bert-v3", "modern-bert",
    "modernbert", "neo-bert", "nomic-bert", "nomic-bert-moe", "roberta",
    "t5encoder", "xlm-roberta",
    "gemma-embedding",   # EmbeddingGemma: gemma3 backbone, runs on the encoder path
    "gemma-embedding2",  # EmbeddingGemma 2: Gemma 4-style encoder with media towers
})
_RERANK_RE = re.compile(r"(?i)(?:^|[-._])rerank(?:er)?(?:[-._]|$)")
_EMBED_RE = re.compile(r"(?i)(?:^|[-._])embed(?:ding)?(?:[-._]|$)")


@dataclass(frozen=True)
class ClassifiedGguf:
    """The header-only verdict for one GGUF file."""
    path: str               # absolute path
    # "model" | "mmproj" | "drafter" | "embedding" | "reranker" | "adapter"
    # | "controlvector" | "asr" | "image-dit" | "image-vae"
    # | "image-dit" | "image-vae"
    kind: str
    arch: str | None
    mtp: bool               # native-head MTP (model kind only)
    quant: str | None    # quant tag from the filename, or None
    loadable: bool          # arch builds a model with no hf override (model kind)
    moe: bool = False       # routed experts present (model kind only)
    name: str | None = None  # general.name, for family refinement (model kind)
    # hidden size; on a drafter, its target's (see `_drafter_hidden_size`);
    # on an mmproj, the text model's it projects to
    n_embd: int | None = None
    # drafter kind: "dflash2" for a DFlash 2 header, else the arch
    drafter_kind: str | None = None
    # base-model ids the header declares (general.basename + size_label,
    # general.base_model.0.name), slugged like filename ids; `general.name`
    # is deliberately not one (it names the file, not the base model).
    # On an mmproj, the model it was converted from.
    declared: tuple = ()
    # On a ``dflash`` drafter, the container its tensors name
    # (arch_table.dflash_container), or None when unknown.
    container: str | None = None
    # The NeMo checkpoint id of a Nemotron speech model or its encoder
    # (``nemo_speech.checkpoint_id``), which pairs the two.
    speech_checkpoint: str | None = None
    # On an mmproj, the projector types its header declares
    # (``clip.vision.projector_type``, ``clip.audio.projector_type``).
    projectors: tuple = ()
    # A decision model (``gmlx.load.decision``): it answers on
    # /v1/systemone and never chats (model kind only).
    decision: bool = False


# Classification
def is_drafter_arch(arch: str | None) -> bool:
    """Whether ``arch`` names a draft/assistant model - a speculative-decoding
    companion for a target model, never a standalone servable model. An MTP
    module arch ends ``_mtp`` (gemma4_mtp, deepseek4_mtp_support) or ``-mtp``
    (qwen4exp-mtp)."""
    if arch in _DRAFTER_ARCHES:
        return True
    return bool(arch) and ("assistant" in arch or "_mtp" in arch
                           or "-mtp" in arch)


def declared_base_ids(meta, *, drafter: bool = False) -> tuple:
    """The base-model ids a GGUF header declares, as filename-style slugs.
    ``general.basename`` gets ``general.size_label`` appended when it carries
    no size token of its own (bartowski's ``Muse-Glimmer`` + ``30B``), so it
    meets the drafter's ``Muse-Glimmer-30B`` on equal terms. A drafter's
    size label can give its own size (Inkling-2-Mini's DSpark says 318M)
    as well as its target's, so a ``drafter`` also declares the bare
    basename."""
    out: list[str] = []
    base = read_string(meta, "general.basename")
    if base:
        size = read_string(meta, "general.size_label")
        if size and not _SIZE_TOKEN_RE.search(base):
            out.append(f"{base}-{size}")
            if drafter:
                out.append(base)
        else:
            out.append(base)
    base_model = read_string(meta, "general.base_model.0.name")
    if base_model:
        out.append(base_model)
    ids: list[str] = []
    for raw in out:
        slug, _q = derive_id(raw)
        if slug and slug != "model" and slug not in ids:
            ids.append(slug)
    return tuple(ids)


def _drafter_kind(meta, arch: str | None) -> str | None:
    if (read_int(meta, "dflash.selector_top_k") or 0) > 0:
        return "dflash2"
    return arch


def _looks_like_drafter(meta, arch: str | None) -> bool:
    if is_drafter_arch(arch):
        return True
    # A supported main-model arch is never a drafter, whatever backbone-style
    # fields it declares (deepseek4 carries ``embedding_length_out`` for the
    # hyper-connection width since the Vision-Exp conversions).
    if arch and arch not in supported_arches():
        for suf in _BACKBONE_FIELDS:
            if read_int(meta, f"{arch}.{suf}") is not None:
                return True
    return False


def _hidden_size(meta, arch: str | None) -> int | None:
    """The hidden size that ``arch`` declares, or ``None`` if it declares none."""
    return read_int(meta, f"{arch}.embedding_length") if arch else None


def _drafter_hidden_size(meta, arch: str | None) -> int | None:
    """The hidden size of the target model for this drafter: its backbone
    field, else its own size (a gemma4 assistant declares both, and they
    differ; a DSpark sidecar declares neither)."""
    if arch:
        for suf in _BACKBONE_FIELDS:
            v = read_int(meta, f"{arch}.{suf}")
            if v:
                return v
    return _hidden_size(meta, arch)


def embedding_kind(meta, basename: str, arch: str | None) -> str | None:
    """``"reranker"`` / ``"embedding"`` if this GGUF is an encoder-style retrieval
    model rather than a generative chat model, else ``None``. Signals (any one):
    a reranker or embedding token in the file name, an encoder architecture, or a
    ``<arch>.pooling_type`` >= 1 (llama.cpp sets it on embedding conversions;
    ``0`` = none = a normal decoder)."""
    if _RERANK_RE.search(basename):
        return "reranker"
    if _EMBED_RE.search(basename):
        return "embedding"
    if arch in ENCODER_ARCHES:
        return "embedding"
    if arch and (read_int(meta, f"{arch}.pooling_type") or 0) >= 1:
        return "embedding"
    return None


def _classify_meta(
    meta, *, basename: str, path: str, mtp_only: bool = False,
    container: str | None = None,
    n_embd: int | None = None,
) -> ClassifiedGguf:
    """Classify from already-read metadata (a live ``GGUFReader`` or a plain dict).
    Split out so the verdict logic is exercised without a real GGUF on disk.
    ``mtp_only``: the caller probed the tensor table and found a NextN/MTP
    sidecar (nextn blocks without a trunk) - classified as a drafter.
    ``container``: the ``dflash`` container the caller read off the tensor
    table. ``n_embd``: optional drafter hidden width read off the tensor table
    when the header omits an ``embedding_length`` key."""
    arch = read_string(meta, "general.architecture")
    quant = quant_tag(basename)
    ap = os.path.abspath(path)

    speech_checkpoint = read_string(meta, "nemo_speech.checkpoint_id")
    if arch in _arch_table.NATIVE_ASR_ENCODER_ARCHES:
        return ClassifiedGguf(ap, "mmproj", arch, False, quant, False,
                              n_embd=read_int(meta, "pee.fusion.proj_dim"),
                              declared=declared_base_ids(meta),
                              speech_checkpoint=speech_checkpoint)
    if arch == "clip" or basename.lower().startswith("mmproj"):
        # The projection width is the text model's hidden size in a file
        # that llama.cpp's mmproj converter wrote, which sets general.type.
        # Its older LLaVA converter stores CLIP's own width there (768).
        width = (read_int(meta, "clip.vision.projection_dim")
                 if read_string(meta, "general.type") == "mmproj" else None)
        projectors = tuple(
            t for t in (read_string(meta, "clip.vision.projector_type"),
                        read_string(meta, "clip.audio.projector_type")) if t)
        return ClassifiedGguf(ap, "mmproj", arch, False, quant, False,
                              n_embd=width, declared=declared_base_ids(meta),
                              projectors=projectors)
    # A LoRA adapter (`gmlx train` / llama.cpp export) carries its base model's
    # `general.architecture`, so without this check it classifies as a loadable
    # chat model and serves a phantom id that 500s on request.
    if (read_string(meta, "general.type") == "adapter"
            or read_string(meta, "adapter.type") is not None):
        return ClassifiedGguf(ap, "adapter", arch, False, quant, False)
    # A llama.cpp control vector carries `general.architecture = "controlvector"`
    # (and no `general.type`); classify it before the model fallback so folder
    # discovery never registers it as a chat model.
    if arch == "controlvector" or read_string(meta, "general.type") == "controlvector":
        return ClassifiedGguf(ap, "controlvector", arch, False, quant, False,
                              n_embd=n_embd)
    if _looks_like_drafter(meta, arch) or mtp_only:
        return ClassifiedGguf(ap, "drafter", arch, False, quant, False,
                              n_embd=_drafter_hidden_size(meta, arch) or n_embd,
                              drafter_kind=_drafter_kind(meta, arch),
                              declared=declared_base_ids(meta, drafter=True),
                              container=container)
    if read_string(meta, "general.type") == "vae" or arch == "autoencoder":
        return ClassifiedGguf(ap, "image-vae", arch, False, quant, False)
    if arch in _arch_table.ASR_ARCHES:
        return ClassifiedGguf(ap, "asr", arch, False, quant, False)
    emb = embedding_kind(meta, basename, arch)
    if emb:
        return ClassifiedGguf(ap, emb, arch, False, quant, False)

    nextn = read_int(meta, f"{arch}.nextn_predict_layers") if arch else None
    mtp = bool(nextn and nextn > 0)
    experts = read_int(meta, f"{arch}.expert_count") if arch else None
    loadable = bool(arch) and arch in supported_arches()
    if not loadable and _image_dit_arch(arch):
        return ClassifiedGguf(ap, "image-dit", arch, False, quant, False)
    from .decision import decision_header

    return ClassifiedGguf(ap, "model", arch, mtp, quant, loadable,
                          moe=bool(experts and experts > 0),
                          name=read_string(meta, "general.name"),
                          n_embd=_hidden_size(meta, arch),
                          declared=declared_base_ids(meta),
                          speech_checkpoint=speech_checkpoint,
                          decision=decision_header(meta))


def _image_dit_arch(arch: str | None) -> bool:
    """Whether an arch that no chat class builds is an image DiT's. Only
    such a file reads the image tables, so a folder of chat models never
    imports gmlx.image."""
    if arch is None:
        return False
    from gmlx.image.catalog import image_arches
    return arch in image_arches()


def _probe_mtp_only(path: str, kv, strict: bool = False) -> bool:
    """True when ``path`` is a NextN/MTP sidecar (llama.cpp ``mtp-*.gguf``,
    e.g. nemotron_h_moe): it carries the SAME arch + metadata as its base
    model, differing only in the tensor table (nextn block, no trunk). Probe
    blk.0 - the same tell llama.cpp's loader uses - so the sidecar lists as
    a drafter, not as a phantom servable model. The tensor-table scan runs
    only on the rare nextn-carrying files; classification stays header-cheap
    elsewhere."""
    arch = read_string(kv, "general.architecture")
    if not arch or (read_int(kv, f"{arch}.nextn_predict_layers") or 0) <= 0:
        return False
    from .headerscan import scan_gguf
    try:
        names = {t.name for t in scan_gguf(path, include_tensors=True).tensors}
    except Exception:
        if strict:
            raise
        return False
    return (any(".nextn." in n for n in names)
            and not any(n.startswith("blk.0.") for n in names))


def carries_nextn_block(path: str) -> bool:
    """Whether the model file at ``path`` (every shard of a split set)
    carries ``nextn.*`` tensors. The header key alone can outlive them: a
    quant may strip the head. Tensor tables only."""
    from .headerscan import scan_gguf

    try:
        shards = find_split_shards(path)
    except Exception:
        return False
    for shard in reversed(shards):  # the head is in the last blocks
        try:
            tensors = scan_gguf(shard, include_tensors=True).tensors
        except Exception:
            return False
        if any(".nextn." in t.name for t in tensors):
            return True
    return False


def _head_beats_drafter(dr: ClassifiedGguf, c: ClassifiedGguf) -> bool:
    """A target whose own file carries its MTP head drafts with it: a
    companion beside it does not pair (:data:`arch_table.IN_FILE_HEAD_MODEL_TYPES`),
    except a DFlash 2 drafter, which pairs over any incumbent."""
    if not c.mtp or dr.drafter_kind == "dflash2":
        return False
    model_type = GGUF_ARCH_TO_MODEL_TYPE.get(c.arch or "")
    return (model_type in _arch_table.IN_FILE_HEAD_MODEL_TYPES
            and carries_nextn_block(c.path))


_DSPARK_NORM_TENSORS = (
    "mtp.0.main_norm.weight",
    "mtp.0.attn_norm.weight",
    "mtp.0.ffn_norm.weight",
    "mtp.0.norm.weight",
    "enc.output_norm.weight",
    "output_norm.weight",
    "blk.0.attn_norm.weight",
)


def _probe_drafter_tensors(
    path: str, kv, strict: bool = False
) -> tuple[str | None, int | None]:
    """The ``dflash`` container and, for a DSpark sidecar whose KV omits
    ``embedding_length``, the hidden width read off its 1D norm tensors.
    Other files keep a header-only read."""
    arch = read_string(kv, "general.architecture")
    need_embd = (
        arch in ("dflash", "deepseek4-dspark")
        and not _drafter_hidden_size(kv, arch)
    )
    if arch != "dflash" and not need_embd:
        return None, None
    from .headerscan import scan_gguf
    try:
        tensors = scan_gguf(path, include_tensors=True).tensors
    except Exception:
        if strict:
            raise
        return None, None
    container = (
        _arch_table.dflash_container(t.name for t in tensors)
        if arch == "dflash" else None
    )
    embd = None
    if need_embd:
        by_name = {t.name: t.shape for t in tensors}
        for key in _DSPARK_NORM_TENSORS:
            shape = by_name.get(key)
            if shape and len(shape) == 1 and int(shape[0]) > 0:
                embd = int(shape[0])
                break
    return container, embd


def _why(e: Exception, src: str) -> str:
    """``e``'s words without the path of ``src`` it starts with."""
    text = str(e)
    return text[len(src) + 2:] if text.startswith(f"{src}: ") else text


def classify_gguf(path: str, *, header: str | None = None,
                  strict: bool = False) -> ClassifiedGguf | None:
    """Read ``path``'s header and classify it. ``None`` if it can't be opened/read
    as a GGUF, or its header does not classify, as a value of the wrong type
    (skipped by the scanner, with one line). With ``strict`` either raises a
    ValueError naming the file instead, a scan the memory free cannot hold
    included. Cheap on multi-GB files - header only.
    ``header`` is another path to read the file from, for a file classified
    under a name it does not hold yet; without it, a path ``as_if`` lists
    reads from the file it maps to, as a companion search finds one."""
    from .headerscan import scan_gguf
    src = header or _as_if_src(path) or path
    try:
        kv = scan_gguf(src, include_tensors=False).kv
    except Exception as e:                       # not a GGUF / unreadable
        if strict:
            raise ValueError(f"{os.path.basename(path)}: its header cannot be read: "
                             f"{_why(e, src)}") from e
        if isinstance(e, OSError):
            _met(path, e)
        _say(f"[discover] skipping {path}: {e}", file=sys.stderr)
        return None
    try:
        container, n_embd = _probe_drafter_tensors(src, kv, strict)
        c = _classify_meta(kv, basename=os.path.basename(path), path=path,
                           mtp_only=_probe_mtp_only(src, kv, strict),
                           container=container, n_embd=n_embd)
    except Exception as e:                       # noqa: BLE001 - one odd header
        if strict:
            raise ValueError(f"{os.path.basename(path)}: its header does not classify: "
                             f"{_why(e, src)}") from e
        _say(f"[discover] skipping {path}: its header does not classify: {e}",
             file=sys.stderr)
        return None
    if c.kind == "model" and c.arch is None:
        # Some DiT GGUFs carry no arch; their tensors tell.
        from gmlx.image.preflight import classify as image_kind
        try:
            dit = image_kind(src) == "image_dit"
        except Exception as e:                   # noqa: BLE001 - stays a model
            if strict:
                raise ValueError(f"{os.path.basename(path)}: its tensor table cannot be "
                                 f"read: {_why(e, src)}") from e
            dit = False
        if dit:
            return ClassifiedGguf(c.path, "image-dit", None, False, c.quant,
                                  False)
    return c


# Header-meta cache - the cheap serve-time answer to "what is this GGUF?"
# (arch / general.name / kind / native-MTP), backing family detection at
# registration and run/chat auto-detection. Two tiers: a process memo, and a
# persistent JSON cache keyed by (mtime, size) so repeat startups and SIGHUP
# re-registers are stat-only even for 30-model configs on slow volumes.
_HEADER_MEMO: dict[str, dict | None] = {}
_HEADER_DISK: dict | None = None


def _header_cache_path() -> str:
    cache_home = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(cache_home, "gmlx", "header-meta.json")


def _load_header_cache() -> dict:
    global _HEADER_DISK
    if _HEADER_DISK is None:
        try:
            import json
            with open(_header_cache_path()) as f:
                loaded = json.load(f)
            _HEADER_DISK = loaded if isinstance(loaded, dict) else {}
        except Exception:                        # absent / corrupt: start fresh
            _HEADER_DISK = {}
    return _HEADER_DISK


def _save_header_cache(cache: dict) -> None:
    """Best-effort atomic write; an unwritable cache dir is silently ignored."""
    try:
        import json
        import tempfile
        p = _header_cache_path()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(p), suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(cache, f)
        os.replace(tmp, p)
    except Exception:  # noqa: S110 - best-effort cache write; discovery re-scans next time
        pass


# Model-card sampling embedded in the GGUF header (llama.cpp writes
# `general.sampling.*` from convert-time metadata). Maps header key -> gmlx
# sampling key. These are THIS model's recommended values, so they beat the
# arch-family guess wherever family defaults apply.
_HEADER_SAMPLING_KEYS = (
    ("temp", "temperature"),
    ("temperature", "temperature"),
    ("top_p", "top_p"),
    ("top_k", "top_k"),
    ("min_p", "min_p"),
    ("repeat_penalty", "repetition_penalty"),
)


def _read_sampling(kv) -> dict:
    """Normalizes llama.cpp "disabled" sentinels to mlx-lm's (`top_k: -1` ->
    `0`, `top_p/min_p >= 1` -> `0.0`); a no-op `repeat_penalty: 1` is dropped."""
    from .gguf_meta import read_float
    out: dict = {}
    for hk, sk in _HEADER_SAMPLING_KEYS:
        if sk in out:
            continue
        v = (read_int(kv, f"general.sampling.{hk}") if sk == "top_k"
             else read_float(kv, f"general.sampling.{hk}"))
        if v is None:
            continue
        if sk == "top_k":
            out[sk] = max(v, 0)
        elif sk in ("top_p", "min_p"):
            if v > 0:
                out[sk] = 0.0 if v >= 1 else round(v, 4)
        elif sk == "repetition_penalty":
            if v > 0 and v != 1:
                out[sk] = round(v, 4)
        elif v >= 0:                             # temperature
            out[sk] = round(v, 4)
    return out


def _read_header(path: str, src: str | None = None) -> tuple:
    """The slow path behind :func:`header_meta`: open the GGUF (from
    ``src`` when given) and return ``(ClassifiedGguf, general.name,
    sampling)``. Raises when unreadable."""
    from .headerscan import scan_gguf
    src = src or path
    kv = scan_gguf(src, include_tensors=False).kv
    container, n_embd = _probe_drafter_tensors(src, kv)
    c = _classify_meta(kv, basename=os.path.basename(path), path=path,
                       mtp_only=_probe_mtp_only(src, kv),
                       container=container, n_embd=n_embd)
    return c, read_string(kv, "general.name"), _read_sampling(kv)


def _meta_of(c, name, sampling) -> dict:
    return {"arch": c.arch, "name": name, "kind": c.kind, "mtp": c.mtp,
            "sampling": sampling, "drafter_kind": c.drafter_kind,
            "declared": list(c.declared),
            "speech_checkpoint": c.speech_checkpoint,
            "decision": c.decision,
            "n_embd": c.n_embd,
            "container": c.container}


_HEADER_CACHE_V = 9
_HEADER_META_KEYS = ("arch", "name", "kind", "mtp", "sampling",
                     "drafter_kind", "declared", "speech_checkpoint",
                     "decision", "n_embd", "container")


def header_meta(path: str) -> dict | None:
    """``{"arch", "name", "kind", "mtp", "sampling", "drafter_kind",
    "declared", "speech_checkpoint", "decision", "n_embd", "container"}``
    from a GGUF's header, or ``None`` when the file is missing/unreadable.
    Unlike :func:`classify_gguf` this is **silent** on failure - registration
    over a config that references a not-yet-pulled file must not spam stderr.
    A sharded model's configured path is its first shard, which carries the
    full KV block, so a plain read of the given path suffices. A path
    ``as_if`` lists reads from its file, uncached; a file that cannot be
    read is recorded (``recording``)."""
    ap = os.path.abspath(os.path.expanduser(path))
    src = _as_if_src(ap)
    if src is not None:
        try:
            return _meta_of(*_read_header(ap, src))
        except Exception:                        # noqa: BLE001 - as header_meta
            return None
    if ap in _HEADER_MEMO:
        return _HEADER_MEMO[ap]
    try:
        st = os.stat(ap)
    except OSError as e:
        _met(ap, e)
        return None                              # not memoized: it may appear later
    disk = _load_header_cache()
    ent = disk.get(ap)
    # v3 adds the declared base ids; v4 the speech companion kind; v5 the
    # speech encoder kind and the NeMo checkpoint id; v6 the decision mark;
    # v7 a drafter's bare basename among its declared ids; v8 the drafter
    # kind of a ``-mtp`` arch; v9 hidden width and dflash container.
    if (isinstance(ent, dict) and ent.get("mtime") == int(st.st_mtime)
            and ent.get("size") == st.st_size and ent.get("v") == _HEADER_CACHE_V):
        meta = {k: ent.get(k) for k in _HEADER_META_KEYS}
        _HEADER_MEMO[ap] = meta
        return meta
    try:
        c, name, sampling = _read_header(ap)
    except OSError as e:
        _met(ap, e)
        return None                              # not memoized: it may pass
    except Exception:
        _HEADER_MEMO[ap] = None                  # unreadable-as-GGUF is stable
        return None
    meta = _meta_of(c, name, sampling)
    _HEADER_MEMO[ap] = meta
    disk[ap] = {"mtime": int(st.st_mtime), "size": st.st_size,
                "v": _HEADER_CACHE_V, **meta}
    _save_header_cache(disk)
    return meta


def header_sampling(path) -> dict:
    """The GGUF's embedded model-card sampling (``general.sampling.*``), mapped
    to gmlx sampling keys. ``{}`` when absent/unreadable/not-a-local-file."""
    if not path or str(path).startswith("hf:"):
        try:
            from gmlx.config import resolve_path
            path = resolve_path(str(path), [])
        except Exception:
            return {}
    meta = header_meta(str(path))
    return dict(meta.get("sampling") or {}) if meta else {}


def find_mtp_companion(
    path: str,
    drafter_arch: str | tuple | None = None,
    *,
    model_type: str | None = None,
) -> str | None:
    """Path of an MTP drafter GGUF (arch in ``drafter_arch``) beside ``path``,
    or ``None``. ``drafter_arch`` defaults to every arch in
    :data:`arch_table.MTP_DRAFTER_ARCHES`; a caller that knows the target
    model type passes that row instead (see :func:`arch_table.drafter_arches`).

    The search covers the model's own folder, then an ``MTP/`` folder inside
    it, then an ``MTP/`` folder beside it (and the parent folder itself when
    the model sits in a quant subfolder), where a Hugging Face repo that
    keeps its quants in subfolders puts the heads. A file with a loadable
    model arch counts only when its tensor table marks it as a NextN
    sidecar, so the target's own shards never match. Header-only peeks
    through :func:`header_meta`'s stat-validated cache. Earlier arches in
    the tuple win over later ones (dspark over legacy nextn); within an
    arch, the nearer folder wins, then the lexically first name. Checks
    ``model_type`` when given, else the target header's arch."""
    if drafter_arch is None:
        drafter_arch = tuple(dict.fromkeys(
            a for row in _arch_table.MTP_DRAFTER_ARCHES.values() for a in row))
    arches = (drafter_arch,) if isinstance(drafter_arch, str) else tuple(drafter_arch)
    ap = os.path.abspath(os.path.expanduser(path))
    parent = os.path.dirname(ap)
    folders = [parent, os.path.join(parent, "MTP"),
               os.path.join(os.path.dirname(parent), "MTP")]
    if quant_tag(f"x-{os.path.basename(parent)}.gguf") is not None:
        folders.append(os.path.dirname(parent))
    return _pick_drafter(folders, arches, ap, model_type=model_type)


def _meta_target_ids(meta: dict | None) -> set:
    if not meta:
        return set()
    ids = set(meta.get("declared") or ())
    name = meta.get("name")
    if name:
        slug, _q = derive_id(name)
        if slug and slug != "model":
            ids.add(slug)
    return ids


def _pick_drafter(
    folders, arches: tuple, ap: str, *, check_declared: bool = True,
    model_type: str | None = None,
) -> str | None:
    """The best drafter GGUF of ``arches`` in ``folders`` that fits ``ap``:
    earlier arches win, then earlier folders, then the lexically first name.
    Checks ``model_type`` when the caller resolved one (e.g. ``--arch``),
    falling back to the target header's arch otherwise."""
    target = header_meta(ap)
    t_arch = target.get("arch") if target else None
    t_embd = target.get("n_embd") if target else None
    t_decl = target.get("declared") or () if target else ()
    t_ids = _meta_target_ids(target)
    best: tuple[int, str] | None = None
    for folder in dict.fromkeys(folders):
        names = _names(folder)
        if names is None:
            continue
        for name in names:
            if not name.endswith(".gguf"):
                continue
            p = os.path.join(folder, name)
            if p == ap:
                continue
            meta = header_meta(p)
            arch = meta.get("arch") if meta else None
            if arch not in arches:
                continue
            if arch in supported_arches() and meta.get("kind") != "drafter":
                continue
            d_decl = meta.get("declared") or ()
            if no_auto_pair(d_decl):
                continue
            if model_type:
                if _arch_table.drafter_serves_type(arch, model_type) is False:
                    continue
                if not _arch_table.container_serves_type(
                        meta.get("container"), model_type):
                    continue
            elif t_arch:
                if _arch_table.drafter_serves(arch, t_arch) is False:
                    continue
                if not _arch_table.container_serves(
                        meta.get("container"), t_arch):
                    continue
            d_embd = meta.get("n_embd")
            if d_embd and t_embd and d_embd != t_embd:
                continue
            if (check_declared and d_decl and t_decl
                    and not (set(d_decl) & t_ids)
                    and not any(t.startswith(f"{d}-")
                                for d in d_decl for t in t_ids)):
                continue
            rank = arches.index(arch)
            if best is None or rank < best[0]:
                best = (rank, p)
            if rank == 0:
                return p
    return best[1] if best else None


def find_sibling_drafter(
    path: str,
    drafter_arch: str | tuple,
    *,
    model_type: str | None = None,
) -> str | None:
    """Path of a drafter GGUF in the sibling repo of ``path``'s repo that
    carries a drafter marker (``<repo>-LiLiCorr-GGUF`` beside
    ``<repo>-GGUF``), or ``None``. Covers the ``<org>__<repo>`` local layout
    and the Hugging Face cache. A target with a native MTP head keeps it, so
    this returns ``None`` for one. Checks ``model_type`` when given, else the
    target header's arch."""
    meta = header_meta(path)
    if meta and meta.get("mtp"):
        return None
    arches = (drafter_arch,) if isinstance(drafter_arch, str) else tuple(drafter_arch)
    ap = os.path.abspath(os.path.expanduser(path))
    return _pick_drafter(_sibling_drafter_folders(ap), arches, ap,
                         check_declared=False, model_type=model_type)


def find_headless_drafter(
    path: str,
    drafter_arch: str | tuple,
    *,
    model_type: str | None = None,
) -> str | None:
    """The drafter of a target with no native MTP head: a NextN sidecar of
    the target's own arch beside it (the head in its own file, as
    llama.cpp's ``mtp-*.gguf``) when ``drafter_arch`` lists that arch, else
    :func:`find_sibling_drafter`. ``None`` for a target with a head. Checks
    ``model_type`` when given, else the target header's arch."""
    meta = header_meta(path)
    if not meta or meta.get("mtp"):
        return None
    arches = (drafter_arch,) if isinstance(drafter_arch, str) else tuple(drafter_arch)
    if model_type:
        sidecar_arches = tuple(
            a for a in arches if GGUF_ARCH_TO_MODEL_TYPE.get(a) == model_type)
    else:
        arch = meta.get("arch")
        sidecar_arches = (arch,) if arch in arches else ()
    if sidecar_arches:
        hit = find_mtp_companion(path, sidecar_arches, model_type=model_type)
        if hit is not None:
            return hit
    return find_sibling_drafter(path, arches, model_type=model_type)


def companion_drafter(model_type: str | None, path: str) -> str | None:
    """The drafter GGUF a load of the model at ``path``, of ``model_type``,
    takes when no drafter is named, or None: for a companion-only family
    (``MTP_COMPANION_AUTO_MODEL_TYPES``) the one :func:`find_mtp_companion`
    finds, for another one with drafter arches the one
    :func:`find_headless_drafter` finds."""
    if model_type not in _arch_table.MTP_COMPANION_AUTO_MODEL_TYPES:
        arches = _arch_table.drafter_arches(model_type) if model_type else ()
        return (find_headless_drafter(path, arches, model_type=model_type)
                if arches else None)
    return find_mtp_companion(
        path, _arch_table.drafter_arches(model_type), model_type=model_type)


def indexer_sidecars(folder: str) -> list[str]:
    """The ``*indexer*.gguf`` files in ``folder``, sorted: the MSA indexer
    sidecars a load of a model there chooses from (the first)."""
    return [os.path.join(folder, n) for n in _names(folder, looked=False) or []
            if not n.startswith(".") and fnmatch.fnmatch(n, "*indexer*.gguf")]


def companion_only(model_type: str | None, path: str) -> bool:
    """Whether a load of the GGUF at ``path``, of ``model_type``, drafts
    only with a companion drafter and refuses without one
    (``MTP_COMPANION_AUTO_MODEL_TYPES``). A file of
    ``IN_FILE_HEAD_MODEL_TYPES`` that carries its head (Qwen4) drafts with
    the head, as the load does."""
    if model_type not in _arch_table.MTP_COMPANION_AUTO_MODEL_TYPES:
        return False
    return not (model_type in _arch_table.IN_FILE_HEAD_MODEL_TYPES
                and carries_nextn_block(path))


def header_model_type(path: str) -> str | None:
    """The model type a load of the GGUF at ``path`` builds, from the arch
    its header names, or None for a missing or unreadable file."""
    from .config_synth import GGUF_ARCH_TO_MODEL_TYPE

    arch = (header_meta(path) or {}).get("arch")
    return GGUF_ARCH_TO_MODEL_TYPE.get(arch or "")


def find_asr_companion(path: str) -> str | None:
    """The speech companion GGUF of the text model at ``path``, or None: one
    in the model's own folder, else one in a sibling repo folder named for
    the model's arch in :data:`arch_table.ASR_COMPANION_REPOS` (any org),
    locally as ``<org>__<repo>`` or in the Hugging Face cache."""
    meta = header_meta(path)
    repo = _arch_table.ASR_COMPANION_REPOS.get(meta.get("arch")) if meta else None
    if repo is None:
        return None
    ap = os.path.abspath(os.path.expanduser(path))
    for folder in [os.path.dirname(ap)] + _asr_repo_folders(ap, repo):
        names = _names(folder)
        if names is None:
            continue
        for name in names:
            p = os.path.join(folder, name)
            if name.endswith(".gguf") and p != ap:
                m = header_meta(p)
                if m and m.get("arch") in _arch_table.ASR_ARCHES:
                    return p
    return None


def is_speech_encoder(path) -> bool:
    """Whether ``path`` is a speech encoder GGUF that feeds a text model's
    embeddings (Nemotron 3.5 Transcribe's)."""
    meta = header_meta(os.path.expanduser(path)) if path else None
    return bool(meta) and meta.get("arch") in _arch_table.NATIVE_ASR_ENCODER_ARCHES


@dataclass(frozen=True)
class Caps:
    """What a projector GGUF gives its text model: image and video input,
    audio input, speech output. ``speech_encoder`` is a Nemotron speech
    encoder, which pairs by checkpoint id."""

    vision: bool = False
    audio_in: bool = False
    speech_out: bool = False
    speech_encoder: bool = False


_NO_CAPS = Caps()
_CAPS_MEMO: dict = {}


def projector_caps(path) -> Caps:
    """The :class:`Caps` of the projector at ``path``, from its header. A
    missing or unreadable file has none."""
    if not path:
        return _NO_CAPS
    ap = os.path.abspath(os.path.expanduser(str(path)))
    try:
        st = os.stat(ap)
    except OSError:
        return _NO_CAPS
    key = (ap, st.st_mtime_ns, st.st_size)
    caps = _CAPS_MEMO.get(key)
    if caps is None:
        from .headerscan import scan_gguf

        try:
            kv = scan_gguf(ap, include_tensors=False).kv
        except Exception:  # noqa: BLE001  not a GGUF
            caps = _NO_CAPS
        else:
            caps = Caps(
                vision=bool(kv.get("clip.has_vision_encoder")),
                audio_in=bool(kv.get("clip.has_audio_encoder")),
                speech_out=bool(kv.get("clip.has_gen_audio_encoder")),
                speech_encoder=kv.get("general.architecture")
                in _arch_table.NATIVE_ASR_ENCODER_ARCHES)
        _CAPS_MEMO[key] = caps
    return caps


def find_speech_encoder(path: str) -> str | None:
    """The speech encoder GGUF in the folder of the text model at ``path``
    whose NeMo checkpoint id is the model's, or None: Nemotron 3.5
    Transcribe ships the two side by side."""
    meta = header_meta(path)
    want = meta.get("speech_checkpoint") if meta else None
    if not want:
        return None
    ap = os.path.abspath(os.path.expanduser(path))
    folder = os.path.dirname(ap)
    if _AS_IF.get() or _MET.get() is not None:
        names = _names(folder, looked=False)
        return None if names is None else _speech_encoder_in(folder, names, ap, want)
    try:
        # Serve resolves a model per request: scan the folder once per change.
        key = (ap, os.stat(folder).st_mtime_ns)
        if key in _SPEECH_PAIRS:
            return _SPEECH_PAIRS[key]
        names = sorted(os.listdir(folder))
    except OSError:
        return None
    _SPEECH_PAIRS[key] = found = _speech_encoder_in(folder, names, ap, want)
    return found


_SPEECH_PAIRS: dict = {}


def _speech_encoder_in(folder: str, names: list, ap: str, want: str):
    for name in names:
        p = os.path.join(folder, name)
        if name.endswith(".gguf") and p != ap:
            m = header_meta(p)
            if (m and m.get("arch") in _arch_table.NATIVE_ASR_ENCODER_ARCHES
                    and m.get("speech_checkpoint") == want):
                return p
    return None


def _asr_repo_folders(ap: str, repo: str) -> list:
    """Folders of ``repo`` under any org beside the repo folder holding
    ``ap``: HF cache snapshots, or ``<org>__<repo>`` (or ``<repo>``)."""
    parts = os.path.normpath(ap).split(os.sep)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i].startswith("models--"):
            root = os.sep.join(parts[:i])
            out = []
            for d in _names(root) or []:
                if d.startswith("models--") and d.lower().endswith("--" + repo.lower()):
                    snaps = os.path.join(root, d, "snapshots")
                    out += [os.path.join(snaps, r) for r in _names(snaps) or []]
            return out
    base = os.path.dirname(os.path.dirname(ap))
    return [os.path.join(base, d) for d in _names(base) or []
            if d.lower() == repo.lower() or d.lower().endswith("__" + repo.lower())]


def _sibling_drafter_folders(ap: str) -> list:
    parts = os.path.normpath(ap).split(os.sep)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i].startswith("models--"):
            root = os.sep.join(parts[:i])
            out = []
            for repo in _marked_repo_names(parts[i]):
                snaps = os.path.join(root, repo, "snapshots")
                revs = _names(snaps) or []
                # The commit main names first, as a cache scan reads it, then
                # the others: a drafter cached only at another commit loads.
                main = _cache_main_commit(os.path.join(root, repo))
                revs.sort(key=lambda r: r != main)
                out += [os.path.join(snaps, r) for r in revs]
            return out
    parent = os.path.dirname(ap)
    return [os.path.join(os.path.dirname(parent), repo)
            for repo in _marked_repo_names(os.path.basename(parent))]


def _cache_main_commit(repo_dir: str) -> str | None:
    """The commit ``refs/main`` names in the Hugging Face cache folder of a
    repo, or None."""
    try:
        with open(os.path.join(repo_dir, "refs", "main")) as fh:
            return fh.read().strip() or None
    except OSError:
        return None


def _marked_repo_names(repo: str) -> list:
    """``repo`` with each drafter marker before its ``-GGUF`` suffix."""
    m = re.search(r"-gguf$", repo, re.IGNORECASE)
    stem, suffix = (repo[:m.start()], repo[m.start():]) if m else (repo, "")
    return [f"{stem}-{marker}{suffix}" for marker in _SIBLING_DRAFTER_MARKERS]


def fill_families(cfg) -> None:
    """Fill each config model's sampling ``family`` (profiles.py key) from its
    GGUF header, in place. Shared by serve registration and the run/chat config
    overlay. An explicit YAML ``family:`` wins; a path that doesn't resolve or
    read (not yet pulled, fake test path) silently stays ``None`` (generic
    defaults). No-op when ``server.family_defaults`` is off. Header reads ride
    the stat-validated cache above, so repeat calls are cheap."""
    if not cfg.family_defaults:
        return
    import gmlx.gen.profiles as _profiles
    from gmlx.config import ConfigError, resolve_path
    for mc in cfg.models.values():
        if mc.family is not None:
            continue
        try:
            path = resolve_path(mc.path, cfg.model_dirs)
        except ConfigError:
            continue
        meta = header_meta(path)
        if meta and meta.get("arch"):
            mc.family = _profiles.detect_family(meta.get("arch"),
                                                meta.get("name"))


# Id derivation
def quant_tag(filename: str) -> str | None:
    """The trailing quant codec in a filename (``Q4_K_S``, ``Q6_K_L``, ``BF16`` ...),
    or ``None``. Split-shard suffix is stripped first."""
    stem = _strip_ext_and_shard(filename)
    m = _QUANT_TRAILING.search(stem)
    return m.group("q").upper() if m else None    # canonical codec case (BF16, Q4_K_S)


def _strip_ext_and_shard(filename: str) -> str:
    name = _strip_shard_suffix(os.path.basename(filename))
    if name.lower().endswith(".gguf"):
        name = name[:-len(".gguf")]
    return name


def _slug(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9.]+", "-", s)           # keep dots (qwen3.6); rest -> '-'
    s = re.sub(r"\.{2,}", ".", s)
    return re.sub(r"-{2,}", "-", s).strip("-.")


def derive_id(filename: str) -> tuple[str, str | None]:
    """Derive a friendly id + the quant tag from a filename. The stem has its
    split suffix, trailing quant tag, and kind markers (mmproj/assistant/...)
    removed, then is lowercased + slugified. Deterministic - same name, same id."""
    stem = _strip_ext_and_shard(filename)
    m = _QUANT_TRAILING.search(stem)
    qtag = m.group("q").upper() if m else None
    if m:
        stem = stem[:m.start()]
    for marker in _ID_MARKERS:
        stem = re.sub(rf"(?i)(?:^|[-._]){marker}(?=[-._]|$)", "-", stem)
    return _slug(stem), qtag


# A leading family + bit-width, e.g. Q4 from Q4_K_M, IQ2 from IQ2_XXS, Q8 from
# Q8_0, BF16 from BF16. Used to compress a codec to its compact id form.
_CODEC_FAMILY = re.compile(r"(?i)^([A-Za-z]+\d+)")


def _id_codecs(filename: str) -> tuple[str, str]:
    """Two slug forms of a filename's trailing quant codec, for id synthesis:
    a compact ``base`` (family + bit width only - ``q4``, ``iq2``, ``q8``,
    ``bf16``) and the ``full`` codec (``q4-k-m``). A leading Unsloth ``UD-``
    recipe marker is preserved on both (``ud-q4`` / ``ud-q4-k-xl``), since UD is a
    distinct recipe, not a size variant. ``("", "")`` if the name has no codec."""
    stem = _strip_ext_and_shard(filename)
    m = _QUANT_TRAILING.search(stem)
    if not m:
        return "", ""
    qtag = m.group("q")                                   # Q4_K_M, IQ2_XXS, BF16
    ud = "ud-" if re.search(r"(?i)UD[-_]$", stem[:m.start("q")]) else ""
    fam = _CODEC_FAMILY.match(qtag)
    base = fam.group(1) if fam else qtag                  # Q4_K_M -> Q4
    return ud + _slug(base), ud + _slug(qtag)


# Directory scan
def parts_below(path: str, folder: str) -> list[str] | None:
    """The names from ``folder`` down to ``path`` when it lies in it: by
    the real path of each, or by file identity, as one folder named in
    another case on a volume that ignores case does; None when it does
    not. A symlink entry inside ``folder`` keeps its location in ``folder``
    while parent-directory symlinks resolve first."""
    stripped = path.rstrip(os.sep) if path != os.sep else path
    if os.altsep:
        stripped = stripped.rstrip(os.altsep) or stripped
    leaf = os.path.basename(stripped)
    if leaf and leaf not in (os.curdir, os.pardir) and os.path.islink(stripped):
        parent = os.path.dirname(stripped) or os.curdir
        real_path = os.path.normpath(os.path.join(os.path.realpath(parent), leaf))
    else:
        real_path = os.path.normpath(os.path.realpath(path))
    real_folder = os.path.normpath(os.path.realpath(folder))
    rel = os.path.relpath(real_path, real_folder)
    if rel != os.pardir and not rel.startswith(os.pardir + os.sep):
        return rel.split(os.sep)
    try:
        folder_st = os.stat(real_folder)
    except OSError:
        return None
    # On case-insensitive volumes, os.path.realpath preserves input casing, so
    # real_path and real_folder can name the same directory even when relpath
    # starts with "..". Walk real_path so relative inputs and <symlink>/..
    # paths resolve before matching.
    try:
        if not os.path.islink(real_path) and os.path.samestat(os.stat(real_path), folder_st):
            return [os.curdir]
    except OSError:
        pass
    parts = [os.path.basename(real_path)]
    d = os.path.dirname(real_path)
    while True:
        try:
            if os.path.samestat(os.stat(d), folder_st):
                return parts[::-1]
        except OSError:
            pass
        up = os.path.dirname(d)
        if up == d:
            return None
        parts.append(os.path.basename(d))
        d = up


def _iter_gguf_files(root: str, recursive: bool, extra=None, heads=None):
    """Yield canonical *.gguf paths under ``root`` (first shard only), sorted.
    ``extra`` maps paths to list as if present to the file to read each
    from: each is listed where it lies under ``root`` (:func:`parts_below`),
    spelled from ``root``, and ``heads`` (a dict) gets the path as listed
    and that file."""
    root = os.path.abspath(os.path.expanduser(os.path.expandvars(root)))
    if not os.path.isdir(root):
        try:
            os.listdir(root)
        except OSError as e:
            _met(root, e)
        _say(f"[discover] not a directory: {root}", file=sys.stderr)
        return
    found = []
    if recursive:
        def unlisted(e: OSError) -> None:
            # The root is a model folder the config names, so it always counts.
            if e.filename is None:
                _unlisted(root, e)
                return
            if os.path.abspath(e.filename) == root:
                _met(root, e)
            else:
                _unlisted(e.filename, e)

        for dirpath, dirs, files in os.walk(root, onerror=unlisted):
            # A video pull's staging folders hold unchecked downloads.
            dirs[:] = [d for d in dirs if not d.startswith(".gmlx-pull-")]
            found += [os.path.join(dirpath, f) for f in files]
    else:
        try:
            found = [os.path.join(root, f) for f in os.listdir(root)]
        except OSError as e:
            # Mirror the recursive branch (os.walk swallows errors): an
            # unreadable dir is skipped with a note, it must not abort serve/init.
            _met(root, e)
            _say(f"[discover] cannot read {root}: {e.strerror}", file=sys.stderr)
            return
    if extra:
        for p, src in extra.items():
            parts = parts_below(os.path.abspath(p), root)
            if parts is None or (len(parts) > 1 and not recursive) or any(
                    d.startswith(".gmlx-pull-") for d in parts[:-1]):
                continue
            listed = os.path.join(root, *parts)
            if heads is not None:
                heads[listed] = src
            if listed not in found:
                found.append(listed)
    for p in sorted(found):
        base = os.path.basename(p)
        if base.startswith("._"):
            continue
        if not p.lower().endswith(".gguf"):
            continue
        if not _is_first_shard(base):  # non-first shard -> skip
            continue
        yield p


def discovered_models(cfg, *, progress=False, images=None, extra=None,
                      raises=False) -> list[ModelCfg]:
    """The models the config's ``discover`` scans find beyond ``cfg.models``.

    Configured entries win: the scan skips their ids and their resolved paths.
    A scan that fails prints one warning and finds nothing, so a flaky folder
    never stops the caller, or raises with ``raises``, as does a file of
    ``extra`` whose header does not classify. ``images``, when a
    list, receives the image models the scans pair (see :func:`scan_dirs`)
    beyond ``cfg.image_models``. ``extra`` lists files as if present (see
    :func:`scan_dirs`)."""
    if not cfg.discover:
        return []
    from gmlx.config import ConfigError, resolve_path

    known_paths = set()
    encoder_ids = {}
    tower_ids: set = set()
    named: set = set()
    for m in cfg.models.values():
        known_paths.add(m.path)
        if m.draft_gguf:
            try:
                rd = resolve_path(m.draft_gguf, cfg.model_dirs)
            except ConfigError:
                rd = None
            if rd:
                named.add(rd)
        try:
            rp = resolve_path(m.path, cfg.model_dirs)
        except ConfigError:
            rp = None
        if rp:
            known_paths.add(rp)
            if not m.adapters:
                encoder_ids[rp] = m.id
                if m.mmproj:
                    tower_ids.add(m.id)
    for im in (*cfg.image_models.values(), *cfg.video_models.values()):
        try:
            rp = resolve_path(im.path, cfg.model_dirs)
        except ConfigError:
            rp = None
        if rp:
            known_paths.add(rp)
    try:
        # Image and video model ids are taken too: a discovered GGUF must
        # not take a name that the image or video entries answer to.
        return scan_dirs(cfg.discover, cfg.model_dirs,
                         known_ids=(set(cfg.models) | set(cfg.image_models)
                                    | set(cfg.video_models)),
                         known_paths=known_paths, progress=progress,
                         images=images, encoder_ids=encoder_ids,
                         tower_ids=tower_ids, named_drafters=named, extra=extra,
                         raises=raises)
    except Exception as e:                       # noqa: BLE001 - a flaky scan dir
        if raises:
            raise
        _say(f"warning: discover scan failed: {e}", file=sys.stderr)
        return []


def before_discovery(cfg):
    """``cfg`` as its file or flags give it, before :func:`merge_discovered`
    added the models its scans found: the config a reload or a restart
    scans again (:func:`keep_before_discovery`)."""
    return getattr(cfg, "_before_discovery", cfg)


def keep_before_discovery(cfg, base) -> None:
    """Keep ``base``, ``cfg`` before the models its scans found were added,
    for :func:`before_discovery`."""
    setattr(cfg, "_before_discovery", base)


def merge_discovered(cfg, *, progress=False) -> list[ModelCfg]:
    """Add :func:`discovered_models` to ``cfg.models``, and the image models
    the scans pair to ``cfg.image_models``, and return the chat models."""
    import copy

    base = copy.copy(cfg)
    base.models, base.image_models = dict(cfg.models), dict(cfg.image_models)
    keep_before_discovery(cfg, base)
    images: list = []
    found = discovered_models(cfg, progress=progress, images=images)
    for m in found:
        cfg.models.setdefault(m.id, m)
    for im in images:
        if im.id not in cfg.models:
            cfg.image_models.setdefault(im.id, im)
    return found


def scan_dirs(
    specs,
    model_dirs,
    *,
    known_ids=frozenset(),
    known_paths=frozenset(),
    known_models=None,
    progress=False,
    stats=None,
    images=None,
    encoder_ids=None,
    tower_ids=None,
    named_drafters=None,
    extra=None,
    raises=False,
) -> list[ModelCfg]:
    """Discover servable models from ``specs`` (each a :class:`config.DiscoverSpec`).

    A spec with ``dir=None`` scans ``model_dirs``. Native-head MTP models get
    ``speculative`` per the spec (``auto``/``True`` -> on for MTP; ``False`` -> off).
    A sibling assistant drafter pairs into the models it can serve as their
    ``draft_gguf`` (see :func:`_drafter_targets`), which also turns
    ``speculative`` on. Sibling mmproj files pair into the model they best match when
    ``pair_mmproj``, and one with no model beside it pairs into the models one
    folder down when they are all one model (see :func:`_pair_parent_mmproj`).
    Every id carries its quant codec (see :func:`_assign_ids`).
    ``known_ids`` /
    ``known_paths`` (from configured ``models:``) are skipped/deduped against, as
    are paths an earlier spec/root in this same call already emitted.
    ``known_models`` maps a configured model's resolved path to its
    :class:`config.ModelCfg`, with any ``draft_gguf`` resolved too. A
    drafter pairs into one of those, unless it is the one the model names
    already, and an mmproj into one that has none. One the scan walks past
    that names no drafter also pairs with the drafter its load finds
    (:func:`companion_drafter`). The model stays out of
    the return list, and the caller writes the key from
    ``stats["draft_pairs"]`` or ``stats["mmproj_pairs"]``.
    ``progress`` streams per-file scan feedback to stderr (used by ``init``).
    ``stats``, if given, is a dict that receives ``skipped``: the count of
    .gguf files seen but unreadable as GGUF (so callers can distinguish an
    empty dir from a dir of truncated downloads); ``draft_pairs``:
    ``{configured id: drafter path}``; and ``mmproj_pairs``:
    ``{configured id: mmproj path}``.
    An image DiT pairs with the text encoder and VAE of its family that the
    scan finds, nearest folder first (see :func:`_pair_images`); each whole
    set appends an :class:`config.ImageModelCfg` to ``images`` when it is a
    list. ``encoder_ids`` maps a configured chat model's resolved path to
    its id, so an encoder that is a configured model is shared by id;
    ``tower_ids`` are the configured ones with an ``mmproj``.
    ``named_drafters`` are the resolved drafter paths that configured
    entries name, for a caller that passes no ``known_models``: the scan
    tells the user to configure none of them.
    ``extra`` maps a path to the file to read it from: each is listed as
    if present at that path, in every root that holds the folder it lies
    in, and classified and paired from the other file (a file not under
    its name yet); with ``raises``, the header of such a file that does
    not classify raises (:func:`classify_gguf`)."""
    extra = {os.path.abspath(p): src for p, src in (extra or {}).items()}
    sources: dict[str, str] = {}
    known_paths = {os.path.abspath(os.path.expanduser(p)) for p in known_paths}
    named_drafters = {os.path.abspath(os.path.expanduser(p))
                      for p in named_drafters or ()}
    configured = {os.path.abspath(os.path.expanduser(p)): mc
                  for p, mc in (known_models or {}).items()}
    draft_pairs: dict[str, str] = {}
    mmproj_pairs: dict[str, str] = {}
    used_ids = set(known_ids)
    out: list[ModelCfg] = []
    skipped = 0
    # Overlapping roots (`dir: null` + an explicit subdir, or `-r` over a parent)
    # would otherwise emit the same GGUF twice, under two ids.
    seen: set[str] = set()
    every: list[ClassifiedGguf] = []

    for spec in specs:
        roots = [spec.dir] if spec.dir else list(model_dirs)
        for root in roots:
            if progress:
                _say(f"[discover] scanning {root} ...", file=sys.stderr)
            paths = []
            heads: dict[str, str] = {}
            walked = []
            for p in _iter_gguf_files(root, spec.recursive, extra, heads):
                ap = os.path.abspath(p)
                if ap in configured:
                    walked.append(ap)
                if ap in known_paths or ap in seen:
                    continue
                seen.add(ap)
                paths.append(p)
            sources.update(heads)
            classified = [c for c in _classify_each(paths, progress=progress, heads=heads,
                                                    strict=raises)
                          if c]
            skipped += len(paths) - len(classified)
            every += classified
            _emit_dir(classified, spec, used_ids, out,
                      configured=configured, draft_pairs=draft_pairs,
                      mmproj_pairs=mmproj_pairs, named=named_drafters,
                      walked=walked)
    if any(c.kind == "image-dit" for c in every):
        _pair_images(every, out, used_ids, images, encoder_ids or {},
                     tower_ids or set(), sources=sources)
    if stats is not None:
        stats["skipped"] = skipped
        stats["draft_pairs"] = draft_pairs
        stats["mmproj_pairs"] = mmproj_pairs
    return out


def _pair_images(classified, chat, used_ids: set, images,
                 encoder_ids: dict, tower_ids: set = frozenset(), *,
                 sources=None) -> None:
    """Pair each image DiT in ``classified`` with the text encoder and VAE
    of its family, matched by weight identity and nearest folder first. A
    whole set appends an ImageModelCfg to ``images`` (when a list); a set
    with a part missing prints the pull command that fills it. The encoder
    is named by its chat model id when it is one of ``chat`` (this scan's
    models) or of ``encoder_ids`` (the configured ones), so the entry
    shares it, unless the family wants a vision tower that chat model has
    not (``tower_ids`` names the configured ones that have one).
    ``sources`` maps a path listed before it holds its file to the file
    its weights are read from."""
    from gmlx.config import ImageModelCfg
    from gmlx.image import catalog

    sources = sources or {}

    def read(path: str) -> str:
        return sources.get(path, path)

    def shards(path: str) -> list | None:
        """The file of each shard of a split DiT a shard of which is
        listed before it holds its name, as ``sources`` maps them, so its
        identity reads all of them; None for any other."""
        folder, base = os.path.split(path)
        try:
            paths = [os.path.join(folder, n) for n in _shard_names(base)]
        except ValueError:
            return None
        if len(paths) < 2 or not any(p in sources for p in paths):
            return None
        return [read(p) for p in paths]

    dits = []
    for c in classified:
        if c.kind != "image-dit":
            continue
        parts = shards(c.path)
        got = (catalog.dit_identity(read(c.path), shards=parts) if parts
               else catalog.dit_identity(read(c.path)))
        if got is None:
            _say(f"[discover] skip (an image GGUF gmlx does not load): "
                 f"{c.path}", file=sys.stderr)
            continue
        dits.append((c, got[0], got[1]))
    if not dits:
        return
    fams = sorted({fam for _c, fam, _v in dits})
    vaes = []
    for c in classified:
        if c.kind == "image-vae":
            got = catalog.vae_identity(read(c.path))
            if got is not None:
                vaes += [catalog.ImageFile(c.path, "vae", f, sha256=got[1])
                         for f in catalog.vae_families(got[0])]
    chat_ids = {os.path.abspath(m.path): m.id for m in chat}
    towered = {m.id for m in chat if m.mmproj} | set(tower_ids)
    chat_ids.update({os.path.abspath(p): i for p, i in encoder_ids.items()})
    encs, towers = [], []
    for fam in fams:
        spec = catalog._spec(fam)
        if spec is None:
            continue
        # The header verdict rules out most files before a tensor read.
        texts = [c.path for c in classified if c.kind == "model"
                 and c.arch == spec.arch and c.n_embd in (None, spec.hidden)]
        for p in dict.fromkeys(texts + list(encoder_ids)):
            parts = shards(p)
            matched = (catalog.encoder_matches(read(p), fam, shards=parts) if parts
                       else catalog.encoder_matches(read(p), fam))
            if matched:
                encs.append(catalog.ImageFile(p, "encoder", fam))
        if catalog.wants_tower(fam):
            towers += [catalog.ImageFile(c.path, "mmproj", fam)
                       for c in classified if c.kind == "mmproj"
                       and catalog.mmproj_matches(read(c.path), fam)]
    id_for = _assign_ids([c for c, _f, _v in dits], used_ids)
    for c, fam, variant in dits:
        enc = catalog.nearest(c.path, [e for e in encs if e.family == fam])
        vae = catalog.nearest(c.path, [v for v in vaes if v.family == fam])
        missing = [n for n, got in (("encoder", enc), ("vae", vae)) if not got]
        if missing:
            r = catalog.recipe_for(fam, variant)
            hint = ""
            if r is not None:
                # The pull looks for the DiT at its quant, so name it.
                tag = (quant_tag(os.path.basename(c.path)) or "").upper()
                q = next((q for q in r.dit_quants if q.upper() == tag), None)
                quant = f" --quant {q}" if q else ""
                hint = (f"; `gmlx pull {r.name}{quant} --only "
                        f"{','.join(missing)}` fetches it")
            _say(f"[discover] image DiT without its "
                 f"{' and '.join(missing)} in the model folders{hint}: "
                 f"{c.path}", file=sys.stderr)
            continue
        chat_id = chat_ids.get(os.path.abspath(enc[0].path))
        if chat_id is not None and catalog.wants_tower(fam) and \
                chat_id not in towered:
            chat_id = None
        mmproj = None
        if chat_id is None and catalog.wants_tower(fam):
            near = catalog.nearest(enc[0].path,
                                   [t for t in towers if t.family == fam])
            mmproj = near[0].path if near else None
        im = ImageModelCfg(id=id_for[c.path], path=c.path,
                           encoder=chat_id or enc[0].path,
                           vae=vae[0].path, encoder_mmproj=mmproj)
        if images is not None:
            images.append(im)
        _say(f"[discover] image model {im.id} (encoder "
             f"{chat_id or os.path.basename(enc[0].path)}): {c.path}",
             file=sys.stderr)


def find_retrieval_models(dirs, *, recursive=True):
    """Classify GGUFs under ``dirs`` and return the embedder / reranker ones this
    runtime can serve - the files :func:`scan_dirs` deliberately drops (it returns
    only chat models, printing a ``[discover]`` note for retrieval GGUFs). Used by
    ``gmlx init`` to offer an embedder / reranker the user already has on disk.

    Returns the retrieval GGUFs whose arch is in :func:`supported_arches` -- the
    ones this runtime can actually serve: Qwen3-Embedding / Qwen3-Reranker on the
    GGUF decoder path (last-token pooling / yes-no), and EmbeddingGemma on the
    encoder path. Encoder GGUFs we can't build (bert / xlm-roberta, not in
    supported_arches) are skipped. Returns ``(embedders, rerankers)`` -- two
    :class:`ClassifiedGguf` lists, de-duplicated by path, in scan order."""
    supported = supported_arches()
    embedders: list[ClassifiedGguf] = []
    rerankers: list[ClassifiedGguf] = []
    seen: set[str] = set()
    for root in dirs:
        for p in _iter_gguf_files(root, recursive):
            ap = os.path.abspath(p)
            if ap in seen:
                continue
            seen.add(ap)
            c = classify_gguf(p)
            if c is None or c.kind not in ("embedding", "reranker"):
                continue
            if c.arch not in supported:        # arch we can't build -> skip
                continue
            (rerankers if c.kind == "reranker" else embedders).append(c)
    return embedders, rerankers


def projector_rank(path: str, lower: tuple = ()) -> tuple:
    """Sort key of a projector file: the 16-bit type this chip runs
    natively first (BF16 on M3 and later, F16 on M1 and M2), then the
    other 16-bit type, then the ``lower`` quant tags in the order given,
    then any other file. Ties keep name order."""
    from .dtypes import has_native_bfloat16

    want = (("BF16", "F16") if has_native_bfloat16() else ("F16", "BF16"))
    want += tuple(lower)
    tag = (quant_tag(os.path.basename(path)) or "").upper()
    return (want.index(tag) if tag in want else len(want), path)


def pick_projector(paths: list[str]) -> str | None:
    """The projector to load of several for one model: BF16 on chips that
    run bfloat16 natively (M3 and later), F16 on M1 and M2, then any other
    in name order. Weights stay 16-bit at rest in each chip's own type."""
    return min(paths, key=projector_rank) if paths else None


# The LFM3 repositories ship one projector per quant beside the models.
# Beside any model, the 16-bit one for this chip pairs first.
_LFM3_PROJECTORS = ("lfm3vl", "lfm3a")
_LFM3_PROJECTOR_QUANTS = ("Q8_0", "Q4_K_M", "Q4_0")


def _pairing_order(mmprojs: list) -> list:
    """The projectors of one folder in the order they pair, where the
    first to match a model wins. LFM3 projectors go by
    :func:`projector_rank`. Every other family keeps scan order, which is
    name order."""
    if not any(t in _LFM3_PROJECTORS for c in mmprojs for t in c.projectors):
        return mmprojs
    return sorted(mmprojs, key=lambda c: projector_rank(
        c.path, _LFM3_PROJECTOR_QUANTS))


def embedder_mmproj_beside(path: str) -> str | None:
    """The projector beside an EmbeddingGemma 2 GGUF: an mmproj in its
    folder whose vision and audio towers project to the model's width. A
    chat model's projector projects to another width, so it never pairs
    here. Of several, :func:`pick_projector` picks one."""
    from gmlx.load.embedder_mmproj import mmproj_mismatch
    from gmlx.load.gguf_meta import read_int
    from gmlx.load.headerscan import scan_gguf

    ap = os.path.abspath(path)
    width = read_int(scan_gguf(ap, include_tensors=False).kv,
                     "gemma-embedding2.embedding_length")
    if not width:
        return None
    folder = os.path.dirname(ap)
    found = []
    for name in _names(folder, looked=False) or []:
        fp = os.path.join(folder, name)
        src = _as_if_src(fp)
        if not name.lower().endswith(".gguf") or fp == ap or not (src or os.path.isfile(fp)):
            continue
        c = classify_gguf(fp, header=src) if src else classify_gguf(fp)
        if c is None or c.kind != "mmproj":
            continue
        try:
            kv = scan_gguf(src or fp, include_tensors=False).kv
        except Exception:                   # noqa: BLE001 (an unreadable file)
            continue
        if mmproj_mismatch(kv, int(width)) is None:
            found.append(fp)
    return pick_projector(found)


# Hugging Face cache scan
def _pick_cache_revision(repo):
    """Pick the cache revision to surface for ``repo`` and a portable ref name for it:
    the ``main`` branch when present (most portable), else a named tag/branch, else the
    most-recently-modified revision's commit hash. Returns ``(revision, ref_name)``, or
    ``(None, None)`` for an empty repo."""
    revs = list(repo.revisions)
    if not revs:
        return None, None
    for r in revs:
        if "main" in r.refs:
            return r, "main"
    newest = max(revs, key=lambda r: r.last_modified)
    refs = sorted(newest.refs)
    return newest, (refs[0] if refs else newest.commit_hash)


def scan_hf_cache(*, known_ids=frozenset(), known_refs=frozenset(),
                  progress=False) -> list[ModelCfg]:
    """Discover servable GGUF models from the **local** Hugging Face cache as portable
    ``hf:<org>/<repo>/<file.gguf>`` entries that :func:`config.resolve_path` resolves
    back to cache files (never the network).

    Scans every cached *model* repo's preferred revision (``main`` when present),
    classifies each GGUF header (model / mmproj / drafter), pairs mmproj and drafter
    files, and synthesizes ids, as :func:`scan_dirs` does, but emits hf refs,
    for the model and its companions, by the file's path in the repo.
    ``known_ids`` / ``known_refs`` (from a configured ``models:``) are skipped/deduped."""
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        _say("[discover] huggingface_hub not installed; skipping hf-cache scan",
             file=sys.stderr)
        return []
    try:
        info = scan_cache_dir()
    except Exception as e:                       # corrupt cache / no cache dir
        _say(f"[discover] could not scan the hf cache: {e}", file=sys.stderr)
        return []

    ref_by_path: dict[str, str] = {}
    classified: list[ClassifiedGguf] = []
    repos = sorted((r for r in info.repos if r.repo_type == "model"),
                   key=lambda r: r.repo_id)
    for repo in repos:
        rev, rev_name = _pick_cache_revision(repo)
        if rev is None:
            continue
        ggufs = [f for f in rev.files
                 if f.file_name.lower().endswith(".gguf")
                 and _is_first_shard(f.file_name)]
        if not ggufs:
            continue
        if progress:
            _say(f"[discover] hf cache: {repo.repo_id}@{rev_name} "
                 f"({len(ggufs)} GGUF model "
                 f"file{plural_s(len(ggufs))})", file=sys.stderr)
        for f in sorted(ggufs, key=lambda f: f.file_name):
            suffix = "" if rev_name == "main" else f"@{rev_name}"
            # The file's path in the repo, so one in a subfolder resolves.
            name = os.path.relpath(str(f.file_path), str(rev.snapshot_path))
            ref = f"hf:{repo.repo_id}/{name.replace(os.sep, '/')}{suffix}"
            if ref in known_refs:
                continue
            c = classify_gguf(os.path.abspath(str(f.file_path)))
            if c is None:
                continue
            ref_by_path[c.path] = ref
            classified.append(c)

    spec = DiscoverSpec(dir=None, recursive=True, pair_mmproj=True, speculative="auto")
    out: list[ModelCfg] = []
    _emit_dir(classified, spec, set(known_ids), out)
    for mc in out:                               # cache file paths -> portable hf refs
        mc.path = ref_by_path.get(mc.path, mc.path)
        if mc.mmproj:
            mc.mmproj = ref_by_path.get(mc.mmproj, mc.mmproj)
        if mc.draft_gguf:
            mc.draft_gguf = (ref_by_path.get(mc.draft_gguf)
                             or _hf_cache_ref(mc.draft_gguf) or mc.draft_gguf)
    return out


def _hf_cache_ref(path: str) -> str | None:
    """The ``hf:`` ref, pinned to its commit, of a file in a Hugging Face
    cache snapshot the scan did not read (a drafter the load finds at
    another commit), or None."""
    parts = os.path.normpath(path).split(os.sep)
    for i in range(len(parts) - 4, -1, -1):
        if parts[i].startswith("models--") and parts[i + 1] == "snapshots":
            repo = parts[i][len("models--"):].replace("--", "/", 1)
            if "/" not in repo:
                return None
            return f"hf:{repo}/{'/'.join(parts[i + 3:])}@{parts[i + 2]}"
    return None


def _classify_each(paths, *, progress, heads=None, strict=False):
    """Classify each GGUF in turn, reporting per-file progress to stderr when
    ``progress`` is set (header reads on a large directory are otherwise silent).
    ``heads`` maps a path to the file its header is read from; with
    ``strict``, the header of such a file that does not classify raises."""
    n = len(paths)
    if progress:
        _say(f"[discover] {n} GGUF file{plural_s(n)} to inspect",
             file=sys.stderr)
    for i, p in enumerate(paths, 1):
        if progress:
            _say(f"[discover]   ({i}/{n}) {os.path.basename(p)}", file=sys.stderr)
        head = (heads or {}).get(p)
        yield classify_gguf(p, header=head, strict=strict) if head else classify_gguf(p)


# Memory fit - a model whose weights exceed the stream budget cannot run
# fully resident, so discovery wires the over-RAM placement instead of
# scaffolding a config that fails at load. Without Metal, this share of
# physical RAM stands in for the budget.
_OVERRAM_RAM_FRACTION = 0.8


def _stream_budget_bytes() -> int | None:
    """The budget a MoE's weights must exceed for discovery to mark it
    ``stream: experts``: the one the expert streaming installer reads
    (``gmlx.device.stream_budget_bytes``). The mark forces streaming, so
    a model under it keeps loading resident."""
    try:
        from gmlx.device import stream_budget_bytes
        budget = stream_budget_bytes()
    except Exception:  # no mlx, or a Metal init error: the RAM fallback
        budget = None
    if budget is not None:
        return budget
    phys = _physmem_bytes()
    return int(_OVERRAM_RAM_FRACTION * phys) if phys else None


def _physmem_bytes() -> int | None:
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None


def _gguf_set_bytes(path: str) -> int | None:
    """Total on-disk bytes of ``path``'s split set (all shards), or its own size
    for a non-split GGUF. ``None`` when nothing could be stat'd (e.g. an hf ref
    or a malformed split name) - callers treat unknown as "fits"."""
    d, base = os.path.split(path)
    try:
        names = _shard_names(base)
    except ValueError:
        names = [base]
    total = 0
    for n in names:
        try:
            total += os.stat(os.path.join(d, n)).st_size
        except OSError:
            pass                                 # missing shard: size what exists
    return total or None


_BLK_RE = re.compile(r"^blk\.(\d+)\.")


def block_of(name: str) -> str | None:
    """The block number of a ``blk.N.*`` tensor name, else None."""
    m = _BLK_RE.match(name)
    return m.group(1) if m else None


def mtp_blocks(tensors) -> set[str]:
    """The block numbers of the NextN/MTP blocks among header
    ``tensors``: each ``blk.N`` that carries a ``nextn.*`` tensor."""
    return {b for t in tensors if ".nextn." in t.name
            for b in [block_of(t.name)] if b is not None}


def text_tensor_bytes(path: str) -> int | None:
    """Bytes of the tensors the text load keeps, from the header tensor
    table: the split set without its metadata and without the NextN/MTP
    blocks (each ``blk.N`` that carries a ``nextn.*`` tensor), which load
    only into a drafter. The figure the streaming installer compares with
    its budget. None when a shard cannot be scanned."""
    from .headerscan import scan_gguf
    from .preflight import find_split_shards

    try:
        tensors = [t for shard in find_split_shards(path)
                   for t in scan_gguf(shard).tensors]
    except Exception:
        return None
    mtp = mtp_blocks(tensors)
    total = sum(int(t.nbytes) for t in tensors if block_of(t.name) not in mtp)
    return total or None


# The DFlash 2 tensors that load as embeddings, which the codec lever keeps.
_DFLASH2_EMBEDS = ("selector_predecessor.weight", "selector_successor.weight",
                   "token_embd.weight", "output.weight")


def _layer_codec_bytes(scan) -> int:
    """Bytes of a DFlash 2 drafter's linears re-encoded at load under
    GMLX_DFLASH_DRAFT_CODEC (``DFlashDrafter.layer_codec``), else 0. They
    are new arrays; the file's pages of the weights they replace are booked
    too, as nothing shows those are let go."""
    if not os.environ.get("GMLX_DFLASH_DRAFT_CODEC"):
        return 0
    from gmlx.spec.dflash_drafter import _LAYER_CODEC

    if (not _LAYER_CODEC or read_string(scan.kv, "general.architecture") != "dflash"
            or _arch_table.dflash_container(t.name for t in scan.tensors) != "dflash2"):
        return 0
    from mlx_kquant.codec_geometry import CODEC_GEOMETRY

    _, bits, block_bytes, block_n = CODEC_GEOMETRY[_LAYER_CODEC]
    total = 0
    for t in scan.tensors:
        geo = CODEC_GEOMETRY.get(t.type_name.lower())
        if geo is not None and geo[1] > bits and t.name not in _DFLASH2_EMBEDS:
            n = 1
            for d in t.shape:
                n *= int(d)
            total += n // block_n * block_bytes
    return total


def _dfly2_head_bytes(scan) -> int:
    """The draft-side copy of the target's head a Hy4 DFly2 drafter builds
    at bind (``mtp_load._patch_draft_head_quantized``), at its codec. Priced
    as for a float target head, which the Hy4 files ship; a quantized head
    builds none."""
    import json

    from gmlx.spec.mtp_load import _DFLY2_DRAFT_HEAD, draft_head_codec

    codec = draft_head_codec(_DFLY2_DRAFT_HEAD)
    hidden = read_int(scan.kv, "hy_v4_dfly2.embedding_length") or 0
    try:
        cfg = json.loads(read_string(scan.kv, "hy_v4_dfly2.hf_config") or "{}")
    except ValueError:
        cfg = {}
    vocab = int(cfg.get("vocab_size")
                or (cfg.get("text_config") or {}).get("vocab_size") or 0)
    if codec is None or not hidden or not vocab:
        return 0
    from mlx_kquant.codec_geometry import CODEC_GEOMETRY

    _, _, block_bytes, block_n = CODEC_GEOMETRY[codec]
    return vocab * hidden // block_n * block_bytes


def drafter_derived_bytes(scan) -> int:
    """Bytes a drafter builds beyond its file: the Inkling 2 DSpark
    drafter derives its folded head and a draft copy of the target's head
    (``gmlx.models.inkling2.dspark.derived_bytes``); in llama.cpp's
    mainline layout the file carries the folded head (``markov_w2``,
    [rank, unpadded vocab]). A DFlash 2 drafter under the codec lever
    builds its re-encoded linears (``_layer_codec_bytes``), and a Hy4
    DFly2 drafter its head copy (``_dfly2_head_bytes``). 0 for every
    other drafter."""
    if read_string(scan.kv, "general.architecture") == "hy_v4_dfly2":
        return _dfly2_head_bytes(scan)
    codec = _layer_codec_bytes(scan)
    if codec:
        return codec
    names = {t.name: t for t in scan.tensors}
    w2 = names.get("markov_w2.weight")
    mainline = w2 is not None and "markov_ctx_mix.weight" in names
    if not mainline and "dspark_hidden_out.weight" not in names:
        return 0
    from gmlx.models.inkling2.dspark import derived_bytes

    hidden = read_int(scan.kv, "dflash.embedding_length") or 0
    if mainline:
        rank, vocab = (int(n) for n in names["markov_w2.weight"].shape[:2])
        return derived_bytes(hidden, rank, vocab, mainline=True)
    return derived_bytes(hidden,
                         read_int(scan.kv, "dflash.dspark.markov_rank") or 0,
                         read_int(scan.kv, "dflash.vocab_size") or 0)


def drafter_holds_experts(path: str | None) -> bool:
    """Whether the drafter at ``path`` keeps a MoE target's experts in
    memory past the stream budget when the pair fits the free RAM
    (``arch_table.HELD_EXPERT_DRAFTER_ARCHES``). Header peek only; False
    for None, the model's own head."""
    meta = header_meta(path) if path else None
    return bool(meta) and meta.get("arch") in _arch_table.HELD_EXPERT_DRAFTER_ARCHES


def drafter_resident_bytes(path: str) -> int:
    """The bytes a drafter file holds once loaded: its size plus what it
    builds at bind (``drafter_derived_bytes``). 0 for a missing file."""
    from .headerscan import scan_gguf

    if not os.path.isfile(path):
        return 0
    try:
        derived = drafter_derived_bytes(scan_gguf(path))
    except Exception:
        derived = 0
    return os.path.getsize(path) + derived


def mtp_block_bytes(path: str) -> int:
    """Bytes of the NextN/MTP blocks of the split set at ``path``, the
    tensors ``text_tensor_bytes`` leaves out, which an MTP drafter built
    from the model's own head loads. 0 when there are none or a shard
    cannot be scanned."""
    from .headerscan import scan_gguf
    from .preflight import find_split_shards

    try:
        tensors = [t for shard in find_split_shards(path)
                   for t in scan_gguf(shard).tensors]
    except Exception:
        return 0
    mtp = mtp_blocks(tensors)
    return sum(int(t.nbytes) for t in tensors if block_of(t.name) in mtp)


def speculative_drafter_file(path: str, draft_gguf: str | None = None
                             ) -> str | None:
    """The drafter GGUF a speculative load of the model at ``path`` takes,
    in the load's order: the ``draft_gguf`` file when one is named, else
    None for the head a Qwen4 file carries, else the companion the load
    finds (:func:`companion_drafter`). None when the load drafts with the
    model's own head or blocks, or finds no file."""
    if draft_gguf:
        return os.path.expanduser(draft_gguf)
    model_type = header_model_type(path)
    if (model_type in _arch_table.MTP_COMPANION_AUTO_MODEL_TYPES
            and not companion_only(model_type, path)):
        return None
    return companion_drafter(model_type, path)


def speculative_drafter_bytes(path: str, draft_gguf: str | None = None) -> int:
    """Bytes of the drafter a speculative load of the model at ``path``
    holds: the file :func:`speculative_drafter_file` names, else the
    model's own NextN blocks. A companion-only family with no companion
    found prices 0, since its load refuses."""
    found = speculative_drafter_file(path, draft_gguf)
    if found is not None:
        return drafter_resident_bytes(found)
    if companion_only(header_model_type(path), path):
        return 0
    return mtp_block_bytes(path)


def _over_budget(c: ClassifiedGguf, env: dict | None = None
                 ) -> tuple[int, int] | None:
    """``(resident bytes, budget)`` when the model is over the stream
    budget, else None. The resident bytes are the text bytes less the
    lookup tables a load serves from the file (``deferred_table_bytes``):
    tables whose bytes alone bring the model under the budget, so that
    it loads with its experts resident, and on an arch that reads them
    ahead of its layers, a table no array holds. The file size bounds the
    text bytes, so only a file over the budget pays for the tensor-table
    scan. ``env`` is a configured model's tables key
    (``config.table_env``), else the shell's value decides."""
    total, budget = _gguf_set_bytes(c.path), _stream_budget_bytes()
    if not total or not budget or total <= budget:
        return None
    text = text_tensor_bytes(c.path)
    if text is not None:
        from gmlx.serve.capacity import deferred_table_bytes

        total = text - deferred_table_bytes(c.path, budget=budget, env=env)
    return (total, budget) if total > budget else None


def _fit_in_memory(mc: ModelCfg, c: ClassifiedGguf,
                   env: dict | None = None) -> None:
    """Wire the over-RAM placement for a model whose weights can't sit resident:
    a MoE gets ``stream: experts`` (and loses ``speculative``, since a
    speculative head needs a fully-resident base); a dense over-RAM model just
    gets a stderr hint (whole-model CPU streaming is a big enough behavior
    change to leave opt-in). The lines say "faster replies" for speculative
    decoding, as every line a catalog pull prints does."""
    over = _over_budget(c, env)
    if over is None:
        return
    total, budget = over
    size = f"{total / 1e9:.0f} GB weights, {budget / 1e9:.0f} GB resident budget"
    if c.moe:
        mc.stream = "experts"
        note = ""
        if mc.speculative:
            mc.speculative = False
            note = ", faster replies off (they need the whole model in memory)"
        _say(f"[discover] larger than memory ({size}): runs from the SSD "
             f"(stream: experts){note}: {c.path}", file=sys.stderr)
    else:
        _say(f"[discover] over-RAM model ({size}): consider `stream: cpu` "
             f"on its entry: {c.path}", file=sys.stderr)


# The end-of-line comment on a ``stream:`` key that discovery wrote. Sync
# re-evaluates the key it marks; a key without it is the user's.
STREAM_MARK_NOTE = "set by discovery: over the memory budget"
# The end-of-line comment on a companion key that ``sync-models
# --add-companions`` added to an entry already in the config.
COMPANION_MARK_NOTE = "added by sync-models"
# The end-of-line comment on an alias that ``gmlx pull`` wrote for a
# catalog name. A later pull repoints an alias that carries it; one
# without it is the user's.
PULL_ALIAS_NOTE = "set by gmlx pull"


def rescan_entry(path: str, env: dict | None = None) -> dict | None:
    """The ``stream`` and ``speculative`` values a fresh scan gives the
    model at ``path`` (as :func:`_emit_dir` does with the default spec),
    or None when the file is not a readable chat model. ``env`` is the
    entry's tables key (``config.table_env``)."""
    c = classify_gguf(path)
    if c is None or c.kind != "model" or not c.loadable:
        return None
    mc = ModelCfg(id="", path=c.path,
                  speculative=bool(c.mtp) and _arch_table.mtp_wired(c.arch))
    _fit_in_memory(mc, c, env)
    return {"stream": mc.stream, "speculative": mc.speculative}


def _emit_dir(classified, spec, used_ids, out, *, configured=None,
              draft_pairs=None, mmproj_pairs=None, named=None, walked=()):
    """Build ModelCfgs for one scan, pairing mmproj/draft per directory.

    A drafter or an mmproj can also pair into a ``configured`` model
    (resolved path -> :class:`config.ModelCfg`); ``draft_pairs`` and
    ``mmproj_pairs`` collect those as ``{id: path}``. An mmproj pairs into
    a configured model only when it has none. ``walked`` are the resolved
    paths of the configured models the scan skipped: one that names no
    drafter pairs with the drafter its load finds."""
    configured = configured or {}
    # The drafters configured entries name, before the pairing below
    # rewrites their draft_gguf: these need no line telling the user to
    # configure them.
    named = set(named or ()) | {os.path.abspath(mc.draft_gguf)
                                for mc in configured.values() if mc.draft_gguf}
    draft_pairs = {} if draft_pairs is None else draft_pairs
    mmproj_pairs = {} if mmproj_pairs is None else mmproj_pairs
    by_dir: dict[str, list[ClassifiedGguf]] = {}
    for c in classified:
        by_dir.setdefault(os.path.dirname(c.path), []).append(c)

    # Assign every id up front across all loadable models in this scan, so the
    # compact-vs-full quant-codec decision sees all siblings (even across subdirs).
    all_models = [c for _d, g in sorted(by_dir.items())
                  for c in g if c.kind == "model" and c.loadable]
    id_for = _assign_ids(all_models, used_ids)

    all_made: list[tuple[ModelCfg, ClassifiedGguf]] = []
    all_old: list = []
    all_old_ids: set = set()
    drafter_kinds: dict[str, str | None] = {}
    unpaired: list[ClassifiedGguf] = []
    cross: list[ClassifiedGguf] = []
    for _dir, group in sorted(by_dir.items()):
        models = [c for c in group if c.kind == "model" and c.loadable]
        for c in group:
            if c.kind == "model" and not c.loadable:
                _say(f"[discover] skip (unsupported arch {c.arch!r}): {c.path}",
                     file=sys.stderr)
            if c.kind in ("embedding", "reranker"):
                wire = ("server.embeddings:" if c.kind == "embedding"
                        else "the /v1/rerank endpoint")
                _say(f"[discover] {c.kind} model - not a chat model (serve via "
                     f"{wire}): {c.path}", file=sys.stderr)
            if c.kind == "adapter":
                _say(f"[discover] LoRA adapter - not a chat model (attach via "
                     f"`adapter:` per model, or run/chat/serve --adapter): "
                     f"{c.path}", file=sys.stderr)
            if c.kind == "controlvector":
                _say(f"[discover] control vector - not a chat model (attach "
                     f"via `control_vectors:` per model, or run/chat/serve "
                     f"--control-vector): {c.path}", file=sys.stderr)
            if c.kind == "asr":
                _say(f"[discover] speech companion - not a chat model (pairs "
                     f"with its text model, or run/chat/serve --asr): {c.path}",
                     file=sys.stderr)

        made: list[tuple[ModelCfg, ClassifiedGguf]] = []
        for c in models:
            spec_flag = False if spec.speculative is False else bool(c.mtp)
            if spec_flag and not _arch_table.mtp_wired(c.arch):
                # The GGUF carries an MTP head, but no target class is wired
                # for the arch - `speculative: true` would fail at load.
                _say(f"[discover] faster-replies head present but not wired "
                     f"for arch {c.arch!r}; speculative stays off: {c.path}",
                     file=sys.stderr)
                spec_flag = False
            fam = _family_profiles.detect_family(c.arch, c.name)
            mc = ModelCfg(id=id_for[c.path], path=c.path, speculative=spec_flag,
                          family=fam if fam != "default" else None)
            _fit_in_memory(mc, c)
            made.append((mc, c))
            out.append(mc)

        if spec.pair_mmproj:
            mms = _pairing_order([c for c in group if c.kind == "mmproj"])
            # A configured model is a candidate beside the scanned ones; the
            # scanned ones pair as they would without it.
            old_mm = _configured_in_dir(_dir, configured) if mms else []
            for mm in mms:
                for tgt in _mmproj_targets(mm, made):
                    if tgt.mmproj is None and not getattr(tgt, "control_vectors", ()):
                        tgt.mmproj = mm.path
                        tgt.mmproj_paired = True
                if old_mm:
                    # Quiet when the call above said why already, or when
                    # an entry here names an mmproj: the user chose.
                    for tgt in _mmproj_targets(
                            mm, made + old_mm,
                            quiet=bool(made) or any(mc.mmproj for mc, _c in old_mm)):
                        if (any(tgt is mc for mc, _c in old_mm)
                                and tgt.mmproj is None
                                and not getattr(tgt, "control_vectors", ())
                                and tgt.id not in mmproj_pairs):
                            mmproj_pairs[tgt.id] = mm.path

        drafters = [c for c in group if c.kind == "drafter"]
        # The usual case: the target is configured already, so it is not in
        # `made` and only this lookup can pair it.
        old = _configured_in_dir(_dir, configured) if drafters else []
        old_ids = {mc.id for mc, _c in old}
        root = _mtp_folder_root(_dir) if drafters else None
        all_made.extend(made)
        for e in old + (_configured_in_repo(root, configured) if root else []):
            if e[0].id not in all_old_ids:
                all_old.append(e)
                all_old_ids.add(e[0].id)
        for dr in drafters:
            drafter_kinds[dr.path] = dr.drafter_kind
            targets = ([] if spec.speculative is False
                       else _drafter_targets(dr, made + old))
            for mc in targets:
                had = mc.draft_gguf
                mc.draft_gguf = dr.path
                mc.speculative = True
                if mc.id in old_ids and had != dr.path:
                    draft_pairs[mc.id] = dr.path
            if not targets:
                unpaired.append(dr)
            if (dr.declared or _sibling_drafter_repo(dr.path) or root) and (
                    not targets or dr.drafter_kind == "dflash2"):
                cross.append(dr)

    if spec.pair_mmproj:
        _pair_parent_mmproj(by_dir, all_made, configured, mmproj_pairs)

    # Cross-directory pass: a drafter that declares its base model (a DFlash 2
    # header does), or sits in a marked sibling repo of its target's, pairs
    # with that model wherever the scan found it, and a
    # DFlash 2 drafter takes over a target its same-directory DFlash v1
    # sibling claimed above. Declared hits only; the filename rule stays
    # same-directory. A drafter in a repo's MTP/ folder is the exception: it
    # pairs on the full rule with the models of its repo, the folders
    # find_mtp_companion searches from the target's side.
    if spec.speculative is not False:
        pool = all_made + all_old
        for dr in cross:
            root = _mtp_folder_root(os.path.dirname(dr.path))
            if root is None:
                targets = _drafter_targets(dr, pool, declared_only=True,
                                           drafter_kinds=drafter_kinds)
            else:
                targets = _drafter_targets(
                    dr, [e for e in pool if _in_repo(e[1].path, root)],
                    drafter_kinds=drafter_kinds)
            for mc in targets:
                loser = mc.draft_gguf
                mc.draft_gguf = dr.path
                mc.speculative = True
                if mc.id in all_old_ids and loser != dr.path:
                    draft_pairs[mc.id] = dr.path
                if loser and loser != dr.path:
                    _say(f"[discover] faster-replies file replaced for "
                         f"{mc.id}: {loser} -> {dr.path}", file=sys.stderr)
            if targets:
                unpaired = [d for d in unpaired if d.path != dr.path]
        # A model the passes above left plain drafts with the drafter its
        # load finds (companion_drafter): a companion-only family's in its
        # folder or an MTP/ in or beside it, a headless target's NextN
        # sidecar there or the one in a marked sibling repo. One in a quant
        # folder scanned without the repo's MTP/ pairs with that one, so
        # the entry drafts where `gmlx run` on its file does. So does a
        # companion-only model whose header names a head it does not draft
        # with: with none found it stays on under auto, for the build to
        # find one, and is plain under `speculative: true`, whose load
        # would refuse it.
        for mc, c in all_made:
            headed = (mc.speculative and not mc.draft_gguf
                      and _header_head_unused(c))
            dr = (None if mc.speculative and not headed
                  else _load_companion(mc, c))
            if dr is not None:
                mc.draft_gguf = dr.path
                mc.speculative = True
                drafter_kinds.setdefault(dr.path, dr.drafter_kind)
                unpaired = [d for d in unpaired if d.path != dr.path]
            elif headed and spec.speculative is True:
                mc.speculative = False
        # A configured model the scan walked past that names no drafter
        # gets the same one, as a pair the caller writes, where the passes
        # above found none for it.
        for ap in walked:
            mc = configured.get(ap)
            if mc is None or mc.draft_gguf or mc.native_mtp:
                continue
            c = classify_gguf(ap)
            dr = (_load_companion(mc, c)
                  if c is not None and c.kind == "model" and c.loadable else None)
            if dr is not None:
                draft_pairs[mc.id] = dr.path
                unpaired = [d for d in unpaired if d.path != dr.path]
    if spec.speculative == "auto":
        for mc, _c in all_made:
            mc.speculative_auto = bool(mc.speculative)
    # One line per drafter, for the scanned models it ends up with. A
    # configured model is the caller's to report: a sync writes its
    # drafter only with --add-companions.
    paired: dict[str, list[str]] = {}
    for mc, _c in all_made:
        if mc.draft_gguf:
            paired.setdefault(mc.draft_gguf, []).append(mc.id)
    for dpath in drafter_kinds:
        if dpath in paired:
            _say(f"[discover] faster replies paired (speculative on for "
                 f"{', '.join(paired[dpath])}): {dpath}", file=sys.stderr)
    for dr in unpaired:
        if dr.path not in named:
            _say(f"[discover] drafter not paired (configure via "
                 f"draft_gguf: on its model): {dr.path}", file=sys.stderr)


def _assign_ids(models, used_ids: set) -> dict[str, str]:
    """Map each model's path to a unique friendly id, quant tag always included.

    Every id carries its quant codec. The compact form (``q4``, ``iq2``, ``q8``)
    is the default; the full codec (``q4-k-m``) is substituted for any base id
    whose siblings would otherwise collapse onto the same compact codec (e.g.
    ``Q4_K_S`` + ``Q4_K_M`` both compress to ``q4``), so the suffix stays
    meaningful instead of degrading to a numeric tiebreak. A numeric ``-N`` is the
    last resort for a genuine full-codec clash. Mutates ``used_ids``."""
    info = []                                            # (path, base_id, compact, full)
    for c in models:
        bn = os.path.basename(c.path)
        base, qtag = derive_id(bn)
        compact, full = _id_codecs(bn)
        if base:
            info.append((c.path, base, compact, full))
        else:                                            # name was essentially just a codec
            codec_id = full or (_slug(qtag) if qtag else "") or "model"
            info.append((c.path, codec_id, "", ""))

    collide: dict[tuple[str, str], int] = {}             # (base_id, compact) -> count
    for _p, base_id, compact, _f in info:
        if compact:
            collide[(base_id, compact)] = collide.get((base_id, compact), 0) + 1

    assigned: dict[str, str] = {}
    for path, base_id, compact, full in info:
        if not full:                                     # no codec to append
            cand = base_id
        elif collide.get((base_id, compact), 0) > 1:     # compact would clash -> full codec
            cand = f"{base_id}-{full}"
        else:
            cand = f"{base_id}-{compact}"
        final, n = cand, 2
        while final in used_ids:
            final = f"{cand}-{n}"
            n += 1
        used_ids.add(final)
        assigned[path] = final
    return assigned


def _mmproj_targets(mm: ClassifiedGguf, made, *, quiet=False) -> list:
    """The models a sibling mmproj belongs to: each quant in ``made`` of the
    model it picks. ``[]`` if no confident match (logged). Two cases:

    * A **generic** projector name (``mmproj-F16.gguf`` -> no model name once the
      ``mmproj`` / codec markers are stripped) carries no signal, so it pairs
      when the models in the directory are all quants of one model, and stays
      unpaired when they are several models.
    * A **named** projector (``mmproj-Qwen2-VL-2B-Instruct-f16``) must actually
      match a model: the shared id-prefix has to cover most of the projector's
      name (>=70%, >=6 chars). A bare family overlap like ``qwen`` between a
      Qwen2-VL projector and a Qwen3-Embedding model is *not* enough - that loose
      match is exactly what mis-paired projectors onto unrelated models before.

    A projector whose header gives another hidden size than the header of
    the model it picks stays unpaired."""
    if not made:
        return []
    if mm.arch in _arch_table.NATIVE_ASR_ENCODER_ARCHES and mm.speech_checkpoint:
        # A speech encoder names its decoder's checkpoint: only that model.
        hits = [(mc, c) for mc, c in made
                if c.speech_checkpoint == mm.speech_checkpoint]
        if not hits and not quiet:
            _say(f"[discover] speech encoder unpaired (no model of NeMo "
                 f"checkpoint {mm.speech_checkpoint}): {mm.path}",
                 file=sys.stderr)
        return _same_width(mm, hits, quiet=quiet) if hits else []
    core = _mmproj_name(mm)
    if not core:                                     # generic projector, no name
        if len({_model_name(c) for _mc, c in made}) == 1:
            return _same_width(mm, made, quiet=quiet)
        if not quiet:
            _say(f"[discover] mmproj unpaired (ambiguous; several models): "
                 f"{mm.path}", file=sys.stderr)
        return []
    best, best_c, best_len = None, None, 0
    for mc, c in made:
        n = _common_prefix_len(core, mc.id)
        if n > best_len:
            best, best_c, best_len = mc, c, n
    if best is not None and best_c is not None \
            and _mmproj_name_matches(core, best.id):
        return _same_width(mm, [(mc, c) for mc, c in made
                                if _model_name(c) == _model_name(best_c)],
                           quiet=quiet)
    if not quiet:
        _say(f"[discover] mmproj unpaired (no model name matches {core!r}): "
             f"{mm.path}", file=sys.stderr)
    return []


def _model_name(c: ClassifiedGguf) -> tuple:
    """A model's arch, file name past its quant and hidden size: one value
    for all the quants of one model."""
    return c.arch, derive_id(os.path.basename(c.path))[0], c.n_embd


def _same_width(mm: ClassifiedGguf, made, *, quiet=False) -> list:
    """The models of ``made`` but those whose header gives another hidden
    size than the projector's (logged)."""
    off = [(mc, c) for mc, c in made
           if mm.n_embd and c.n_embd and mm.n_embd != c.n_embd]
    if off and not quiet:
        _say(f"[discover] mmproj unpaired (it projects to a hidden size "
             f"of {mm.n_embd}, {', '.join(mc.id for mc, _c in off)} "
             f"{'has' if len(off) == 1 else 'have'} "
             f"{', '.join(sorted({str(c.n_embd) for _mc, c in off}))}): "
             f"{mm.path}", file=sys.stderr)
    return [mc for mc, c in made if not any(mc is o for o, _c in off)]


def _mmproj_name(mm: ClassifiedGguf) -> str:
    """The model name in a projector's filename, ``""`` for a generic one."""
    core, _ = derive_id(os.path.basename(mm.path))   # markers (mmproj) stripped
    # llama.cpp's conversion default is mmproj-model-f16.gguf: a residual
    # core of "model" is the generic-name case, not a model called "model".
    return "" if core == "model" else core


def _mmproj_name_matches(core: str, model_id: str) -> bool:
    """A named projector matches a model when their shared id prefix covers
    most of the projector's name (>=70%, >=6 chars)."""
    return _common_prefix_len(core, model_id) >= max(6, int(0.7 * len(core)))


_SIZE_WORD_RE = re.compile(r"(\d+x)?\d+(\.\d+)?[bkm]|a\d+(\.\d+)?[bm]")


def _same_model_named(a: str, b: str) -> bool:
    """Whether the id slugs ``a`` and ``b`` name one model: past their size
    words, they share a run of two words, or every word of the shorter."""
    x, y = ([w for w in s.split("-") if not _SIZE_WORD_RE.fullmatch(w)]
            for s in (a, b))
    run = max((_common_run(x[i:], y[j:])
               for i in range(len(x)) for j in range(len(y))), default=0)
    return run >= min(2, len(x), len(y))


def _common_run(x: list, y: list) -> int:
    """The number of leading words ``x`` and ``y`` share."""
    n = 0
    while n < min(len(x), len(y)) and x[n] == y[n]:
        n += 1
    return n


def _pair_parent_mmproj(by_dir, made, configured, mmproj_pairs) -> None:
    """Pair a projector with no model beside it into the models one folder
    down, when every model there is the same one: a repository that keeps
    each quant in its own folder and the projector at its root, as
    unsloth's do. A projector whose header gives another hidden size, or
    names another model, than the models' headers stays unpaired. A
    configured model without an mmproj lands in ``mmproj_pairs``. Several
    projectors: the first in pairing order wins, as beside a model."""
    for parent, group in sorted(by_dir.items()):
        mmprojs = _pairing_order([c for c in group if c.kind == "mmproj"])
        if (not mmprojs or any(c.kind == "model" for c in group)
                or _configured_in_dir(parent, configured)):
            continue
        below = [c for d, g in by_dir.items() if os.path.dirname(d) == parent
                 for c in g if c.kind == "model"]
        old = [(mc, c) for ap, mc in configured.items()
               if os.path.dirname(os.path.dirname(ap)) == parent
               for c in [classify_gguf(ap)]
               if c is not None and c.kind == "model"]
        below += [c for _mc, c in old]
        old_mcs = [mc for mc, c in old if c.loadable]
        targets = [mc for mc, c in made
                   if os.path.dirname(os.path.dirname(c.path)) == parent]
        if not targets and not old_mcs:
            continue
        names = {_model_name(c) for c in below}
        ids = {i for c in below for i in c.declared}
        widths = {c.n_embd for c in below if c.n_embd}
        for mm in mmprojs:
            if len(names) > 1:
                _say(f"[discover] mmproj unpaired (the models in the folders "
                     f"below differ in name or arch): {mm.path}",
                     file=sys.stderr)
                continue
            if mm.n_embd and widths and widths != {mm.n_embd}:
                _say(f"[discover] mmproj unpaired (it projects to a hidden "
                     f"size of {mm.n_embd}, the models below have "
                     f"{', '.join(map(str, sorted(widths)))}): {mm.path}",
                     file=sys.stderr)
                continue
            if mm.declared and ids and not any(
                    _same_model_named(a, b) for a in mm.declared for b in ids):
                _say(f"[discover] mmproj unpaired (its header names "
                     f"{mm.declared[0]!r}, not the models below): {mm.path}",
                     file=sys.stderr)
                continue
            core = _mmproj_name(mm)
            hits = [mc for mc in targets + old_mcs
                    if not core or _mmproj_name_matches(core, mc.id)]
            if not hits:
                _say(f"[discover] mmproj unpaired (no model name matches "
                     f"{core!r}): {mm.path}", file=sys.stderr)
            for mc in hits:
                if mc.mmproj is not None or getattr(mc, "control_vectors", ()):
                    continue
                if any(mc is o for o in old_mcs):
                    mmproj_pairs.setdefault(mc.id, mm.path)
                else:
                    mc.mmproj = mm.path
                    mc.mmproj_paired = True


def _configured_in_dir(dirpath: str, configured) -> list:
    """``(ModelCfg, ClassifiedGguf)`` for each configured model in ``dirpath``.

    The scan skips these files, so only this lookup can offer them to a
    drafter beside them. One cached header read each."""
    out = []
    for ap, mc in configured.items():
        if os.path.dirname(ap) != dirpath:
            continue
        c = classify_gguf(ap)
        if c is not None and c.kind == "model" and c.loadable:
            out.append((mc, c))
    return out


def _mtp_folder_root(dirpath: str) -> str | None:
    """The repo folder above ``dirpath`` when ``dirpath`` is its ``MTP/``
    folder, else None."""
    if os.path.basename(dirpath).lower() != "mtp":
        return None
    return os.path.dirname(dirpath)


def _in_repo(path: str, root: str) -> bool:
    """Whether ``path`` sits in ``root`` or in a folder directly under it."""
    parent = os.path.dirname(path)
    return parent == root or os.path.dirname(parent) == root


def _configured_in_repo(root: str, configured) -> list:
    """:func:`_configured_in_dir` over ``root`` and its direct subfolders."""
    dirs = {os.path.dirname(ap) for ap in configured
            if _in_repo(ap, root)}
    return [e for d in sorted(dirs) for e in _configured_in_dir(d, configured)]


# A drafter repo named for its target's repo plus one of these markers
# (NVIDIA's ``<repo>-LiLiCorr-GGUF`` beside ``<repo>-GGUF``, OpenBMB's
# ``<repo>-DSpark-gguf``) pairs with the models of that repo wherever the
# scan found them.
_SIBLING_DRAFTER_MARKERS = ("LiLiCorr", "DSpark")

# Drafters that never pair on their own, by declared base id. Every lookup
# checks this: the serve scan, pull registration, and the chat, run and
# loader companion search. --draft-gguf and a configured draft_gguf still
# load them.
_NO_AUTO_PAIR = frozenset({
    # MiniCPM-V-4_7-1B's DSpark (its header declares MiniCPM-V-4.7 at the
    # drafter's own 214M). The 1B decodes faster alone on Apple silicon.
    "minicpm-v-4.7-214m",
})


def no_auto_pair(declared) -> bool:
    """Whether a drafter with these declared base ids stays unpaired."""
    return bool(declared) and not _NO_AUTO_PAIR.isdisjoint(declared)
_SIBLING_DRAFTER_MARKER_RE = re.compile(
    "-(?:" + "|".join(_SIBLING_DRAFTER_MARKERS) + ")(?=-gguf$|$)", re.IGNORECASE)


def _repo_name(path: str) -> str:
    """The repo a GGUF sits in: ``<org>--<repo>`` of an HF cache entry, else
    its directory's name (the ``<org>__<repo>`` local layout)."""
    parts = os.path.normpath(os.path.abspath(path)).split(os.sep)
    for part in reversed(parts[:-1]):
        if part.startswith("models--"):
            return part[len("models--"):].replace("--", "__", 1)
    return parts[-2] if len(parts) > 1 else ""


def _sibling_drafter_repo(drafter_path: str) -> str | None:
    """The target repo a marked drafter repo names, or None."""
    repo = _repo_name(drafter_path)
    target = _SIBLING_DRAFTER_MARKER_RE.sub("", repo)
    return target.lower() if target != repo else None


def _target_ids(c: ClassifiedGguf) -> set:
    """Ids a target answers to: its declared base ids plus ``general.name``."""
    ids = set(c.declared)
    if c.name:
        slug, _q = derive_id(c.name)
        if slug and slug != "model":
            ids.add(slug)
    return ids


def _names_family(declared, c: ClassifiedGguf) -> bool:
    """Whether a drafter id is the family part of one of ``c``'s ids: a
    drafter header that names ``Gemma-4`` alone serves a gemma-4 target of
    whatever size, and the filename then decides."""
    return any(t.startswith(f"{d}-") for d in declared for t in _target_ids(c))


def _drafter_targets(dr: ClassifiedGguf, made, *, declared_only: bool = False,
                     drafter_kinds: dict | None = None) -> list:
    """The models the drafter ``dr`` can serve; empty leaves it unpaired.

    A candidate must have a wired MTP class, a resident placement (MTP needs a
    resident base), an arch that :data:`arch_table.MTP_DRAFTER_ARCHES` lists
    for this drafter, a ``dflash`` container that serves its arch
    (:func:`arch_table.container_serves`), and an equal hidden size where
    both files declare one. A paired candidate is off the
    table unless a DFlash 2 drafter is replacing an incumbent of another kind
    (``drafter_kinds``: drafter path -> kind).

    Header identity decides first: a hit when the drafter's declared base ids
    meet the target's; a veto when both declare and disjointly, unless a
    drafter id names the target's family (``gemma-4`` before
    ``gemma-4-12b-it``). Otherwise (``declared_only`` off) the filename
    selects among the candidates, on the :func:`_mmproj_targets` rule, and a
    lone candidate pairs without it. Two quants of one target both pair on
    purpose."""
    if no_auto_pair(dr.declared):
        return []
    kinds = drafter_kinds or {}
    supersede = dr.drafter_kind == "dflash2"

    def _open(mc) -> bool:
        if mc.draft_gguf is None or mc.draft_gguf == dr.path:
            return True
        return supersede and kinds.get(mc.draft_gguf) != "dflash2"

    cands = [(mc, c) for mc, c in made
             if _open(mc) and _drafter_fits(dr, mc, c)]
    if not cands:
        return []
    sibling = _sibling_drafter_repo(dr.path)
    if sibling is not None:
        hits = [mc for mc, c in cands if _repo_name(c.path).lower() == sibling]
        if hits:
            return hits
    if dr.declared:
        hits = [mc for mc, c in cands if set(dr.declared) & _target_ids(c)]
        if hits:
            return hits
        cands = [(mc, c) for mc, c in cands
                 if not c.declared or _names_family(dr.declared, c)]
        if not cands:
            return []
    if declared_only:
        return []
    cands = [(mc, c) for mc, c in cands if mc.draft_gguf is None]
    if not cands:
        return []
    core, _ = derive_id(os.path.basename(dr.path))   # markers (dflash/draft) stripped
    hits = [mc for mc, _c in cands
            if core and core != "model"
            and _common_prefix_len(core, mc.id) >= max(6, int(0.7 * len(core)))]
    if hits:
        return hits
    return [cands[0][0]] if len(cands) == 1 else []


def _drafter_fits(dr: ClassifiedGguf, mc, c: ClassifiedGguf) -> bool:
    """Whether the drafter ``dr`` can serve the scanned model ``c`` (entry
    ``mc``), on the rule :func:`_drafter_targets` states."""
    return (_arch_table.mtp_wired(c.arch) and not mc.stream
            and not getattr(c, "decision", False)
            and _arch_table.drafter_serves(dr.arch, c.arch) is not False
            and _arch_table.container_serves(dr.container, c.arch)
            and not (dr.n_embd and c.n_embd and dr.n_embd != c.n_embd)
            and not _head_beats_drafter(dr, c))


def _header_head_unused(c: ClassifiedGguf) -> bool:
    """Whether the model ``c`` declares a head in its header that its load
    does not draft with: a companion-only family (``companion_only``)."""
    return c.mtp and companion_only(
        GGUF_ARCH_TO_MODEL_TYPE.get(c.arch or ""), c.path)


def _load_companion(mc, c: ClassifiedGguf) -> ClassifiedGguf | None:
    """The drafter a load of the model ``c`` (entry ``mc``) takes when none
    is named (:func:`companion_drafter`), when it classifies as a drafter
    that serves ``c``, or None. A target with a head of a family outside
    ``MTP_COMPANION_AUTO_MODEL_TYPES`` drafts with the head, so it gets
    none."""
    from .config_synth import GGUF_ARCH_TO_MODEL_TYPE

    hit = companion_drafter(GGUF_ARCH_TO_MODEL_TYPE.get(c.arch or ""), c.path)
    dr = classify_gguf(hit) if hit else None
    if dr is None or dr.kind != "drafter":
        return None
    return dr if _drafter_fits(dr, mc, c) else None


def _common_prefix_len(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


# Scaffold
def _rel(path: str, model_dirs) -> str:
    """A path relative to a model_dirs root (for a portable config), else absolute.
    An ``hf:`` cache ref is already portable - pass it through untouched."""
    if isinstance(path, str) and path.startswith("hf:"):
        return path
    ap = os.path.abspath(path)
    for d in model_dirs:
        dd = os.path.abspath(os.path.expanduser(os.path.expandvars(d)))
        if ap == dd or ap.startswith(dd + os.sep):
            return os.path.relpath(ap, dd)
    return ap


def paired_mark_matters() -> bool:
    """Whether a config this Mac writes keeps the scan's ``mmproj_paired``
    mark: only a split reads it, so only a Mac with a peer paired writes
    it, and a config written with no peer loads on a release that does
    not know the key. A config that has it is read as before."""
    try:
        from gmlx.cluster.pairing import ClusterHome

        return ClusterHome().has_peers()
    except Exception:  # noqa: BLE001 - an unreadable store pairs nothing
        return False


def model_to_entry(mc: ModelCfg, model_dirs) -> dict:
    """A plain config-entry dict for one :class:`ModelCfg` (``path`` plus any
    companions), for ``sync-models`` to splice into a YAML ``models:`` block. Paths render
    relative to a ``model_dirs`` root when possible, matching :func:`scaffold_yaml`."""
    entry: dict = {"path": _rel(mc.path, model_dirs)}
    if mc.mmproj:
        entry["mmproj"] = _rel(mc.mmproj, model_dirs)
        # The scan's mark on an mmproj it paired outlives the write.
        if mc.mmproj_paired and paired_mark_matters():
            entry["mmproj_paired"] = True
    if mc.draft_gguf:
        entry["draft_gguf"] = _rel(mc.draft_gguf, model_dirs)
    # A `draft_gguf` turns speculative decoding on at config load, so only
    # `auto` adds to it.
    if mc.speculative_auto:
        entry["speculative"] = "auto"
    elif mc.speculative and not mc.draft_gguf:
        entry["speculative"] = True
    if mc.stream:
        entry["stream"] = mc.stream
    return entry


def _fmt_num(v) -> str:
    """Render a YAML number without a trailing ``.0`` on whole floats (900.0 -> 900)."""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


_SAMPLING_SHORT = (("temperature", "t"), ("top_p", "top_p"), ("top_k", "top_k"),
                   ("min_p", "min_p"), ("repetition_penalty", "rep"),
                   ("presence_penalty", "presence"))
_SAMPLING_PART = (r"(?:" + "|".join(s for _k, s in _SAMPLING_SHORT)
                  + r")=-?[0-9][0-9.]*(?:e-?[0-9]+)?")
_FAMILY_COMMENT_RE = re.compile(
    r"# sampling \((?:gguf|(?:"
    + "|".join(re.escape(f) for f in sorted(_family_profiles.FAMILIES)
               if f != "default")
    + rf")(?: \+ gguf)?)\)(?:: {_SAMPLING_PART}(?: {_SAMPLING_PART})*)?")


def is_family_comment(line: str) -> bool:
    """Whether ``line`` is a comment line that :func:`family_comment`
    writes above an entry, ``# sampling (<family> + gguf): t=1 ...``. A
    sync removes only these lines, so a comment the user wrote never
    matches by accident."""
    return _FAMILY_COMMENT_RE.fullmatch(line.strip()) is not None


def family_comment(mc: ModelCfg) -> str:
    """A one-line sampling summary for a model entry's comment
    (``qwen3.6: t=1.0 top_p=0.95 top_k=20``): the family base refined by the
    GGUF's own embedded ``general.sampling.*`` -- the values serve time
    actually applies. "" when neither source knows anything. Documentation
    only -- detection re-runs from the GGUF header at serve time."""
    fam = mc.family
    base = (_family_profiles.family_base(fam).get("sampling", {})
            if fam and fam != "default" else {})
    hs = header_sampling(mc.path)
    eff = {**base, **hs}
    parts = [f"{s}={_fmt_num(eff[k])}" for k, s in _SAMPLING_SHORT if eff.get(k)]
    src = (fam if fam and fam != "default" else "") if not hs else (
        f"{fam} + gguf" if fam and fam != "default" else "gguf")
    if not src:
        return ""
    # `sampling (<src>):` and not `<src>: ...`: a comment that starts with a
    # bare `word:` reads as a commented-out key.
    return f"sampling ({src}): {' '.join(parts)}" if parts else f"sampling ({src})"


CONFIG_DOCS_URL = f"{DOCS_URL}config.html"


def _scaffold_server_block(dirs, *, hf_cache, port, token_queue_timeout_s,
                           stt, tts, embeddings, rerank, ttl_s,
                           default_model, disk_cache, disk_cache_gb,
                           embeddings_mmproj=None) -> list[str]:
    """The server block: the bind, the model folders and the chosen values."""
    lines = ["server:", "  host: 127.0.0.1", f"  port: {int(port or 8080)}"]
    if dirs:
        lines.append("  model_dirs:")
        lines.extend(f"    - {d}" for d in dirs)
    else:
        lines.append("  model_dirs: []")
    if hf_cache:
        lines.append("  hf_cache: true")
    if token_queue_timeout_s is not None:
        lines.append(f"  token_queue_timeout_s: {_fmt_num(token_queue_timeout_s)}")
    for key, value in (("stt", stt), ("tts", tts), ("embeddings", embeddings),
                       ("rerank", rerank)):
        if value:
            lines.append(f"  {key}: {value}")
        if key == "embeddings" and value and embeddings_mmproj is not None:
            lines.append("  embeddings_mmproj: "
                         + ("false" if embeddings_mmproj is False
                            else str(embeddings_mmproj)))
    lines.append("  defaults:")
    lines.append(f"    ttl_s: {_fmt_num(900 if ttl_s is None else ttl_s)}")
    if default_model:
        lines.append(f"    model: {default_model}")
    lines.append("  cache:")
    lines.append("    enabled: true")
    if disk_cache:
        gb = 50 if disk_cache_gb is None else disk_cache_gb
        lines.append("    disk:")
        from gmlx.config import default_apc_disk_path
        lines.append(f"      path: {default_apc_disk_path()}")
        lines.append(f"      max_gb: {_fmt_num(gb)}")
    lines.append("")
    return lines


# The comment an empty models block carries until the first model is added.
# Older gmlx wrote the first form.
NO_MODELS_COMMENTS = ("# No models found.", "# No models yet.")


def missing_dirs(dirs) -> list[str]:
    """The folders in ``dirs`` that do not exist yet."""
    return [d for d in dirs
            if not os.path.exists(os.path.expanduser(os.path.expandvars(d)))]


def _strip_no_models(tok):
    """``tok`` without the empty-models comment lines, or None when no line is left."""
    value = getattr(tok, "value", None)
    if not isinstance(value, str) or "# No models" not in value:
        return tok
    kept = [ln for ln in value.splitlines(keepends=True)
            if not ln.lstrip().startswith(NO_MODELS_COMMENTS)]
    if not kept:
        return None
    tok.value = "".join(kept)
    return tok


def drop_no_models_comment(doc) -> None:
    """Remove the empty-models comment from a ruamel round-trip ``doc``."""
    ca = getattr(doc, "ca", None)
    if ca is None:
        return
    if ca.end:
        ca.end = [t for t in map(_strip_no_models, ca.end)
                  if t is not None and t.value.strip()]
    for item in ca.items.values():
        for i, slot in enumerate(item):
            if isinstance(slot, list):
                item[i] = [t for t in map(_strip_no_models, slot) if t is not None] or None
            elif slot is not None:
                item[i] = _strip_no_models(slot)


def _scaffold_models_block(models, dirs) -> list[str]:
    """One entry per discovered model, each under its sampling comment."""
    lines = ["models:"]
    mark = any(m.mmproj_paired for m in models) and paired_mark_matters()
    if not models:
        lines.append("  # No models yet. `gmlx pull` adds one. For GGUF files you copy "
                     "into model_dirs, run `gmlx sync-models`.")
    for mc in sorted(models, key=lambda m: m.id):
        note = family_comment(mc)
        if note:
            lines.append(f"  # {note}")
        lines.append(f"  {mc.id}:")
        lines.append(f"    path: {_rel(mc.path, dirs)}")
        if mc.profile:
            lines.append(f"    profile: {mc.profile}")
        if mc.mmproj:
            lines.append(f"    mmproj: {_rel(mc.mmproj, dirs)}")
            if mc.mmproj_paired and mark:
                lines.append("    mmproj_paired: true")
        if mc.draft_gguf:
            # The drafter key turns speculative decoding on at load.
            lines.append(f"    draft_gguf: {_rel(mc.draft_gguf, dirs)}")
        if mc.speculative_auto:
            lines.append("    speculative: auto")
        elif mc.speculative and not mc.draft_gguf:
            lines.append("    speculative: true")
        if mc.stream:
            lines.append(f"    stream: {mc.stream}  # {STREAM_MARK_NOTE}")
    lines.append("")
    return lines


def scaffold_yaml(models: list[ModelCfg], *, model_dirs,
                  hf_cache: bool = False,
                  disk_cache: bool = False, disk_cache_gb=None,
                  stt=None, tts=None, embeddings=None, rerank=None,
                  embeddings_mmproj=None,
                  default_model=None, aliases=None, ttl_s=None,
                  token_queue_timeout_s=None, talk=None, port=None) -> str:
    """Emit a starter YAML config from discovered models. The file holds only a
    header, the chosen server values and the model entries; every other key is
    documented at :data:`CONFIG_DOCS_URL`. Local paths render relative to
    ``model_dirs`` when possible; ``hf:`` cache refs pass through portably. The
    output parses cleanly via :func:`config.load_config`. ``hf_cache`` writes
    ``server.hf_cache: true`` (set by ``init --from-hf-cache`` so the
    cache-resident entries resolve).

    ``stt`` / ``tts`` / ``embeddings`` / ``rerank`` write ``server.<svc>``,
    and ``embeddings_mmproj`` (a path, or False) ``server.embeddings_mmproj``;
    ``ttl_s`` and ``token_queue_timeout_s`` write their server keys (``0`` =>
    never / wait forever); ``default_model`` writes ``server.defaults.model``;
    ``aliases`` (``{name: id}``) writes an ``aliases:`` block. ``disk_cache`` turns
    the APC SSD tier on, with ``disk_cache_gb`` as the per-namespace ``max_gb`` cap
    (default 50 when unset). All must reference ids that exist in ``models`` - the
    caller curates that. ``talk`` (``{voice, wake_word, mode}``) writes a top-level
    ``talk:`` block for the voice-chat client. ``port`` overrides the default 8080
    (``init --port``)."""
    # Anchor cwd-relative roots: the server resolves `model_dirs` against its
    # own cwd (launchd runs at `/`), so a root written as typed ("models")
    # silently yields a zero-model server from any other directory. `~` and
    # `$VAR` forms stay verbatim -- they expand at load and stay portable.
    dirs = [d if d.startswith(("~", "$")) or os.path.isabs(os.path.expandvars(d))
            else os.path.abspath(d)
            for d in model_dirs]
    lines = [
        "# gmlx configuration, written by `gmlx init`.",
        f"# Every key, with its default: {CONFIG_DOCS_URL}",
        "# The settings a server runs with: gmlx serve --print-config",
        "# The sampling each model starts from: gmlx profiles",
        "",
    ]
    lines += _scaffold_server_block(
        dirs, hf_cache=hf_cache, port=port,
        token_queue_timeout_s=token_queue_timeout_s,
        stt=stt, tts=tts, embeddings=embeddings, rerank=rerank, ttl_s=ttl_s,
        embeddings_mmproj=embeddings_mmproj,
        default_model=default_model, disk_cache=disk_cache,
        disk_cache_gb=disk_cache_gb)
    if aliases:
        lines.append("aliases:")
        lines.extend(f"  {name}: {target}" for name, target in aliases.items())
        lines.append("")
    lines += _scaffold_models_block(models, dirs)
    if talk:
        lines.append("talk:")
        lines.append(f"  voice: {talk['voice']}")
        lines.append(f"  wake_word: \"{talk['wake_word']}\"")
        lines.append(f"  mode: {talk['mode']}")
        lines.append("  push_to_talk_modifier: "
                     f"{talk.get('push_to_talk_modifier', 'globe')}")
        lines.append("")
    return "\n".join(lines)
