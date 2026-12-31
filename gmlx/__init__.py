"""gmlx - a local inference platform for Apple Silicon: run, chat with,
serve, and fine-tune community GGUF models natively on MLX.

``load_model`` loads any text-only GGUF (the K-quant, legacy, and IQ codec
families) straight off the file - no safetensors round-trip, no conversion -
into an mlx-lm-compatible ``class Model`` whose quantized leaves are
``KQuant*`` modules, gated only on gmlx recognizing the GGUF arch.

The K-quant ops/kernels come from the companion ``mlx-kquant`` project (a
runtime dependency). mlx-vlm and mlx-lm are part of gmlx, copied into
``gmlx._vendor``.
"""

from __future__ import annotations

import importlib

DOCS_URL = "https://asher.github.io/gmlx/"

# Exports are resolved lazily (PEP 562) so that importing the package - e.g.
# for `gmlx --help` / `validate` / `pull`, which never touch a model -
# doesn't pay the MLX + kernel-extension import, and so a broken runtime
# environment fails at first *use* with a message naming the missing piece.
_EXPORTS = {
    "load_model": "load.loader",
    "resolve_model": "load.resolve",
    "validate": "commands.manage",
    "kld": "commands.kld",
    "train_lora": "commands.train",
    "train_rl": "tune.rl",
    "RLConfig": "tune.rl",
    "eval_rl_model": "tune.rl",
    "generate": "gen.generation",
    "bench": "gen.benchmarks",
    # The preflight function is deliberately not exported: it shares its name
    # with its submodule, and once anything imports gmlx.load.preflight (the
    # loader does) the submodule attribute shadows a lazy export - the name
    # would resolve to the function or the module depending on import order.
    # Use `from gmlx.load.preflight import preflight`.
    "UnsupportedCodecError": "load.preflight",
    "ARCH_TABLE": "load.arch_table",
    "UnsupportedArchError": "load.arch_table",
    "KQuantLinear": "load.modules",
    "KQuantEmbedding": "load.modules",
    "KQuantSwitchLinear": "load.modules",
    "KQuantMultiLinear": "load.modules",
    "install_kquant_modules": "load.modules",
    "install_gguf_bridge": "serve.bridge_lm",
    # The prompt cache of a gmlx model, in the owned cache classes. Tools
    # that score a gmlx model (mlx-kld) call it in place of mlx-lm's.
    "make_prompt_cache": "cache.kv_cache",
    # Tokenizer-only entry points: synthesize the HF tokenizer from GGUF
    # metadata without paying the model load. Used by eval tooling (mlx-kld)
    # that needs tokenizer parity checks before deciding to load weights.
    "detect_arch": "load.remap",
    "load_tokenizer_from_gguf": "load.tokenizer",
    # Vocabulary bytes for tools that line up two tokenizers over one text.
    "token_bytes": "load.tokenizer",
    "whitespace_start_mask": "load.tokenizer",
    "vocab_map_hash": "load.tokenizer",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name == "__version__":
        from importlib import metadata
        try:
            version = metadata.version("gmlx")
        except metadata.PackageNotFoundError:  # uninstalled checkout
            version = "0.0.0+unknown"
        globals()[name] = version
        return version
    try:
        module_name = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        module = importlib.import_module(f".{module_name}", __name__)
    except ImportError as exc:  # pragma: no cover - exercised without runtime deps
        raise ImportError(
            "gmlx requires mlx, mlx-kquant, transformers, "
            "tokenizers, and gguf at runtime (Apple Silicon for the Metal "
            f"kernels). Importing gmlx.{module_name} failed - install "
            "with:  pip install gmlx"
        ) from exc
    value = getattr(module, name)
    globals()[name] = value  # cache so subsequent lookups skip __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_EXPORTS) | {"__version__"})
