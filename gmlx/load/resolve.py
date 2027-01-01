"""Resolve a local GGUF path or server-config model id/alias to a file path."""

from __future__ import annotations

import os


def resolve_model(raw: str | os.PathLike[str], *, config: str | os.PathLike[str] | None = None) -> str:
    """Resolve ``raw`` to an absolute local GGUF file path.

    Accepts a local path (with ``~`` expansion) or a bare model id/alias from
    the server config (including auto-discovered models under ``model_dirs``).
    Raises ``FileNotFoundError`` if no matching file exists and
    ``gmlx.config.ConfigError`` if the config cannot be read.
    """
    raw_s = os.fspath(raw)
    cfg_s = os.fspath(config) if config is not None else None
    expanded = os.path.expanduser(raw_s)
    if os.path.isfile(expanded):
        return os.path.abspath(expanded)
    if "/" in raw_s or os.sep in raw_s or raw_s.lower().endswith(".gguf"):
        raise FileNotFoundError(
            f"model not found: {raw_s!r}. Pass an existing local .gguf path or "
            "pull it with gmlx pull."
        )

    import gmlx.config as cfgmod
    from gmlx.load.discovery import fill_families, merge_discovered

    cfg, _ = cfgmod.load_cli_config(cfg_s)
    if cfg is not None:
        if raw_s.split("@", 1)[0] not in cfg.models and raw_s not in cfg.aliases:
            merge_discovered(cfg)
        fill_families(cfg)
        rm = cfgmod.resolve_cli_model(raw_s, cfg)
        if rm is not None and os.path.isfile(rm.path):
            return os.path.abspath(rm.path)
    raise FileNotFoundError(
        f"model not found: {raw_s!r}. Pass an existing local .gguf path or "
        "a model id/alias from your server config."
    )
