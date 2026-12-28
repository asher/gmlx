"""Look up a module that may never have been imported."""

from __future__ import annotations

import sys
from types import ModuleType


def loaded(name: str) -> ModuleType | None:
    """The module ``name`` when its import has finished, else None.

    ``sys.modules`` also holds a module that another thread is still
    importing, without the names its body has yet to define."""
    mod = sys.modules.get(name)
    spec = getattr(mod, "__spec__", None)
    if getattr(spec, "_initializing", False):
        return None
    return mod
