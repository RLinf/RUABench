"""Load optional compiled C++ extensions installed into ``site-packages/ruabench_native``."""

from __future__ import annotations

import sysconfig
from importlib import import_module
from pathlib import Path

NATIVE_PACKAGE = "ruabench_native"


def default_target_dir() -> Path:
    """Return the active Python environment's ``platlib`` directory for compiled extensions."""
    return Path(sysconfig.get_path("platlib")) / NATIVE_PACKAGE


def load_optional(name: str):
    """Import ``ruabench_native.<name>`` when built, otherwise return ``None``."""
    module_name = f"{NATIVE_PACKAGE}.{name}"
    try:
        return import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name not in {NATIVE_PACKAGE, module_name}:
            raise
        return None
