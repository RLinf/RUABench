"""Unified environment interaction and scheduling."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rbench.runtime.environment import RBenchEnvironment

__all__ = ["RBenchEnvironment"]


def __getattr__(name):
    if name != "RBenchEnvironment":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from rbench.runtime.environment import RBenchEnvironment

    globals()[name] = RBenchEnvironment
    return RBenchEnvironment


def __dir__():
    return sorted(set(globals()) | set(__all__))
