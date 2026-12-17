"""Simulation environments, worlds, scenes, cameras, robots, planners, and observations."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ruabench.env.task_env import TaskEnv

__all__ = ["TaskEnv"]


def __getattr__(name: str):
    if name == "TaskEnv":
        from ruabench.env.task_env import TaskEnv

        globals()["TaskEnv"] = TaskEnv
        return TaskEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
