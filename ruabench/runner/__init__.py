"""Runner package: episode config, environment execution, CLI, recording, and evaluation."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from ruabench.core.config import (
    CONFIG_DEFAULTS,
    CONFIG_DIR,
    CONFIG_GROUPS,
    GROUP_DEFAULT_FILES,
    PATH_FIELDS,
    config_default_path,
    device_placements,
    group_default_path,
)
from ruabench.env.session import (
    SimulationSession,
    configure_warp_cache,
    register_environment_factory,
)

if TYPE_CHECKING:
    from ruabench.env.world import IsaacWorld as IsaacWorld
    from ruabench.runner import config as config
    from ruabench.runner.cli import run_main as main
    from ruabench.runner.cli import run_main as run_main
    from ruabench.runner.config import TASK_IDS as TASK_IDS
    from ruabench.runner.config import EpisodeConfig as EpisodeConfig
    from ruabench.runner.config import RunConfig as RunConfig
    from ruabench.runner.config import RunMode as RunMode
    from ruabench.runner.config import create_task as create_task
    from ruabench.runner.config import load_task_definition as load_task_definition
    from ruabench.runner.config import offline_vla as offline_vla
    from ruabench.runner.config import prepare_paths as prepare_paths
    from ruabench.runner.config import prepare_task_layer as prepare_task_layer
    from ruabench.runner.config import resolve_episode as resolve_episode
    from ruabench.runner.config import resolve_step_budget as resolve_step_budget
    from ruabench.runner.config import resolve_task_id as resolve_task_id
    from ruabench.runner.config import runtime_task_config as runtime_task_config
    from ruabench.runner.config import sample_lighting as sample_lighting
    from ruabench.runner.config import task_config_path as task_config_path
    from ruabench.runner.config import validate_vla_mode as validate_vla_mode
    from ruabench.runner.environment import RemoteEnvironmentClient as RemoteEnvironmentClient
    from ruabench.runner.environment import RUABenchEnvironment as RUABenchEnvironment

__all__ = [
    "CONFIG_DEFAULTS",
    "CONFIG_DIR",
    "CONFIG_GROUPS",
    "EpisodeConfig",
    "GROUP_DEFAULT_FILES",
    "IsaacWorld",
    "PATH_FIELDS",
    "RUABenchEnvironment",
    "RemoteEnvironmentClient",
    "RunConfig",
    "RunMode",
    "SimulationSession",
    "TASK_IDS",
    "config",
    "config_default_path",
    "configure_warp_cache",
    "create_task",
    "device_placements",
    "group_default_path",
    "load_task_definition",
    "main",
    "offline_vla",
    "prepare_paths",
    "prepare_task_layer",
    "resolve_episode",
    "resolve_step_budget",
    "resolve_task_id",
    "run_main",
    "runtime_task_config",
    "sample_lighting",
    "task_config_path",
    "validate_vla_mode",
]

_CONFIG_EXPORTS = frozenset(
    {
        "EpisodeConfig",
        "RunConfig",
        "RunMode",
        "TASK_IDS",
        "create_task",
        "load_task_definition",
        "offline_vla",
        "prepare_paths",
        "prepare_task_layer",
        "resolve_episode",
        "resolve_step_budget",
        "resolve_task_id",
        "runtime_task_config",
        "sample_lighting",
        "task_config_path",
        "validate_vla_mode",
    }
)
_CONFIG_COMPAT_ATTRS = frozenset({"_check_inputs", "_resolve_episode"})


def _create_default_environment(**options):
    """Keep runner imports lightweight until the constructor is actually needed."""
    from ruabench.runner.environment import RUABenchEnvironment

    return RUABenchEnvironment(**options)


register_environment_factory(_create_default_environment)


def __getattr__(name: str):
    if name == "IsaacWorld":
        from ruabench.env.world import IsaacWorld

        return IsaacWorld
    if name in {"main", "run_main"}:
        from ruabench.runner import cli

        return cli.run_main
    if name in {"RUABenchEnvironment", "RemoteEnvironmentClient"}:
        from ruabench.runner import environment

        return getattr(environment, name)
    if name == "config" or name in _CONFIG_EXPORTS or name in _CONFIG_COMPAT_ATTRS:
        config_module = import_module(".config", __name__)
        return config_module if name == "config" else getattr(config_module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
