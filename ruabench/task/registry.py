import json
import sys
from importlib import import_module
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf

from ruabench.core.config import register_task_registry
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.shared import declarations

__all__ = [
    "ACTIVE_TASK_IDS",
    "TASK_CATALOGUE",
    "TASK_IDS",
    "TASK_NUMBERS",
    "create_task",
    "public_task_id",
    "resolve_task_id",
    "source_task_id",
    "task_for_embodiment",
    "task_embodiment",
    "task_config_path",
    "task_type",
    "tasks",
]

# Numbers are contiguous 01-73: atomic 01-32, composite 33-42, bimanual gripper 43-60,
# bimanual dexterous 61-65, single-arm dexterous 66-73.
TASK_CATALOGUE = json.loads(Path(__file__).with_name("catalogue.json").read_text(encoding="utf-8"))
TASK_NUMBERS = {row["task_id"]: row["number"] for row in TASK_CATALOGUE}
_TASKS_BY_NUMBER = {row["number"]: row["task_id"] for row in TASK_CATALOGUE}
TASK_IDS = ACTIVE_TASK_IDS = tuple(TASK_NUMBERS)
_TASK_CLASSES = {row["task_id"]: row["class"] for row in TASK_CATALOGUE}
_TASK_CONFIGS = {row["task_id"]: row["config"] for row in TASK_CATALOGUE}


# A registered entry owns its config and language. The source owns the shared
# task implementation, sampling namespace and published layout identity.
_SOURCES = {
    row["task_id"]: row["source_task_id"] for row in TASK_CATALOGUE if "source_task_id" in row
}
_EMBODIMENTS = {row["task_id"]: row["embodiment"] for row in TASK_CATALOGUE if "embodiment" in row}
_ENTRIES = {(source, _EMBODIMENTS[entry]): entry for entry, source in _SOURCES.items()}


def source_task_id(task_id: str) -> str:
    """Return the original task identity used by shared scene and scoring logic."""
    return _SOURCES.get(task_id, task_id)


def task_embodiment(task_id: str) -> str | None:
    """A dedicated entry binds a robot. Ordinary tasks retain their YAML defaults."""
    return _EMBODIMENTS.get(task_id)


def task_for_embodiment(task_id: str, embodiment: str) -> str:
    """Select the registered counterpart, retaining unpaired tasks unchanged."""
    return _ENTRIES.get((task_id, embodiment), task_id)


_EMBODIMENT_SUFFIXES = ("_single_dex", "_dual_dex", "_single", "_dual")


def _workflow_from_config(config_path: str) -> str:
    stem = Path(config_path).parent.name.strip().lower().replace("-", "_")
    for suffix in _EMBODIMENT_SUFFIXES:
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def _semantic_task_aliases() -> dict[str, str]:
    aliases: dict[str, str] = {}
    by_workflow: dict[str, list[str]] = {}
    for row in TASK_CATALOGUE:
        task_id = row["task_id"]
        config_name = Path(row["config"]).parent.name.strip().lower().replace("-", "_")
        aliases[config_name] = task_id
        workflow = _workflow_from_config(row["config"])
        by_workflow.setdefault(workflow, []).append(task_id)
    for workflow, task_ids in by_workflow.items():
        if len(task_ids) == 1:
            aliases.setdefault(workflow, task_ids[0])
    return aliases


_SEMANTIC_TASK_ALIASES = _semantic_task_aliases()


def public_task_id(task_id: str) -> str:
    return f"task {TASK_NUMBERS[task_id]:02d}" if task_id in TASK_NUMBERS else task_id


def resolve_task_id(task_id: str) -> str:
    """Accept task N, task-N, task_N, N, config names, or unique workflow names; retain stable IDs."""
    value = str(task_id).strip().lower().replace("-", " ").replace("_", " ")
    number = value.removeprefix("task ")
    if number.isdecimal():
        index = int(number)
        if index not in _TASKS_BY_NUMBER:
            raise ValueError(f"Unknown task number: {task_id}")
        return _TASKS_BY_NUMBER[index]
    semantic_key = value.replace(" ", "_")
    if semantic_key in _SEMANTIC_TASK_ALIASES:
        return _SEMANTIC_TASK_ALIASES[semantic_key]
    return task_id


def _registered_id(task_id: str) -> str:
    resolved = resolve_task_id(task_id)
    if resolved not in _TASK_CLASSES:
        raise ValueError(f"Unknown task: {task_id}")
    return resolved


def task_type(task_id: str) -> type[BaseTask]:
    module, name = _TASK_CLASSES[_registered_id(task_id)].split(":")
    return getattr(import_module(module), name)


def tasks() -> dict[str, type[BaseTask]]:
    return {task_id: task_type(task_id) for task_id in TASK_IDS}


class RuntimeTaskList(ListConfig):
    """Keep immutable sequence reads cheap while preserving OmegaConf's container API."""

    def __getitem__(self, index):
        reads = self.__dict__.setdefault("_runtime_reads", {})
        content = self.__dict__["_content"]
        key = (
            (index, len(content)) if isinstance(index, int) and isinstance(content, list) else None
        )
        if key is not None and key in reads:
            return reads[key]
        frozen = key is not None and self._get_flag("readonly")
        value = super().__getitem__(index)
        if frozen and not OmegaConf.is_interpolation(self, index):
            reads[key] = value
        return value

    def _set_item_impl(self, key, value):
        self.__dict__.pop("_runtime_reads", None)
        return super()._set_item_impl(key, value)

    def __delitem__(self, key):
        self.__dict__.pop("_runtime_reads", None)
        return super().__delitem__(key)

    def sort(self, *args, **kwargs):
        self.__dict__.pop("_runtime_reads", None)
        return super().sort(*args, **kwargs)


class RuntimeTaskConfig(DictConfig):
    """Reuse reads from frozen task settings without caching interpolations or absent keys."""

    def __init__(self, content, **kwargs):
        super().__init__(content, **kwargs)
        # Preserve OmegaConf nodes, metadata and parent-relative interpolation in this owned copy.
        nodes = self.__dict__["_content"]
        if not isinstance(nodes, dict):
            return
        for key, node in tuple(nodes.items()):
            if isinstance(node, (DictConfig, ListConfig)):
                container = RuntimeTaskConfig if isinstance(node, DictConfig) else RuntimeTaskList
                nodes[key] = container(node, parent=self, key=key)

    def __len__(self):
        content = self.__dict__["_content"]
        return len(content) if isinstance(content, dict) else super().__len__()

    def get(self, key, default_value=None):
        reads = self.__dict__.get("_runtime_reads", {})
        if isinstance(key, str):
            if key in reads:
                return reads[key]
            # Avoid building key suggestions for an ordinary optional read. Typed keys
            # such as enums still need OmegaConf's normalization and validation.
            nodes = self.__dict__["_content"]
            if (
                isinstance(nodes, dict)
                and key not in nodes
                and self._metadata.key_type in (Any, str)
            ):
                return default_value
        return super().get(key, default_value)

    def _get_impl(self, key, **kwargs):
        reads = self.__dict__.setdefault("_runtime_reads", {})
        if isinstance(key, str) and key in reads:
            return reads[key]
        frozen = isinstance(key, str) and self._get_flag("readonly")
        value = super()._get_impl(key, **kwargs)
        if frozen and key in self and not OmegaConf.is_interpolation(self, key):
            reads[key] = value
        return value

    def _set_item_impl(self, key, value):
        self.__dict__.pop("_runtime_reads", None)
        return super()._set_item_impl(key, value)

    def __delitem__(self, key):
        self.__dict__.pop("_runtime_reads", None)
        return super().__delitem__(key)


def runtime_task_config(config):
    if (
        OmegaConf.is_config(config)
        and OmegaConf.is_readonly(config)
        and not isinstance(config, RuntimeTaskConfig)
    ):
        # Keep the public schema frozen; optional runtime reads need no struct error formatting.
        config = RuntimeTaskConfig(config)
        OmegaConf.set_struct(config, False)
    return config


def create_task(task_id: str, config=None) -> BaseTask:
    task_id = _registered_id(task_id)
    cls = task_type(task_id)
    config = runtime_task_config(config)
    factory = getattr(cls, "from_config", cls)
    instance = factory(config)
    if task_id in _SOURCES:
        instance.entry_id = task_id
    return instance


def task_config_path(task_id: str) -> Path:
    return Path(__file__).parent / _TASK_CONFIGS[_registered_id(task_id)]


register_task_registry(sys.modules[__name__], declarations)
