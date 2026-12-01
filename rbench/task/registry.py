import json
from importlib import import_module
from pathlib import Path

from omegaconf import DictConfig, ListConfig, OmegaConf

from rbench.task.base import BaseTask as BaseTask

__all__ = [
    "ACTIVE_TASK_IDS",
    "TASK_CATALOGUE",
    "TASK_IDS",
    "TASK_NUMBERS",
    "create_task",
    "public_task_id",
    "resolve_task_id",
    "task_config_path",
    "tasks",
]

# Basic tasks use 01-32; composite tasks retain 36-48 (42 unassigned). Stable IDs identify tasks across versions.
TASK_CATALOGUE = json.loads(Path(__file__).with_name("catalogue.json").read_text(encoding="utf-8"))
TASK_NUMBERS = {row["task_id"]: row["number"] for row in TASK_CATALOGUE}
_TASKS_BY_NUMBER = {row["number"]: row["task_id"] for row in TASK_CATALOGUE}
TASK_IDS = ACTIVE_TASK_IDS = tuple(TASK_NUMBERS)
_TASK_CLASSES = {row["task_id"]: row["class"] for row in TASK_CATALOGUE}


def public_task_id(task_id: str) -> str:
    return f"task {TASK_NUMBERS[task_id]:02d}" if task_id in TASK_NUMBERS else task_id


def resolve_task_id(task_id: str) -> str:
    """Accept task N, task-N, task_N or N, including zero padding; retain stable IDs."""
    value = str(task_id).strip().lower().replace("-", " ").replace("_", " ")
    number = value.removeprefix("task ")
    if number.isdecimal():
        index = int(number)
        if index not in _TASKS_BY_NUMBER:
            raise ValueError(f"Unknown task number: {task_id}")
        return _TASKS_BY_NUMBER[index]
    return task_id


def _task_type(task_id: str) -> type[BaseTask]:
    module, name = _TASK_CLASSES[task_id].split(":")
    return getattr(import_module(module), name)


def tasks() -> dict[str, type[BaseTask]]:
    return {task_id: _task_type(task_id) for task_id in TASK_IDS}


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
        if isinstance(key, str) and key in reads:
            return reads[key]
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
    return _task_type(resolve_task_id(task_id))(runtime_task_config(config))


def task_config_path(task_id: str) -> Path:
    task_id = resolve_task_id(task_id)
    if task_id not in TASK_NUMBERS:
        raise ValueError(f"Unknown task: {task_id}")
    return Path(__file__).parent / "config" / task_id / "task.yaml"
