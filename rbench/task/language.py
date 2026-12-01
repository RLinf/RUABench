"""Task-owned paraphrases and descriptions, with only public goal substitutions."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from random import Random

import yaml


@dataclass(frozen=True)
class TaskLanguage:
    instructions: tuple[str, ...]
    description: str


@dataclass(frozen=True)
class EpisodeLanguage:
    index: int
    instruction: str
    language: TaskLanguage


def sample_episode_language(task, seed):
    """Freeze one rendered command, using an RNG independent of scene sampling."""
    task.__dict__.pop("_episode_language", None)
    language = task_language(task)
    index = Random(seed).randrange(len(language.instructions))
    selected = EpisodeLanguage(index, language.instructions[index], language)
    task._episode_language = selected
    descriptor = getattr(type(task), "instruction", None)
    if not isinstance(descriptor, property) or descriptor.fset is not None:
        task.__dict__.setdefault("_language_original_instruction", task.instruction)
        task.instruction = selected.instruction
    return selected


def episode_instruction(task):
    selected = getattr(task, "_episode_language", None)
    return selected.instruction if selected is not None else task.instruction


@lru_cache(maxsize=None)
def language_resource(task_id):
    path = Path(__file__).with_name("config") / task_id / "language.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None


def instruction_template(task_id):
    return language_resource(task_id)["instructions"][0]


def task_language(task):
    """Render task-owned text without sampling or advancing a clock.

    Tasks decide whether their current configuration uses the language resource.
    Other configurations and uncovered tasks retain their original instruction.
    """
    selected = getattr(task, "_episode_language", None)
    if selected is not None:
        return selected.language
    resource = language_resource(getattr(task, "task_id", ""))
    if resource and getattr(task, "_language_enabled", True):
        # Only public goals enter the text, never hidden mappings or schedules.
        context = {
            "target_number": getattr(task, "target_number", "requested"),
        }
        return TaskLanguage(
            tuple(text.format_map(context) for text in resource["instructions"]),
            resource["description"].format_map(context),
        )
    return TaskLanguage((task.instruction,), task.instruction)
