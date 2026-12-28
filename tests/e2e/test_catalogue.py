"""Check the installed CLI and task resources without starting Isaac."""

import json
import subprocess
import sysconfig
from pathlib import Path

import pytest

from ruabench.core.config import read_document
from ruabench.runner.cli import task_instruction
from ruabench.task import registry


def _cli(cwd, *args):
    executable = Path(sysconfig.get_path("scripts")) / "ruabench"
    return subprocess.check_output([executable, *args], cwd=cwd, text=True, timeout=90)


def _check_numbers(rows):
    # Check before the registry turns the catalogue into dictionaries.
    numbers = [row["number"] for row in rows]
    assert len(set(numbers)) == len(numbers), "duplicate task number"
    assert sorted(numbers) == list(range(1, len(rows) + 1))


def test_installed_cli_help(tmp_path):
    help_text = _cli(tmp_path, "--help")
    for command in ("list", "run", "eval", "metrics"):
        assert command in help_text


def test_installed_catalogue(tmp_path):
    catalogue = registry.TASK_CATALOGUE
    _check_numbers(catalogue)
    assert len({row["task_id"] for row in catalogue}) == len(catalogue)
    assert registry.resolve_task_id("task 01") == "C-TR-01"
    inventory = json.loads(_cli(tmp_path, "list", "--json"))
    for entry, listed in zip(catalogue, inventory, strict=True):
        task_id = entry["task_id"]
        public_id = f"task {entry['number']:02d}"
        assert registry.resolve_task_id(public_id) == task_id
        assert listed["task_id"] == public_id
        assert listed["config_id"] == task_id
        config = registry.task_config_path(task_id)
        assert read_document(config)["task_id"] == task_id
        language = read_document(config.with_name("language.yaml"))
        assert language["description"].strip(), task_id
        instructions = language["instructions"]
        assert instructions and all(text.strip() for text in instructions), task_id
        assert listed["instruction"] == instructions[0]


def test_duplicate_task_number():
    first, second = registry.TASK_CATALOGUE[:2]
    with pytest.raises(AssertionError, match="duplicate task number"):
        _check_numbers([first, dict(second, number=first["number"])])


def test_missing_language_file(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "task_config_path", lambda task_id: tmp_path / "task.yaml")
    with pytest.raises(ValueError, match=r"missing language\.yaml"):
        task_instruction("fixture-without-language")


def test_unknown_task_number():
    with pytest.raises(ValueError, match="Unknown task number"):
        registry.resolve_task_id("task 00")
