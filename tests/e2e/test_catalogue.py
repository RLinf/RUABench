"""Check the installed CLI and task resources without starting Isaac."""

import json
import subprocess
import sysconfig
from pathlib import Path

from ruabench.core.config import read_document
from ruabench.task import registry


def _cli(cwd, *args):
    executable = Path(sysconfig.get_path("scripts")) / "ruabench"
    return subprocess.check_output([executable, *args], cwd=cwd, text=True, timeout=90)


def test_installed_cli_help(tmp_path):
    help_text = _cli(tmp_path, "--help")
    for command in ("list", "run", "eval", "metrics"):
        assert command in help_text


def test_installed_catalogue(tmp_path):
    catalogue = registry.TASK_CATALOGUE
    assert len({row["task_id"] for row in catalogue}) == len(catalogue)
    assert registry.resolve_task_id("task 01") == "C-TR-01"
    inventory = json.loads(_cli(tmp_path, "list", "--json"))
    for index, (entry, listed) in enumerate(zip(catalogue, inventory, strict=True), start=1):
        assert entry["number"] == index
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


def test_installed_task_implementations():
    implementations = registry.tasks()
    assert set(implementations) == set(registry.TASK_IDS)
    for task_id, task_type in implementations.items():
        assert issubclass(task_type, registry.BaseTask), task_id
