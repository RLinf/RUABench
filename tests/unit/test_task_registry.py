"""Check task number mappings and error handling without invoking the CLI."""

import pytest

from ruabench.runner.cli import task_instruction
from ruabench.task import registry


def test_contiguous_task_numbers():
    # A duplicate number would silently overwrite an entry during indexing.
    rows = registry.TASK_CATALOGUE
    assert [row["number"] for row in rows] == list(range(1, len(rows) + 1))
    for row in rows:
        assert registry.resolve_task_id(str(row["number"])) == row["task_id"]


def test_missing_language_file(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "task_config_path", lambda task_id: tmp_path / "task.yaml")
    with pytest.raises(ValueError, match=r"missing language\.yaml"):
        task_instruction("fixture-without-language")


def test_unknown_task_number():
    with pytest.raises(ValueError, match="Unknown task number"):
        registry.resolve_task_id("task 00")
