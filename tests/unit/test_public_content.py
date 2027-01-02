"""Exercise the privacy check with synthetic data in a temporary Git index."""

import runpy
import subprocess
import sys
from pathlib import Path

import pytest

CHECK = Path(__file__).resolve().parents[2] / ".github/scripts/check_public_content.py"
rules = runpy.run_path(str(CHECK))
findings = rules["findings"]


@pytest.mark.parametrize("word", rules["TERMS"])
def test_project_references_are_case_insensitive(word):
    assert list(findings("notes.md", f"old_{word.upper()}_log", None)) == ["project reference"]


def test_compatibility_does_not_exempt_other_content():
    legacy, adapter, *_ = rules["TERMS"]
    line = f'prefix = "{legacy}"'
    path = "ruabench/core/config.py"
    assert not list(findings(path, line, None))
    assert list(findings(path, line + f" # {legacy}", None)) == ["project reference"]
    assert list(findings("scripts/install.sh", f"# internal {adapter}", None))
    inventory = "tests/e2e/test_package.py"
    declaration = f'"agent": {{"{adapter}"}},'
    assert not list(findings(inventory, declaration, None))
    assert list(findings(inventory, declaration + f" # {adapter}", None)) == ["project reference"]
    assert list(
        findings(rules["ADAPTER"] + "client.py", "from " + adapter + " # /" + "home/u", None)
    ) == ["absolute path"]


def test_public_examples_and_code_are_allowed():
    for text in (
        "https://example.org/home/guide",
        "/World/Workcell/table",
        "RUABENCH_USD_ASSETS=/path/to/assets",
        "owner: str | None = None",
        "contact: bool = False",
        "serpent OtherBenchmark",
    ):
        assert not list(findings("example.py", text, None))


def test_git_check_redacts_personal_details_and_ignores_untracked_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUABENCH_PRIVATE_NAMES", "sample-user")
    subprocess.run(["git", "init", "-q"], check=True)
    Path("README.md").write_text("author = {Example, Test},\n")
    Path("sample-user.txt").write_text("local")
    Path("notes.md").write_text("portable\n")
    subprocess.run(["git", "add", "README.md", "notes.md"], check=True)
    cmd = [sys.executable, str(CHECK)]
    subprocess.run(cmd, check=True)

    lines = [
        "Test Example",
        "sample-user",
        "Created" + " by Example Contributor",
        "user@" + "internal.invalid",
        "/" + "mnt/shared/example",
        "C:" + r"\Users\example",
        "10." + "23.45.67",
        "hf_" + "x" * 30,
    ]
    Path("notes.md").write_text("\n".join(lines))
    subprocess.run(["git", "add", "notes.md", "sample-user.txt"], check=True)
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 1
    assert "filename" in result.stdout
    for number, value in enumerate(lines, 1):
        assert f"notes.md:{number}:" in result.stdout
        assert value not in result.stdout + result.stderr
