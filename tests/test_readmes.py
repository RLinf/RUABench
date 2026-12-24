import subprocess
import sys
from pathlib import Path

import pytest

CHECK = Path(__file__).resolve().parents[1] / ".github/scripts/check_readmes.py"
MISC = "https://raw.githubusercontent.com/RLinf/misc/"
PIN = "a" * 40
PICTURE = """<picture>
  <source media="(prefers-color-scheme: dark)" srcset="dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="light.svg">
  <img src="light.svg">
</picture>"""


def check(root, body, switch="[中文](README.zh-CN.md)"):
    (root / "README.md").write_text(f"{switch}\n{body}\n", encoding="utf-8")
    (root / "README.zh-CN.md").write_text('<a href="./README.md">English</a>', encoding="utf-8")
    for name in ("dark.svg", "light.svg"):
        (root / name).write_text('<svg xmlns="http://www.w3.org/2000/svg"/>')
    return subprocess.run([sys.executable, str(CHECK)], cwd=root, text=True, capture_output=True)


def test_offline_readmes(tmp_path):
    body = f"""{PICTURE}
![logo]({MISC}{PIN}/ruabench/readme/news/zh_1_dark.svg)
<img src="https://example.invalid/badge">
<img src="light.svg" srcset="dark.svg 1x, light.svg 2x">
```
![example](sample.png)
```"""
    result = check(tmp_path, body)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("![example](missing.png)", "missing.png"),
        ('<img src="broken.png">', "broken.png"),
        ('<img src="light.svg" srcset="light.svg 1x, hi.svg 2x">', "hi.svg"),
        (PICTURE.replace("dark.svg", "missing.svg"), "missing.svg"),
        (PICTURE.replace("dark.svg", "light.svg"), "distinct dark and light"),
        (PICTURE.replace("scheme: dark", "scheme: light"), "distinct dark and light"),
        (f"![logo]({MISC}main/ruabench/readme/logo.svg)", "pinned"),
        ("![escape](../image.png)", "outside repository"),
    ],
)
def test_invalid_image_reports_location(tmp_path, body, error):
    (tmp_path / "broken.png").write_text("not a PNG")
    result = check(tmp_path, body)
    assert result.returncode != 0
    assert "README.md:" in result.stderr and error in result.stderr


def test_language_switch(tmp_path):
    result = check(tmp_path, PICTURE, switch="[English](README.md)")
    assert result.returncode != 0
    assert "missing language switch to README.zh-CN.md" in result.stderr
