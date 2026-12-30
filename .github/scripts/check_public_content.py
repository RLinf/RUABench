"""Find private details in tracked text and paths without logging matched values."""

import os
import re
import subprocess
from pathlib import Path

READMES = {"README.md", "README.zh-CN.md"}
TERMS = ("rbench", "rpent", "rondo", "robodojo")
PROJECT = re.compile(r"(?<![a-z])(?:" + "|".join(TERMS) + r")(?![a-z])", re.I)
ADAPTER = "policy/agent/rpent/"
SPELLING = re.compile(
    r"ruabench/task/(?:config|family)/target_selection/spell_rondo(?:_single(?:_dex)?|_dual)?/"
)
LEGACY_READERS = {
    "policy/agent/rpent/install.py",
    "ruabench/core/config.py",
    "ruabench/env/scene/objects/visuals.py",
    "ruabench/runner/evaluation/metrics/anytime.py",
    "ruabench/runner/evaluation/report/validation.py",
    "ruabench/runner/recording/eval_layout.py",
}


def without_public_references(path, line):
    """Strip public identifiers only for the project-name check."""
    if path == ".github/scripts/check_public_content.py":
        return ""
    if path in READMES:
        return line.replace("[RPent](https://github.com/RLinf/RPent)", "").replace(
            "[RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo)", ""
        )
    code, _, comment = line.partition("#")
    if path == "tests/e2e/test_package.py" and code.strip() == '"agent": {"rpent"},':
        return comment
    if path in LEGACY_READERS:
        code = re.sub(
            r'"(?:package://rbench/|RBench\.|rbench(?:/|:\{name\}|\.(?:scene_template\.v1|anytime-progress\.v1|eval_layout\.v2|layout-table\.v1))?)"',
            "",
            code,
        )
    if path.startswith(ADAPTER):
        # The public adapter documents and imports its upstream dependency.
        code = re.sub("rpent", "", code, flags=re.I)
        if path == ADAPTER + "README.md":
            comment = re.sub("rpent", "", comment, flags=re.I)
        elif comment.lstrip().startswith("RPent "):
            comment = comment.replace("RPent", "", 1)
    if path == "scripts/install.sh":
        code = re.sub("rpent", "", code, flags=re.I)
        comment = comment.replace("<isaac|planner|rpent|gr00t>", "")
    if path in {
        "ruabench/runner/evaluation/launcher.py",
        "ruabench/runner/evaluation/run/batch.py",
        "ruabench/runner/evaluation/metrics/usage.py",
    }:
        code = re.sub(r'"(?:--rpent-bin|rpent)"|rpent_bin', "", code)
    if SPELLING.match(path) or path == "ruabench/task/catalogue.json":
        code = code.replace("spell_rondo", "")
        if path.endswith("/language.yaml") or code.strip() == "target_word: RONDO":
            code = code.replace("RONDO", "")
    if path.startswith("ruabench/task/") and path.endswith((".yaml", ".py")):
        code = code.replace("robodojo_", "").replace("scenes/robodojo/configs/", "")
    return code + "#" + comment


# Absolute filesystem paths, excluding system binaries, documented placeholders,
# USD prim paths and simulator settings. Match Windows drive paths and UNC too.
HOST_PATH = re.compile(
    r"(?<![\w~/.$}*>!)-])(?:file://)?(?:"
    r"(?!C:/Users/Public\b)[A-Za-z]:[\\/](?!/)|\\\\[\w.-]+\\|"
    r"/(?!Users/Public\b|(?:bin|usr|dev|proc|World|Model|Objects|Robots|Room|Order|Static|Workcell|"
    r"RoomBackground|workroom|glass|order_kit|rtx|persistent|app|env_0|Visual|Asset)/"
    r"|opt/homebrew/bin|path/to/|tmp/(?:rbc\b|ruabench_gpu_reload_))[\w-][\w.-]*/[\w.{-])"
)
PRIVATE = {
    "absolute path": HOST_PATH,
    "private address": re.compile(
        r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"
    ),
    "email": re.compile(
        r"(?<![\w.+-])[\w.+-]+@(?!example\.(?:com|org|net)\b)[\w.-]+\.[a-zA-Z]{2,}\b"
    ),
    "personal attribution": re.compile(
        r"(?:\b(?:author|maintainer|signed-off-by)\b|__author__|作者|联系人|维护者|负责人)"
        r"\s*[:：=]\s*(?!Your Name\b)['\"@]?[^\W\d_]|(?:created|written) by\s*:?\s+[A-Z][a-z]+ [A-Z][a-z]+",
        re.I,
    ),
    "personal contact": re.compile(
        r"(?<![\w.])(?:contact|owner)\s*(?:[:=]\s*['\"@][\w@]|:\s*[a-z]+\s+[a-z]+\b)", re.I
    ),
    "credential": re.compile(
        r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|\b(?:gh[pousr]_|github_pat_|hf_|sk-)[\w-]{20,}"
    ),
}


def name_pattern(readme):
    """Reuse public citation names without copying a roster into the rules."""
    names = {s.strip() for s in os.getenv("RUABENCH_PRIVATE_NAMES", "").split(",") if s.strip()}
    for authors in re.findall(r"^\s*author\s*=\s*\{([^{}]+)\}", readme, re.M):
        for author in authors.split(" and "):
            family, sep, given = author.partition(", ")
            if sep:
                names.update(
                    (
                        author,
                        f"{given} {family}",
                        f"{family} {given}",
                        given + family,
                        family + given,
                    )
                )
    if names:
        return re.compile(
            r"(?<![^\W_])(?:" + "|".join(map(re.escape, sorted(names))) + r")(?![^\W_])", re.I
        )


def findings(path, text, names):
    for category, rule in PRIVATE.items():
        if rule.search(text):
            yield category
    if (
        names
        and names.search(text)
        and not (path in READMES and re.fullmatch(r"\s*author\s*=\s*\{[^{}]+\},?", text))
    ):
        yield "personal name"
    if PROJECT.search(text) and PROJECT.search(without_public_references(path, text)):
        yield "project reference"


def main():
    files = (
        subprocess.check_output(["git", "ls-files", "-z"])
        .decode(errors="surrogateescape")
        .split("\0")
    )
    readme = Path("README.md")
    if readme.is_symlink():
        raise SystemExit("Expected a regular README file")
    names = name_pattern(readme.read_text(encoding="utf-8"))
    failures = 0
    for path in filter(None, files):
        # Check filenames too. Never echo a suspect filename in diagnostics.
        label = SPELLING.sub("", path.removeprefix(ADAPTER))
        if any(findings("", label, names)) or not path.isprintable():
            print("Private or unsupported filename in the Git index (redacted)")
            failures += 1
            continue
        target = Path(path)
        data = os.readlink(target).encode() if target.is_symlink() else target.read_bytes()
        if b"\0" in data:
            continue
        for number, line in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            for category in findings(path, line, names):
                print(f"{path}:{number}: {category} (redacted)")
                failures += 1
    if not failures:
        print("Public content check passed.")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
