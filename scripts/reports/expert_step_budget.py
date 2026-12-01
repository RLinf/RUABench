"""Summarize historical successful task evidence without treating timeouts as successes."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def collect(root, physics_hz=500):
    active = {
        row["task_id"] for row in json.loads((root / "rbench/task/catalogue.json").read_text())
    }
    rows = []
    for path in sorted((root / "docs/source/_static").rglob("*validation.json")):
        document = json.loads(path.read_text())

        def visit(value, pointer="", task=None):
            if isinstance(value, dict):
                candidate = value.get("task_id", value.get("task", task))
                task = candidate if isinstance(candidate, str) else task
                seconds = value.get("sim_time_s")
                if (
                    task in active
                    and value.get("outcome") == "success"
                    and value.get("valid") is not False
                    and type(seconds) in (int, float)
                    and seconds >= 0
                ):
                    recorded = value.get("physics_steps")
                    rows.append(
                        {
                            "task_id": task,
                            "seed": value.get("seed"),
                            "sim_time_s": seconds,
                            "env_steps": recorded
                            if type(recorded) is int
                            else round(seconds * physics_hz),
                            "step_source": "recorded"
                            if type(recorded) is int
                            else f"converted_at_{physics_hz}_hz",
                            "source": str(path.relative_to(root)),
                            "json_pointer": pointer,
                            "source_freeze": value.get(
                                "source_freeze",
                                document.get("base_commit", document.get("target_commit")),
                            ),
                        }
                    )
                for key, child in value.items():
                    visit(child, pointer + "/" + str(key), task)
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    visit(child, pointer + "/" + str(index), task)

        visit(document)
    rows.sort(key=lambda row: row["env_steps"], reverse=True)
    covered = {row["task_id"] for row in rows}
    return {
        "scope": "Historical validation documents; not fresh current-head expert or VLA runs.",
        "conversion_physics_hz": physics_hz,
        "documented_tasks": len(covered),
        "catalogue_tasks": len(active),
        "tasks_without_success_evidence_in_this_scan": sorted(active - covered),
        "longest": rows[0] if rows else None,
        "records": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = collect(ROOT)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "records"}, indent=2))


if __name__ == "__main__":
    main()
