"""Original W-U14 evaluator timing and reader; controlled fixture, no physics."""

import argparse
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path

from rbench.task.tasks.w_u14 import Task

from .native_progress import collect_native_facts
from .settlement_adapter import ProgressLedger


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args(argv)
    SOURCE = Path(inspect.getfile(Task)).resolve().parents[3]
    FIXTURE = Path(__file__).resolve().parents[2] / "tests/integration/fixtures/wu14_controlled.py"
    OUT = options.output.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    probe_dir = OUT / "controlled-wu14-fixture"
    probe_dir.mkdir(exist_ok=True)
    vertices = [
        [x, y, z] for x in (-0.020, 0.020) for y in (-0.015, 0.015) for z in (-0.025, 0.025)
    ]
    (probe_dir / "controlled-support.json").write_text(
        json.dumps({"frame": "asset_root", "units": "m", "vertices_m": vertices})
    )
    module_spec = importlib.util.spec_from_file_location("success_audit_wu14_controlled", FIXTURE)
    helper = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(helper)
    fixture, state, step, prime, _ = helper.build_helpers(SOURCE, probe_dir)
    rows = []

    def observe(task, s, ledger):
        s[
            "robot"
        ] = {}  # Controlled robot-contact state; native contact pairs are injected by fixture helper.
        native = step(task, s)
        facts = collect_native_facts(task, s)
        ledger.observe(
            facts, source=f"original-wu14-evaluate:{s['sim_time_s']}", episode_id=ledger.episode_id
        )
        settled = ledger.settle(native.status, reason=native.reason)
        assert native.score == settled["score"]
        return {
            "time_s": s["sim_time_s"],
            "native": str(native.status),
            "facts": facts,
            "score": settled["score"],
            "since": dict(task.since),
            "completed": dict(task.completed),
        }

    for elapsed, expected in [(0.495, 0), (0.5, 2), (0.505, 2)]:
        task = fixture()
        ledger = ProgressLedger("W-U14", f"initial-{elapsed}")
        observe(task, state(task, t=1.0), ledger)
        observed = observe(task, state(task, t=1.0 + elapsed), ledger)
        rows.append(
            {
                "case": f"initial-dwell-{elapsed}",
                "expected_count": expected,
                "actual_count": observed["facts"]["initial_stable_count"],
                "passed": observed["facts"]["initial_stable_count"] == expected,
                "observed": observed,
            }
        )

    def prepared_revised():
        task = fixture()
        prime(task)
        ledger = ProgressLedger("W-U14", "revised")
        displaced = state(task, t=30.9, phase="revised")
        displaced["entities"]["part0"]["position"][0] += 0.2
        displaced["entities"]["part2"]["position"][0] += 0.2
        observe(task, displaced, ledger)  # Original evaluate clears native since values.
        observe(task, state(task, t=31.0, phase="revised"), ledger)
        return task, ledger

    for elapsed, expected in [(0.495, 0), (0.5, 2), (0.505, 2)]:
        task, ledger = prepared_revised()
        observed = observe(task, state(task, t=31.0 + elapsed, phase="revised"), ledger)
        rows.append(
            {
                "case": f"revised-dwell-{elapsed}",
                "expected_count": expected,
                "actual_count": observed["facts"]["revised_stable_count"],
                "passed": observed["facts"]["revised_stable_count"] == expected,
                "observed": observed,
            }
        )

    task, ledger = prepared_revised()
    observe(task, state(task, t=31.495, phase="revised"), ledger)
    interrupted = state(task, t=31.497, phase="revised")
    interrupted["entities"]["part2"]["position"][0] += 0.2
    cut = observe(task, interrupted, ledger)
    resumed = observe(task, state(task, t=31.502, phase="revised"), ledger)
    before = observe(task, state(task, t=31.997, phase="revised"), ledger)
    at = observe(task, state(task, t=32.002, phase="revised"), ledger)
    rows.append(
        {
            "case": "interruption-resets-native-timer",
            "passed": "part_2_slot_1" not in cut["since"]
            and resumed["since"].get("part_2_slot_1") == 31.502
            and before["facts"]["revised_stable_count"] == 1
            and at["facts"]["revised_stable_count"] == 2,
            "interrupted": cut,
            "resumed": resumed,
            "one_step_short": before,
            "at_dwell": at,
        }
    )
    report = {
        "native_task_source_sha256": hashlib.sha256(
            Path(inspect.getfile(Task)).read_bytes()
        ).hexdigest(),
        "cases": rows,
        "passed": all(row["passed"] for row in rows),
        "case_count": len(rows),
        "native_timers_mutated_by_reader": False,
        "physics_simulated": False,
        "fixture_source": str(FIXTURE),
        "fixture_source_sha256": hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        "scope": "Original Task.evaluate/placement_good with previously audited controlled fixture geometry/contact. Reader uses native since/completed; no new scoring timer. Not official-asset physical evidence.",
    }
    (OUT / "wu14-reader-timing.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "case_count": len(rows),
                "summary": [
                    {k: r.get(k) for k in ["case", "expected_count", "actual_count", "passed"]}
                    for r in rows
                ],
            },
            indent=2,
        )
    )

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
