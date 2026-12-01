"""CPU integration smoke: real task objects/models, controlled device samples."""

import argparse
import hashlib
import inspect
import json
from copy import deepcopy
from pathlib import Path

from rbench.runner import resolve_episode
from rbench.task.registry import create_task

from .native_progress import collect_native_facts
from .settlement_adapter import WEIGHTS, ProgressLedger


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    OUT = parser.parse_args(argv).output
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    templates = {}
    for task_id in WEIGHTS:
        try:
            task = create_task(task_id, resolve_episode(task_id, seed=0).task)
            templates[task_id] = task
            definitions = getattr(task, "definitions", getattr(task, "_episode_entities", ()))
            entities = {
                entity.entity_id: {
                    "position": list(entity.position),
                    "displacement_m": 0.0,
                    "grasped": False,
                }
                for entity in definitions
            }
            if task_id == "R-ELECTRORECOVERY-01":
                entities["knife_switch"].update(
                    angle_rad=0.0,
                    angular_velocity_rad_s=0.0,
                    contact_force_n={"left_finger_n": 0.0, "right_finger_n": 0.0},
                )
            state = {"sim_time_s": 0.0, "entities": entities, **task.state_fields()}
            facts = collect_native_facts(task, state)
            ledger = ProgressLedger(task_id, "initial-seed0")
            ledger.observe(
                facts, source="unmodified-native-task-initial-state", episode_id="initial-seed0"
            )
            rows.append(
                {
                    "task": task_id,
                    "case": "initial-native-reader",
                    "status": "ok",
                    "facts": facts,
                    "settlement": ledger.settle("running"),
                    "source_module": type(task).__module__,
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "task": task_id,
                    "case": "initial-native-reader",
                    "status": "unverified",
                    "exception": type(exc).__name__,
                    "message": str(exc),
                }
            )

    if "R-FOAM-01" in templates:
        for stop in [None, 60.0]:
            task = deepcopy(templates["R-FOAM-01"])
            episode = "native-foam-success" if stop is None else "native-foam-safety-failure"
            ledger = ProgressLedger(task.task_id, episode)
            dosing = False
            changes = []
            last_score = None
            step = 0
            while not task.model.process.done:
                process = task.model.process
                if process.displayed_do_percent >= 43:
                    dosing = True
                elif process.displayed_do_percent <= 39:
                    dosing = False
                q = task.model.actual_q
                if dosing:
                    q = min(task.model.travel_m, q + 0.39 * 0.005 / (task.model.area_m2 * 1e6))
                task.model.advance(
                    0.005,
                    {
                        "pump_q_m": q,
                        "hand_contact": dosing,
                        "withdrawn": True,
                        "probe_present": stop is None or process.time < stop,
                    },
                )
                step += 1
                if step % 100 == 0 or process.done:
                    native = task.evaluate({})
                    facts = collect_native_facts(task, {})
                    ledger.observe(facts, source=f"native-process-step:{step}", episode_id=episode)
                    settled = ledger.settle(native.status, reason=native.reason)
                    assert native.score == settled["score"], (
                        task.task_id,
                        native.score,
                        settled["score"],
                    )
                    if settled["score"] != last_score:
                        changes.append({"time_s": process.time, "score": settled["score"]})
                        last_score = settled["score"]
            expected = 100 if stop is None else 50
            rows.append(
                {
                    "task": task.task_id,
                    "case": episode,
                    "status": "ok" if settled["score"] == expected else "mismatch",
                    "native_reason": native.reason,
                    "native_status": str(native.status),
                    "expected_score": expected,
                    "actual_score": settled["score"],
                    "facts": facts,
                    "settlement": settled,
                    "score_changes": changes,
                    "controlled_inputs": "Measured q/contact feedback sequence; optional probe_present false after60s. Native model/Task.evaluate unchanged. No rigid-body simulation.",
                }
            )

        # Read the terminal native DO-failure history once, independently of the
        # online ledger. Ordinary DO failure must not invalidate metered dose.
        task = deepcopy(templates["R-FOAM-01"])
        online = ProgressLedger(task.task_id, "foam-do-final-observation")
        dosing = False
        step = 0
        while not task.model.process.done:
            process = task.model.process
            if process.time < 60:
                if process.displayed_do_percent >= 43:
                    dosing = True
                elif process.displayed_do_percent <= 39:
                    dosing = False
            else:
                dosing = False
            q = task.model.actual_q
            if dosing:
                q = min(task.model.travel_m, q + 0.39 * 0.005 / (task.model.area_m2 * 1e6))
            task.model.advance(0.005, {"pump_q_m": q, "hand_contact": dosing, "withdrawn": True})
            step += 1
            if step % 100 == 0 or process.done:
                native = task.evaluate({})
                facts = collect_native_facts(task, {})
                online.observe(facts, source=f"native-step:{step}", episode_id=online.episode_id)
        terminal_only = ProgressLedger(task.task_id, "foam-final-only")
        terminal_only.observe(
            facts, source="single-native-terminal-observation", episode_id=terminal_only.episode_id
        )
        one = terminal_only.settle(native.status, reason=native.reason)
        stream = online.settle(native.status, reason=native.reason)
        passed = (
            str(native.status) == "failure"
            and native.reason == "foam_overflow"
            and task.model.failure is None
            and facts["metering_valid"]
            and one["score"] == stream["score"]
            and one["score"] >= 10
        )
        rows.append(
            {
                "task": task.task_id,
                "case": "native-do-failure-terminal-observe-once",
                "status": "ok" if passed else "mismatch",
                "native_status": str(native.status),
                "native_reason": native.reason,
                "manual_model_device_failure": task.model.failure,
                "process_events": process.events,
                "native_failure_time_s": process.time,
                "facts": facts,
                "terminal_only_settlement": one,
                "online_settlement": stream,
                "controlled_inputs": "Native metering control until60s then no further dose; original process evolves to50% and fails. No imposed DO jump and no physics.",
            }
        )

    if "R-ELECTRORECOVERY-01" in templates:
        task = deepcopy(templates["R-ELECTRORECOVERY-01"])
        task.model.step(75.0, enabled=True)
        sample = {
            "entities": {
                "knife_switch": {
                    "angle_rad": 1.7,
                    "angular_velocity_rad_s": 0.0,
                    "rotation": [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]],
                    "axis": [0, -1.0, 0],
                    "contact_force_n": {"left_finger_n": 0.0, "right_finger_n": 0.0},
                    "grasped": False,
                }
            }
        }
        ledger = ProgressLedger(task.task_id, "native-electro-seed0")
        timeline = []
        for step in range(403):
            sample["entities"]["knife_switch"]["contact_force_n"]["left_finger_n"] = (
                0.2 if step == 1 else 0.0
            )
            task.update(sample, 0.005)
            native = task.evaluate(sample)
            facts = collect_native_facts(task, sample)
            ledger.observe(
                facts,
                source=f"native-update-evaluate-step:{step}",
                episode_id="native-electro-seed0",
            )
            settled = ledger.settle(native.status, reason=native.reason)
            assert native.score == settled["score"], (task.task_id, native.score, settled["score"])
            if step in [0, 1, 2, 401, 402]:
                timeline.append(
                    {
                        "step": step,
                        "time_s": task.model.time_s,
                        "native": str(native.status),
                        "score": settled["score"],
                    }
                )
        rows.append(
            {
                "task": task.task_id,
                "case": "native-electro-open-dwell",
                "status": "ok" if settled["score"] == 100 else "mismatch",
                "native_status": str(native.status),
                "native_reason": native.reason,
                "expected_score": 100,
                "actual_score": settled["score"],
                "facts": facts,
                "settlement": settled,
                "timeline": timeline,
                "controlled_inputs": "Native75sCu/Ni integration then controlled hinge angle/contact at0.005s; original update/evaluate, no physical hinge release.",
            }
        )

    report = {
        "native_task_modules_sha256": {
            type(task).__module__: hashlib.sha256(
                Path(inspect.getfile(type(task))).read_bytes()
            ).hexdigest()
            for task in templates.values()
        },
        "cases": rows,
        "passed": all(row["status"] == "ok" for row in rows),
        "gpu_started": False,
        "source_modified": False,
        "scope": "Five actual native-object initial readers; complete CPU temporal settlement examples for FOAM success/ordinaryfailure and ELECTRO success. Controlled inputs, not physics/anti-hack detection proof.",
    }
    (OUT / "native-integration-smoke.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "cases": [
                    {k: r.get(k) for k in ["task", "case", "status", "actual_score", "message"]}
                    for r in rows
                ],
            },
            indent=2,
        )
    )

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
