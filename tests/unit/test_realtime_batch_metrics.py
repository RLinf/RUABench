import json
import sys
from io import StringIO

import pytest

from rbench.evaluation.native import EpisodeMetrics, write_json_atomic
from rbench.evaluation.realtime_retry import run_policy_command, run_realtime_batch
from rbench.evaluation.summary import main
from rbench.task.base import TaskResult, TaskStatus


def make_batch(root, retry="valid"):
    def launch(output, seeds):
        for slot, seed in enumerate(seeds):
            original = output == root
            if seed == 5 and (
                (original and retry == "missing") or (not original and retry == "missing_retry")
            ):
                continue
            invalid = seed == 5 and (original or retry == "invalid")
            outcome = "infrastructure_invalid" if invalid else "failure"
            error = "realtime_clock_overrun" if invalid else None
            task = TaskResult(TaskStatus.RUNNING if invalid else TaskStatus.FAILURE)
            rid = f"run-{seed}-{int(original)}"
            condition = "other.hdr" if not original and retry == "changed" else "original.hdr"
            metrics = EpisodeMetrics(start=1, stop=2, drained=2, method_kind="vla").record(
                episode_id=rid,
                task="task",
                scene="home",
                seed=seed,
                method="gr00t",
                controller="policy",
                instruction="move",
                budget={"mode": "realtime"},
                result=task,
                outcome=outcome,
                valid=not invalid,
                infrastructure_error=error,
                observed=2,
                execution={"num_envs": len(seeds), "background_texture": condition},
            )
            native = {
                "episode_id": rid,
                "env_id": slot,
                "task_id": "task",
                "seed": seed,
                "valid": not invalid,
                "outcome": outcome,
                "infrastructure_reason": error,
                "final_score": metrics["task_score"]["total"],
            }
            env = output / f"env_{slot}"
            if original and seed == 5 and retry == "startup_only":
                metrics = EpisodeMetrics(method_kind="vla").record(
                    episode_id=rid,
                    task="task",
                    scene="home",
                    seed=seed,
                    method="gr00t",
                    controller="policy",
                    instruction="",
                    budget={"mode": "realtime"},
                    result=None,
                    outcome="environment_initialization_failed",
                    valid=True,
                    infrastructure_error=None,
                    observed=2,
                    execution={"num_envs": len(seeds)},
                )
            else:
                write_json_atomic(env / "result.json", native)
            write_json_atomic(env / "episodes" / rid / "episode_metrics.json", metrics)
        return 0

    return run_realtime_batch(root, [4, 5], launch)


def report(root, tmp_path, width=2):
    trials = [
        {
            "method": "gr00t",
            "trial_id": f"task/home/{s}",
            "task": "task",
            "scene": "home",
            "seed": s,
            "mode": "realtime",
            "execution": {"num_envs": width},
        }
        for s in (4, 5)
    ]
    manifest = write_json_atomic(tmp_path / "manifest.json", {"trials": trials})
    out = tmp_path / "report.json"
    main([str(manifest), str(root), str(out)])
    return json.loads(out.read_text())


@pytest.mark.parametrize("retry, valid", [("valid", 2), ("invalid", 1), ("changed", 1)])
def test_recomputed_moved_batch_uses_native_attempts(tmp_path, retry, valid):
    batch = tmp_path / "original"
    settlement = make_batch(batch, retry)
    moved = batch.rename(tmp_path / "relocated")
    d = report(moved, tmp_path)
    cell = d["cells"][0]
    assert cell["valid"] == settlement["valid"] == valid
    assert cell["unresolved"] == settlement["unresolved"] == 2 - valid
    assert cell["task_scores"]["total"] == {"mean": 0, "measured": valid, "missing": 0}
    assert cell["infra_invalid_attempts"] == (2 if retry == "invalid" else 1)
    physical = d["realtime_batch_attempts"]
    assert len(physical) == 3 and sum(row["selected"] for row in physical) == valid
    last = physical[-1]
    assert last["path"].startswith("retry-1/") and last["num_envs"] == 1
    assert last["selected"] == (retry == "valid")
    if retry == "changed":
        assert last["reason"] == "retry_condition_mismatch" and last["native_score"] == 0
    assert report(moved, tmp_path) == d
    with pytest.raises(SystemExit):
        report(moved, tmp_path, width=1)


@pytest.mark.parametrize(
    "damage", ["score", "identity", "extra", "extra_outside", "width", "missing"]
)
def test_batch_summary_refuses_inconsistent_artifacts(tmp_path, damage):
    root = tmp_path / "runs"
    batch = root / "batch"
    d = make_batch(batch)
    path = next((batch / "retry-1").rglob("episode_metrics.json"))
    metrics = json.loads(path.read_text())
    if damage == "score":
        d["episodes"][1]["final_score"] = 37
        write_json_atomic(batch / "realtime_attempts.json", d)
    elif damage == "identity":
        metrics["run_id"] = "different"
        write_json_atomic(path, metrics)
    elif damage in {"extra", "extra_outside"}:
        dest = batch if damage == "extra" else root
        write_json_atomic(dest / "another-attempt/episode_metrics.json", metrics)
    elif damage == "width":
        metrics["execution"]["num_envs"] = 2
        write_json_atomic(path, metrics)
    else:
        path.unlink()
    with pytest.raises(SystemExit):
        report(root, tmp_path)


@pytest.mark.parametrize("failure", ["missing", "missing_retry", "startup_only"])
def test_missing_slot_preserves_scored_sibling(tmp_path, failure):
    batch = tmp_path / "batch"
    settlement = make_batch(batch, failure)
    d = report(batch, tmp_path)
    assert (settlement["valid"], settlement["unresolved"]) == (1, 1)
    cell = d["cells"][0]
    assert (cell["valid"], cell["unresolved"], cell["task_scores"]["total"]["mean"]) == (1, 1, 0)
    evidence = d["realtime_batch_attempts"][-1]
    assert evidence["seed"] == 5 and evidence["selected"] is False
    assert evidence["reason"] == "result_missing" and evidence["native_score"] is None
    assert evidence["native_status"] == ("unresolved" if failure == "startup_only" else None)
    assert evidence["attempt"] == (2 if failure == "missing_retry" else 1)


def test_policy_launch_exits_before_any_slot(tmp_path):
    program = tmp_path / "launch.py"
    program.write_text(
        'import sys\nif "--check-config" in sys.argv:\n'
        '    print(\'{"run":{"seeds":[4,5]}}\')\nelse:\n    sys.exit(1)\n'
    )
    batch = tmp_path / "batch"
    run_policy_command(
        [sys.executable, str(program), "--seed", "4", "--output", str(batch)], StringIO()
    )
    d = report(batch, tmp_path)
    cell = d["cells"][0]
    assert (cell["planned"], cell["valid"], cell["unresolved"]) == (2, 0, 2)
    assert all(a["reason"] == "result_missing" for a in d["realtime_batch_attempts"])


def test_pre_start_record_can_lack_observed_execution_but_not_override_batch_width(tmp_path):
    batch = tmp_path / "batch"
    make_batch(batch, "startup_only")
    path = next((batch / "env_1").rglob("episode_metrics.json"))
    metrics = json.loads(path.read_text())
    del metrics["execution"]
    write_json_atomic(path, metrics)
    assert report(batch, tmp_path)["cells"][0]["unresolved"] == 1
    with pytest.raises(SystemExit):
        report(batch, tmp_path, width=1)


def test_missing_slot_cannot_take_unrelated_score_from_outside_its_batch(tmp_path):
    root = tmp_path / "runs"
    batch = root / "batch"
    make_batch(batch, "missing")
    good = next((batch / "env_0").rglob("episode_metrics.json"))
    record = json.loads(good.read_text())
    record.update(seed=5, trial_id="task/home/5", run_id="extra")
    write_json_atomic(root / "unrelated/episode_metrics.json", record)
    with pytest.raises(SystemExit):
        report(root, tmp_path)


@pytest.mark.parametrize(
    "fault",
    ["removed_scored_result", "removed_infra_result", "unowned_score", "orphan_seed", "orphan_id"],
)
def test_missing_result_must_match_preserved_evidence(tmp_path, fault):
    batch = tmp_path / "batch"
    make_batch(
        batch,
        "startup_only"
        if fault.startswith("orphan")
        else "missing"
        if fault == "unowned_score"
        else "valid",
    )
    if fault in {"removed_scored_result", "removed_infra_result"}:
        (
            batch / ("env_0" if fault == "removed_scored_result" else "env_1") / "result.json"
        ).unlink()
    elif fault == "unowned_score":
        src = next((batch / "env_0").rglob("episode_metrics.json"))
        d = json.loads(src.read_text())
        d.update(seed=5, run_id="unowned", trial_id="task/home/5")
        write_json_atomic(batch / "env_1/episodes/unowned/episode_metrics.json", d)
    else:
        src = next((batch / "env_1").rglob("episode_metrics.json"))
        d = json.loads(src.read_text())
        d.update({"seed": 12} if fault == "orphan_seed" else {"run_id": "other"})
        write_json_atomic(src, d)
    with pytest.raises(SystemExit):
        report(batch, tmp_path)
