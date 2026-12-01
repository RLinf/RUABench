import json
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest

from rbench.evaluation.native import write_json_atomic
from rbench.evaluation.realtime_retry import (
    run_policy_command,
    run_policy_commands,
    run_realtime_batch,
)


def _native(output, *, seed, env=0, episode=None, outcome="failure", score=24, error=None):
    path = output / f"env_{env}/result.json"
    write_json_atomic(
        path,
        {
            "env_id": env,
            "seed": seed,
            "episode_id": episode or f"{output.name}-e{env}",
            "task_id": "C-TR-01",
            "valid": error is None,
            "outcome": outcome,
            "infrastructure_reason": error,
            "infrastructure_error": error,
            "task_result": {"score": score},
            "wall_time_s": 10.0,
            "sim_time_s": 9.7,
        },
    )
    return path


def test_multi_environment_retries_only_affected_timing_seeds(tmp_path):
    calls = []

    def launch(output, seeds):
        calls.append(seeds)
        if output.name == "cohort":
            _native(output, seed=4, env=0, outcome="success", score=100)
            _native(
                output,
                seed=7,
                env=1,
                outcome="infrastructure_invalid",
                score=90,
                error="realtime_image_timeout",
            )
            _native(output, seed=9, env=2, outcome="timeout", score=18)
            write_json_atomic(output / "result.json", {"valid": False})
            return 1
        # The affected seed has a different index during its independent retry.
        _native(output, seed=7, outcome="failure", score=30)
        return 0

    output = tmp_path / "cohort"
    summary = run_realtime_batch(output, (4, 7, 9), launch)
    assert calls == [(4, 7, 9), (7,)]
    assert summary["planned"] == summary["valid"] == 3
    assert summary["success_rate"] == pytest.approx(1 / 3)
    assert summary["mean_score"] == pytest.approx((100 + 30 + 18) / 3)
    a, b, c = summary["episodes"]
    assert (a["selected_attempt"], a["final_score"]) == (1, 100)
    assert (b["selected_attempt"], b["final_score"]) == (2, 30)
    assert (c["selected_attempt"], c["final_score"]) == (1, 18)
    assert b["attempts"][0]["final_score"] is None
    assert b["attempts"][0]["task_result"]["score"] == 90
    assert [a["num_envs"] for a in b["attempts"]] == [3, 1]
    assert b["attempts"][1]["rtf"] == pytest.approx(0.97)
    assert json.loads((output / "realtime_attempts.json").read_text()) == summary


@pytest.mark.parametrize(
    ("reason", "attempt_count"),
    [
        ("realtime_clock_overrun", 2),
        ("realtime_image_timeout", 2),
        ("worker_disconnected", 1),
        (None, 1),
    ],
)
def test_persistent_fault_does_not_contribute_points(tmp_path, reason, attempt_count):
    def launch(output, seeds):
        if reason is not None:
            _native(
                output,
                seed=seeds[0],
                outcome="infrastructure_invalid",
                error=reason,
            )
        return 0

    summary = run_realtime_batch(tmp_path / "cohort", (0,), launch)
    assert summary["valid"] == 0
    assert summary["coverage"] == 0
    assert summary["mean_score"] is None
    assert summary["success_rate"] is None
    record = summary["episodes"][0]
    assert record["outcome"] == "evaluation_incomplete"
    assert record["final_score"] is None and record["selected_attempt"] is None
    assert len(record["attempts"]) == attempt_count


@pytest.mark.parametrize("fault", ["wrong_seed", "same_episode"])
def test_mismatched_retry_identity_cannot_be_scored(tmp_path, fault):
    def launch(output, seeds):
        if output.name == "cohort":
            _native(
                output,
                seed=seeds[0],
                episode="original",
                outcome="infrastructure_invalid",
                error="realtime_clock_overrun",
            )
        else:
            _native(
                output,
                seed=1 if fault == "wrong_seed" else seeds[0],
                episode="original" if fault == "same_episode" else "retry",
                outcome="success",
                score=100,
            )
        return 0

    record = run_realtime_batch(tmp_path / "cohort", (0,), launch)["episodes"][0]
    assert record["attempts"][1]["result_error"] == "result_identity_mismatch"
    assert record["final_score"] is None


def test_certified_native_controller_failure_retains_earned_points(tmp_path):
    def launch(output, seeds):
        path = _native(output, seed=seeds[0], episode="control", outcome="agent_invalid_action")
        record = json.loads(path.read_text())
        record["valid"] = False
        write_json_atomic(path, record)
        write_json_atomic(
            path.parent / "episodes/control/episode_metrics.json",
            {
                "run_id": "control",
                "seed": seeds[0],
                "task": record["task_id"],
                "status": "failure",
                "verdict_source": "RBench.method_failure",
                "native_verdict": False,
                "task_score": {"total": 24},
            },
        )
        return 1

    summary = run_realtime_batch(tmp_path / "cohort", (4,), launch)
    assert summary["valid"] == 1 and summary["mean_score"] == 24
    assert summary["episodes"][0]["outcome"] == "agent_invalid_action"


def test_nonfinite_native_diagnostics_do_not_erase_a_valid_score(tmp_path):
    def launch(output, seeds):
        path = _native(output, seed=seeds[0], outcome="timeout", score=25)
        result = json.loads(path.read_text())
        result["task_result"]["metrics"] = {"missing_geometry": float("nan")}
        path.write_text(json.dumps(result), encoding="utf-8")
        return 0

    summary = run_realtime_batch(tmp_path / "cohort", (0,), launch)
    assert summary["episodes"][0]["final_score"] == 25
    attempt = summary["episodes"][0]["attempts"][0]
    assert attempt["task_result"]["metrics"] == {"missing_geometry": None}


@pytest.mark.parametrize("mode", ["realtime", "offline"])
def test_policy_batch_uses_documented_attempt_paths(monkeypatch, tmp_path, mode):
    output = tmp_path / "policy-output"
    calls = []

    def launch(command, check):
        path = Path(command[-1])
        calls.append(path)
        if path == output:
            _native(
                path,
                seed=8,
                outcome="infrastructure_invalid",
                error="realtime_image_timeout",
            )
        else:
            _native(path, seed=8, outcome="success", score=100)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("rbench.evaluation.realtime_retry.subprocess.run", launch)
    monkeypatch.setattr(
        "rbench.evaluation.realtime_retry.subprocess.check_output",
        lambda command, *, text: json.dumps({"run": {"seeds": [8]}}),
    )
    log = StringIO()
    run_policy_command(["eval.sh", f"--mode={mode}", "--seed", "8", "--output", str(output)], log)
    records = [json.loads(line) for line in log.getvalue().splitlines()]
    if mode == "realtime":
        assert calls == [output, output / "retry-1"]
        assert [a["final_score"] for a in records] == [None, 100]
    else:
        assert calls == [output]
        assert len(records) == 1
        assert not (output / "realtime_attempts.json").exists()


def test_policy_batch_keeps_siblings_and_original_background_on_partial_retry(
    monkeypatch, tmp_path
):
    output = tmp_path / "policy-output"
    config = {
        "run": {"num_envs": 2, "seeds": [8, 9], "max_lag_s": 0.25},
        "environment": {"rendering": {"background": {"texture": "/assets/original.hdr"}}},
    }

    def inspect(command, *, text):
        assert command[-1] == "--check-config"
        return json.dumps(config)

    monkeypatch.setattr("rbench.evaluation.realtime_retry.subprocess.check_output", inspect)

    def launch(command, check):
        path = Path(command[-1])
        if path == output:
            _native(path, env=0, seed=8, outcome="success", score=100)
            _native(
                path,
                env=1,
                seed=9,
                outcome="infrastructure_invalid",
                error="realtime_clock_overrun",
            )
        else:
            assert path == output / "retry-1" and "--seed" not in command
            runtime = json.loads(Path(command[command.index("--runtime-config") + 1]).read_text())
            assert runtime == {"num_envs": 1, "seeds": [9], "seed": 9, "max_lag_s": 0.25}
            assert command[command.index("--hdr") + 1] == "/assets/original.hdr"
            _native(path, seed=9, score=33)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("rbench.evaluation.realtime_retry.subprocess.run", launch)
    log = StringIO()
    run_policy_command(["eval.sh", "--seed", "8", "--output", str(output)], log)
    summary = json.loads((output / "realtime_attempts.json").read_text())
    assert [e["final_score"] for e in summary["episodes"]] == [100, 33]
    assert [json.loads(line)["seed"] for line in log.getvalue().splitlines()] == [8, 9, 9]


@pytest.mark.parametrize("changed", ["scene", "budget", "execution", "method", "checkpoint"])
def test_changed_native_retry_conditions_are_not_scored(tmp_path, changed):
    def launch(output, seeds):
        first = output.name == "cohort"
        path = _native(
            output,
            seed=5,
            episode=output.name,
            outcome="infrastructure_invalid" if first else "success",
            error="realtime_image_timeout" if first else None,
            score=100,
        )
        conditions = {
            "scene": "home",
            "budget": {"max_env_steps": 20},
            "method": "gr00t",
            "checkpoint": "model-a",
            "execution": {"background_texture": "first.hdr"},
        }
        if not first:
            conditions[changed] = {"modified": 1} if changed in ("budget", "execution") else "other"
        write_json_atomic(
            path.parent / "episodes" / output.name / "episode_metrics.json",
            {"run_id": output.name, "seed": 5, "task": "C-TR-01", **conditions},
        )
        return 0

    episode = run_realtime_batch(tmp_path / "cohort", [5], launch)["episodes"][0]
    assert episode["attempts"][1]["result_error"] == "retry_condition_mismatch"
    assert episode["outcome"] == "evaluation_incomplete"


def test_unresolved_native_metrics_never_count_a_raw_partial_score(tmp_path):
    def launch(output, seeds):
        path = _native(output, seed=seeds[0], episode="original", outcome="timeout", score=33)
        write_json_atomic(
            path.parent / "episodes/original/episode_metrics.json",
            {
                "run_id": "original",
                "seed": seeds[0],
                "task": "C-TR-01",
                "status": "unresolved",
                "native_verdict": None,
                "task_score": {"total": None},
            },
        )
        return 0

    summary = run_realtime_batch(tmp_path / "cohort", [0], launch)
    assert summary["valid"] == 0 and summary["episodes"][0]["final_score"] is None


def test_suite_checks_resolved_seed_groups_before_any_launch(monkeypatch, tmp_path):
    commands = [
        ["eval.sh", "--task", task, "--seed", str(seed), "--output", str(tmp_path / path)]
        for task, seed, path in (("A", 0, "first"), ("B", 0, "other"), ("A", 1, "overlap"))
    ]
    launches = []

    def inspect(command, *, text):
        assert command[-1] == "--check-config"
        seed = int(command[command.index("--seed") + 1])
        return json.dumps(
            {
                "task": {"id": command[command.index("--task") + 1]},
                "environment": {"scene": {"kind": "laboratory"}},
                "run": {"seeds": [seed, seed + 1]},
            }
        )

    monkeypatch.setattr("rbench.evaluation.realtime_retry.subprocess.check_output", inspect)
    monkeypatch.setattr(
        "rbench.evaluation.realtime_retry.run_policy_command",
        lambda cmd, log, *, config: launches.append((cmd, config)),
    )
    with pytest.raises(ValueError, match="Overlapping realtime seed 1 for A/laboratory"):
        run_policy_commands(commands, StringIO())
    assert not launches

    commands[-1][4] = "2"
    commands.append(["eval.sh", "--mode", "offline", "--output", str(tmp_path / "offline")])
    run_policy_commands(commands, StringIO())
    assert [[0, 1], [0, 1], [2, 3]] == [c["run"]["seeds"] for _, c in launches[:3]]
    assert launches[3] == (commands[3], None)
