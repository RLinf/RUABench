"""A group's cleanup diagnostics must respect episode boundaries."""

import json
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf

from rbench.evaluation.summary import summarize
from rbench.runner import CONFIG_DIR
from rbench.runtime.environment import EnvironmentSlot, RBenchEnvironment
from rbench.runtime.interactive import InteractiveBridgeGroup
from rbench.task.base import TaskResult, TaskStatus


@pytest.mark.parametrize("failure", ["log", "ik", "group_barrier"])
def test_close_preserves_unaffected_terminal_scores(tmp_path, monkeypatch, failure):
    monkeypatch.setattr("importlib.metadata.version", lambda _: "test")
    task = SimpleNamespace(task_id="CUP-SEARCH-01", instruction="Find the ball.")
    config = SimpleNamespace(
        task_id=task.task_id,
        policy=SimpleNamespace(kind="expert"),
        run=OmegaConf.merge(
            OmegaConf.load(CONFIG_DIR / "runtime.yaml"),
            {"num_envs": 2, "seeds": [0, 1], "output": str(tmp_path), "max_sim_time_s": 10},
        ),
        environment=SimpleNamespace(
            **{
                name: OmegaConf.load(CONFIG_DIR / f"{name}.yaml")
                for name in ("camera", "rendering", "scene", "simulation")
            }
        ),
    )
    bridge = InteractiveBridgeGroup(2)
    run = RBenchEnvironment(SimpleNamespace(), config, command_bridge=bridge)
    run.epoch = time.monotonic()
    world = SimpleNamespace(scene=SimpleNamespace(loader=SimpleNamespace(data={})))
    for index, seed in enumerate(run.seeds):
        output = tmp_path / f"env_{index}"
        output.mkdir()
        slot = EnvironmentSlot(index, seed, task, world, None, output, Mock())
        slot.metrics.start = run.epoch
        slot.result = TaskResult(TaskStatus.SUCCESS)
        run.slots.append(slot)
    first, peer = run.slots
    run.finish_slot(first, "success")
    endpoint = bridge.select(0)
    endpoint.last_observation = {
        "episode_id": first.episode_id,
        "status": {"active": False, "success": True},
        "evaluation": run._episode_metrics(first, first.outcome),
    }
    bridge.service(run)
    assert endpoint.call("observe")["evaluation"]["status"] == "success"
    assert endpoint.final_evaluation(first.episode_id) is None
    assert peer.active
    run.finish_slot(peer, "success")

    error = OSError("injected close failure")
    if failure == "log":
        run.slots[0].log.close.side_effect = error
    elif failure == "ik":
        run.slots[0].ik = object()
        run.session.close_one = Mock(side_effect=error)
    else:
        run._sync_epoch_barrier = Mock(side_effect=error)

    with pytest.raises(RuntimeError, match="injected close failure"):
        run.close()
    group = json.loads((tmp_path / "result.json").read_text())
    assert "injected close failure" in group["cleanup_errors"][0]
    records = [
        json.loads((s.output / "episodes" / s.episode_id / "episode_metrics.json").read_text())
        for s in run.slots
    ]
    slot_error = failure != "group_barrier"
    assert [r["status"] for r in records] == [
        "infra_invalid" if slot_error else "success",
        "success",
    ]
    assert [r["valid"] for r in group["environments"]] == [not slot_error, True]
    for index, slot in enumerate(run.slots):
        final = bridge.select(index).final_evaluation(slot.episode_id)
        assert final["evaluation"] == records[index]
        assert final["status"]["valid"] == group["environments"][index]["valid"]
        assert slot.result.status == TaskStatus.SUCCESS and slot.result.score == 100
    assert endpoint.call("observe")["evaluation"] == records[0]
    with pytest.raises(ValueError, match="different episode"):
        endpoint.final_evaluation(peer.episode_id)
    trials = [{k: r[k] for k in ("method", "trial_id", "task", "scene", "seed")} for r in records]
    summary = summarize(trials, records)["tasks"][0]
    assert summary["successes"] == summary["valid"] == (1 if slot_error else 2)
    assert summary["infra_invalid_attempts"] == int(slot_error)
    assert summary["native_sr"] == 1
    assert summary["task_scores"]["total"] == {
        "mean": 100,
        "measured": summary["valid"],
        "missing": 0,
    }
