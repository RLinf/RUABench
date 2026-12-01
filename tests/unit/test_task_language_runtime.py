"""Language context survives the common environment's policy and recording paths."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from rbench.evaluation.native import EpisodeMetrics
from rbench.runtime.environment import RBenchEnvironment
from rbench.runtime.vla import VLAAdapter
from rbench.task.language import episode_instruction, sample_episode_language, task_language


def test_real_reset_hook_samples_after_goal_reset_without_advancing_scene_rng():
    from random import Random

    task = SimpleNamespace(task_id="C-TR-01", instruction="legacy", target_number=2, rng=Random(14))
    sample_episode_language(task, 1)

    def reset(context, rng):
        task.target_number = 7
        rng.random()

    task.reset = reset
    scene = SimpleNamespace(
        objects={}, entity_specs={}, get=lambda name: None, select=lambda **kw: ()
    )
    camera = SimpleNamespace(
        enabled=False, width=640, height=360, wrist=SimpleNamespace(enabled=False)
    )
    world = SimpleNamespace(scene=scene, config=SimpleNamespace(scene={}, camera=camera))
    slot = SimpleNamespace(
        task=task, seed=22, episode_id="episode", world=world, original=SimpleNamespace(entities=[])
    )
    run = object.__new__(RBenchEnvironment)
    run.interactive_scene = SimpleNamespace()
    run._reset_task(slot)
    selected = task._episode_language
    assert selected.index == Random(slot.seed).randrange(10) and "7" in selected.instruction
    assert task.instruction == selected.instruction
    expected = Random(14)
    expected.random()
    assert task.rng.getstate() == expected.getstate()
    run._reset_task(slot)
    assert task._episode_language == selected
    slot.seed = 23
    run._reset_task(slot)
    assert task._episode_language.index == Random(23).randrange(10)
    assert task._episode_language.instruction != selected.instruction


def language_task():
    task = SimpleNamespace(task_id="W-U03", config={})
    task.instruction = task_language(task).instructions[2]
    sample_episode_language(task, 13)
    return task


def test_batched_observation_preserves_description_and_external_task_fallback():
    task = language_task()
    external = SimpleNamespace(instruction="Move the cup", task_id="EXTERNAL")
    run = object.__new__(RBenchEnvironment)
    run._client, run._initialized, run._offline = False, True, False
    run.renderer = None
    run.slots = [SimpleNamespace(task=t, active=True) for t in (task, external)]
    run._robot_observation = lambda slot: {"joint_position": np.zeros(7)}

    observation = run.observe()

    assert observation["instruction"] == [episode_instruction(task), external.instruction]
    assert observation["task_description"] == [
        task_language(task).description,
        external.instruction,
    ]
    assert observation["proprio"]["joint_position"].shape == (2, 7)


def instruction_seen_by_model(task):
    sent = []
    run = object.__new__(RBenchEnvironment)
    run.expert_enabled = False
    run.agent = SimpleNamespace(publish=lambda request: sent.append(request) or True)
    run.config = SimpleNamespace(run=SimpleNamespace(control_hz=20))
    run.steps, run.frame_time = 10, 0.02
    run.camera = SimpleNamespace(capture_started_s=0, capture_finished_s=0)
    run.renderer = SimpleNamespace(
        snapshot=lambda index: np.zeros((2, 2, 4)), wrist_frame=None, depth_buffers=None
    )
    run.event = lambda *args, **kwargs: None
    slot = SimpleNamespace(
        metrics=EpisodeMetrics(),
        task=task,
        in_flight=False,
        pending=None,
        active=True,
        actions=None,
        motion=SimpleNamespace(status="idle"),
        start_step=0,
        index=0,
        episode_id="episode",
        request_id=0,
        state={"robot": {"finger_gap": 0.08}},
        world=SimpleNamespace(
            robot=SimpleNamespace(
                robot_id="arm",
                arm_positions=lambda: [0] * 7,
                joint_names=[f"j{i}" for i in range(7)],
            )
        ),
    )

    run.request(slot, 0.02)
    run.request(slot, 0.02)
    assert len(sent) == 1
    assert sent[0]["instruction"] == episode_instruction(task)
    assert sent[0]["task_description"] == task_language(task).description

    seen = []
    model = SimpleNamespace(predict=lambda observation: seen.append(observation) or [[0] * 8])
    assert len(VLAAdapter(model)(sent[0])["actions"]) == 1
    stopped_model = SimpleNamespace(predict=lambda observation: {"finish": True})
    assert VLAAdapter(stopped_model)(sent[0]) == {"finish": True}
    assert seen[0]["instruction"] == episode_instruction(task)
    assert seen[0]["task_description"] == task_language(task).description
    return seen[0]["instruction"]


def test_policy_request_delivers_description_to_model_without_changing_instruction():
    task = language_task()
    assert instruction_seen_by_model(task) == task.instruction


def report_environment(tmp_path, monkeypatch, task, count):
    import importlib.metadata

    monkeypatch.setattr(importlib.metadata, "version", lambda name: "test")
    run = object.__new__(RBenchEnvironment)
    environment = OmegaConf.create(
        {
            "scene": {"kind": "warehouse"},
            "simulation": {"device": "cpu", "physics_hz": 500},
            "camera": {"frequency_hz": 25, "width": 2, "height": 2},
            "robot": {"joint_control_hz": 200},
        }
    )
    config = SimpleNamespace(
        environment=environment,
        run=OmegaConf.create(
            {
                "mode": "offline",
                "max_sim_time_s": 1,
                "control_hz": 20,
                "max_lag_s": 0.5,
                "max_env_steps": 10,
            }
        ),
        task_id=task.task_id,
        as_dict=lambda: {},
    )
    run.__dict__.update(
        config=config,
        renderer=None,
        resource_meter=None,
        epoch=None,
        wall_s=0.04,
        render_gpu=0,
        gpu_inventory={},
        device_roles={},
        physics_threads=1,
        actual_physics_threads=1,
        session=SimpleNamespace(),
        video_writer=None,
        seeds=(13,) * count,
        infrastructure_error=None,
        tensor_device="cpu",
        actual_gpu_dynamics=False,
        actual_broadphase="MBP",
        steps=10,
        profiled=False,
        setup_wall_s=0,
        max_lag_s=0,
        agent=None,
        expert_enabled=False,
        factory=None,
        planner_pool=None,
        _closed=False,
        _stage_previews=lambda: None,
        output=tmp_path,
    )
    run.slots = []
    for index in range(count):
        output = tmp_path / f"env_{index}"
        output.mkdir()
        run.slots.append(
            SimpleNamespace(
                metrics=EpisodeMetrics(),
                task=task,
                output=output,
                index=index,
                episode_id=f"episode_{index}",
                seed=13,
                valid=True,
                infrastructure_error=None,
                outcome="timeout",
                result=None,
                rejected=0,
                delays=[],
                ages=[],
                inference_times=[],
                config=None,
                world=SimpleNamespace(scene=SimpleNamespace(loader=SimpleNamespace(data={}))),
                terminal_state={"sim_time_s": 0.02},
                terminal_wall_s=0.04,
                recorders={},
                expert=None,
                actions=None,
            )
        )

    return run


@pytest.mark.parametrize("count", [1, 2])
def test_environment_reports_keep_language_in_current_and_archived_results(
    tmp_path, monkeypatch, count
):
    task = language_task()
    run = report_environment(tmp_path, monkeypatch, task, count)
    result = run._write_report(0, [])

    expected = task_language(task)
    for slot, report in zip(run.slots, result["environments"], strict=True):
        saved = json.loads((slot.output / "result.json").read_text())
        archived = json.loads(
            (slot.output / "episodes" / slot.episode_id / "result.json").read_text()
        )
        for entry in (report, saved, archived):
            assert entry["instruction"] == episode_instruction(task)
            assert entry["instructions"] == list(expected.instructions)
            assert entry["task_description"] == expected.description
        assert expected.description in (slot.output / "task_description.md").read_text()
    if count == 1:
        assert result["instruction"] == episode_instruction(task)
        assert result["instructions"] == list(expected.instructions)
        assert result["task_description"] == expected.description


def test_recorded_transitions_preserve_the_exact_model_prompt(tmp_path, monkeypatch):
    from random import Random

    from rbench.recording.hdf5 import HDF5Recorder

    h5py = pytest.importorskip("h5py")
    task = language_task()
    sent = instruction_seen_by_model(task)
    run = report_environment(tmp_path, monkeypatch, task, 1)
    slot = run.slots[0]
    slot.log, slot.active = True, True
    run._archive_before_reset(slot)
    archive_path = slot.output / "episodes" / slot.episode_id / "result.json"
    reset_report = json.loads(archive_path.read_text())
    assert reset_report["reset_before_termination"]
    run._closed = True
    run._flush_previews = lambda: None
    robot = SimpleNamespace(
        position_target=np.zeros((1, 9)),
        arm_ids=range(7),
        finger_ids=[7, 8],
        gripper_closing_effort_n=0,
        joint_names=[f"j{i}" for i in range(7)],
    )
    world = SimpleNamespace(robot=robot)
    state = {"robot": {"joint_pos": np.zeros(9), "finger_gap": 0.05}}
    frame = np.zeros((2, 3, 3), dtype=np.uint8)
    recorder = HDF5Recorder(tmp_path, run.config)
    run.dataset_recorder = recorder
    try:
        for timestamp in (0.0, 0.05, 0.1):
            recorder.command(robot, timestamp)
            recorder.capture(world, state, timestamp, frame, frame)
        run._write_report(0, [])
    finally:
        recorder.close()
    report = json.loads((tmp_path / "result.json").read_text())
    with h5py.File(recorder.path) as data:
        assert len(data["action"]) == 2
        saved = json.loads(data.attrs["result_json"])
        assert sent == report["instruction"] == saved["instruction"] == data.attrs["instruction"]
        for entry in (
            reset_report,
            saved,
            report,
            report["environments"][0],
            json.loads(archive_path.read_text()),
        ):
            assert entry["seed"] == data.attrs["seed"] == 13
            assert "instruction_seed" not in entry
            assert entry["instruction"] == sent
            assert entry["instruction_sampler"] == "rbench-language-seed-v2"
            assert entry["instruction_index"] == Random(13).randrange(10)
