import json
from copy import deepcopy
from random import Random
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from rbench import runner
from rbench.env.scene.scene_types import EntitySpec, SceneSpec
from rbench.recording import eval_layout
from rbench.runtime.environment import RBenchEnvironment


@pytest.fixture
def saved_layout(tmp_path, monkeypatch):
    monkeypatch.setenv("RBENCH_USD_ASSETS", str(tmp_path))
    asset = tmp_path / "tool.usda"
    asset.write_text("#usda 1.0\n")
    scene = SceneSpec(
        (EntitySpec("part0", "movable", "tool", (0.1, 0.0, 0.8), {"usd_path": str(asset)}),),
        {"goals": [["part0", "slot0"]]},
        "W-U03",
    )
    rng = Random(8)
    rng.random()
    root = [[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]]
    config = SimpleNamespace(
        task_id=scene.label,
        task=OmegaConf.create({"_random_state": {"seed": 8, "state": rng.getstate()}}),
        as_dict=lambda: {
            "policy": {"kind": "expert"},
            "run": {
                "output": str(tmp_path),
                "num_envs": 1,
                "seed": 8,
                "seeds": [8],
                "mode": "offline",
                "record_hdf5": True,
                "finish_expert_after_success": False,
            },
            "environment": {
                "camera": {"enabled": True, "depth": True},
                "simulation": {"physics_hz": 200},
                "rendering": {},
                "robot": {"motion": {}},
            },
            "task": {"id": scene.label},
            "expert": {},
            "config_sources": [],
        },
    )
    slot = SimpleNamespace(
        seed=8, original=scene, config=config, task=SimpleNamespace(instruction="Place the tool.")
    )
    record = {
        "instruction": "Place the tool.",
        "sim_time_s": 0,
        "physics": {
            "robot": {"root": root, "position": [[0.03]], "velocity": [[0]]},
            "objects": [{"entity_id": "part0", "body": "body", "root": deepcopy(root)}],
            "position_target": [[0.03]],
            "effort_target": [[0]],
            "gripper_force": 0,
        },
        "appearance": {"lighting": {"texture": "asset://tool.usda"}},
    }
    return tmp_path / eval_layout.FILENAME, eval_layout.capture(slot, record), scene


def test_export_preserves_rng_and_native_scene(saved_layout, tmp_path):
    from rbench.task.shared.sampling import episode_random

    path, layout, scene = saved_layout
    assert not eval_layout.publish(path, layout, valid=False, outcome="success", success=True)
    assert not eval_layout.publish(path, layout, valid=True, outcome="timeout", success=False)
    assert not path.exists()
    assert eval_layout.publish(path, layout, valid=True, outcome="success", success=True)
    loaded = eval_layout.read(path)
    assert {"schema_version", "versions", "assets", "first_frames", "cameras"}.isdisjoint(loaded)
    assert "record_hdf5" not in loaded["resolved"]["run"]
    assert loaded["resolved"]["environment"]["camera"] == {"enabled": True, "depth": True}
    rng = Random(8)
    rng.random()
    assert episode_random(8, loaded["runtime_task"]["_random_state"]).random() == rng.random()
    eval_layout.verify_scene(loaded, scene, tmp_path)
    scene.sampled["goals"][0][1] = "other-slot"
    with pytest.raises(eval_layout.LayoutMismatch, match=r"scene\.sampled\.goals"):
        eval_layout.verify_scene(loaded, scene, tmp_path)
    assert not json.loads((tmp_path / "differences.json").read_text())["passed"]


@pytest.mark.parametrize(
    ("mode", "record_flag", "record_hdf5"),
    [
        ("offline", [], False),
        ("realtime", [], False),
        ("offline", ["--no-hdf5"], False),
        ("offline", ["--hdf5"], True),
    ],
)
def test_layout_load_uses_current_recording_flag(
    saved_layout, monkeypatch, capsys, mode, record_flag, record_hdf5
):
    path, layout, _ = saved_layout
    layout["resolved"]["run"]["record_hdf5"] = True
    layout["resolved"]["environment"]["camera"]["wrist"] = {"enabled": True}
    layout.pop("layout_id")
    layout["layout_id"] = eval_layout._layout_id(layout)
    eval_layout.write(path, layout)
    monkeypatch.setattr(
        runner, "create_task", lambda *_: SimpleNamespace(validate_config=lambda: None)
    )
    monkeypatch.setattr(runner.IsaacWorld, "validate_config", lambda *_: None)

    assert (
        runner.main(
            ["--layout", str(path), "--expert", "--mode", mode, "--check-config", *record_flag]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["run"]["record_hdf5"] is record_hdf5


def test_interactive_replay_uses_current_evaluation_metadata(saved_layout, monkeypatch):
    path, layout, _ = saved_layout
    layout["resolved"]["run"].update(
        evaluation_method="expert",
        evaluation_method_kind="baseline",
        evaluation_checkpoint="source-checkpoint",
    )
    layout["resolved"]["environment"]["camera"]["wrist"] = {"enabled": True}
    layout.pop("layout_id")
    layout["layout_id"] = eval_layout._layout_id(layout)
    eval_layout.write(path, layout)
    monkeypatch.setattr(
        runner, "create_task", lambda *_: SimpleNamespace(validate_config=lambda: None)
    )
    monkeypatch.setattr(runner.IsaacWorld, "validate_config", lambda *_: None)

    resolved = runner.resolve_episode(
        {
            "layout": path,
            "mode": "offline",
            "expert": False,
            "save_replay": True,
            "evaluation_method_kind": "agent",
            "evaluation_method": "rpent",
        },
        interactive=True,
    )

    assert resolved.run.record_hdf5
    assert resolved.replay_controller == "agent"
    assert resolved.run.evaluation_method_kind == "agent"
    assert resolved.run.evaluation_method == "rpent"
    assert resolved.run.evaluation_checkpoint is None


def test_save_layout_and_save_replay_are_mutually_exclusive(capsys):
    with pytest.raises(SystemExit) as error:
        runner.main(["--task", "W-U03", "--save-layout", "--save-replay", "--check-config"])
    assert error.value.code == 2
    assert "--save-replay cannot be combined with --save-layout" in capsys.readouterr().err


def test_replay_export_keeps_valid_timeouts_and_preserves_loaded_layout(saved_layout, tmp_path):
    path, layout, _ = saved_layout
    slot = SimpleNamespace(
        active=False,
        valid=True,
        outcome="timeout",
        config=SimpleNamespace(save_replay=True, layout=None),
        initial_layout=layout,
    )
    assert RBenchEnvironment._publish_eval_layout(slot, tmp_path) == layout["layout_id"]
    loaded, source = eval_layout.read(path, include_source=True)
    destination = tmp_path / "from-fixed-layout"
    destination.mkdir()
    slot.config.layout = loaded
    slot.config.layout_source = source
    assert RBenchEnvironment._publish_eval_layout(slot, destination) == layout["layout_id"]
    assert (destination / eval_layout.FILENAME).read_bytes() == source

    slot.outcome = "client_aborted"
    assert RBenchEnvironment._publish_eval_layout(slot, tmp_path / "aborted") is None


def test_legacy_layout_replays_from_json_without_reference_files(
    saved_layout, tmp_path, monkeypatch
):
    path, layout, scene = saved_layout
    legacy = {key: value for key, value in layout.items() if key != "layout_id"}
    legacy.update(
        schema_version=2,
        versions={"rbench_source_sha256": "old-source"},
        assets={"tool.usda": "old-asset"},
        first_frames={"external.png": "old-rgb", "external-depth.npy": "old-depth"},
        cameras={"external": {"pose": [0, 0, 0, 1, 0, 0, 0]}},
    )
    layout_id = eval_layout._layout_id(legacy)
    path.write_text(json.dumps({**legacy, "layout_id": layout_id}))
    assert not (tmp_path / "layout-evidence").exists()
    loaded = eval_layout.read(path)
    assert loaded["layout_id"] == layout_id
    eval_layout.verify_scene(loaded, scene, tmp_path)

    record = {
        "instruction": loaded["language"]["instruction"],
        "sim_time_s": 0,
        "physics": deepcopy(loaded["physics"]),
        "appearance": legacy["appearance"],
    }
    monkeypatch.setattr(eval_layout, "initial_record", lambda slot: record)
    slot = SimpleNamespace(config=SimpleNamespace(layout=loaded, save_layout=False))
    environment = SimpleNamespace(output=tmp_path)
    RBenchEnvironment._capture_eval_layout(environment, slot)
    assert not (tmp_path / "differences.json").exists()

    record["physics"]["objects"][0]["root"][0][0] += 0.002
    with pytest.raises(eval_layout.LayoutMismatch, match="position"):
        RBenchEnvironment._capture_eval_layout(environment, slot)
    assert json.loads((tmp_path / "differences.json").read_text())["differences"] == [
        "('part0', 'body') position",
    ]


def test_settled_state_compares_physics_without_modifying_it(saved_layout):
    _, layout, _ = saved_layout
    evidence = deepcopy(layout)
    layout = eval_layout._paths(layout, decode=True)
    evidence.update(instruction="Place the tool.", sim_time_s=0)
    body = evidence["physics"]["objects"][0]["root"][0]
    body[3] = -1
    body[0] = 0.001
    assert eval_layout.replay_differences(layout, evidence) == []
    body[0] = 0.0011
    body[7] = 0.0002
    assert eval_layout.replay_differences(layout, evidence) == [
        "('part0', 'body') position",
        "('part0', 'body') velocity",
    ]
    assert body[0] == 0.0011


def test_layout_paths_resolve_linked_asset_bundle(tmp_path, monkeypatch):
    bundle = tmp_path / "assets"
    bundle.mkdir()
    shared = tmp_path / "shared"
    shared.mkdir()
    (bundle / "models").symlink_to(shared, target_is_directory=True)
    monkeypatch.setenv("RBENCH_USD_ASSETS", str(bundle))
    parent = shared / "parent.usda"
    parent.touch()

    encoded = eval_layout._paths({"usd_path": str(parent)})
    assert encoded == {"usd_path": "asset://models/parent.usda"}
    assert eval_layout._paths(encoded, decode=True) == {"usd_path": str(parent.resolve())}
