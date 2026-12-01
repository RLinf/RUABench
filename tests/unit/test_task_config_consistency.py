from pathlib import Path

import pytest

from rbench.utils.config import read_document

TASK_CONFIGS = sorted(
    (Path(__file__).resolve().parents[2] / "rbench/task/config").glob("*/task.yaml")
)
SCENE_KINDS = {"warehouse", "laboratory", "home"}
RENDERING_KEYS = {"appearance", "background", "fill_lights", "hdr", "settings"}
CAMERA_KEYS = {
    "position_m",
    "target_m",
    "orientation_wxyz",
    "vertical_fov_degrees",
    "width",
    "height",
}
NON_RENDERING_GROUPS = ("simulation", "robot", "scene", "camera", "runtime")


def _override_blocks(node, label):
    if isinstance(node, dict):
        for key, value in node.items():
            path = f"{label}.{key}"
            if key == "overrides":
                yield path, value
            else:
                yield from _override_blocks(value, path)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _override_blocks(value, f"{label}[{index}]")


def test_task_config_inventory():
    assert len(TASK_CONFIGS) == 44


@pytest.mark.parametrize("scene, old_room", [("warehouse", "Room"), ("home", "room")])
def test_room_visibility_does_not_require_a_physical_floor(tmp_path, scene, old_room):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    from rbench.env.scene.room_backgrounds import load_room

    stage = Usd.Stage.CreateInMemory()
    workcell = "/World/Workcell"
    stage.DefinePrim(f"{workcell}/{old_room}")
    old_wall = UsdGeom.Cube.Define(stage, f"{workcell}/{old_room}/wall")
    collision = UsdPhysics.CollisionAPI.Apply(old_wall.GetPrim())
    collision.CreateCollisionEnabledAttr(True)
    fixture = UsdGeom.Cube.Define(stage, f"{workcell}/table_slab")
    if scene == "warehouse":
        floor = UsdGeom.Cube.Define(stage, f"{workcell}/{old_room}/floor")
        floor_collision = UsdPhysics.CollisionAPI.Apply(floor.GetPrim())
        floor_collision.CreateCollisionEnabledAttr(True)

    asset = tmp_path / "room.usda"
    source = Usd.Stage.CreateNew(str(asset))
    UsdGeom.Xform.Define(source, "/Room")
    new_wall = UsdGeom.Cube.Define(source, "/Room/wall")
    UsdPhysics.CollisionAPI.Apply(new_wall.GetPrim())
    source.GetRootLayer().Save()
    load_room(
        stage,
        {
            "profile": scene,
            "asset_path": str(asset),
            "source_prim": "/Room",
            "position": [0, 0, 0],
            "disabled_graphs": [],
            "replace_workcell_visuals": True,
            "seat_frame": False,
        },
        workcell_path=workcell,
        room_path="/World/RoomBackground",
    )

    assert old_wall.GetPrim().IsActive()
    assert old_wall.ComputeVisibility() == UsdGeom.Tokens.invisible
    assert collision.GetCollisionEnabledAttr().Get() is True
    assert fixture.ComputeVisibility() == UsdGeom.Tokens.inherited
    replacement = stage.GetPrimAtPath("/World/RoomBackground/Asset/wall")
    assert UsdGeom.Imageable(replacement).ComputeVisibility() == UsdGeom.Tokens.inherited
    assert UsdPhysics.CollisionAPI(replacement).GetCollisionEnabledAttr().Get() is False
    if scene == "warehouse":
        assert floor.ComputeVisibility() == UsdGeom.Tokens.invisible
        assert floor_collision.GetCollisionEnabledAttr().Get() is True


@pytest.mark.parametrize("path", TASK_CONFIGS, ids=lambda path: path.parent.name)
def test_task_config_consistency(path):
    task = read_document(path)
    default = task["overrides"]
    assert default["scene"]["kind"] in SCENE_KINDS
    steps = default["runtime"]["max_env_steps"]
    assert type(steps) is int and steps > 0

    # Inspect declarations directly, including variant and asset-pool overrides.
    # Runtime validation alone can miss keys nested under the wrong group.
    for label, overrides in _override_blocks(task, path.parent.name):
        for group in NON_RENDERING_GROUPS:
            misplaced = RENDERING_KEYS.intersection(overrides.get(group, {}))
            assert not misplaced, f"{label}.{group}: misplaced rendering keys {sorted(misplaced)}"

        scene = overrides.get("scene", {})
        if "kind" in scene:
            assert scene["kind"] in SCENE_KINDS, f"{label}.scene.kind"
        assert "workcell_path" not in scene, f"{label}.scene.workcell_path"
        for item in scene.get("imports", []):
            asset_tokens = Path(item["asset_path"]).parts[-3:]
            assert asset_tokens != ("warehouse", "closed", "asset.usd"), (
                f"{label}.scene.imports: use the shared room loader"
            )

        runtime = overrides.get("runtime", {})
        assert "max_sim_time_s" not in runtime, f"{label}.runtime: use max_env_steps"
        assert "parallel_planners" not in runtime, f"{label}.runtime: inherit parallel_planners"
        assert "fill_lights" not in overrides.get("rendering", {}), f"{label}.rendering.fill_lights"
        camera = CAMERA_KEYS.intersection(overrides.get("camera", {}))
        assert not camera, f"{label}.camera: inherit {sorted(camera)}"
