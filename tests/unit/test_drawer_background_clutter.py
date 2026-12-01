"""CPU scene/seed contracts; measured official pool bounds, no simulator or asset loading."""

from copy import deepcopy
from pathlib import Path
from random import Random

import pytest
import yaml
from omegaconf import OmegaConf

from rbench.env.scene.scene_types import EntitySpec
from rbench.task.shared import background_clutter as background
from rbench.task.tasks.drawer_dispatch import DrawerDispatchTask

ROOT = Path(__file__).parents[2]


def clutter_task(seed):
    config_path = ROOT / "rbench/task/config/DRAWER-DISPATCH-01/task.yaml"
    raw = yaml.safe_load(config_path.read_text())
    pool = raw["distractors"]["pool"]
    assets = [
        {
            **entry,
            # Unit tests exercise placement using controlled, dependency-free
            # templates. Actual official USD completeness is checked separately.
            "entity": {"asset_id": "template/cuboid", "parameters": {"half_size": [0.02] * 3}},
        }
        for entry in pool["assets"]
    ]
    declaration = {**raw["distractors"], "assets": assets, "placement": pool["placement"]}
    task = object.__new__(DrawerDispatchTask)
    task.config = OmegaConf.create({"background_clutter": declaration})
    task.definitions = (
        EntitySpec(
            "clutter_support",
            "static",
            "template/cuboid",
            (0, 0, 0.775),
            {"half_size": [0.4, 1.75, 0.025]},
        ),
    )
    task.episode_seed = seed
    task.rng = Random(seed)
    task.rng.random()  # Stand in for core episode sampling; scene_spec must not consume it.
    task.sampled = {"seed": seed, "stock_positions": {"core_marker": [-0.3, 0.75, 1.0]}}
    return task


@pytest.mark.parametrize("seed", [0, 1, 7, 42])
def test_scene_reproduces_without_consuming_core_rng_and_respects_camera_regions(seed):
    task = clutter_task(seed)
    before = task.rng.getstate()
    core = deepcopy(task.sampled["stock_positions"])
    first = task.scene_spec()
    record = deepcopy(task.sampled["background_clutter"])
    second = task.scene_spec()
    assert task.rng.getstate() == before
    assert first.entities == second.entities
    assert record == task.sampled["background_clutter"]
    assert first.sampled["background_clutter"] == record
    assert task.sampled["stock_positions"] == core
    assert len(record["objects"]) == 2
    spec = OmegaConf.to_container(task.config.background_clutter, resolve=True)
    project = background._main_view_projection(task._background_clutter_camera())
    assert task._background_clutter_visible(record["objects"], spec["assets"], project)
    region = spec["regions"][0]["bounds_xy_m"]
    for item in record["objects"]:
        low, high = item["bounds_xy_m"]
        assert all(region[0][i] <= low[i] <= high[i] <= region[1][i] for i in range(2))
        assert item["support"] == "clutter_support"
        for reserved in spec["reserved_xy_m"]:
            assert not all(low[i] < reserved[1][i] and high[i] > reserved[0][i] for i in range(2))


def test_different_seeds_change_clutter_while_repeat_reset_uses_recorded_poses():
    layouts = []
    for seed in (0, 1, 7, 42):
        task = clutter_task(seed)
        task.scene_spec()
        objects = task.sampled["background_clutter"]["objects"]
        layouts.append(tuple(tuple(item["position_m"]) for item in objects))
        restored = []

        class Context:
            def set_initial_pose(self, *args):
                restored.append(args)

        background.reset_background_clutter(task, Context())
        assert restored == [
            (item["entity_id"], item["position_m"], item["orientation_wxyz"]) for item in objects
        ]
    assert len(set(layouts)) == 4


def test_main_camera_cutoff_rejects_an_asset_that_is_outside_or_under_status_bar():
    task = clutter_task(0)
    spec = OmegaConf.to_container(task.config.background_clutter, resolve=True)
    project = background._main_view_projection(task._background_clutter_camera())
    first = spec["assets"][0]
    record = dict(
        asset=first["name"], orientation_wxyz=[1, 0, 0, 0], position_m=[-0.3, -1.1, 0.801]
    )
    assert not task._background_clutter_visible([record], spec["assets"], project)
    record["position_m"] = [2, -1, 1.8]
    assert not task._background_clutter_visible([record], spec["assets"], project)


def test_support_alias_does_not_move_original_fixture_and_declares_tested_camera_aspect():
    data = yaml.safe_load((ROOT / "rbench/task/config/DRAWER-DISPATCH-01/task.yaml").read_text())
    entities = {entry["entity_id"]: entry for entry in data["entities"]}
    assert entities["table_support"]["position"] == [0, 0, 0.75]
    alias = entities["clutter_support"]
    assert alias["prim_path"] == "/World/Workcell/table_slab/root/slab_collision"
    assert alias["parameters"]["reuse_prim"] is True
    assert alias["parameters"]["contact_target"] is False
    assert alias["position"][2] + alias["parameters"]["half_size"][2] == 0.8
    default_camera = yaml.safe_load((ROOT / "rbench/configs/camera.yaml").read_text())
    camera = DrawerDispatchTask._background_clutter_camera()
    assert "camera" not in data["overrides"]
    assert camera["width"] / camera["height"] == pytest.approx(4 / 3)
    assert camera["position_m"] == default_camera["position_m"]
    assert camera["target_m"] == default_camera["target_m"]


def test_clutter_retry_changes_layout_and_reproduces():
    support = EntitySpec(
        "table", "static", "template/cuboid", (0.0, 0.0, 0.0), {"half_size": [1.0, 1.0, 0.1]}
    )
    item = dict(
        name="prop",
        category="test",
        bounds_m=[[-0.02, -0.02, 0], [0.02, 0.02, 0.04]],
        orientation_wxyz=[1, 0, 0, 0],
        entity=dict(asset_id="template/cuboid", parameters={"half_size": [0.02, 0.02, 0.02]}),
    )
    settings = dict(
        count=[1, 1],
        assets=[item],
        regions=[dict(support="table", bounds_xy_m=[[-0.8, -0.8], [0.8, 0.8]], surface_z_m=0.1)],
        reserved_xy_m=[],
        placement={"minimum_gap_m": 0.01},
    )

    def run():
        attempts = []

        def accept(records):
            attempts.append(records[0]["position_m"])
            return len(attempts) > 1

        record = background.sample_background_clutter(
            [support], settings, 7, "TEST", accept=accept
        )[1]
        return attempts, record

    attempts, record = run()
    assert len(attempts) == 2 and attempts[0] != attempts[1]
    assert run() == (attempts, record)


def test_same_aspect_main_camera_resolutions_produce_the_same_projection():
    task = clutter_task(0)
    task.scene_spec()
    camera = {**task._background_clutter_camera(), "width": 640, "height": 360}
    larger = {**camera, "width": 960, "height": 540}
    small_project = background._main_view_projection(camera)
    large_project = background._main_view_projection(larger)
    spec = OmegaConf.to_container(task.config.background_clutter, resolve=True)
    records = task.sampled["background_clutter"]["objects"]
    assert task._background_clutter_visible(records, spec["assets"], small_project)
    assert task._background_clutter_visible(records, spec["assets"], large_project)
    item = records[0]
    asset = next(entry for entry in spec["assets"] if entry["name"] == item["asset"])
    a, b = background.bounds_after(asset["bounds_m"], item["orientation_wxyz"])
    low = [a[i] + item["position_m"][i] for i in range(3)]
    high = [b[i] + item["position_m"][i] for i in range(3)]
    small, large = small_project(low, high), large_project(low, high)
    assert small[0] == pytest.approx(large[0])
    assert small[1] == pytest.approx(large[1])


@pytest.mark.parametrize("width,height", [(640, 360), (960, 540)])
def test_caption_safe_boundary_matches_actual_writer_min_font_and_margin(width, height):
    task = clutter_task(0)
    camera = {**task._background_clutter_camera(), "width": width, "height": height}
    minimum = task._background_clutter_minimum_ndc_y(camera)
    font = max(14, width // 48)
    caption_top = height - 2 * (font + 8) - 8
    assert (1 - minimum) * height / 2 == pytest.approx(caption_top - 2)
    spec = OmegaConf.to_container(task.config.background_clutter, resolve=True)
    project = background._main_view_projection(camera)
    # Use a controlled visible object for both output sizes. Production placement
    # follows the declared960x540 camera; lowering output size changes HUD ratio.
    records = [
        dict(
            asset=spec["assets"][0]["name"],
            position_m=[-0.31, -0.48, 0.80108],
            orientation_wxyz=[1, 0, 0, 0],
        )
    ]
    assert task._background_clutter_visible(records, spec["assets"], project, minimum)
    for item in records:
        asset = next(entry for entry in spec["assets"] if entry["name"] == item["asset"])
        a, b = background.bounds_after(asset["bounds_m"], item["orientation_wxyz"])
        low = [a[i] + item["position_m"][i] for i in range(3)]
        high = [b[i] + item["position_m"][i] for i in range(3)]
        screen = project(low, high)
        bottom_pixel = (1 - screen[0][1]) * height / 2
        assert bottom_pixel <= caption_top - 2


def test_640p_bbox_between_old_cutoff_and_caption_is_rejected():
    task = clutter_task(0)
    spec = OmegaConf.to_container(task.config.background_clutter, resolve=True)
    item = spec["assets"][0]
    record = dict(asset=item["name"], position_m=[0, 0, 0], orientation_wxyz=[1, 0, 0, 0])

    def under_caption(*args, **kwargs):
        return [-0.5, -0.74], [-0.4, -0.6], 1.0, 2.0

    minimum = task._background_clutter_minimum_ndc_y({"width": 640, "height": 360})
    assert not task._background_clutter_visible([record], spec["assets"], under_caption, minimum)
