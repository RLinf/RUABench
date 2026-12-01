"""Adversarial scoring states for the default two-parcel faucet task.

These are scorer contract tests, not physical-rollout success claims. The box
sizes below are the default carton/mailer declarations. Tests independently
check box vertices against the pad, so a center-distance surrogate cannot serve
as the oracle for correct placement. Small stable overhang remains allowed.
"""

from copy import deepcopy
from itertools import product
from math import cos, pi, sin
from random import Random

import pytest
from omegaconf import OmegaConf

from rbench.task.base import TaskStatus
from rbench.task.registry import task_config_path
from rbench.task.tasks.d_leak_02 import FaucetLeakModel, FaucetLeakTask

UP = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
PARCEL_HALF_SIZES = ((0.0432, 0.032, 0.0272), (0.0472, 0.036, 0.0176))


@pytest.fixture
def episode():
    # Avoid simulator/asset loading: exercise the actual default sampler/model
    # and evaluator with explicit observations, as a runtime snapshot would.
    definition = OmegaConf.load(task_config_path("D-LEAK-02"))
    config = deepcopy(definition.parameters)
    config.entities = []
    task = object.__new__(FaucetLeakTask)
    task.config = config
    task._sample_config = config
    task._declared_vessels = {"work0": {}, "work1": {}}
    task.model = FaucetLeakModel(require_catch=False)
    task.since = None
    state = {
        "sim_time_s": 0.0,
        "robot": {},
        "rays": {
            "supply": {
                "position": [0.18, -0.2, 0.8],
                "entity_id": None,
                "part_id": None,
            }
        },
        "entities": {
            "valve": {"angle_rad": -pi / 2},
            "catchsite": {
                "position": [0.0, 0.0, 0.75],
                "rotation": UP,
                "half_size": [0.4, 1.75, 0.05],
                "floor_z": 0.8,
                "velocity": [0.0, 0.0, 0.0],
            },
        },
    }
    for index, half in enumerate(PARCEL_HALF_SIZES):
        target = f"dest{index}"
        center = [-0.26, -0.16 + index * 0.21, 0.805]
        state["entities"][target] = {
            "position": center,
            "rotation": UP,
            "half_size": [0.075, 0.065, 0.005],
            "floor_z": 0.810,
            "velocity": [0.0, 0.0, 0.0],
        }
        state["entities"][f"work{index}"] = {
            "position": [center[0], center[1], 0.810 + half[2]],
            "rotation": UP,
            "half_size": half,
            "extents": half,
            "velocity": [0.0, 0.0, 0.0],
            "angular_velocity": [0.0, 0.0, 0.0],
            "grasped": False,
            "support_contact_n": {target: 2.8},
            "support_contact_force_w": {target: [0.0, 0.0, 2.8]},
            "contact_force_n": {
                "left_finger_n": 0.0,
                "right_finger_n": 0.0,
                "robot_n": 0.0,
                "net_contact_n": 2.8,
            },
        }
    return task, state


def place(state, index, x=0.0, y=0.0, yaw=0.0):
    item = state["entities"][f"work{index}"]
    pad = state["entities"][f"dest{index}"]
    half = item["half_size"]
    c, s = cos(yaw), sin(yaw)
    item["position"] = [pad["position"][0] + x, pad["position"][1] + y, pad["floor_z"] + half[2]]
    item["rotation"] = ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))
    item["extents"] = [
        abs(c) * half[0] + abs(s) * half[1],
        abs(s) * half[0] + abs(c) * half[1],
        half[2],
    ]
    return item


def vertices_inside_pad(state, index):
    item = state["entities"][f"work{index}"]
    pad = state["entities"][f"dest{index}"]
    for signs in product((-1, 1), repeat=3):
        corner = [
            item["position"][axis]
            + sum(item["rotation"][axis][j] * signs[j] * item["half_size"][j] for j in range(3))
            for axis in range(3)
        ]
        delta = [corner[j] - pad["position"][j] for j in range(3)]
        local = [sum(pad["rotation"][j][axis] * delta[j] for j in range(3)) for axis in range(2)]
        if any(abs(local[j]) > pad["half_size"][j] + 1e-10 for j in range(2)):
            return False
    return True


def observe(task, state, now, dt=0.005):
    state["sim_time_s"] = now
    task.model.advance(dt, task.sample(state))
    return task.evaluate(state)


def settled_result(task, state):
    observe(task, state, 0.0)
    return observe(task, state, 0.61, dt=0.61)


@pytest.mark.parametrize("index,x,y", [(0, 0.029, 0.030), (0, -0.028, -0.032), (1, -0.024, -0.028)])
def test_whole_parcel_inside_pad_corner_is_delivered(episode, index, x, y):
    task, state = episode
    place(state, index, x, y)
    assert vertices_inside_pad(state, index)
    assert settled_result(task, state).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("seed", [17, 91, 306])
def test_random_fully_supported_placements_do_not_require_centering(episode, index, seed):
    task, state = episode
    rng = Random(seed)
    checked = 0
    for _ in range(500):
        x, y, yaw = rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04), rng.uniform(-pi, pi)
        place(state, index, x, y, yaw)
        if not vertices_inside_pad(state, index):
            continue
        checked += 1
        assert task.sample(state)["items"][index]["delivered"], (index, x, y, yaw)
    assert checked >= 50


@pytest.mark.parametrize("index", [0, 1])
def test_small_stable_overhang_is_not_newly_forbidden(episode, index):
    task, state = episode
    x = 0.075 - PARCEL_HALF_SIZES[index][0] + 0.002
    place(state, index, x=x)
    assert not vertices_inside_pad(state, index)
    assert settled_result(task, state).status == TaskStatus.SUCCESS


@pytest.mark.parametrize(
    "change",
    [
        {"grasped": True},
        {"contact_force_n": {"left_finger_n": 4.0, "right_finger_n": 4.0, "robot_n": 8.0}},
        {"contact_force_n": {"left_finger_n": 0.0, "right_finger_n": 0.0, "robot_n": 2.8}},
        {"contact_force_n": {"hand_max_n": 2.8, "robot_n": 2.8}},
        {"angular_velocity": [0.0, 0.0, 3.0]},
        {"velocity": [0.20, 0.0, 0.0]},
        {
            "support_contact_n": {"dest1": 2.8},
            "support_contact_force_w": {"dest1": [0.0, 0.0, 2.8]},
        },
        {"support_contact_n": {}, "support_contact_force_w": {}},
        {"support_contact_force_w": {"dest0": [2.8, 0.0, 0.0]}},
        {"support_contact_force_w": {"dest0": [0.0, 0.0, -2.8]}},
    ],
    ids=[
        "grasped",
        "pinched",
        "palm_supported",
        "multi_finger_support",
        "spinning",
        "moving",
        "wrong_pad",
        "no_contact",
        "side_contact",
        "downward_contact",
    ],
)
def test_contact_alone_does_not_certify_safe_release(episode, change):
    task, state = episode
    state["entities"]["work0"].update(change)
    assert settled_result(task, state).status == TaskStatus.RUNNING


def test_negligible_pad_touch_while_robot_carries_parcel_does_not_complete(episode):
    task, state = episode
    state["entities"]["work0"].update(
        support_contact_n={"dest0": 0.0101},
        support_contact_force_w={"dest0": [0.0, 0.0, 0.0101]},
        contact_force_n={"left_finger_n": 2.8, "right_finger_n": 0.0, "robot_n": 2.8},
    )
    assert settled_result(task, state).status == TaskStatus.RUNNING


def test_hover_above_pad_is_not_saved_by_stale_contact(episode):
    task, state = episode
    state["entities"]["work0"]["position"][2] += 0.030
    assert settled_result(task, state).status == TaskStatus.RUNNING


def test_parcel_outside_pad_is_not_saved_by_stale_contact(episode):
    task, state = episode
    place(state, 0, x=0.12)
    assert settled_result(task, state).status == TaskStatus.RUNNING


@pytest.mark.parametrize("yaw", [0.0, 0.73, pi / 2, pi])
def test_scoring_is_invariant_to_rigid_scene_translation_and_yaw(episode, yaw):
    task, state = episode
    place(state, 0, x=0.029, y=0.030)
    c, s = cos(yaw), sin(yaw)
    rotation = ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))
    for name, entity in state["entities"].items():
        if name == "valve":
            continue
        x, y, z = entity["position"]
        entity["position"] = [c * x - s * y + 0.4, s * x + c * y - 0.3, z + 0.25]
        entity["rotation"] = rotation
        if name.startswith("dest") or name == "catchsite":
            entity["floor_z"] += 0.25
        else:
            hx, hy, hz = entity["half_size"]
            entity["extents"] = [abs(c) * hx + abs(s) * hy, abs(s) * hx + abs(c) * hy, hz]
    assert vertices_inside_pad(state, 0)
    assert settled_result(task, state).status == TaskStatus.SUCCESS


def test_brief_contact_loss_requires_a_new_continuous_stable_interval(episode):
    task, state = episode
    assert observe(task, state, 0).status == TaskStatus.RUNNING
    assert observe(task, state, 0.59).status == TaskStatus.RUNNING
    item = state["entities"]["work0"]
    item["support_contact_n"] = {}
    item["support_contact_force_w"] = {}
    assert observe(task, state, 0.595).status == TaskStatus.RUNNING
    item["support_contact_n"] = {"dest0": 2.8}
    item["support_contact_force_w"] = {"dest0": [0.0, 0.0, 2.8]}
    assert observe(task, state, 0.6).status == TaskStatus.RUNNING
    assert observe(task, state, 1.19).status == TaskStatus.RUNNING
    assert observe(task, state, 1.21).status == TaskStatus.SUCCESS


@pytest.mark.parametrize("preexisting", [True, False])
def test_damage_cannot_be_erased_by_eventual_good_placement(episode, preexisting):
    task, state = episode
    if preexisting:
        task.model.failure = "quality_failure"
    else:
        task.model.items[0]["wet"] = 1.001
    result = settled_result(task, state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "quality_failure"


def test_shut_faucet_does_not_need_zero_tail_flow(episode):
    task, state = episode
    task.model.flow = 2.0
    for k in range(121):
        result = observe(task, state, k * 0.005)
    assert task.model.flow > 0.3
    assert result.status == TaskStatus.SUCCESS


def test_nearly_closed_but_unsealed_valve_is_not_success(episode):
    task, state = episode
    state["entities"]["valve"]["angle_rad"] = (
        task.config.valve_closed_rad + task.config.valve_seat_rad + 1e-6
    )
    assert settled_result(task, state).status == TaskStatus.RUNNING


@pytest.mark.parametrize("declared", [None, False])
def test_resampled_parcels_enable_full_robot_contact_measurement(declared):
    # A variant may replace work entities and omit the default YAML flag.
    # Inspect the actual sampled definitions used to build the sensors.
    task = object.__new__(FaucetLeakTask)
    entities = []
    for index, half in enumerate(PARCEL_HALF_SIZES):
        parameters = {"half_size": list(half), "support_contacts": [f"dest{index}"]}
        if declared is not None:
            parameters["robot_contact"] = declared
        entities.append(
            dict(
                entity_id=f"work{index}",
                role="movable",
                asset_id="template/cube",
                position=[0.0, index * 0.2, 0.83],
                parameters=parameters,
            )
        )
    task.config = OmegaConf.create(dict(work_ids=["work0", "work1"], entities=entities))
    for seed in (0, 7):
        task.sample_episode(seed)
        assert all(entity.parameters.get("robot_contact") is True for entity in task.definitions)
        assert [entity.parameters["support_contacts"] for entity in task.definitions] == [
            ["dest0"],
            ["dest1"],
        ]


@pytest.mark.parametrize(
    "contact",
    [
        {"left_finger_n": 0.0},
        {"left_finger_n": 0.0, "right_finger_n": 0.0},
        {"hand_max_n": 0.0, "by_link_n": {"thumb": 0.0, "index": 0.0}},
    ],
    ids=["one_finger_only", "two_fingers_without_arm", "multi_finger_without_arm"],
)
def test_partial_robot_observation_cannot_certify_release(episode, contact):
    task, state = episode
    state["entities"]["work0"]["contact_force_n"] = contact
    assert settled_result(task, state).status == TaskStatus.RUNNING


def test_contact_magnitude_without_direction_cannot_certify_pad_support(episode):
    task, state = episode
    del state["entities"]["work0"]["support_contact_force_w"]
    assert settled_result(task, state).status == TaskStatus.RUNNING


@pytest.mark.parametrize(
    "entity,field,value",
    [
        ("work0", "rotation", [[float("nan")] * 3 for _ in range(3)]),
        ("dest0", "rotation", [[float("nan")] * 3 for _ in range(3)]),
        ("work0", "velocity", [float("nan"), 0.0, 0.0]),
        ("work0", "angular_velocity", [0.0, 0.0, float("nan")]),
        ("work0", "contact_force_n", {"robot_n": float("nan")}),
        ("work0", "support_contact_force_w", {"dest0": [0.0, 0.0, float("nan")]}),
        ("work0", "support_contact_n", {"dest0": float("nan")}),
    ],
    ids=[
        "object_rotation",
        "pad_rotation",
        "linear_velocity",
        "angular_velocity",
        "robot_force",
        "pad_force_vector",
        "pad_force_magnitude",
    ],
)
def test_nonfinite_observation_never_becomes_success(episode, entity, field, value):
    task, state = episode
    state["entities"][entity][field] = value
    assert settled_result(task, state).status == TaskStatus.RUNNING


def test_episode_reset_clears_damage_and_requires_a_new_dwell(episode):
    task, state = episode
    task.model.failure = "quality_failure"
    assert settled_result(task, state).status == TaskStatus.FAILURE
    task._reset_process(3)
    assert observe(task, state, 0.0).status == TaskStatus.RUNNING
    assert observe(task, state, 0.59).status == TaskStatus.RUNNING
    assert observe(task, state, 0.61).status == TaskStatus.SUCCESS
    # Subsequent state observation must not reuse delivery evidence from the
    # successful previous pose. Reset alone is not a placement certificate.
    task._reset_process(4)
    place(state, 0, x=0.12)
    assert settled_result(task, state).status == TaskStatus.RUNNING


def puddle_scene(task, state, *, table_z=0.8, pool_ml=50.0):
    """A settled residual pool, independently sized from its 1.2 mm depth."""
    task.model.pool = pool_ml
    task.model.total_out = pool_ml
    task.model.radius = (pool_ml * 1e-6 / (pi * 0.0012)) ** 0.5
    task.model.flow = 0.0
    task.model.on = False
    for name in ("work0", "work1", "dest0", "dest1"):
        state["entities"][name]["position"][2] += table_z - 0.8
        if name.startswith("dest"):
            state["entities"][name]["floor_z"] += table_z - 0.8
    state["entities"]["catchsite"] = dict(
        position=[0.0, 0.0, table_z - 0.05],
        rotation=UP,
        half_size=[0.4, 1.75, 0.05],
        floor_z=table_z,
        velocity=[0.0, 0.0, 0.0],
    )
    state["rays"]["supply"]["position"][2] = table_z
    return task.model.radius


def expose_then_deliver(task, state, index, exposure_s=12.0):
    for step in range(int(exposure_s / 0.1)):
        observe(task, state, step * 0.1, dt=0.1)
    place(state, index)
    item = state["entities"][f"work{index}"]
    target = f"dest{index}"
    item.update(
        grasped=False,
        contact_force_n={"robot_n": 0.0},
        support_contact_n={target: 2.8},
        support_contact_force_w={target: [0.0, 0.0, 2.8]},
    )
    observe(task, state, exposure_s + 0.1)
    return observe(task, state, exposure_s + 0.71)


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("yaw", [0.0, pi / 2])
@pytest.mark.parametrize("table_z", [0.8, 1.05])
def test_parcel_edge_in_residual_water_is_damaged_even_when_center_is_outside(
    episode, index, yaw, table_z
):
    task, state = episode
    radius = puddle_scene(task, state, table_z=table_z)
    item = place(state, index, yaw=yaw)
    extent = item["extents"][0]
    # Eight millimetres of the box's near edge is visibly in the water disk;
    # its center is outside the historical radius + 23 mm surrogate.
    distance = radius + extent - 0.008
    assert distance > radius + 0.023
    assert distance - extent < radius
    item["position"] = [
        task.config.flow_origin_m[0] + distance,
        task.config.flow_origin_m[1],
        table_z + item["half_size"][2],
    ]
    item["support_contact_n"] = {}
    item["support_contact_force_w"] = {}
    result = expose_then_deliver(task, state, index)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "quality_failure"


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("clearance_m", [0.015, 0.020])
def test_lifted_parcel_above_residual_water_stays_dry(episode, index, clearance_m):
    task, state = episode
    puddle_scene(task, state)
    item = state["entities"][f"work{index}"]
    item["position"] = [
        task.config.flow_origin_m[0] + 0.060,
        task.config.flow_origin_m[1],
        0.8 + clearance_m + item["half_size"][2],
    ]
    # The valve is shut and the parcel is away from the spout. Its entire lower
    # face is at least 15 mm above a 1.2 mm puddle: it cannot absorb pool water.
    item.update(
        grasped=True,
        contact_force_n={"robot_n": 2.8},
        support_contact_n={},
        support_contact_force_w={},
    )
    result = expose_then_deliver(task, state, index)
    assert task.model.items[index]["wet"] == 0.0
    assert result.status == TaskStatus.SUCCESS


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("yaw", [0.0, 0.47, 1.2])
@pytest.mark.parametrize("gap_m", [-0.005, 0.005])
def test_water_disk_at_rotated_parcel_corner_uses_rectangle_distance(episode, index, yaw, gap_m):
    task, state = episode
    radius = puddle_scene(task, state)
    item = place(state, index, yaw=yaw)
    hx, hy, hz = item["half_size"]
    # Closest point from the disk center to the rotated rectangle is its corner,
    # at exactly radius + gap. A bounding sphere would incorrectly wet dry gaps.
    a, b = hx + (radius + gap_m) / 2**0.5, hy + (radius + gap_m) / 2**0.5
    item["position"] = [
        task.config.flow_origin_m[0] + cos(yaw) * a - sin(yaw) * b,
        task.config.flow_origin_m[1] + sin(yaw) * a + cos(yaw) * b,
        0.8 + hz,
    ]
    observe(task, state, 0.1, dt=0.1)
    assert (task.model.items[index]["wet"] > 0.0) is (gap_m < 0)


@pytest.mark.parametrize("index", [0, 1])
def test_tilted_dry_parcel_projection_over_water_is_not_immersion(episode, index):
    task, state = episode
    radius = puddle_scene(task, state)
    item = state["entities"][f"work{index}"]
    angle = pi / 6
    c, s = cos(angle), sin(angle)
    hx, _, hz = item["half_size"]
    item["rotation"] = ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))
    extent_x, extent_z = c * hx + s * hz, s * hx + c * hz
    item["position"] = [
        task.config.flow_origin_m[0] + radius + extent_x - 0.008,
        task.config.flow_origin_m[1],
        0.8 + extent_z,
    ]
    item["extents"] = [extent_x, item["half_size"][1], extent_z]
    # The near end projects 8 mm inside the water disk but is 43/47 mm above
    # the tabletop. The low far edge is outside; the parcel is held at 30 deg.
    assert 2 * hx * s > 0.04
    item.update(
        grasped=True,
        contact_force_n={"robot_n": 2.8},
        support_contact_n={},
        support_contact_force_w={},
    )
    observe(task, state, 0.1, dt=0.1)
    assert task.model.items[index]["wet"] == 0.0


@pytest.mark.parametrize("index", [0, 1])
def test_tilted_parcel_low_edge_in_water_is_wet(episode, index):
    task, state = episode
    radius = puddle_scene(task, state)
    item = state["entities"][f"work{index}"]
    angle = -pi / 6
    c, s = cos(angle), sin(angle)
    hx, hy, hz = item["half_size"]
    item["rotation"] = ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))
    low_toe_x = -c * hx - s * hz
    extent_z = abs(s) * hx + c * hz
    item["position"] = [
        task.config.flow_origin_m[0] + radius - low_toe_x - 0.004,
        task.config.flow_origin_m[1],
        0.8 + extent_z,
    ]
    item["extents"] = [c * hx + abs(s) * hz, hy, extent_z]
    # The actual lowest edge (not merely its whole projected box) enters the
    # puddle by four millimetres while the parcel is held at an angle.
    item.update(
        grasped=True,
        contact_force_n={"robot_n": 2.8},
        support_contact_n={},
        support_contact_force_w={},
    )
    observe(task, state, 0.1, dt=0.1)
    assert task.model.items[index]["wet"] > 0.0


@pytest.mark.parametrize("seed", [0, 387, 566, 999])
def test_layout_dry_clearance_bounds_every_allowed_pad_position(seed):
    from rbench.env.scene.scene_types import EntitySpec

    definition = OmegaConf.to_container(OmegaConf.load(task_config_path("D-LEAK-02")))
    entities = []
    for entity in definition["entities"]:
        name = entity["entity_id"]
        if name == "flow_display":
            continue
        parameters = deepcopy(entity.get("parameters", {}))
        if name.startswith("work"):
            # Independently checked against the authored USD collision bounds.
            parameters["half_size"] = PARCEL_HALF_SIZES[int(name[-1])]
        elif name == "valve":
            # The actual faucet's fixed mounting box; visual geometry omitted.
            parameters["fixed_parts"] = [
                dict(name="mount_block", position=[0, 0, -0.244], half_size=[0.053, 0.045, 0.014])
            ]
        entities.append(
            EntitySpec(name, entity["role"], "template/cube", tuple(entity["position"]), parameters)
        )
    definitions, record = FaucetLeakTask._sample_layout(
        entities, definition["parameters"]["leak_layout"], seed, 110, 1.0
    )
    by_id = {entity.entity_id: entity for entity in definitions}
    for index in (0, 1):
        pad = by_id[f"dest{index}"]
        sphere_radius = sum(v * v for v in PARCEL_HALF_SIZES[index]) ** 0.5
        # The successful center region is the whole pad (plus 1 mm contact
        # tolerance), rather than the former 35 mm disk around its center.
        half = [v + sphere_radius + 0.001 for v in pad.parameters["half_size"][:2]]
        delta = [abs(record["flow_origin_m"][j] - pad.position[j]) for j in (0, 1)]
        nearest = sum(max(0.0, delta[j] - half[j]) ** 2 for j in (0, 1)) ** 0.5
        expected = nearest - record["maximum_pool_radius_m"]
        assert record["delivered_parcel_clearance_m"][f"dest{index}"] == pytest.approx(expected)
        assert expected >= definition["parameters"]["leak_layout"]["dry_margin_m"]


def test_valve_reopens_on_post_physics_snapshot_before_success_dwell(episode):
    task, state = episode
    assert observe(task, state, 0.0).status == TaskStatus.RUNNING
    assert task.model.on is False
    # Runtime advances the model before the next physics snapshot is scored.
    # A passive handle may leave its seal during that physics step; there is
    # deliberately no model.advance here to erase the stale prior opening.
    state["sim_time_s"] = 0.61
    state["entities"]["valve"]["angle_rad"] = (
        task.config.valve_closed_rad + task.config.valve_seat_rad + 0.001
    )
    assert task.evaluate(state).status == TaskStatus.RUNNING
    assert task.since is None
    state["sim_time_s"] = 0.62
    state["entities"]["valve"]["angle_rad"] = task.config.valve_closed_rad
    assert task.evaluate(state).status == TaskStatus.RUNNING
    state["sim_time_s"] = 1.23
    assert task.evaluate(state).status == TaskStatus.SUCCESS
