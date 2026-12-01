"""Finite-width stream regression states, not native robot rollouts.

Expected geometry is derived independently from the rendered stream's 2 mm
square half-width and authored parcel OBBs. The center ray remains a real-input
contract: its first upstream hit stops the stream before a lower parcel.
"""

import sys
from math import cos, pi, sin
from types import ModuleType, SimpleNamespace

import pytest

from rbench.env.scene.scene_manager import SceneManager
from rbench.env.scene.scene_types import RaySpec, SceneBuilder
from rbench.task.base import TaskStatus
from tests.unit.test_leak_scoring_stress import episode as _base_episode

STREAM_HALF_WIDTH_M = 0.002


class BoxQuery:
    """Independent slab-intersection oracle standing in for native raycasts."""

    def __init__(self, state):
        self.state = state

    def raycast_closest(self, start, direction, distance):
        hits = []
        for name, item in self.state["entities"].items():
            if "half_size" not in item:
                continue
            rotation = item["rotation"]
            delta = [start[i] - item["position"][i] for i in range(3)]
            p = [sum(rotation[j][i] * delta[j] for j in range(3)) for i in range(3)]
            d = [sum(rotation[j][i] * direction[j] for j in range(3)) for i in range(3)]
            lo, hi = 0.0, distance
            for axis, half in enumerate(item["half_size"]):
                if abs(d[axis]) < 1e-12:
                    if abs(p[axis]) > half:
                        lo, hi = 1.0, 0.0
                        break
                else:
                    a, b = sorted(((-half - p[axis]) / d[axis], (half - p[axis]) / d[axis]))
                    lo, hi = max(lo, a), min(hi, b)
            if lo <= hi:
                hits.append(
                    dict(
                        hit=True,
                        distance=lo,
                        collision=f"/World/Objects/{name}/body",
                        position=[start[i] + lo * direction[i] for i in range(3)],
                    )
                )
        return min(hits, key=lambda hit: hit["distance"]) if hits else {"hit": False}


@pytest.fixture
def episode(monkeypatch):
    task, state = _base_episode.__wrapped__()
    query = BoxQuery(state)
    module = ModuleType("omni.physx")
    module.get_physx_scene_query_interface = lambda: query
    monkeypatch.setitem(sys.modules, "omni.physx", module)
    original_sample = task.sample

    def sample(current, **kwargs):
        manager = object.__new__(SceneManager)
        manager.rays = [
            RaySpec(
                "supply",
                task.config.flow_origin_m,
                footprint_half_size_m=(STREAM_HALF_WIDTH_M,) * 2,
                footprint_targets=("work0", "work1"),
            )
        ]
        manager.loader = SimpleNamespace(namespace=None)
        manager.objects = {
            name: SimpleNamespace(prim_path=f"/World/Objects/{name}")
            for name in current["entities"]
        }
        current["rays"] = manager.get_ray_results(current["entities"])
        return original_sample(current, **kwargs)

    task.sample = sample
    return task, state


def blocker(state, center, half):
    state["entities"]["upstream_blocker"] = dict(
        position=center,
        half_size=half,
        rotation=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    )


def edge_parcel(task, state, index, gap, *, yaw=0.0, height=1.0):
    """Put a large parcel face gap metres from the stream's center axis."""
    item = state["entities"][f"work{index}"]
    origin = task.config.flow_origin_m
    c, s = cos(yaw), sin(yaw)
    hx, hy, hz = item["half_size"]
    item.update(
        position=[origin[0] + c * (hx + gap), origin[1] + s * (hx + gap), height],
        rotation=((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)),
        extents=[abs(c) * hx + abs(s) * hy, abs(s) * hx + abs(c) * hy, hz],
        support_contact_n={},
        support_contact_force_w={},
    )
    task.model.pool = 0.0
    task.model.flow = 2.0
    task.model.on = False
    state["rays"]["supply"].update(
        position=[origin[0], origin[1], 0.8], entity_id="catchsite", part_id="surface"
    )
    return item


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("gap", [0.0001, 0.001, 0.001999])
def test_parcel_edge_inside_visible_stream_fails_immediately(episode, index, gap):
    task, state = episode
    edge_parcel(task, state, index, gap)
    sample = task.sample(state)
    assert sample["ray"]["entity_id"] != f"work{index}"
    assert sample["items"][index]["stream_hit"] is True
    result = task.evaluate(state)
    assert result.status == TaskStatus.FAILURE
    assert result.reason == "quality_failure"
    assert task.model.items[index]["wet_contact"] is True
    assert task.model.items[index]["wet_source"] == "stream"
    assert task.model.items[1 - index]["wet_contact"] is False


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("gap", [0.002001, 0.003, 0.01])
def test_parcel_outside_stream_width_remains_dry(episode, index, gap):
    task, state = episode
    edge_parcel(task, state, index, gap)
    assert task.sample(state)["items"][index]["stream_hit"] is False
    assert task.evaluate(state).status != TaskStatus.FAILURE
    assert task.model.items[index]["wet_contact"] is False


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("yaw", [pi / 6, pi / 4, -pi / 3, 2 * pi / 3])
@pytest.mark.parametrize("inside", [False, True])
def test_rotated_face_uses_actual_square_water_cross_section(episode, index, yaw, inside):
    task, state = episode
    # Support function of the square along this face's unit normal.
    radius = STREAM_HALF_WIDTH_M * (abs(cos(yaw)) + abs(sin(yaw)))
    gap = radius + (-0.0001 if inside else 0.0001)
    edge_parcel(task, state, index, gap, yaw=yaw)
    assert task.sample(state)["items"][index]["stream_hit"] is inside
    assert (task.evaluate(state).status == TaskStatus.FAILURE) is inside


@pytest.mark.parametrize("index", [0, 1])
def test_rotated_box_aabb_overlap_is_not_actual_stream_contact(episode, index):
    task, state = episode
    item = edge_parcel(task, state, index, 0.001, yaw=pi / 4)
    origin = task.config.flow_origin_m
    hx, hy, _ = item["half_size"]
    extent_x = (hx + hy) / 2**0.5
    item["position"][:2] = [origin[0] + extent_x + 0.0005, origin[1]]
    # Its AABB overlaps the stream by 1.5 mm, but its local Y face separates them.
    center_local_y = abs((item["position"][0] - origin[0]) * sin(pi / 4))
    assert center_local_y - hy > STREAM_HALF_WIDTH_M * 2**0.5
    assert task.sample(state)["items"][index]["stream_hit"] is False
    assert task.evaluate(state).status != TaskStatus.FAILURE


@pytest.mark.parametrize("index", [0, 1])
def test_stream_geometry_without_actual_water_does_not_wet(episode, index):
    task, state = episode
    edge_parcel(task, state, index, 0.001)
    task.model.flow = 0.0
    assert task.evaluate(state).status != TaskStatus.FAILURE
    assert task.model.items[index]["wet_contact"] is False


@pytest.mark.parametrize("index", [0, 1])
def test_upstream_ray_blocker_stops_water_before_lower_edge_parcel(episode, index):
    task, state = episode
    item = edge_parcel(task, state, index, 0.001)
    blocker_height = item["position"][2] + item["half_size"][2] + 0.02
    blocker(state, [*task.config.flow_origin_m[:2], blocker_height], [0.01, 0.01, 0.005])
    assert task.sample(state)["items"][index]["stream_hit"] is False
    assert task.evaluate(state).status != TaskStatus.FAILURE


@pytest.mark.parametrize("index", [0, 1])
def test_parcel_above_the_water_source_remains_dry(episode, index):
    task, state = episode
    edge_parcel(task, state, index, 0.001, height=task.config.flow_origin_m[2] + 0.1)
    assert task.sample(state)["items"][index]["stream_hit"] is False
    assert task.evaluate(state).status != TaskStatus.FAILURE


@pytest.mark.parametrize("index", [0, 1])
def test_brief_edge_wetting_remains_failure_after_water_stops(episode, index):
    task, state = episode
    edge_parcel(task, state, index, 0.001)
    assert task.evaluate(state).status == TaskStatus.FAILURE
    task.model.flow = 0.0
    state["entities"][f"work{index}"]["position"][0] += 0.2
    state["sim_time_s"] += 0.005
    assert task.evaluate(state).status == TaskStatus.FAILURE
    assert task.model.items[index]["wet_source"] == "stream"


@pytest.mark.parametrize("index", [0, 1])
def test_blocked_center_does_not_hide_unblocked_stream_edge(episode, index):
    task, state = episode
    edge_parcel(task, state, index, 0.001)
    blocker(state, [*task.config.flow_origin_m[:2], 1.08], [0.0003, 0.01, 0.005])
    sample = task.sample(state)
    assert sample["ray"]["entity_id"] == "upstream_blocker"
    assert sample["items"][index]["stream_hit"] is True
    assert task.evaluate(state).status == TaskStatus.FAILURE


@pytest.mark.parametrize("index", [0, 1])
def test_side_blocker_stops_edge_water_even_when_center_is_clear(episode, index):
    task, state = episode
    edge_parcel(task, state, index, 0.001)
    origin = task.config.flow_origin_m
    blocker(state, [origin[0] + 0.0015, origin[1], 1.08], [0.00051, 0.01, 0.005])
    sample = task.sample(state)
    assert sample["ray"]["entity_id"] == "catchsite"
    assert sample["items"][index]["stream_hit"] is False
    assert task.evaluate(state).status != TaskStatus.FAILURE


def test_faucet_ray_width_comes_from_the_selected_visual_asset():
    from rbench.runner import resolve_episode
    from rbench.task.registry import create_task

    config = resolve_episode("D-LEAK-02", expert=False, hdf5=False)
    task = create_task(config.task_id, config.runtime_task)
    builder = SceneBuilder()
    task.build_scene(builder)
    (ray,) = builder.rays
    display = next(e for e in task.definitions if e.entity_id == "flow_display")
    stream = next(p for p in display.parameters["parts"] if p["name"] == "stream")
    assert ray.footprint_half_size_m == tuple(stream["half_size"][:2])
    assert ray.footprint_half_size_m == (STREAM_HALF_WIDTH_M,) * 2
    assert ray.footprint_targets == ("work0", "work1")


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("pitch", [pi / 6, -pi / 4])
@pytest.mark.parametrize("gap,wet", [(0.001, True), (0.003, False)])
def test_tilted_parcel_uses_its_projected_real_box(episode, index, pitch, gap, wet):
    task, state = episode
    item = edge_parcel(task, state, index, gap)
    c, s = cos(pitch), sin(pitch)
    hx, hy, hz = item["half_size"]
    extent_x = abs(c) * hx + abs(s) * hz
    item["position"][0] = task.config.flow_origin_m[0] + extent_x + gap
    item["rotation"] = ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))
    item["extents"] = [extent_x, hy, abs(s) * hx + abs(c) * hz]
    assert task.sample(state)["items"][index]["stream_hit"] is wet
    assert (task.evaluate(state).status == TaskStatus.FAILURE) is wet


def test_upper_parcel_shields_lower_parcel_at_same_stream_edge(episode):
    task, state = episode
    edge_parcel(task, state, 0, 0.001, height=1.08)
    edge_parcel(task, state, 1, 0.001, height=0.95)
    sample = task.sample(state)
    assert sample["items"][0]["stream_hit"] is True
    assert sample["items"][1]["stream_hit"] is False
    assert task.evaluate(state).status == TaskStatus.FAILURE
    assert task.model.items[0]["wet_contact"] is True
    assert task.model.items[1]["wet_contact"] is False


@pytest.mark.parametrize(
    "half,targets,direction",
    [
        ((0.002, 0.0), ("work0",), (0, 0, -1)),
        ((0.002, 0.002), (), (0, 0, -1)),
        ((float("nan"), 0.002), ("work0",), (0, 0, -1)),
        ((0.002, 0.002), ("work0", "work0"), (0, 0, -1)),
        ((0.002, 0.002), ("work0",), (1, 0, 0)),
    ],
)
def test_invalid_footprint_declarations_are_rejected(half, targets, direction):
    with pytest.raises(ValueError, match="ray footprint"):
        RaySpec(
            "supply",
            (0, 0, 1),
            direction=direction,
            footprint_half_size_m=half,
            footprint_targets=targets,
        )


@pytest.mark.parametrize(
    "half,distance,rotation",
    [
        ((0.0, 0.002), 2.0, ((1, 0, 0), (0, 1, 0), (0, 0, 1))),
        ((0.002, 0.002), 0.0, ((1, 0, 0), (0, 1, 0), (0, 0, 1))),
        ((0.002, 0.002), float("inf"), ((1, 0, 0), (0, 1, 0), (0, 0, 1))),
        ((0.002, 0.002), 2.0, ((1, 0), (0, 1), (0, 0))),
    ],
)
def test_witness_geometry_rejects_invalid_query_even_without_rayspec(half, distance, rotation):
    from rbench.env.scene.ray_footprint import witness_origins

    target = dict(position=(0, 0, 0.5), half_size=(0.04, 0.03, 0.02), rotation=rotation)
    with pytest.raises(ValueError, match="ray footprint"):
        witness_origins((0, 0, 1), half, distance, target)


def test_footprint_targets_must_be_declared_scene_entities():
    from rbench.env.scene.scene_types import SceneSpec

    ray = RaySpec(
        "supply",
        (0, 0, 1),
        footprint_half_size_m=(0.002, 0.002),
        footprint_targets=("missing_parcel",),
    )
    with pytest.raises(ValueError, match="declared entities"):
        SceneSpec(entities=(), sampled={}, rays=(ray,))
