import copy
import json
from collections import deque
from dataclasses import replace
from functools import lru_cache
from math import acos, atan2, cos, dist, pi, sin, sqrt
from pathlib import Path
from typing import ClassVar

from rbench.env.scene.assets import asset_root
from rbench.env.scene.scene_types import DeviceCommand, configured_entities
from rbench.motion.types import Pose
from rbench.task.base import TaskResult, TaskStatus
from rbench.task.language import instruction_template
from rbench.task.registry import public_task_id as public_task_id
from rbench.task.shared.assembly import AssemblyTask, touching, touching_any
from rbench.task.shared.clutter import sample_clutter as sample_clutter
from rbench.task.shared.composition import grasped_with_contact
from rbench.task.shared.predicates import hand_release_ready
from rbench.task.shared.progress_score import weighted_score

__all__ = [
    "MUGS",
    "RACKS",
    "SourceMugHookTask",
    "TRAYS",
    "Task",
    "YAW",
    "boundary_distance",
    "bundle",
    "geometry",
    "hanging_evidence",
    "in_polygon",
    "initialize_carrier",
    "inverse_rotate",
    "point_pose",
    "rack_geometry",
    "rotate",
    "source_target",
    "target_pose",
    "threaded_geometry",
    "upper_edge",
]

# Source-derived mug/rack geometry and released-hanging predicates for W-U07.


MUGS = {"M01": "mug_00004", "M02": "mug_00002", "M04": "mug_00010"}
RACKS = {
    "H01": "cup_holder_00000",
    "H02": "cup_holder_00001",
    "H03": "generated_h03",
    "H04": "generated_h04",
}
TRAYS = {"T01", "T02", "T03", "U01", "U02", "U03"}
YAW = -pi / 2


def bundle(code):
    if code in {"H03", "H04"}:
        return (
            asset_root()
            / "models/mechanisms/source_rack_carrier/variants"
            / ("u01_" + code.lower())
            / ("v4" if code == "H04" else "v2")
        )
    if code in TRAYS:
        return (
            asset_root()
            / "models/mechanisms/source_rack_carrier/variants"
            / (code.lower() + "_h02")
            / ("v4" if code.startswith("U") else "v2")
        )
    if code in MUGS:
        family, model = "containers/robodojo_hook_mug", MUGS[code]
    elif code in RACKS:
        family, model = "mechanisms/robodojo_cup_rack", RACKS[code]
    else:
        raise ValueError(f"Unselected {public_task_id('W-U07')} asset: {code}")
    return asset_root() / "models" / family / "variants" / model / ("v4" if code == "H02" else "v2")


@lru_cache(maxsize=32)
def geometry(code):
    return json.loads((bundle(code) / "metadata.json").read_text())


@lru_cache(maxsize=16)
def native_geometry(rack, tray):
    rack_metadata = json.loads(rack.with_name("metadata.json").read_text())
    tray_metadata = json.loads(tray.with_name("metadata.json").read_text())
    return {**rack_metadata, "tray_colliders": tray_metadata["tray_colliders"]}


def rotate(rotation, vector):
    return [sum(rotation[i][j] * vector[j] for j in range(3)) for i in range(3)]


def inverse_rotate(rotation, vector):
    return [sum(rotation[j][i] * vector[j] for j in range(3)) for i in range(3)]


def in_polygon(point, outline):
    x, z = point
    inside = False
    previous = outline[-1]
    for current in outline:
        ax, az = previous
        bx, bz = current
        if (az > z) != (bz > z) and x < (bx - ax) * (z - az) / (bz - az) + ax:
            inside = not inside
        previous = current
    return inside


def boundary_distance(point, outline):
    best = float("inf")
    previous = outline[-1]
    for current in outline:
        dx, dz = current[0] - previous[0], current[1] - previous[1]
        length2 = dx * dx + dz * dz
        t = (
            max(
                0, min(1, ((point[0] - previous[0]) * dx + (point[1] - previous[1]) * dz) / length2)
            )
            if length2
            else 0
        )
        best = min(
            best,
            sqrt((point[0] - previous[0] - t * dx) ** 2 + (point[1] - previous[1] - t * dz) ** 2),
        )
        previous = current
    return best


def _peg_in_handle_frame(cup, carrier, peg):
    world_start_offset = rotate(carrier["rotation"], peg["start_m"])
    world_axis = rotate(carrier["rotation"], peg["axis"])
    delta = [carrier["position"][i] + world_start_offset[i] - cup["position"][i] for i in range(3)]
    return inverse_rotate(cup["rotation"], delta), inverse_rotate(cup["rotation"], world_axis)


def threaded_geometry(cup, carrier, mug_info, rack_info):
    """Intersect the selected source peg with the actual handle opening plane."""
    peg = rack_info["target_peg"]
    start, axis = _peg_in_handle_frame(cup, carrier, peg)
    if abs(axis[1]) < 0.4:
        return {"threaded": False, "reason": "peg_parallel_to_opening"}
    t = -start[1] / axis[1]
    if not (0.001 < t < peg["length_m"] - 0.001):
        return {
            "threaded": False,
            "peg_parameter_m": t,
            "source_radius_m": peg["radius_m"],
            "reason": "peg_out_of_range",
        }
    intersection = [start[i] + t * axis[i] for i in range(3)]
    outline = mug_info["handle_hole_outline_xz_m"]
    inside = in_polygon([intersection[0], intersection[2]], outline)
    distance = boundary_distance([intersection[0], intersection[2]], outline)
    # Boundary tolerance is only for the source-vs-cooked surface gap; contact
    # with a named source-derived handle hull is independently mandatory.
    minimum = max(0.0005, peg["radius_m"] - 0.001)
    return {
        "threaded": bool(inside and distance >= minimum),
        "peg_parameter_m": t,
        "opening_intersection_m": intersection,
        "opening_boundary_distance_m": distance,
        "source_radius_m": peg["radius_m"],
    }


def _peg_overlaps_handle_opening(cup, carrier, mug_info, rack_info):
    """Retain earned credit while the peg still occupies the handle opening."""
    peg = rack_info["target_peg"]
    start, axis = _peg_in_handle_frame(cup, carrier, peg)
    radius = peg["radius_m"]
    half_depth = mug_info["handle_half_thickness_m"] + radius * sqrt(max(0.0, 1 - axis[1] ** 2))
    low, high = 0.0, peg["length_m"]
    if abs(axis[1]) > 1e-9:
        entry, leave = sorted(
            ((-half_depth - start[1]) / axis[1], (half_depth - start[1]) / axis[1])
        )
        low, high = max(low, entry), min(high, leave)
    elif abs(start[1]) > half_depth:
        return False
    if low > high:
        return False

    # Within the handle thickness, test the shaft nearest the opening's center.
    center = mug_info["handle_hole_center_m"]
    axis_xz_sq = axis[0] ** 2 + axis[2] ** 2
    t = low
    if axis_xz_sq > 1e-9:
        projected = sum((center[i] - start[i]) * axis[i] for i in (0, 2)) / axis_xz_sq
        t = min(high, max(low, projected))
    point = (start[0] + t * axis[0], start[2] + t * axis[2])
    outline = mug_info["handle_hole_outline_xz_m"]
    return in_polygon(point, outline) or boundary_distance(point, outline) <= radius


def _handle_touches_peg(state, paths, mug_info, rack_info):
    peg = paths["carrier0"] + "/" + rack_info["target_peg"]["collider"]
    return touching_any(
        state, (paths["part0"] + "/" + name for name in mug_info["handle_colliders"]), peg
    )


def _cup_touches_tray(state, paths, rack_info):
    tray_path = paths.get("tray0", paths["carrier0"])
    return touching_any(
        state,
        (tray_path + "/" + name for name in rack_info.get("tray_colliders", ["body_floor"])),
        paths["part0"],
    )


def _cup_clear_of_robot(state, paths):
    return not touching(state, paths["part0"], state["assembly"]["robot_path"])


def _assembly_clear_of_robot(state, paths):
    return not touching_any(
        state,
        (paths[key] for key in ("part0", "carrier0", "tray0") if key in paths),
        state["assembly"]["robot_path"],
    )


def _relative_speed(cup, carrier):
    return sqrt(sum((cup["link_velocity"][i] - carrier["velocity"][i]) ** 2 for i in range(3)))


def _released_hanging_stable(state, cup, carrier, mug_info, rack_info):
    paths = state["assembly"]["paths"]
    return bool(
        _assembly_clear_of_robot(state, paths)
        and _handle_touches_peg(state, paths, mug_info, rack_info)
        and not _cup_touches_tray(state, paths, rack_info)
        and _relative_speed(cup, carrier) < 0.05
        and threaded_geometry(cup, carrier, mug_info, rack_info)["threaded"]
    )


def hanging_evidence(state, mug_info, rack_info, *, require_open_gripper=True):
    cup, carrier = (state["entities"][key] for key in ("part0", "carrier0"))
    paths = state["assembly"]["paths"]
    contact = _handle_touches_peg(state, paths, mug_info, rack_info)
    data = threaded_geometry(cup, carrier, mug_info, rack_info)
    data.update(
        handle_contact=contact,
        floor_contact=_cup_touches_tray(state, paths, rack_info),
        robot_clear=_cup_clear_of_robot(state, paths),
        relative_speed_m_s=_relative_speed(cup, carrier),
    )
    data["supported"] = data["threaded"] and contact and not data["floor_contact"]
    data["released_stable"] = bool(
        data["supported"] and data["robot_clear"] and data["relative_speed_m_s"] < 0.05
    )
    if require_open_gripper:
        data["open_gripper"] = hand_release_ready(state["robot"])
        data["released_stable"] = data["released_stable"] and data["open_gripper"]
    return data


def upper_edge(outline, x):
    crossings = []
    for a, b in zip(outline, outline[1:] + outline[:1]):
        if min(a[0], b[0]) <= x <= max(a[0], b[0]) and abs(b[0] - a[0]) > 1e-10:
            crossings.append(a[1] + (x - a[0]) * (b[1] - a[1]) / (b[0] - a[0]))
    if not crossings:
        raise ValueError("Handle opening has no vertical section at its target centre")
    return max(crossings)


def target_pose(mug_info, rack_info, phase, yaw=YAW, orientation_wxyz=None, offset_m=(0, 0, 0)):
    peg = rack_info["target_peg"]
    center = list(mug_info["handle_hole_center_m"])
    advance = 0.055 if phase == "approach" else -0.014
    peg_point = [peg["tip_m"][i] + advance * peg["axis"][i] for i in range(3)]
    if phase == "seat" and orientation_wxyz is None:
        center[2] = (
            upper_edge(mug_info["handle_hole_outline_xz_m"], center[0])
            - peg["radius_m"] / max(abs(peg["axis"][0]), 0.4)
            + 0.0005
        )
    if orientation_wxyz is None:
        rotated = [
            cos(yaw) * center[0] - sin(yaw) * center[1],
            sin(yaw) * center[0] + cos(yaw) * center[1],
            center[2],
        ]
    else:
        rotated = Pose((0, 0, 0), tuple(orientation_wxyz)).apply(center)
    root = [peg_point[i] - rotated[i] + offset_m[i] for i in range(3)]
    if phase == "seat" and orientation_wxyz is not None:
        # Follow a vertical lowering ray through the source aperture. The target
        # lies beyond first mesh contact; the seat skill stops on actual support.
        transform = Pose((0, 0, 0), tuple(orientation_wxyz))
        columns = [transform.apply(tuple(int(i == j) for i in range(3))) for j in range(3)]
        rotation = [[columns[j][i] for j in range(3)] for i in range(3)]
        carrier = {"position": [0, 0, 0], "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}
        for index in range(1, 161):
            drop = index * 0.0005
            cup = {"position": [root[0], root[1], root[2] - drop], "rotation": rotation}
            if not threaded_geometry(cup, carrier, mug_info, rack_info)["threaded"]:
                root[2] -= drop + 0.001
                break
        else:
            raise ValueError("No source-aperture upper boundary along seating ray")
    return root


@lru_cache(maxsize=64)
def source_target(mug_code, rack_code, phase, yaw, orientation_wxyz, offset_m):
    return tuple(
        target_pose(geometry(mug_code), geometry(rack_code), phase, yaw, orientation_wxyz, offset_m)
    )


def hook_supported(state):
    a = state["assembly"]
    cup, slot = (state["entities"][key] for key in ("part0", "carrier0"))
    hook = [slot["position"][0] + 0.043, slot["position"][1], slot["position"][2] + 0.115]
    local = [
        sum(cup["rotation"][k][axis] * (hook[k] - cup["position"][k]) for k in range(3))
        for axis in range(3)
    ]
    contacts = any(
        touching(
            state,
            a["paths"]["part0"] + f"/body_handle{i}",
            a["paths"]["carrier0"] + f"/slot_hook_{j}",
        )
        for i in range(3)
        for j in range(3)
    )
    return (
        contacts and 0.033 < local[0] < 0.057 and abs(local[1]) < 0.025 and 0.009 < local[2] < 0.052
    )


def operation_seated(state):
    a = state["assembly"]
    item, slot = (state["entities"][key] for key in ("part0", "carrier0"))
    delta = [item["position"][i] - slot["position"][i] for i in range(3)]
    support = touching(state, a["paths"]["part0"], a["paths"]["carrier0"] + "/body_floor")
    low, high = (0.01, 0.03)
    support = hook_supported(state)
    low, high = (0.035, 0.1)
    if sum((abs(x) for x in state["robot"]["joint_pos"][-2:])) <= 0.06:
        return False
    speed = sqrt(sum(((item["link_velocity"][i] - slot["velocity"][i]) ** 2 for i in range(3))))
    return (
        abs(delta[0]) < 0.045
        and abs(delta[1]) < 0.038
        and (low < delta[2] < high)
        and support
        and (not touching(state, a["paths"]["part0"], a["robot_path"]))
        and (speed < 0.05)
    )


class OperationTask(AssemblyTask):
    def expert_target(self, name, state, context, step):
        if name == "release_retreat":
            anchor = context["release_anchor"]
            return [anchor[0] - 0.08, anchor[1] + 0.04, 1.1]
        if name == "hook_alignment":
            from math import cos, sin

            yaw = step.get("yaw_rad", 0)
            center = list(state["entities"][step["target_id"]]["position"])
            center[0] += 0.043 * (1 - cos(yaw))
            center[1] -= 0.043 * sin(yaw)
            center = [center[i] + step["offset_m"][i] for i in range(3)]
            return center
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        if name == "hook_supported":
            item = state["entities"]["part0"]
            yaw = condition.get("yaw_rad", -0.2617993877991494)
            center = self.expert_target(
                "hook_alignment",
                state,
                context,
                dict(target_id="carrier0", yaw_rad=yaw, offset_m=[0, 0, 0.075]),
            )
            rotation = item["rotation"]
            trace = (
                cos(yaw) * (rotation[0][0] + rotation[1][1])
                + sin(yaw) * (rotation[1][0] - rotation[0][1])
                + rotation[2][2]
            )
            angle = acos(max(-1, min(1, (trace - 1) / 2)))
            return (
                hook_supported(state)
                and angle < 0.09
                and (dist(item["position"], center) < condition.get("tolerance_m", 0.007))
            )
        if name == "hook_released":
            item = state["entities"]["part0"]
            slot = state["entities"]["carrier0"]
            velocity = item.get("link_velocity", item["velocity"])
            released = _cup_clear_of_robot(state, state["assembly"]["paths"])
            if released:
                context.setdefault("release_anchor", tuple(state["robot"]["finger_mid_position"]))
            return (
                released
                and sum(((velocity[i] - slot["velocity"][i]) ** 2 for i in range(3))) < 0.05**2
            )
        return super().expert_condition(name, state, context, condition)

    config_fields = frozenset(
        (
            "assembly_kind",
            "carrier_speed_m_s",
            "departure_y_m",
            "entities",
            "pickup_jitter_m",
            "required_dwell_s",
            "start_after_s",
            "timeout_s",
        )
    )
    kind_choices: ClassVar[set[str]] = {"hook"}

    def _clear_operation(self):
        self.lid_latched = False
        self.imprint = False
        self.last_ink = None
        self.devices = {}

    def sample_episode(self, seed):
        self.begin_episode(seed)
        self._set_entities(
            configured_entities(self.task_id, self.config.entities),
            [
                dict(
                    entity_id="carrier0",
                    floor_part="body_floor",
                    yaw_rad=0,
                    moving=True,
                    source=False,
                )
            ],
            [(0, 0)],
            ["mug"],
            seed,
        )
        self._clear_operation()

    def reset(self, context, rng):
        super().reset(context, rng)
        self._clear_operation()

    def update(self, state, dt):
        commands = list(super().update(state, dt))
        return tuple(commands)

    def evaluate(self, state):
        if self.outcome:
            return self.outcome
        now = state["sim_time_s"]
        slot = state["entities"]["carrier0"]
        key = "part_0_slot_0"
        good = operation_seated(state)
        self.current[key] = good
        if good:
            self.since.setdefault(key, now)
        else:
            self.since.pop(key, None)
        stable = good and now - self.since[key] >= self.config.required_dwell_s
        if stable:
            self.completed.setdefault(key, now)
        if slot["position"][1] > 0.65 and key not in self.accepted:
            if not stable:
                self.outcome = TaskResult(TaskStatus.FAILURE, "missed_window")
            else:
                self.accepted[key] = now
        if stable:
            self.since.setdefault("released_hook", now)
            if now - self.since["released_hook"] >= 2:
                self.outcome = TaskResult(TaskStatus.SUCCESS, "hook_complete")
        else:
            self.since.pop("released_hook", None)
        return self.outcome or TaskResult(TaskStatus.RUNNING)

    def state_fields(self):
        return {
            **super().state_fields(),
            "operation": dict(kind="hook", imprint=self.imprint, **self.devices),
        }

    def video_labels(self, state):
        kind = "hook"
        info = "杯柄穿钩、机械臂离开杯子及架盘、连续挂稳2.5秒"
        return (f"{self.task_id} | t={state['sim_time_s']:.2f}s | {kind}", info)


class SourceMugHookTask(OperationTask):
    expert_failure_is_task_failure = False
    subtask_weights = {"cup_picked_up": 15, "cup_hanging": 55, "completion": 30}
    pickup_rise_m = 0.020
    transport_window_s = 0.25
    transport_max_slide_m_s = 0.005
    transport_min_belt_speed_fraction = 0.5
    transport_max_tilt_deg = 5.0
    transport_min_support_n = 0.10

    def _clear_operation(self):
        super()._clear_operation()
        self.pickup_baseline_z = None
        self._transport_samples = deque()
        self.rack_transport = None

    def reset(self, context, rng):
        super().reset(context, rng)
        if self.config.get("tray_variant"):
            rack = next(e for e in self.definitions if e.entity_id == "carrier0")
            context.set_initial_pose(
                "carrier0", rack.position, rack.parameters["initial_orientation_wxyz"]
            )

    config_fields = OperationTask.config_fields | {
        "mug_variant",
        "rack_variant",
        "tray_variant",
        "rack_randomization",
        "pickup_region_xy_m",
    }

    def validate_config(self):
        super().validate_config()
        if self.config.mug_variant not in MUGS or self.config.rack_variant not in RACKS:
            raise ValueError(
                f"{public_task_id('W-U07')} requires one of the three retained mugs and a reviewed rack"
            )
        if self.config.get("tray_variant") not in TRAYS | {None}:
            raise ValueError(
                f"{public_task_id('W-U07')} requires one of the three reviewed source trays"
            )
        if len(self.config.pickup_jitter_m) != 2 or any(
            not 0 <= v <= 0.02 for v in self.config.pickup_jitter_m
        ):
            raise ValueError(
                f"{public_task_id('W-U07')} pickup jitter must be two extents in [0,.02] metres"
            )

        region = self.config.get("pickup_region_xy_m")
        if region is not None:
            from math import isfinite

            if (
                len(region) != 4
                or any(type(v) not in (int, float) or not isfinite(v) for v in region)
                or not -0.30 <= region[0] < region[1] <= -0.08
                or not -0.35 <= region[2] < region[3] <= 0.35
            ):
                raise ValueError("Cup initialization must fit the reviewed clear desktop region")
            if any(self.config.pickup_jitter_m):
                raise ValueError("Use either a pickup region or pickup jitter, not both")
            info = geometry(self.config.mug_variant)
            if (
                region[0] + info["bounds_min_m"][0] < -0.385
                or region[1] + info["bounds_max_m"][0] > -0.005
            ):
                raise ValueError("Cup source mesh intersects the table edge or conveyor clearance")

        randomization = self.config.get("rack_randomization")
        if randomization is not None:
            if self.config.get("tray_variant") not in {"U01", "U02", "U03"}:
                raise ValueError("Rack randomization requires the reviewed uniform shallow tray")
            if set(randomization) != {"offset_xy_m", "yaw_extent_rad"}:
                raise ValueError("Invalid rack randomization fields")
            extents = randomization["offset_xy_m"]
            values = [*extents, randomization["yaw_extent_rad"]]
            from math import isfinite

            if (
                len(extents) != 2
                or any(type(v) not in (int, float) or not isfinite(v) or v < 0 for v in values)
                or extents[0] > 0.04
                or extents[1] > 0.07
                or randomization["yaw_extent_rad"] > pi / 15
            ):
                raise ValueError(
                    "Rack offset exceeds source-tray support limits (40/70 mm, 12 degrees)"
                )

    def sample_episode(self, seed):
        super().sample_episode(seed)
        rng = self.rng
        cup = next(e for e in self.definitions if e.entity_id == "part0")
        region = self.config.get("pickup_region_xy_m")
        if region is not None:
            initial = [
                rng.uniform(region[0], region[1]),
                rng.uniform(region[2], region[3]),
                cup.position[2],
            ]
            jitter = [initial[i] - cup.position[i] for i in range(2)]
        else:
            jitter = [rng.uniform(-extent, extent) for extent in self.config.pickup_jitter_m]
            initial = [cup.position[0] + jitter[0], cup.position[1] + jitter[1], cup.position[2]]
        self.cup_initial_position = initial
        self.definitions = tuple(
            replace(e, position=tuple(initial)) if e.entity_id == "part0" else e
            for e in self.definitions
        )
        rack_randomization = self.config.get("rack_randomization")
        rng = self.rng
        self.rack_initial_xy = (
            [rng.uniform(-extent, extent) for extent in rack_randomization["offset_xy_m"]]
            if rack_randomization
            else [0.0, 0.0]
        )
        self.rack_initial_yaw = (
            rng.uniform(-rack_randomization["yaw_extent_rad"], rack_randomization["yaw_extent_rad"])
            if rack_randomization
            else 0.0
        )
        if self.config.get("tray_variant"):
            self._place_rack()
        self.sampled.update(
            mug_variant=self.config.mug_variant,
            rack_variant=self.config.rack_variant,
            pickup_jitter_xy_m=jitter,
            cup_initial_position_m=self.cup_initial_position,
            pickup_region_xy_m=list(region) if region is not None else None,
            rack_initial_xy_m=self.rack_initial_xy,
            rack_initial_yaw_rad=self.rack_initial_yaw,
            tray_variant=self.config.get("tray_variant"),
        )

    def _place_rack(self):
        dx, dy = self.rack_initial_xy
        half_yaw = self.rack_initial_yaw / 2
        entities = []
        for entity in self.definitions:
            if entity.entity_id == "carrier0":
                x, y, z = entity.position
                entity = replace(
                    entity,
                    position=(x + dx, y + dy, z),
                    parameters={
                        **entity.parameters,
                        "initial_orientation_wxyz": [cos(half_yaw), 0.0, 0.0, sin(half_yaw)],
                    },
                )
            elif entity.role == "conveyor":
                entity = replace(entity, parameters={**entity.parameters, "speed_m_s": 0.0})
            entities.append(entity)
        self.definitions = tuple(entities)
        bodies = {e.entity_id: e for e in entities}
        self._carrier_assets = {}
        for name, variant, part in (
            ("carrier0", self.config.rack_variant, "rack"),
            ("tray0", self.config.tray_variant, "tray"),
        ):
            body = bodies[name]
            if body.asset_id != f"source_rack_carrier_{variant.lower()}_{part}":
                raise ValueError(f"Selected W-U07 {part} package does not match {variant}")
            self._carrier_assets[name] = Path(body.parameters["usd_path"]).resolve()

    def update(self, state, dt):
        # The first device update sees the settled snapshot before physics advances.
        if self.pickup_baseline_z is None:
            self.pickup_baseline_z = state["entities"]["part0"]["position"][2]
        if not self.config.get("tray_variant"):
            return super().update(state, dt)
        speed = (
            self.config.carrier_speed_m_s
            if state["sim_time_s"] >= self.config.start_after_s
            else 0.0
        )
        if speed == self.last_speed:
            return ()
        self.last_speed = speed
        return (DeviceCommand("conveyor", speed),)

    def scene_spec(self):
        spec = super().scene_spec()
        expected = {
            "part0": (bundle(self.config.mug_variant) / "asset.usd").resolve(),
        }
        if self.config.get("tray_variant"):
            expected.update(self._carrier_assets)
        else:
            expected["carrier0"] = (bundle(self.carrier_code) / "asset.usd").resolve()
        for entity in spec.entities:
            if entity.entity_id in expected:
                if (
                    Path(entity.parameters.get("usd_path", "")).resolve()
                    != expected[entity.entity_id]
                ):
                    raise ValueError(
                        f"Selected source geometry and {public_task_id('W-U07')} functional frames disagree"
                    )
        return spec

    @property
    def carrier_code(self):
        if self.config.rack_variant in {"H03", "H04"}:
            if self.config.get("tray_variant") != "U01":
                raise ValueError("Generated rack variants require the reviewed U01 carrier")
            return self.config.rack_variant
        return self.config.get("tray_variant") or self.config.rack_variant

    @property
    def mug_info(self):
        return geometry(self.config.mug_variant)

    @property
    def rack_info(self):
        if self.config.get("tray_variant"):
            return native_geometry(self._carrier_assets["carrier0"], self._carrier_assets["tray0"])
        return geometry(self.carrier_code)

    def _rack_for_evaluation(self):
        return self.rack_info

    def expert_step(self, step, state):
        from copy import deepcopy

        step = deepcopy(step)
        rack = state["entities"]["carrier0"]
        yaw = self.rack_initial_yaw
        if self.config.get("tray_variant"):
            yaw = atan2(rack["rotation"][1][0], rack["rotation"][0][0])
        if step.get("target_query", "").startswith("rack_"):
            step["yaw_rad"] = step.get("yaw_rad", YAW) + yaw
        if step.get("skill") == "grasp" and step.get("settings", {}).get("align_held_object"):
            step["settings"]["placement_yaw_rad"] = (
                step["settings"].get("placement_yaw_rad", YAW) + yaw
            )
        return step

    def expert_target(self, name, state, context, step):
        if name.startswith("rack_"):
            phase = name.removeprefix("rack_")
            orientation = step.get("orientation_wxyz")
            carrier = state["entities"]["carrier0"]
            yaw = step.get("yaw_rad", YAW + self.rack_initial_yaw)
            offset_m = step.get("offset_m", (0, 0, 0))
            if self.config.get("tray_variant"):
                rotation = carrier["rotation"]
                yaw -= atan2(rotation[1][0], rotation[0][0])
                offset_m = inverse_rotate(rotation, offset_m)
                if orientation:
                    rack_frame = Pose((0, 0, 0), tuple(carrier["orientation_wxyz"]))
                    orientation = (
                        rack_frame.inverse()
                        .compose(Pose((0, 0, 0), tuple(orientation)))
                        .orientation_wxyz
                    )
            offset = target_pose(
                self.mug_info,
                self.rack_info,
                phase,
                yaw,
                tuple(orientation) if orientation else None,
                tuple(offset_m),
            )
            delta = rotate(carrier["rotation"], offset)
            return [carrier["position"][i] + delta[i] for i in range(3)]
        if name == "release_retreat":
            anchor = context.setdefault(
                "release_anchor", tuple(state["robot"]["finger_mid_position"])
            )
            direction = context.setdefault(
                "release_direction",
                tuple(step["offset_m"])
                if "offset_m" in step
                else Pose((0, 0, 0), tuple(state["robot"]["hand_quaternion"])).apply((0, 0, -0.12)),
            )
            return [anchor[i] + direction[i] for i in range(3)]
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        if name == "hook_inserted":
            cup, carrier = (state["entities"][key] for key in ("part0", "carrier0"))
            data = threaded_geometry(cup, carrier, self.mug_info, self.rack_info)
            if not data["threaded"]:
                return False
            axis = inverse_rotate(
                cup["rotation"], rotate(carrier["rotation"], self.rack_info["target_peg"]["axis"])
            )
            normal = abs(axis[1])
            radius = self.rack_info["target_peg"]["radius_m"]
            # Require the peg tip and its cross-section beyond the complete
            # source handle thickness; tracking a root point is not insertion.
            required = (
                self.mug_info["handle_half_thickness_m"]
                + radius * sqrt(max(0, 1 - normal * normal))
                + 0.001
            ) / normal
            return self.rack_info["target_peg"]["length_m"] - data["peg_parameter_m"] >= required
        if name == "hook_supported":
            return hanging_evidence(
                state, self.mug_info, self.rack_info, require_open_gripper=False
            )["supported"]
        if name == "hook_released":
            if not _assembly_clear_of_robot(state, state["assembly"]["paths"]):
                return False
            context.setdefault("release_anchor", tuple(state["robot"]["finger_mid_position"]))
            return hanging_evidence(
                state, self.mug_info, self.rack_info, require_open_gripper=False
            )["released_stable"]
        return super().expert_condition(name, state, context, condition)

    def _rack_on_moving_tray(self, state, rack):
        tray = state["entities"]["tray0"]
        now = state["sim_time_s"]
        relative = inverse_rotate(
            tray["rotation"], [a - b for a, b in zip(rack["position"], tray["position"])]
        )[:2]
        tray_y, rack_y = tray["position"][1], rack["position"][1]
        samples = self._transport_samples
        samples.append((now, relative, tray_y, rack_y))
        cutoff = now - self.transport_window_s + 1e-9
        while len(samples) > 1 and samples[1][0] <= cutoff:
            samples.popleft()
        start, previous, previous_tray_y, previous_rack_y = samples[0]
        # Measure sliding over multiple steps so contact solver jitter does not
        # break a stable ride at the low task belt speed.
        slide = tray_forward = rack_forward = None
        if start <= cutoff:
            elapsed = now - start
            slide = dist(relative, previous) / elapsed
            # The W-U07 conveyor and departure window run along world +Y.
            tray_forward = (tray_y - previous_tray_y) / elapsed
            rack_forward = (rack_y - previous_rack_y) / elapsed
        min_forward = self.config.carrier_speed_m_s * self.transport_min_belt_speed_fraction
        upright = rack["rotation"][2][2]
        tilt = acos(max(-1.0, min(1.0, upright))) * 180 / pi
        rack_support = rack.get("support_contact_force_w", {}).get("tray0", (0, 0, 0))[2]
        belt_support = tray.get("support_contact_force_w", {}).get("conveyor", (0, 0, 0))[2]
        valid = (
            upright > cos(self.transport_max_tilt_deg * pi / 180)
            and min(rack_support, belt_support) > self.transport_min_support_n
            and slide is not None
            and slide <= self.transport_max_slide_m_s
            and 0 < min_forward <= min(tray_forward, rack_forward)
        )
        self.rack_transport = {
            "valid": valid,
            "tilt_deg": tilt,
            "rack_on_tray_n": rack_support,
            "tray_on_belt_n": belt_support,
            "slide_m_s": slide,
            "tray_forward_m_s": tray_forward,
            "rack_forward_m_s": rack_forward,
        }
        return valid

    def evaluate(self, state):
        if self.outcome:
            return self.outcome
        now = state["sim_time_s"]
        cup, carrier = (state["entities"][key] for key in ("part0", "carrier0"))
        if (
            "cup_picked_up" not in self.completed
            and getattr(self, "pickup_baseline_z", None) is not None
            and cup["position"][2] >= self.pickup_baseline_z + self.pickup_rise_m
            and grasped_with_contact(cup)
        ):
            self.completed["cup_picked_up"] = now
        key = "part_0_slot_0"
        transport_ok = not self.config.get("tray_variant") or self._rack_on_moving_tray(
            state, carrier
        )
        rack_info = self._rack_for_evaluation()
        self.current[key] = transport_ok and _released_hanging_stable(
            state, cup, carrier, self.mug_info, rack_info
        )
        if self.current[key]:
            self.since.setdefault(key, now)
        else:
            self.since.pop(key, None)
            self.since.pop("released_hook", None)
            # A brief loss of stability restarts dwell. Hanging credit ends when
            # the handle comes off the peg, even if the rack also lost support.
            if key in self.completed and not _peg_overlaps_handle_opening(
                cup, carrier, self.mug_info, rack_info
            ):
                self.completed.pop(key)
        stable = self.current[key] and now - self.since[key] >= self.config.required_dwell_s
        if stable:
            self.completed.setdefault(key, now)
            self.since.setdefault("released_hook", now)
        if stable and now - self.since["released_hook"] >= 2:
            status, reason = TaskStatus.SUCCESS, "hook_complete"
        elif carrier["position"][1] > self.config.departure_y_m and not stable:
            status, reason = TaskStatus.FAILURE, "missed_window"
        else:
            status, reason = TaskStatus.RUNNING, ""
        score, metrics = weighted_score(
            status,
            self.subtask_weights,
            {
                "cup_picked_up": "cup_picked_up" in self.completed,
                "cup_hanging": key in self.completed,
                "completion": status == TaskStatus.SUCCESS,
            },
        )
        result = TaskResult(status, reason, metrics, score=score)
        if status != TaskStatus.RUNNING:
            self.outcome = result
        return result

    def state_fields(self):
        result = super().state_fields()
        result["operation"].update(
            mug_variant=self.config.mug_variant,
            rack_variant=self.config.rack_variant,
            tray_variant=self.config.get("tray_variant"),
            rack_initial_xy_m=self.rack_initial_xy,
            rack_initial_yaw_rad=self.rack_initial_yaw,
            target_peg=copy.deepcopy(self._rack_for_evaluation()["target_peg"]),
            cup_initial_position_m=self.cup_initial_position,
            support_semantics="source peg through source handle opening; named mesh contact; released stable",
            rack_transport=getattr(self, "rack_transport", None),
        )
        return result


# Seeded rigid mounting transforms for W-U07; tray and slider frames remain fixed.


def point_pose(point, xy, yaw, vector=False):
    c, s = cos(yaw), sin(yaw)
    return [
        c * point[0] - s * point[1] + (0 if vector else xy[0]),
        s * point[0] + c * point[1] + (0 if vector else xy[1]),
        point[2],
    ]


def rack_geometry(source, xy, yaw):
    info = copy.deepcopy(source)
    for peg in info["all_pegs"]:
        for field in ["start_m", "tip_m"]:
            peg[field] = point_pose(peg[field], xy, yaw)
        peg["axis"] = point_pose(peg["axis"], xy, yaw, vector=True)
    info["target_peg"] = next(
        p for p in info["all_pegs"] if p["collider"] == source["target_peg"]["collider"]
    )
    info["rack_initialization"] = {"offset_xy_m": list(xy), "yaw_rad": yaw}
    return info


def initialize_carrier(folder, parameters, xy, yaw):
    """Declare immutable instance transforms; native USD is only touched after engine launch."""
    import json
    from pathlib import Path

    source = json.loads((Path(folder) / "metadata.json").read_text())
    result = copy.deepcopy(parameters)
    for part in result["moving_parts"]:
        if part["name"] not in source["rack_colliders"]:
            continue
        center = point_pose(part["position"], xy, yaw)
        c, s = abs(cos(yaw)), abs(sin(yaw))
        x, y, z = part["half_size"]
        part.update(position=center, half_size=[c * x + s * y, s * x + c * y, z])
    result["initial_subtree_poses"] = [
        {
            "paths": ["moving/" + name for name in source["rack_colliders"]]
            + ["moving/rack_visual"],
            "translation_m": [*xy, 0.0],
            "yaw_rad": yaw,
        }
    ]
    return result


# Task-local handled mug selection and desk clutter.


class Task(SourceMugHookTask):
    task_id = "W-U07"
    instruction = instruction_template("W-U07")

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.definitions, self.sampled["desk_clutter"] = sample_clutter(
            self.definitions,
            self.rng,
            self.task_id,
            position_sampler=_desk_clutter_position,
            required_ids=("clutter_cup_yellow", "clutter_cup_orange"),
            reserved=[(*self.cup_initial_position[:2], 0.052, 0.039)],
        )

    def reset(self, context, rng):
        super().reset(context, rng)
        reset_clutter(context)


def _desk_clutter_position(rng, half, records, count):
    hx, _hy = half
    x, y = rng.uniform(-0.30, -0.08), rng.uniform(-0.35, 0.35)
    return None if x - hx < -0.35 or x + hx > -0.04 else (x, y)


def reset_clutter(context):
    for name, e in context.entity_specs.items():
        if name.startswith("clutter_"):
            context.set_initial_pose(name, e.position, e.parameters["initial_orientation_wxyz"])
