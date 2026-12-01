import hashlib
import os
from collections import deque
from copy import deepcopy
from dataclasses import replace
from itertools import pairwise
from math import atan2, cos, pi, sin, sqrt
from pathlib import Path
from tempfile import NamedTemporaryFile

from omegaconf import OmegaConf

from rbench.env.scene.assets import AssetResolver
from rbench.env.scene.scene_types import (
    DeviceCommand,
    ReleaseConnectionCommand,
    configured_entities,
)
from rbench.motion.types import Pose
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.language import instruction_template
from rbench.task.registry import public_task_id
from rbench.task.shared.assembly import touching_any
from rbench.task.shared.background_clutter import entity_bounds
from rbench.task.shared.progress_score import weighted_score
from rbench.task.shared.sampling import entity_pose, place_group, support_layout_fits

__all__ = ["CuttingTask", "Task", "point", "release_evidence"]


def fixture_layer(source, *, kinematic):
    if type(kinematic) is not bool:
        raise ValueError("W-U01 fixture kinematic_enabled must be a boolean")
    path = source.resolve().as_posix()
    delimiter = "@@@" if "@" in path else "@"
    path = path.replace("@@@", r"\@@@")
    reference = f"{delimiter}{path}{delimiter}"
    text = (
        '#usda 1.0\n(defaultPrim = "Model"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\n'
        'def Xform "Model" (\n'
        f"    prepend references = {reference}\n"
        ") {\n"
        f"    bool physics:kinematicEnabled = {str(kinematic).lower()}\n"
        "}\n"
    )
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "rbench" / "w-u01"
    cache = cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / f"{hashlib.sha256(text.encode()).hexdigest()}.usda"
    if not target.is_file():
        with NamedTemporaryFile(dir=cache, mode="w", encoding="utf-8", delete=False) as stream:
            stream.write(text)
        try:
            Path(stream.name).replace(target)
        finally:
            Path(stream.name).unlink(missing_ok=True)
    return target


def support_surfaces(scene, names):
    from pxr import Usd, UsdGeom

    time = Usd.TimeCode.Default()
    static_cache = UsdGeom.BBoxCache(time, [UsdGeom.Tokens.default_], False, True)
    belt_cache = UsdGeom.BBoxCache(time, [UsdGeom.Tokens.default_])
    result = {}
    for name in names:
        obj = scene.get(name)
        cache = belt_cache if name == "conveyor" else static_cache
        bounds = cache.ComputeWorldBound(scene.sim.stage.GetPrimAtPath(obj.prim_path))
        aligned = bounds.ComputeAlignedRange()
        if aligned.IsEmpty() or (
            name == "conveyor" and any(aligned.GetSize()[i] <= 0 for i in (0, 1))
        ):
            raise ValueError(f"W-U01 has no usable bounds for {name}: {obj.prim_path}")
        result[name] = tuple(aligned.GetMin()), tuple(aligned.GetMax())
    return result


def knife_rack_contacts(knife):
    sensor = knife.contact
    data = sensor.contact_physx_view.get_contact_data(dt=sensor._sim_physics_dt)
    magnitudes, points, normals, _, counts, starts = data
    body_index = knife.contact_index * sensor.num_bodies
    counts = counts[body_index].tolist()
    starts = starts[body_index].tolist()
    contacts = []
    for index in knife.support_filter_indices["knife_rack"]:
        start = starts[index]
        end = start + counts[index]
        if start < end:
            forces = magnitudes[start:end].reshape(-1, 1) * normals[start:end]
            contacts.extend(zip(points[start:end].tolist(), forces.tolist(), strict=True))
    return contacts


# Contact-gated release of a pre-cut rigid seam; not a deformable fracture model.


def point(item, local):
    return [
        item["position"][i] + sum(item["rotation"][i][j] * local[j] for j in range(3))
        for i in range(3)
    ]


def local_point(frame, world):
    return local_vector(frame, tuple(a - b for a, b in zip(world, frame["position"], strict=True)))


def local_vector(frame, world_vector):
    return tuple(
        sum(axis * v for axis, v in zip(column, world_vector, strict=True))
        for column in zip(*frame["rotation"], strict=True)
    )


def point_velocity(item, world):
    x, y, z = (a - b for a, b in zip(world, item["position"], strict=True))
    wx, wy, wz = item.get("angular_velocity", (0, 0, 0))
    velocity = item.get("link_velocity", item.get("velocity", (0, 0, 0)))
    return (
        velocity[0] + wy * z - wz * y,
        velocity[1] + wz * x - wx * z,
        velocity[2] + wx * y - wy * x,
    )


def upward_force(item, support):
    return item.get("support_contact_force_w", {}).get(support, (0.0, 0.0, 0.0))[2]


def cut_seam_connected(state):
    return state["entities"]["banana_left"].get("connections", {}).get("cut_seam")


def board_supports_banana(entities):
    return all(upward_force(entities[name], "cutting_board") > 0.02 for name in BANANA_HALVES)


def support_load_averages(history, now, window_s):
    cutoff = now - window_s
    while len(history) > 1 and history[1][0] <= cutoff:
        history.popleft()
    if not history or history[0][0] > cutoff + 1e-9:
        return None
    impulses = [0.0] * (len(history[0]) - 1)
    for (time, *forces), (next_time, *_) in pairwise(history):
        duration = next_time - max(time, cutoff)
        for index, force in enumerate(forces):
            impulses[index] += force * duration
    return tuple(impulse / window_s for impulse in impulses)


def stationary(item):
    return (
        sum(v * v for v in item["velocity"]) < 0.03**2
        and sum(v * v for v in item["angular_velocity"]) < 0.5**2
    )


def blade_contacts(state, paths, knife_parameters):
    blade_paths = [paths["knife"] + "/" + name for name in knife_parameters["blade_colliders"]]
    return [
        pair
        for pair in state.get("contact_pairs", ())
        if any(any(p == blade or p.startswith(blade + "/") for blade in blade_paths) for p in pair)
        and any(
            any(
                p == paths[n] or p.startswith(paths[n] + "/")
                for n in ("banana_left", "banana_right")
            )
            for p in pair
        )
    ]


def release_evidence(state, paths, knife_parameters, left_parameters):
    entities = state["entities"]
    board = entities["cutting_board"]
    knife, left = entities["knife"], entities["banana_left"]
    seam = point(left, left_parameters["seam_local_m"])
    edge = point(knife, knife_parameters["blade_contact_local_m"])
    normal = [left["rotation"][i][0] for i in range(3)]
    blade_normal = [knife["rotation"][i][1] for i in range(3)]
    plane_error = abs(sum((edge[i] - seam[i]) * normal[i] for i in range(3)))
    alignment = abs(sum(normal[i] * blade_normal[i] for i in range(3)))
    pairs = blade_contacts(state, paths, knife_parameters)
    support = board_supports_banana(entities)
    relative_velocity = tuple(
        a - b for a, b in zip(point_velocity(knife, edge), point_velocity(board, edge), strict=True)
    )
    downward_velocity = local_vector(board, relative_velocity)[2]
    seam_delta = local_point(board, edge)
    seam_on_board = local_point(board, seam)
    tangent_distance = sqrt(sum((seam_delta[i] - seam_on_board[i]) ** 2 for i in (0, 1)))
    eligible = bool(
        pairs
        and knife.get("grasped", False)
        and support
        and plane_error < CUT_PLANE_TOLERANCE_M
        and alignment > CUT_MIN_NORMAL_ALIGNMENT
        and tangent_distance < CUT_XY_TOLERANCE_M
        and downward_velocity < -0.003
    )
    return {
        "eligible": eligible,
        "blade_contacts": [list(pair) for pair in pairs],
        "plane_error_m": plane_error,
        "normal_alignment": alignment,
        "seam_world_m": seam,
        "seam_normal_w": normal,
        "edge_world_m": edge,
        "downward_velocity_m_s": downward_velocity,
        "both_halves_supported": support,
    }


# Task45: real moving bowl, rigid connected banana halves, knife and cradle.
PARK_DWELL_S = 0.5
PARK_LOAD_WINDOW_S = 0.1
PARK_MAX_DRIFT_M = 0.005
PARK_MAX_TILT_DEG = 3
PARK_TABLE_WEIGHT_FRACTION = 0.70
BOARD_DWELL_S = 0.2
BOARD_WEIGHT_FRACTION = 0.7
BANANA_HALVES = ("banana_left", "banana_right")
BOWL_CONTENT_RADIUS_M = 0.07
CUT_PLANE_TOLERANCE_M = 0.006
CUT_XY_TOLERANCE_M = 0.025
CUT_MIN_NORMAL_ALIGNMENT = 0.97
CUT_END_HEIGHT_M = 0.006
CUT_RETRACT_TOLERANCE_M = 0.001
SLOT_CONTACT_TOLERANCE_M = 0.002
SLOT_MIN_UPWARD_N = 0.03
BELT_MAX_TILT_DEG = 0.5
BELT_MAX_HEIGHT_ERROR_M = 0.005
BELT_LOAD_WINDOW_S = 0.1
BELT_LOAD_TOLERANCE = 0.05
BELT_RAILS = ("conveyor_rail_left", "conveyor_rail_right")
BELT_OTHER_SUPPORTS = ("table_support", *BELT_RAILS)
FINAL_TIME_EPS_S = 1e-9


class CuttingTask(BaseTask):
    task_id = "W-U01"
    instruction = instruction_template("W-U01")
    subtask_weights = {
        "bowl_parked": 10,
        "banana_on_board": 10,
        "banana_cut": 30,
        "left_half_in_bowl": 10,
        "right_half_in_bowl": 10,
        "knife_returned": 10,
        "bowl_returned": 20,
    }
    config_fields = frozenset(
        {
            "entities",
            "belt_speed_m_s",
            "required_dwell_s",
            "timeout_s",
            "departure_y_m",  # Older resolved episodes included the removed pre-parking cutoff.
            "plate_parking_xy_m",
            "return_plate_xy_m",
            "return_plate_choose_gap",
            "episode_layout",
        }
    )

    def __init__(self, config):
        self.config = config
        self.validate_config()
        self.sample_episode(self.configured_seed)

    def sample_episode(self, seed):
        self.begin_episode(seed)
        self.definitions = configured_entities(self.task_id, self.config.entities)
        self.specs = {e.entity_id: e for e in self.definitions}
        self.nominal_board = self.specs["cutting_board"]
        self.nominal_bowl = self.specs["plate"]
        self.parking_xy = tuple(self.config.plate_parking_xy_m)
        layout = self.config.get("episode_layout")
        if layout:
            self._sample_layout(layout)
        self.paths = {n: e.prim_path or "/World/Objects/" + n for n, e in self.specs.items()}
        self.robot_paths = tuple(
            e.prim_path or "/World/Robot" for e in self.definitions if e.role == "robot"
        ) or ("/World/Robot",)
        self.sampled = {"seed": seed, "plate_parking_xy_m": self.parking_xy}
        if layout:
            self.sampled["board_side"] = (
                "negative_y" if self.specs["cutting_board"].position[1] < 0 else "positive_y"
            )
        self.released = False
        self.cut_complete = False
        self.cut_lowest_height = None
        self.reset_parking()
        self.board_loaded = False
        self.board_since = None
        self.belt_load_history = deque()
        self.since = None
        self.started = False
        self.events = []

    def _sample_layout(self, layout):
        rng = self.rng
        side = rng.choice((-1, 1))
        conveyor = tuple(bound[:2] for bound in entity_bounds(self.specs["conveyor"]))
        for _ in range(96):
            board = place_group(
                self.specs,
                ("cutting_board",),
                rng.uniform(*layout.fixture_x_m),
                side * rng.uniform(*layout.fixture_abs_y_m),
                rng.uniform(-layout.board_yaw_deg, layout.board_yaw_deg),
            )
            knife = place_group(
                self.specs,
                ("knife_rack", "knife"),
                rng.uniform(*layout.fixture_x_m),
                -side * rng.uniform(*layout.fixture_abs_y_m),
                rng.uniform(-layout.knife_yaw_deg, layout.knife_yaw_deg),
            )
            board_y = board["cutting_board"].position[1]
            parking = (layout.parking_x_m, board_y - side * layout.parking_offset_m)
            radius = layout.parking_radius_m
            parking_box = tuple(tuple(v + sign * radius for v in parking) for sign in (-1, 1))
            if support_layout_fits(
                self.specs["table_support"],
                (board, knife),
                clearance=0.015,
                obstacles=(parking_box, conveyor),
                edge_margin=layout.table_edge_margin_m,
            ):
                break
        else:
            raise ValueError("W-U01 cannot fit sampled fixtures and bowl parking on the table")
        belt_edge_margin = layout.get("belt_edge_margin_m", 0.005)
        for _ in range(96):
            bowl = place_group(
                self.specs,
                ("plate", "banana_left", "banana_right"),
                self.specs["plate"].position[0],
                rng.uniform(*layout.bowl_y_m),
                rng.uniform(-layout.bowl_yaw_deg, layout.bowl_yaw_deg),
            )
            if support_layout_fits(self.specs["conveyor"], (bowl,), edge_margin=belt_edge_margin):
                break
        else:
            raise ValueError("W-U01 cannot fit the sampled banana bowl on the conveyor")
        self.parking_xy = parking
        self.specs.update(board | knife | bowl)
        self.definitions = tuple(self.specs.values())

    def background_clutter_spec(self):
        spec = super().background_clutter_spec()
        if not self.config.get("episode_layout"):
            return spec
        if spec is None:
            return None
        spec = OmegaConf.to_container(spec, resolve=True)
        x, y = self.parking_xy
        r = self.config.episode_layout.parking_radius_m
        return {**spec, "reserved_xy_m": [*spec["reserved_xy_m"], [[x - r, y - r], [x + r, y + r]]]}

    def build_scene(self, builder):
        for entity in self.definitions:
            if entity.entity_id not in BELT_RAILS:
                builder.add(entity)

    def scene_spec(self):
        scene = super().scene_spec()
        # Bind the authored rails after clutter sampling to preserve the layout inputs.
        rails = tuple(entity for entity in self.definitions if entity.entity_id in BELT_RAILS)
        entities = []
        for entity in scene.entities:
            parameters = dict(entity.parameters)
            if entity.entity_id in ("cutting_board", "knife_rack"):
                kinematic = parameters.get("rigid_properties", {}).get("kinematic_enabled")
                if kinematic is not None:
                    source = AssetResolver().resolve(entity, files=True).usd_path
                    parameters["usd_path"] = str(fixture_layer(source, kinematic=kinematic))
                    entity = replace(entity, parameters=parameters)
            elif entity.entity_id == "knife":
                # Resolved recipes made before the explicit sensor setting used this flag.
                if parameters.get("support_contact_points"):
                    parameters.setdefault("max_contact_data_count_per_prim", 256)
                    entity = replace(entity, parameters=parameters)
            entities.append(entity)
        return replace(scene, entities=(*entities, *rails))

    def reset(self, context, rng):
        self.released = False
        self.cut_complete = False
        self.cut_lowest_height = None
        self.reset_parking()
        self.board_loaded = False
        self.board_since = None
        self.belt_load_history = deque()
        self.since = None
        self.started = False
        self.events = []
        self.robot_paths = tuple(
            e.prim_path or "/World/Robot"
            for e in context.entity_specs.values()
            if e.role == "robot"
        ) or ("/World/Robot",)
        for name, entity in context.entity_specs.items():
            self.paths[name] = entity.prim_path or "/World/Objects/" + name
            if entity.role == "movable" or (
                self.config.get("episode_layout") and name in {"cutting_board", "knife_rack"}
            ):
                context.set_initial_pose(
                    name,
                    entity.position,
                    entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )
        context.reset_connections()
        self._support_surfaces = None
        context.set_state_reader(self.read_physical_state)

    def read_physical_state(self, scene, entities, robot_state):
        if self._support_surfaces is None:
            names = ("conveyor", "table_support", *BELT_RAILS)
            self._support_surfaces = support_surfaces(scene, names)
        belt = scene.devices["conveyor"]
        entities["conveyor"] = {
            **scene.get("conveyor").get_state(robot_state),
            "role": "conveyor",
            "surface_velocity_w": tuple(belt.speed_m_s * v for v in belt.direction),
        }
        for name, bounds in self._support_surfaces.items():
            entities[name]["surface_bounds_w"] = bounds
        for name in BANANA_HALVES:
            half = scene.get(name)
            local_com = half.body.data.body_com_pos_b[half.body_index, 0].tolist()
            entities[name]["center_of_mass_w"] = point(entities[name], local_com)
        entities["knife"]["support_contact_points_w"] = {
            "knife_rack": knife_rack_contacts(scene.get("knife"))
        }

    def state_fields(self):
        return {
            "cutting": {
                "released": self.released,
                "cut_complete": self.cut_complete,
                "plate_parked": self.plate_parked,
                "board_loaded": self.board_loaded,
                "events": list(self.events),
            }
        }

    def supported(self, state, item, support):
        obj = state["entities"][item]
        return bool(
            obj.get("support_contact_n", {}).get(support, 0) > 0.02
            and not obj.get("grasped", False)
            and (obj.get("contact_force_n") or {}).get("robot_n", 0) < 0.01
        )

    def reset_parking(self):
        self.plate_parked = False
        self.parked_since = None
        self.parking_reference = None
        self.parking_load_history = deque()

    @staticmethod
    def conveyor_footprint(entities):
        # Older audit snapshots already contain the combined bounds.
        recorded = entities.get("conveyor", {}).get("footprint_bounds_w")
        if recorded is not None:
            return recorded
        parts = [
            entities.get(name, {}).get("surface_bounds_w") for name in ("conveyor", *BELT_RAILS)
        ]
        if any(bounds is None for bounds in parts):
            return None
        lower, upper = zip(*parts, strict=True)
        return tuple(map(min, zip(*lower, strict=True))), tuple(map(max, zip(*upper, strict=True)))

    def parking_pose_valid(self, state):
        if not self.supported(state, "plate", "table_support"):
            return False
        entities = state["entities"]
        plate = entities["plate"]
        table_bounds = entities.get("table_support", {}).get("surface_bounds_w")
        conveyor_bounds = self.conveyor_footprint(entities)
        if table_bounds is None or conveyor_bounds is None:
            return False
        if plate["rotation"][2][2] < cos(PARK_MAX_TILT_DEG * pi / 180):
            return False
        x, y = plate["position"][:2]
        table_min, table_max = table_bounds
        if not (table_min[0] <= x <= table_max[0] and table_min[1] <= y <= table_max[1]):
            return False
        belt_min, belt_max = conveyor_bounds
        if belt_min[0] <= x <= belt_max[0] and belt_min[1] <= y <= belt_max[1]:
            return False
        return upward_force(plate, "table_support") > 0.02

    def bowl_payload(self, state):
        entities = state["entities"]
        plate = entities["plate"]
        rim_height = 2 * self.specs["plate"].parameters["half_size"][2]
        contents = []
        above_bowl = []
        for name in BANANA_HALVES:
            half = entities[name]
            center = half.get("center_of_mass_w", half.get("position"))
            over_bowl = False
            if center is not None:
                x, y, z = local_point(plate, center)
                over_bowl = x * x + y * y < BOWL_CONTENT_RADIUS_M**2 and z >= 0
                if over_bowl:
                    above_bowl.append(name)
            if upward_force(half, "plate") > 0.02 or (over_bowl and z <= rim_height):
                contents.append(name)
        if len(contents) == 1:
            left, right = BANANA_HALVES
            if entities[left].get("connections", {}).get("cut_seam", False):
                return BANANA_HALVES
            if len(above_bowl) == 2 and touching_any(state, (self.paths[left],), self.paths[right]):
                return BANANA_HALVES
        return tuple(contents)

    def bowl_weight(self, payload):
        return sum(self.specs[name].parameters["mass_kg"] for name in ("plate", *payload)) * 9.81

    def update_parking(self, state):
        if self.plate_parked:
            return
        bowl = state["entities"]["plate"]
        if not self.parking_pose_valid(state) or not stationary(bowl):
            self.parked_since = None
            self.parking_reference = None
            self.parking_load_history.clear()
            return
        now = state["sim_time_s"]
        position = bowl["position"]
        payload = self.bowl_payload(state)
        reference = self.parking_reference
        if (
            reference is None
            or payload != reference[1]
            or sum((a - b) ** 2 for a, b in zip(position, reference[0])) > PARK_MAX_DRIFT_M**2
        ):
            self.parking_reference = (tuple(position), payload)
            self.parked_since = now
            self.parking_load_history.clear()
        history = self.parking_load_history
        if not history or now > history[-1][0]:
            history.append((now, upward_force(bowl, "table_support")))
        # Smooth contact jitter locally so that an impact cannot compensate for
        # insufficient table support later in the dwell.
        averages = support_load_averages(history, now, PARK_LOAD_WINDOW_S)
        if averages is None:
            return
        if averages[0] < PARK_TABLE_WEIGHT_FRACTION * self.bowl_weight(payload) - 1e-9:
            self.parked_since = None
            return
        if self.parked_since is None:
            self.parked_since = now
        self.plate_parked = now - self.parked_since >= PARK_DWELL_S - 1e-9

    def bowl_base_bounds_xy(self, plate):
        radius = self.specs["plate"].parameters["belt_base_radius_m"]
        radii = [radius * sqrt(a * a + b * b) for a, b, _ in plate["rotation"][:2]]
        center = plate["position"][:2]
        return (
            tuple(p - r for p, r in zip(center, radii, strict=True)),
            tuple(p + r for p, r in zip(center, radii, strict=True)),
        )

    def point_on_board(self, board, world):
        lower, upper = self.specs["cutting_board"].parameters["top_bounds_xy_m"]
        local = local_point(board, world)
        return all(lower[i] <= local[i] <= upper[i] for i in (0, 1))

    def board_ready(self, state):
        if state.get("contact_pairs") and any(
            touching_any(state, (self.paths[name] for name in BANANA_HALVES), robot)
            for robot in self.robot_paths
        ):
            return False
        entities = state["entities"]
        for name in BANANA_HALVES:
            half = entities[name]
            if (
                not self.supported(state, name, "cutting_board")
                or upward_force(half, "cutting_board")
                <= BOARD_WEIGHT_FRACTION * self.specs[name].parameters["mass_kg"] * 9.81
                or not stationary(half)
            ):
                return False
            com = half.get("center_of_mass_w")
            if com is None or not self.point_on_board(entities["cutting_board"], com):
                return False
        return True

    def update_board(self, state):
        if self.board_loaded or cut_seam_connected(state) is False:
            return
        if not self.board_ready(state):
            self.board_since = None
            return
        now = state["sim_time_s"]
        if self.board_since is None:
            self.board_since = now
        self.board_loaded = now - self.board_since >= BOARD_DWELL_S - 1e-9

    def update_cut(self, state):
        if self.released:
            return ()
        entities = state["entities"]
        knife = entities["knife"]
        if not knife.get("grasped", False) or cut_seam_connected(state) is False:
            self.cut_lowest_height = None
            return ()
        board = entities["cutting_board"]
        knife_parameters = self.specs["knife"].parameters
        edge = point(knife, knife_parameters["blade_contact_local_m"])
        edge_local = local_point(board, edge)
        height = edge_local[2] - self.specs["cutting_board"].parameters["support_height_m"]
        left, right = (entities[name] for name in BANANA_HALVES)
        left_parameters = self.specs["banana_left"].parameters
        seam = point(left, left_parameters["seam_local_m"])
        other_seam = point(right, self.specs["banana_right"].parameters["seam_local_m"])
        if not all(self.point_on_board(board, p) for p in (edge, seam, other_seam)):
            self.cut_lowest_height = None
            return ()
        lowest_height = self.cut_lowest_height
        if lowest_height is None:
            if height > CUT_END_HEIGHT_M:
                evidence = release_evidence(state, self.paths, knife_parameters, left_parameters)
                if evidence["eligible"]:
                    self.cut_lowest_height = height
                    self.events.append(
                        {
                            "event": "actual_blade_contact",
                            "sim_time_s": state["sim_time_s"],
                            **evidence,
                        }
                    )
            return ()

        # Check the moving seam throughout the stroke, including at the depth crossing.
        normal = [left["rotation"][i][0] for i in range(3)]
        seam_local = local_point(board, seam)
        dx, dy = (edge_local[i] - seam_local[i] for i in (0, 1))
        distance = sqrt(dx * dx + dy * dy)
        nx, ny, _ = local_vector(board, normal)
        normal_length_xy = sqrt(nx * nx + ny * ny)
        aligned = abs(sum(normal[i] * knife["rotation"][i][1] for i in range(3)))
        if (
            distance >= CUT_XY_TOLERANCE_M
            or abs(dx * nx + dy * ny) >= CUT_PLANE_TOLERANCE_M * normal_length_xy
            or aligned <= CUT_MIN_NORMAL_ALIGNMENT
            or height > lowest_height + CUT_RETRACT_TOLERANCE_M
        ):
            self.cut_lowest_height = None
            return ()
        self.cut_lowest_height = min(lowest_height, height)
        if lowest_height > CUT_END_HEIGHT_M >= height:
            self.cut_lowest_height = None
            contacts = blade_contacts(state, self.paths, knife_parameters)
            if not contacts or not board_supports_banana(entities):
                return ()
            self.released = True
            self.cut_complete = True
            self.events.append(
                {
                    "event": "blade_completed_downstroke",
                    "sim_time_s": state["sim_time_s"],
                    "edge_world_m": edge,
                    "seam_xy_offset_m": distance,
                    "height_above_board_m": height,
                    "seam_world_m": seam,
                    "blade_contacts": [list(pair) for pair in contacts],
                }
            )
            return (ReleaseConnectionCommand("banana_left", "cut_seam"),)
        return ()

    def update(self, state, dt):
        commands = []
        if not self.started:
            commands.append(DeviceCommand("conveyor", self.config.belt_speed_m_s))
            self.started = True
        self.update_parking(state)
        self.update_board(state)
        commands.extend(self.update_cut(state))
        return tuple(commands)

    def half_in_bowl(self, state, name):
        entities = state["entities"]
        half, bowl = entities[name], entities["plate"]
        return (
            self.supported(state, name, "plate")
            and sum((half["position"][i] - bowl["position"][i]) ** 2 for i in (0, 1))
            < BOWL_CONTENT_RADIUS_M**2
        )

    def packed(self, state):
        return all(self.half_in_bowl(state, name) for name in BANANA_HALVES)

    def rack_slot_loads(self, state):
        entities = state["entities"]
        rack = entities["knife_rack"]
        contacts = entities["knife"].get("support_contact_points_w", {}).get("knife_rack", ())
        loads = []
        tolerance = SLOT_CONTACT_TOLERANCE_M
        local_contacts = [(local_point(rack, pos), force[2]) for pos, force in contacts]
        for center_x, half_length, half_gap, floor_z in self.specs["knife_rack"].parameters[
            "slots_m"
        ]:
            loads.append(
                sum(
                    up
                    for (x, y, z), up in local_contacts
                    if abs(x - center_x) <= half_length + tolerance
                    and abs(y) <= half_gap + tolerance
                    and abs(z - floor_z) <= tolerance
                    and up > 0
                )
            )
        return loads

    def knife_home(self, state):
        entities = state["entities"]
        knife = entities["knife"]
        if not self.supported(state, "knife", "knife_rack") or not stationary(knife):
            return False
        rack = entities["knife_rack"]
        # The knife's +X points from handle to tip. The rack's +X points
        # from the wide handle slot to the narrow blade slot.
        facing = sum(a[0] * b[0] for a, b in zip(knife["rotation"], rack["rotation"], strict=True))
        return facing > 0 and min(self.rack_slot_loads(state)) > SLOT_MIN_UPWARD_N

    def plate_seated_on_belt(self, state):
        if not self.supported(state, "plate", "conveyor"):
            return False
        entities = state["entities"]
        belt = entities.get("conveyor", {})
        bounds = belt.get("surface_bounds_w")
        if bounds is None:
            return False
        lower, upper = bounds
        plate = entities["plate"]
        bottom_z = plate["position"][2]
        rotation = plate["rotation"]
        if abs(bottom_z - upper[2]) > BELT_MAX_HEIGHT_ERROR_M:
            return False
        # Allow small contact-solver deviations from a level bowl.
        if rotation[2][2] < cos(BELT_MAX_TILT_DEG * pi / 180):
            return False
        base_min, base_max = self.bowl_base_bounds_xy(plate)
        if any(base_min[i] < lower[i] or base_max[i] > upper[i] for i in (0, 1)):
            return False
        relative = {
            "velocity": tuple(
                v - b for v, b in zip(plate["velocity"], belt["surface_velocity_w"], strict=True)
            ),
            "angular_velocity": plate["angular_velocity"],
        }
        return stationary(relative)

    def plate_on_belt(self, state):
        history = self.belt_load_history
        if not self.plate_seated_on_belt(state):
            history.clear()
            return False
        now = state["sim_time_s"]
        if not history or now > history[-1][0]:
            plate = state["entities"]["plate"]
            off_belt = sum(
                max(0.0, upward_force(plate, support)) for support in BELT_OTHER_SUPPORTS
            )
            history.append((now, upward_force(plate, "conveyor"), off_belt))
        averages = support_load_averages(history, now, BELT_LOAD_WINDOW_S)
        if averages is None:
            return False
        belt_up, off_belt_up = averages
        # A brief average suppresses contact-solver jitter while still requiring
        # the actual inner surface to bear substantially all of the loaded bowl.
        weight = self.bowl_weight(BANANA_HALVES)
        tolerance = BELT_LOAD_TOLERANCE * weight
        return belt_up >= weight - tolerance and off_belt_up <= tolerance

    def evaluate(self, state):
        seam = cut_seam_connected(state)
        if seam is False and not self.cut_complete:
            _, metrics = weighted_score(
                TaskStatus.FAILURE, self.subtask_weights, dict.fromkeys(self.subtask_weights, False)
            )
            return TaskResult(TaskStatus.FAILURE, "unauthorized_seam_release", metrics)

        cut = self.cut_complete and seam is False
        left_packed, right_packed = (
            cut and self.half_in_bowl(state, name) for name in BANANA_HALVES
        )
        knife_returned = cut and self.knife_home(state)
        if any(
            state["entities"][n]["position"][2] < 0.65
            for n in ("plate", "knife", "banana_left", "banana_right")
        ):
            status, reason = TaskStatus.FAILURE, "object_lost"
        else:
            now = state["sim_time_s"]
            plate_returned = self.plate_on_belt(state)
            if knife_returned and left_packed and right_packed and plate_returned:
                self.since = self.since if self.since is not None else now
            else:
                self.since = None
            deadline = self.config.timeout_s
            # The episode clock can round on either side of the final physics step.
            if (
                self.since is not None
                and now - self.since >= self.config.required_dwell_s - FINAL_TIME_EPS_S
                and now <= deadline + FINAL_TIME_EPS_S
            ):
                status, reason = TaskStatus.SUCCESS, "cut_and_returned"
            elif now >= deadline - FINAL_TIME_EPS_S:
                status, reason = TaskStatus.FAILURE, "processing_window_closed"
            else:
                status, reason = TaskStatus.RUNNING, ""
        score, metrics = weighted_score(
            status,
            self.subtask_weights,
            {
                "bowl_parked": self.plate_parked,
                "banana_on_board": self.board_loaded,
                "banana_cut": cut,
                "left_half_in_bowl": left_packed,
                "right_half_in_bowl": right_packed,
                "knife_returned": knife_returned,
                "bowl_returned": status == TaskStatus.SUCCESS,
            },
        )
        return TaskResult(status, reason, metrics, score=score)

    def expert_condition(self, name, state, context, condition):
        if name == "plate_parked":
            return self.plate_parked
        if name == "whole_supported_on_board":
            # Before cutting, either connected half can support the entire banana.
            # Final on_board still requires both halves released and supported.
            entities = state["entities"]
            board = entities["cutting_board"]
            halves = [entities[n] for n in ("banana_left", "banana_right")]
            return bool(
                not self.released
                and all(
                    abs(item["position"][axis] - board["position"][axis]) < board["extents"][axis]
                    for item in halves
                    for axis in (0, 1)
                )
                and sum(
                    item.get("support_contact_n", {}).get("cutting_board", 0) for item in halves
                )
                > 0.05
            )
        if name == "on_board":
            return self.board_loaded
        if name == "cut_released":
            return self.released
        if name == "cut_complete":
            return self.cut_complete
        if name == "knife_home":
            return self.knife_home(state)
        if name == "plate_on_belt":
            return self.plate_on_belt(state)
        if name == "half_on_plate":
            # Match this task's measured packing condition for one curved half.
            # The generic box-bottom placement test is not its contact geometry.
            item = condition["object_id"]
            if item not in ("banana_left", "banana_right"):
                raise ValueError("half_on_plate requires a banana half")
            return (
                self.supported(state, item, "plate")
                and sum(
                    (
                        state["entities"][item]["position"][i]
                        - state["entities"]["plate"]["position"][i]
                    )
                    ** 2
                    for i in (0, 1)
                )
                < 0.07**2
            )
        if name == "packed":
            return self.packed(state)
        return super().expert_condition(name, state, context, condition)

    def expert_step(self, step, state):
        if step.get("skill") == "grasp" and step.get("object_id") == "knife":
            return {
                **step,
                "settings": {
                    **step["settings"],
                    "follow_object_yaw": True,
                    "hold_grasp_orientation": True,
                },
            }
        if (
            step.get("skill") == "grasp"
            and step.get("object_id") == "plate"
            and step.get("support_id") == "table_support"
        ):
            step = deepcopy(step)
            obj = state["entities"]["plate"]
            parameters = self.specs["plate"].parameters
            body = Pose(tuple(obj["position"]), tuple(obj["orientation_wxyz"]))
            target = body.apply(parameters["loaded_grasp_finger_mid_local_m"])
            orientation = body.compose(
                Pose((0, 0, 0), tuple(parameters["loaded_grasp_hand_orientation_wxyz"]))
            ).orientation_wxyz
            clearance = step["settings"]["grasp_clearance_m"]
            delta = tuple(
                target[i] - obj["grasp_position"][i] - (clearance if i == 2 else 0)
                for i in range(3)
            )
            step["settings"]["grasp_orientation_wxyz"] = list(orientation)
            step["settings"]["grasp_tool_offset_m"] = list(
                Pose((0, 0, 0), orientation).inverse().apply(delta)
            )
            return step
        if (
            self.config.get("episode_layout")
            and step.get("skill") == "grasp"
            and step.get("object_id") == "plate"
        ):
            # The calibrated belt grasp is relative to the bowl's rim. Rotate
            # the wrist along with that rim, then hold the measured grasp on lift.
            direction = entity_pose(self.nominal_bowl).apply((1, 0, 0))
            origin = self.nominal_bowl.position
            nominal_yaw = atan2(direction[1] - origin[1], direction[0] - origin[0])
            yaw = step["settings"]["gripper_yaw_rad"] - nominal_yaw
            return {
                **step,
                "settings": {
                    **step["settings"],
                    "grasp_orientation_wxyz": [0, cos(yaw / 2), sin(yaw / 2), 0],
                    "follow_object_yaw": True,
                    "hold_grasp_orientation": True,
                },
            }
        if step.get("target_query") not in {"knife_above_seam", "knife_end_cut"}:
            return step
        step = deepcopy(step)
        # Natural placement can change the seam yaw. Keep the blade plane
        # perpendicular to the measured seam normal instead of flattening fruit.
        rotation = state["entities"]["banana_left"]["rotation"]
        yaw = atan2(rotation[1][0], rotation[0][0]) - pi / 2
        step["orientation_wxyz"] = [cos(yaw / 2), 0, 0, sin(yaw / 2)]
        return step

    def expert_target(self, name, state, context, step):
        entities = state["entities"]
        if name in ("plate_parking", "plate_return"):
            target_id = "table_support" if name == "plate_parking" else "conveyor"
            target = entities.get(
                target_id, {"position": [0, 0, 0.838], "floor_z": 0.838, "velocity": [0, 0, 0]}
            )
            xy = self.parking_xy if name == "plate_parking" else self.config.return_plate_xy_m
            if name == "plate_return" and getattr(self.config, "return_plate_choose_gap", False):
                # Select the observed free gap once; avoid chasing the moving plates
                # during descent while preserving all live collision obstacles.
                xy = context.setdefault(
                    "plate_return_xy",
                    [
                        self.config.return_plate_xy_m[0],
                        (
                            entities["infeed_plate"]["position"][1]
                            + entities["outfeed_plate"]["position"][1]
                        )
                        / 2,
                    ],
                )
            return {
                **target,
                "position": [*xy, target["position"][2]],
                "placement_offset_m": [0, 0],
                "floor_z": 0.8 if name == "plate_parking" else 0.838,
            }
        if name == "whole_on_board":
            target = entities["cutting_board"]
            offset = self.specs["banana_left"].parameters["whole_center_offset_m"]
            board = entity_pose(self.specs["cutting_board"])
            delta = Pose((0, 0, 0), board.orientation_wxyz).compose(
                Pose((0, 0, 0), entity_pose(self.nominal_board).inverse().orientation_wxyz)
            )
            offset = delta.apply(tuple(offset) + (0,) if len(offset) == 2 else offset)
            return {
                **target,
                "position": [
                    target["position"][0] + offset[0],
                    target["position"][1] + offset[1],
                    target["position"][2],
                ],
                "placement_offset_m": [0, 0],
                "placement_orientation_wxyz": delta.orientation_wxyz,
            }
        if name in ("knife_above_seam", "knife_end_cut"):
            seams = [
                point(entities[n], self.specs[n].parameters["seam_local_m"])
                for n in ("banana_left", "banana_right")
            ]
            seam = [sum(p[i] for p in seams) / 2 for i in range(3)]
            # Follow the middle of the real opening once the halves separate.
            # Place the asset's actual blade contact point over the seam.
            edge = Pose((0, 0, 0), tuple(step["orientation_wxyz"])).apply(
                self.specs["knife"].parameters["blade_contact_local_m"]
            )
            return [
                seam[0] - edge[0],
                seam[1] - edge[1],
                entities["cutting_board"]["floor_z"]
                + (0.16 if name == "knife_above_seam" else 0.018),
            ]
        if name == "knife_return":
            return {
                **entities["knife_rack"],
                "position": list(self.specs["knife"].position),
                "floor_z": entities["knife_rack"]["floor_z"],
                "placement_offset_m": [0, 0],
                "placement_orientation_wxyz": list(
                    self.specs["knife"].parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
                ),
            }
        if name == "half_to_plate":
            target = entities["plate"]
            parameters = self.specs[step["object_id"]].parameters
            offset = parameters.get("plate_center_offset_m", parameters["whole_center_offset_m"])
            return {
                **target,
                "position": [
                    target["position"][0] + offset[0],
                    target["position"][1] + offset[1],
                    target["position"][2],
                ],
                "placement_offset_m": [0, 0],
            }
        return super().expert_target(name, state, context, step)

    def video_labels(self, state):
        return (
            f"{public_task_id(self.task_id)} | {state['sim_time_s']:.2f}s | contact-gated knife cut",
            f"Plate parked: {self.plate_parked} | seam released: {self.released} | stroke complete: {self.cut_complete}",
        )


class Task(CuttingTask):
    task_id = "W-U01"
