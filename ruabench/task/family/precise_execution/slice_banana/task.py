from collections import deque
from dataclasses import replace
from itertools import pairwise
from math import cos, pi, sqrt

from omegaconf import OmegaConf

from ruabench.core.language import instruction_template
from ruabench.env.scene.objects.geometry import translate_entity_state
from ruabench.env.scene.scene_types import (
    DeviceCommand,
    ReleaseConnectionCommand,
    configured_entities,
)
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.assembly import touching_any
from ruabench.task.shared.background_clutter import entity_bounds
from ruabench.task.shared.sampling import place_group, support_layout_fits
from ruabench.task.shared.scoring import weighted_score
from ruabench.task.shared.scoring.score_window import ScoreWindow

__all__ = ["CuttingTask", "Task", "point", "release_evidence"]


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


def blade_downward_velocity(board, knife, edge):
    relative_velocity = tuple(
        a - b for a, b in zip(point_velocity(knife, edge), point_velocity(board, edge), strict=True)
    )
    return local_vector(board, relative_velocity)[2]


def release_evidence(state, paths, knife_parameters, left_parameters, right_parameters=None):
    entities = state["entities"]
    board = entities["cutting_board"]
    knife, left = entities["knife"], entities["banana_left"]
    seam = point(left, left_parameters["seam_local_m"])
    if right_parameters is not None and "banana_right" in entities:
        other_seam = point(entities["banana_right"], right_parameters["seam_local_m"])
        seam = [0.5 * (seam[i] + other_seam[i]) for i in range(3)]
    edge = point(knife, knife_parameters["blade_contact_local_m"])
    normal = [left["rotation"][i][0] for i in range(3)]
    blade_normal = [knife["rotation"][i][1] for i in range(3)]
    plane_error = abs(sum((edge[i] - seam[i]) * normal[i] for i in range(3)))
    alignment = abs(sum(normal[i] * blade_normal[i] for i in range(3)))
    pairs = blade_contacts(state, paths, knife_parameters)
    support = board_supports_banana(entities)
    downward_velocity = blade_downward_velocity(board, knife, edge)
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
CUT_PLANE_TOLERANCE_M = 0.035
CUT_XY_TOLERANCE_M = 0.045
CUT_MIN_NORMAL_ALIGNMENT = 0.70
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
        self._return_belt = self._return_terminal = None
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
            if entity.entity_id == "knife":
                # Resolved recipes made before the explicit sensor setting used this flag.
                if parameters.get("support_contact_points"):
                    parameters.setdefault("max_contact_data_count_per_prim", 256)
                    entity = replace(entity, parameters=parameters)
            entities.append(entity)
        return replace(scene, entities=(*entities, *rails))

    def reset(self, context, rng):
        self._substep_lost = False
        self.released = False
        self.cut_complete = False
        self._return_belt = self._return_terminal = None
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

    def begin_score_window(self, length):
        if getattr(self, "_return_terminal", None) is not None or self._substep_lost:
            return None
        return ScoreWindow(self, length, self._read_cutting_step, self._cutting_window)

    def _read_cutting_step(self, scene, dt, now):
        from ruabench.task.shared.substep_guards import check_substep_min_z

        lost = check_substep_min_z(scene, ("plate", "knife", *BANANA_HALVES), 0.65, dt)
        frame = {
            "lost": lost is not None,
            "parking": None,
            "board": None,
            "return": None,
        }
        # Capture only the branch that the 20Hz update left active. None of these
        # branches can become active inside a single scoring window.
        if getattr(self, "parked_since", None) is not None and not self.plate_parked:
            frame["parking"] = scene.read_substep_state(("plate",), dt, now)
        if getattr(self, "board_since", None) is not None and not self.board_loaded:
            state = scene.read_substep_state(
                (*BANANA_HALVES, "cutting_board"), dt, now, contacts=True
            )
            self._read_centers_of_mass(scene, state["entities"])
            frame["board"] = state
        if getattr(self, "_return_belt", None) is not None:
            state = scene.read_substep_state(
                ("plate", *BANANA_HALVES, "knife", "knife_rack"), dt, now
            )
            contacts = knife_rack_contacts(scene.get("knife"))
            state["entities"]["knife"].update(
                translate_entity_state(
                    {"support_contact_points_w": {"knife_rack": contacts}}, scene.loader.offset
                )
            )
            frame["return"] = state
        return frame

    def _cutting_window(self, frames, dt):
        # Replay the original substep order on immutable observations.
        for frame in frames:
            if getattr(self, "_return_terminal", None) is not None:
                break
            if not self._substep_lost and frame["lost"]:
                self._substep_lost = True
            if self._substep_lost:
                break
            parking = frame["parking"]
            if parking is not None and getattr(self, "parked_since", None) is not None:
                if not self.plate_parked:
                    parking["entities"].update(self._parking_surfaces)
                    plate = parking["entities"]["plate"]
                    if (
                        not self.parking_pose_valid(parking)
                        or not stationary(plate)
                        or self._parking_drifted(plate["position"])
                    ):
                        self.reset_parking()
                    else:
                        self._observe_parking_load(
                            plate, parking["sim_time_s"], self.parking_reference[1]
                        )
            board = frame["board"]
            if board is not None and getattr(self, "board_since", None) is not None:
                if not self.board_loaded and not self.board_ready(board):
                    self.board_since = None
            returning = frame["return"]
            if returning is not None and getattr(self, "_return_belt", None) is not None:
                returning["entities"]["conveyor"] = self._return_belt
                now = returning["sim_time_s"]
                if not (
                    self.plate_on_belt(returning)
                    and self.packed(returning)
                    and self.knife_home(returning)
                ):
                    self.since = None
                elif self.since is None:
                    self.since = now
                elif now - self.since >= self.config.required_dwell_s - FINAL_TIME_EPS_S:
                    # The seam was already confirmed open before this interval.
                    self._return_terminal = self._evaluate_return(returning, cut=True)

    def step_substep_events(self, scene, dt, sim_time_s):
        from ruabench.task.shared.substep_guards import check_substep_min_z

        if getattr(self, "_return_terminal", None) is not None:
            return
        if not self._substep_lost:
            self._substep_lost = (
                check_substep_min_z(scene, ("plate", "knife", *BANANA_HALVES), 0.65, dt) is not None
            )

        if self._substep_lost:
            return
        # Static bounds are in the same local frame as the substep poses.
        if getattr(self, "parked_since", None) is not None and not self.plate_parked:
            state = scene.read_substep_state(("plate",), dt, sim_time_s)
            state["entities"].update(self._parking_surfaces)
            plate = state["entities"]["plate"]
            if (
                not self.parking_pose_valid(state)
                or not stationary(plate)
                or self._parking_drifted(plate["position"])
            ):
                self.reset_parking()
            else:
                self._observe_parking_load(plate, sim_time_s, self.parking_reference[1])
        if getattr(self, "board_since", None) is not None and not self.board_loaded:
            state = scene.read_substep_state(
                (*BANANA_HALVES, "cutting_board"), dt, sim_time_s, contacts=True
            )
            self._read_centers_of_mass(scene, state["entities"])
            if not self.board_ready(state):
                self.board_since = None
        if getattr(self, "_return_belt", None) is not None:
            names = ("plate", *BANANA_HALVES, "knife", "knife_rack")
            state = scene.read_substep_state(names, dt, sim_time_s)
            entities = state["entities"]
            entities["conveyor"] = self._return_belt
            contacts = knife_rack_contacts(scene.get("knife"))
            entities["knife"].update(
                translate_entity_state(
                    {"support_contact_points_w": {"knife_rack": contacts}}, scene.loader.offset
                )
            )
            if not (self.plate_on_belt(state) and self.packed(state) and self.knife_home(state)):
                self.since = None
            elif self.since is None:
                self.since = sim_time_s
            elif sim_time_s - self.since >= self.config.required_dwell_s - FINAL_TIME_EPS_S:
                # The seam was already confirmed open before this interval.
                self._return_terminal = self._evaluate_return(state, cut=True)

    @staticmethod
    def _read_centers_of_mass(scene, entities):
        for name in BANANA_HALVES:
            half = scene.get(name)
            local_com = half.body.data.body_com_pos_b[half.body_index, 0].tolist()
            entities[name]["center_of_mass_w"] = point(entities[name], local_com)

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
        self._read_centers_of_mass(scene, entities)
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
        self._parking_surfaces = None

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

    def _parking_drifted(self, position):
        reference = self.parking_reference[0]
        return sum((a - b) ** 2 for a, b in zip(position, reference)) > PARK_MAX_DRIFT_M**2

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
        if reference is None or payload != reference[1] or self._parking_drifted(position):
            entities = state["entities"]
            self._parking_surfaces = {
                "table_support": entities["table_support"],
                "conveyor": {"footprint_bounds_w": self.conveyor_footprint(entities)},
            }
            self.parking_reference = (tuple(position), payload)
            self.parked_since = now
            self.parking_load_history.clear()
        if self._observe_parking_load(bowl, now, payload):
            self.plate_parked = now - self.parked_since >= PARK_DWELL_S - 1e-9

    def _observe_parking_load(self, bowl, now, payload):
        history = self.parking_load_history
        if not history or now > history[-1][0]:
            history.append((now, upward_force(bowl, "table_support")))
        # Smooth contact jitter locally so that an impact cannot compensate for
        # insufficient table support later in the dwell.
        averages = support_load_averages(history, now, PARK_LOAD_WINDOW_S)
        if averages is None:
            return False
        if averages[0] < PARK_TABLE_WEIGHT_FRACTION * self.bowl_weight(payload) - 1e-9:
            self.parked_since = None
            return False
        if self.parked_since is None:
            self.parked_since = now
        return True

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
            return ()
        board = entities["cutting_board"]
        knife_parameters = self.specs["knife"].parameters
        left_parameters = self.specs["banana_left"].parameters
        right_parameters = self.specs["banana_right"].parameters
        edge = point(knife, knife_parameters["blade_contact_local_m"])
        seam = point(entities["banana_left"], left_parameters["seam_local_m"])
        other_seam = point(entities["banana_right"], right_parameters["seam_local_m"])
        if not all(self.point_on_board(board, p) for p in (edge, seam, other_seam)):
            return ()
        evidence = release_evidence(
            state, self.paths, knife_parameters, left_parameters, right_parameters
        )
        if not evidence["eligible"]:
            return ()
        self.released = self.cut_complete = True
        self.events.append(
            {"event": "actual_blade_contact", "sim_time_s": state["sim_time_s"], **evidence}
        )
        return (ReleaseConnectionCommand("banana_left", "cut_seam"),)

    def update(self, state, dt):
        commands = []
        if not self.started:
            commands.append(DeviceCommand("conveyor", self.config.belt_speed_m_s))
            self.started = True
        self.update_parking(state)
        self.update_board(state)
        commands.extend(self.update_cut(state))
        if self.cut_complete and cut_seam_connected(state) is False:
            self._return_belt = state["entities"]["conveyor"]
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
        if getattr(self, "_return_terminal", None) is not None:
            return self._return_terminal
        seam = cut_seam_connected(state)
        if seam is False and not self.cut_complete:
            _, metrics = weighted_score(
                TaskStatus.FAILURE, self.subtask_weights, dict.fromkeys(self.subtask_weights, False)
            )
            return TaskResult(TaskStatus.FAILURE, "unauthorized_seam_release", metrics)

        return self._evaluate_return(state, cut=self.cut_complete and seam is False)

    def _evaluate_return(self, state, *, cut):
        left_packed, right_packed = (
            cut and self.half_in_bowl(state, name) for name in BANANA_HALVES
        )
        knife_returned = cut and self.knife_home(state)
        if getattr(self, "_substep_lost", False) or any(
            state["entities"][n]["position"][2] < 0.65
            for n in ("plate", "knife", "banana_left", "banana_right")
        ):
            status, reason = TaskStatus.FAILURE, "object_lost"
        else:
            now = state["sim_time_s"]
            plate_returned = self.plate_on_belt(state)
            if knife_returned and left_packed and right_packed and plate_returned:
                self._return_belt = state["entities"]["conveyor"]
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


class Task(CuttingTask):
    task_id = "W-U01"
