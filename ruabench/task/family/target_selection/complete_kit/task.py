"""Two-arm kit completion: read kit spec, open box, add missing part, close lid.

The box holds one part, either a screw or a washer, in size S (blue) or L (yellow).
A display screen shows the required matching kit pair (e.g. yellow screw + yellow nut)
for the episode. One arm opens the hinged lid; only then may the other arm take the
complementary part (same size, opposite kind) from four spares on the table and put
it in the box. Finally, the lid arm closes the lid and both arms release cleanly.

Which part is in the box and where each spare lies are sampled from the seed.
Progress and the verdict use measured poses, the measured lid angle and
measured finger contacts. Policy stage never decides success.

The stationary configuration is a debugging baseline. The moving variant adds
a dynamic box, a parent-bound passive hinge and measured conveyor support.
"""

from dataclasses import replace
from itertools import product
from math import atan2, dist, isfinite, sqrt
from types import MappingProxyType

import numpy as np

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.core.types import Pose
from ruabench.env.scene.scene_types import VisualCommand
from ruabench.task.base import ContinuousTask, TaskResult, TaskStatus
from ruabench.task.shared.placement import relative_quaternion_transform
from ruabench.task.shared.scoring import measured_progress
from ruabench.task.shared.scoring.score_window import ScoreWindow
from ruabench.task.shared.substep_guards import substep_local_position

KINDS = ("screw", "washer")
SIZES = ("S", "L")
SCREEN_PAGE_BY_SIZE = {"L": 0, "S": 1}
GRASP_DISPLACEMENT_M = 0.015
HACKING_FAILURES = frozenset(
    {
        "spare_taken_before_reveal",
    }
)


def pose(entity):
    return Pose(tuple(entity["position"]), tuple(entity.get("orientation_wxyz", (1, 0, 0, 0))))


def speed(entity):
    return sqrt(sum(v * v for v in entity["velocity"]))


def relative_speed(entity, reference):
    return sqrt(sum((a - b) ** 2 for a, b in zip(entity["velocity"], reference["velocity"])))


def finger_force(entity):
    forces = entity.get("contact_force_n") or {}
    return max(forces.get("left_finger_n", 0.0), forces.get("right_finger_n", 0.0))


def robot_contact_force(entity):
    forces = entity.get("contact_force_n") or {}
    return max(
        forces.get("left_finger_n", 0.0),
        forces.get("right_finger_n", 0.0),
        forces.get("robot_n", 0.0),
    )


def confirmed_grasp(entity):
    """A gripper is actively grasping or pinching this object with finger contact."""
    return bool(entity.get("grasped", False)) or finger_force(entity) > 0.1


def any_robot_contact(entity):
    """Any gripper finger or robot link is contacting this object right now."""
    return bool(entity.get("grasped", False)) or robot_contact_force(entity) > 0.1


touched = any_robot_contact


def _frozen_point(value):
    return None if value is None else tuple(float(v) for v in value)


def _frozen_entity(row):
    """Copy only the immutable scoring inputs out of one substep row."""
    return MappingProxyType(
        {
            "position": tuple(float(v) for v in row["position"]),
            "orientation_wxyz": tuple(
                float(v) for v in row.get("orientation_wxyz", (1.0, 0.0, 0.0, 0.0))
            ),
            "velocity": tuple(float(v) for v in row.get("velocity", (0.0, 0.0, 0.0))),
            "half_size": tuple(float(v) for v in row.get("half_size", (0.0, 0.0, 0.0))),
            "grasped": bool(row.get("grasped", False)),
            "contact_force_n": MappingProxyType(dict(row.get("contact_force_n") or {})),
            "support_contact_n": MappingProxyType(dict(row.get("support_contact_n") or {})),
        }
    )


def complement(kind, size):
    return ("washer" if kind == "screw" else "screw"), size


class KitCompleteTask(ContinuousTask):
    task_id = "B-KIT-COMPLETE-01"
    instruction = instruction_template("B-KIT-COMPLETE-01")
    config_fields = ContinuousTask.config_fields | frozenset(
        {
            "support_arm",
            "pick_arm",
            "kit_part_id",
            "spare_ids",
            "box_id",
            "lid_id",
            "kit_slot_box_m",
            "fill_slot_box_m",
            "spare_slots_m",
            "table_height_m",
            "interior_half_size_m",
            "floor_height_m",
            "rim_height_m",
            "lid_open_angle_rad",
            "lid_closed_angle_rad",
            "lid_follow_lookahead_s",
            "reveal_dwell_s",
            "spare_move_tolerance_m",
            "settled_speed_m_s",
            "lost_height_m",
            "window_s",
            "place_clearance_m",
            "place_clearance_by_kind_m",
            "belt_speed_m_s",
            "conveyor_id",
            "reach_y_m",
            "minimum_travel_m",
            "require_lid_support",
        }
    )

    # ------------------------------------------------------------------ config

    def validate_config(self):
        super().validate_config()
        c = self.config
        if not c.support_arm or not c.pick_arm or c.support_arm == c.pick_arm:
            raise ValueError("lid support and part pick require distinct named arms")
        for name in (
            "table_height_m",
            "floor_height_m",
            "rim_height_m",
            "lid_open_angle_rad",
            "reveal_dwell_s",
            "spare_move_tolerance_m",
            "settled_speed_m_s",
            "lost_height_m",
            "place_clearance_m",
        ):
            try:
                as_float(c[name], name, positive=True)
            except ValueError:
                raise ValueError(f"{name} must be positive and finite") from None
        lid_closed = c.get("lid_closed_angle_rad", 0.08)
        if (
            (
                not isinstance(lid_closed, (int, float, np.integer, np.floating))
                or isinstance(lid_closed, (bool, np.bool_))
            )
            or not isfinite(lid_closed)
            or not 0 < lid_closed < c.lid_open_angle_rad
        ):
            raise ValueError(
                "lid_closed_angle_rad must be positive, finite and below lid_open_angle_rad"
            )
        lookahead = c.get("lid_follow_lookahead_s", 0.0)
        if (
            (
                not isinstance(lookahead, (int, float, np.integer, np.floating))
                or isinstance(lookahead, (bool, np.bool_))
            )
            or not isfinite(lookahead)
            or lookahead < 0
        ):
            raise ValueError("lid_follow_lookahead_s must be finite and nonnegative")
        if c.rim_height_m <= c.floor_height_m:
            raise ValueError("box rim must be above the box floor")
        clearances = c.get("place_clearance_by_kind_m", {})
        if not hasattr(clearances, "items") or any(
            kind not in KINDS
            or (
                not isinstance(value, (int, float, np.integer, np.floating))
                or isinstance(value, (bool, np.bool_))
            )
            or not isfinite(value)
            or value <= 0
            for kind, value in clearances.items()
        ):
            raise ValueError(
                "place_clearance_by_kind_m needs positive finite values for known kinds"
            )
        window = c.get("window_s")
        if window is not None and (
            (
                not isinstance(window, (int, float, np.integer, np.floating))
                or isinstance(window, (bool, np.bool_))
            )
            or not isfinite(window)
            or window <= 0
        ):
            raise ValueError("window_s must be positive and finite when set")
        for name, length in (
            ("kit_slot_box_m", 2),
            ("fill_slot_box_m", 2),
            ("interior_half_size_m", 2),
        ):
            values = c[name]
            if len(values) != length or any(
                (
                    not isinstance(v, (int, float, np.integer, np.floating))
                    or isinstance(v, (bool, np.bool_))
                )
                or not isfinite(v)
                for v in values
            ):
                raise ValueError(f"{name} requires {length} finite coordinates")
        if min(c.interior_half_size_m) <= 0:
            raise ValueError("box interior must have positive size")
        spares = list(c.spare_ids)
        if len(spares) != 4 or len(set(spares)) != 4 or c.kit_part_id in spares:
            raise ValueError("task needs four distinct spares and a separate kit part")
        if len(c.spare_slots_m) != len(spares) or any(len(s) != 2 for s in c.spare_slots_m):
            raise ValueError("each spare needs one table slot (x, y)")
        roles = {e.entity_id: e.role for e in self.definitions}
        belt_speed = c.get("belt_speed_m_s", 0)
        if (
            (
                not isinstance(belt_speed, (int, float, np.integer, np.floating))
                or isinstance(belt_speed, (bool, np.bool_))
            )
            or not isfinite(belt_speed)
            or belt_speed < 0
        ):
            raise ValueError("belt speed must be finite and nonnegative")
        moving = belt_speed > 0
        expected = {
            c.box_id: "movable_container" if moving else "static",
            c.lid_id: "mechanism",
            c.kit_part_id: "movable",
        }
        if moving:
            expected[c.conveyor_id] = "conveyor"
            if window is None or not isfinite(c.belt_speed_m_s):
                raise ValueError("moving kits require finite belt speed and a deadline")
            bounds = c.reach_y_m
            if len(bounds) != 2 or not all(isfinite(v) for v in bounds) or bounds[0] >= bounds[1]:
                raise ValueError("reach_y_m requires ordered finite bounds")
            if not bounds[0] <= self.spec(c.box_id).position[1] < bounds[1]:
                raise ValueError("box must start inside the work window")
            if self.spec(c.lid_id).parameters.get("hinge_parent") != c.box_id:
                raise ValueError("moving lid must be physically bound to its box")
            travel = c.get("minimum_travel_m", 0)
            if (
                (
                    not isinstance(travel, (int, float, np.integer, np.floating))
                    or isinstance(travel, (bool, np.bool_))
                )
                or not isfinite(travel)
                or not 0 < travel < bounds[1] - self.spec(c.box_id).position[1]
            ):
                raise ValueError("minimum_travel_m must fit inside the work window")
        expected.update({s: "movable" for s in spares})
        if any(roles.get(name) != role for name, role in expected.items()):
            raise ValueError("box, lid, kit part and spares must have their declared roles")
        screen = next((e for e in self.definitions if e.entity_id == "order_screen"), None)
        if screen is not None:
            if screen.role != "static":
                raise ValueError("order_screen must have role static")
            if screen.parameters.get("order_page_count", 0) < len(SIZES):
                raise ValueError("order_screen must provide at least one page per kit size")
        types = {self.part_type(s) for s in spares}
        if types != {(k, s) for k in KINDS for s in SIZES}:
            raise ValueError("spares must be exactly one of each kind and size")

    def _ensure_spec_cache(self):
        if getattr(self, "_spec_cache_defs", None) is not self.definitions:
            self._spec_by_id = {e.entity_id: e for e in self.definitions}
            self._spec_cache_defs = self.definitions
            self._vertex_cache = {}

    def spec(self, entity_id):
        self._ensure_spec_cache()
        try:
            return self._spec_by_id[entity_id]
        except KeyError:
            raise StopIteration(entity_id) from None

    def part_type(self, entity_id):
        parameters = self.spec(entity_id).parameters
        kind, size = parameters.get("kit_kind"), parameters.get("kit_size")
        if kind not in KINDS or size not in SIZES:
            raise ValueError(f"{entity_id} must declare kit_kind and kit_size")
        return kind, size

    # ---------------------------------------------------------------- sampling

    def sample_episode(self, seed):
        super().sample_episode(seed)
        c = self.config
        spares = list(c.spare_ids)
        # 1. Which of the four part types is already in the box.
        source = self.spec(self.rng.choice(spares))
        present = (source.parameters["kit_kind"], source.parameters["kit_size"])
        needed_type = complement(*present)
        needed = next(s for s in spares if self.part_type(s) == needed_type)
        # 2. Which table slot each spare lies in.
        slots = [tuple(s) for s in c.spare_slots_m]
        self.rng.shuffle(slots)
        box = self.spec(c.box_id).position
        placed = {}
        for spare, slot in zip(spares, slots):
            half_z = self.spec(spare).parameters["half_size"][2]
            placed[spare] = (slot[0], slot[1], c.table_height_m + half_z + 0.002)
        kit_half_z = source.parameters["half_size"][2]
        box_orientation = tuple(
            self.spec(c.box_id).parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
        )
        placed[c.kit_part_id] = Pose(tuple(box), box_orientation).apply(
            (
                c.kit_slot_box_m[0],
                c.kit_slot_box_m[1],
                c.floor_height_m + kit_half_z + 0.002,
            )
        )
        # The kit part takes the model of the sampled type, keeping its own
        # task-side parameters such as contact declarations.
        own = dict(self.spec(c.kit_part_id).parameters)
        for key in (
            "usd_path",
            "half_size",
            "parts",
            "mass_kg",
            "grasp_local_offset_m",
            "kit_kind",
            "kit_size",
            "kit_collision_vertices_m",
        ):
            if key in source.parameters:
                own[key] = source.parameters[key]
            else:
                own.pop(key, None)
        own["initial_orientation_wxyz"] = box_orientation
        self.definitions = tuple(
            replace(
                e,
                position=placed.get(e.entity_id, e.position),
                **(
                    {"asset_id": source.asset_id, "parameters": own}
                    if e.entity_id == c.kit_part_id
                    else {}
                ),
            )
            for e in self.definitions
        )
        if c.get("belt_speed_m_s", 0) > 0:
            self.definitions = tuple(
                replace(e, parameters={**e.parameters, "speed_m_s": c.belt_speed_m_s})
                if e.entity_id == c.conveyor_id
                else e
                for e in self.definitions
            )
        self._spec_cache_defs = None
        self.belt_marks = next(
            (
                e.parameters.get("parts", ())
                for e in self.definitions
                if e.entity_id == "belt_marks"
            ),
            (),
        )
        screen = next((e for e in self.definitions if e.entity_id == "order_screen"), None)
        self.order_page_count = int(screen.parameters.get("order_page_count", 0)) if screen else 0
        self.origins = {e.entity_id: e.position for e in self.definitions}
        self.present_type = present
        self.needed_id = needed
        # Recorded for reproduction only; never exposed through state_fields.
        self.sampled["kit"] = {
            "present": list(present),
            "needed": needed,
            "spare_slots": {s: list(placed[s][:2]) for s in spares},
        }
        self.reset_state()

    def reset_state(self):
        self._lost_height = float(self.config.lost_height_m)
        self._monitored_parts = (*self.config.spare_ids, self.config.kit_part_id)
        self._next_snapshot_s = 0.0
        self._substeps = 1
        self._placement_active = False
        self._moving_box = self.config.box_id if self.config.get("belt_speed_m_s", 0) > 0 else None
        self.process = {
            "stage": "closed",
            "revealed": False,
            "open_s": 0.0,
            "delivered": False,
            "lid_closed": False,
            "failure": "",
        }
        self.success_since = None
        self._terminal_result = None
        self._terminal_subtasks = None
        self.unsupported_since = None
        self._last_lid_break_s = None
        self.lid_unsupported_since = None
        self.last_visual_s = -1.0
        self.needed_grasped = False
        self.failure_reasons = []
        self._screen_page_shown = None

    def state_fields(self):
        # The needed part is deliberately absent: it must be read from the box.
        return {"process": dict(self.process)}

    # --------------------------------------------------------------- screen UI

    def _order_screen_commands(self, *, force=False):
        if not getattr(self, "order_page_count", 0):
            return ()
        size = self.present_type[1]
        page = SCREEN_PAGE_BY_SIZE[size]
        if not force and self._screen_page_shown == page:
            return ()
        self._screen_page_shown = page
        u0 = page / self.order_page_count
        u1 = (page + 1) / self.order_page_count
        return (
            VisualCommand(
                "order_screen",
                "order_page",
                mesh_uvs=((u0, 0), (u1, 0), (u1, 1), (u0, 1)),
            ),
        )

    def visual_commands_at_reset(self, state):
        return self._order_screen_commands(force=True)

    def visual_commands_at_capture(self, state):
        return self._order_screen_commands(force=True)

    # ----------------------------------------------------------------- judging

    def _cached_local_vertices(self, item, item_id=None) -> tuple[np.ndarray, float]:
        self._ensure_spec_cache()
        if item_id is not None:
            spec = self.spec(item_id)
            params = spec.parameters
            vertices = params.get("kit_collision_vertices_m")
            if vertices:
                key = ("v", item_id, id(spec), id(vertices), len(vertices))
                cached = self._vertex_cache.get(key)
                if cached is None:
                    arr = np.asarray(vertices, dtype=np.float64)
                    radius = float(np.linalg.norm(arr, axis=1).max()) if len(arr) else 0.0
                    cached = (arr, radius)
                    self._vertex_cache[key] = cached
                return cached
            parts_raw = params.get("parts", ())
            collision_parts = [p for p in parts_raw if p.get("collision", True)]
            if collision_parts:
                key = ("p", item_id, id(spec), id(parts_raw), len(parts_raw))
                cached = self._vertex_cache.get(key)
                if cached is None:
                    pts = [
                        tuple(
                            o + s * h
                            for o, s, h in zip(
                                part.get("position", (0, 0, 0)), signs, part["half_size"]
                            )
                        )
                        for part in collision_parts
                        for signs in product((-1, 1), repeat=3)
                    ]
                    arr = np.asarray(pts, dtype=np.float64)
                    radius = float(np.linalg.norm(arr, axis=1).max()) if len(arr) else 0.0
                    cached = (arr, radius)
                    self._vertex_cache[key] = cached
                return cached
        half_size = tuple(float(v) for v in item["half_size"])
        key = ("fb", half_size)
        cached = self._vertex_cache.get(key)
        if cached is None:
            pts = [
                tuple(s * h for s, h in zip(signs, half_size))
                for signs in product((-1, 1), repeat=3)
            ]
            arr = np.asarray(pts, dtype=np.float64)
            radius = float(np.linalg.norm(arr, axis=1).max()) if len(arr) else 0.0
            cached = (arr, radius)
            self._vertex_cache[key] = cached
        return cached

    def _box_limits(self):
        c = self.config
        hx, hy = c.interior_half_size_m
        return hx, hy, c.floor_height_m, c.rim_height_m

    def inside_box(self, item, box, item_id=None, *, limits=None):
        hx, hy, floor, rim = self._box_limits() if limits is None else limits
        rel_pos, rel_rot = relative_quaternion_transform(item, box)
        if not (abs(rel_pos[0]) <= hx and abs(rel_pos[1]) <= hy):
            return False
        vx, vy = hx + 0.015, hy + 0.015
        verts, radius = self._cached_local_vertices(item, item_id)
        z_lo, z_hi = floor - 0.010, rim + 0.018
        if (
            rel_pos[0] < -vx - radius - 1e-6
            or rel_pos[0] > vx + radius + 1e-6
            or rel_pos[1] < -vy - radius - 1e-6
            or rel_pos[1] > vy + radius + 1e-6
            or rel_pos[2] < z_lo - radius - 1e-6
            or rel_pos[2] > z_hi + radius + 1e-6
        ):
            return False
        pts = verts @ rel_rot.T + rel_pos
        return bool(
            (pts[:, 0] >= -vx).all()
            and (pts[:, 0] <= vx).all()
            and (pts[:, 1] >= -vy).all()
            and (pts[:, 1] <= vy).all()
            and (pts[:, 2] >= z_lo).all()
            and (pts[:, 2] <= z_hi).all()
        )

    def wrong_part_intrudes_box(self, item, box, item_id=None, *, limits=None):
        """True if an unheld wrong part rests inside or intrudes into the box cavity."""
        hx, hy, floor, rim = self._box_limits() if limits is None else limits
        rel_pos, rel_rot = relative_quaternion_transform(item, box)
        if (
            abs(rel_pos[0]) <= hx
            and abs(rel_pos[1]) <= hy
            and floor - 0.01 <= rel_pos[2] <= rim + 0.01
        ):
            return True
        verts, radius = self._cached_local_vertices(item, item_id)
        z_lo, z_hi = floor - 0.006, rim + 0.005
        if (
            rel_pos[0] < -hx - radius - 1e-6
            or rel_pos[0] > hx + radius + 1e-6
            or rel_pos[1] < -hy - radius - 1e-6
            or rel_pos[1] > hy + radius + 1e-6
            or rel_pos[2] < z_lo - radius - 1e-6
            or rel_pos[2] > z_hi + radius + 1e-6
        ):
            return False
        pts = verts @ rel_rot.T + rel_pos
        if (
            (pts[:, 0] >= -hx).all()
            and (pts[:, 0] <= hx).all()
            and (pts[:, 1] >= -hy).all()
            and (pts[:, 1] <= hy).all()
            and (pts[:, 2] >= z_lo).all()
            and (pts[:, 2] <= z_hi).all()
        ):
            return True
        inset_x = max(0.0, hx - 0.005)
        inset_y = max(0.0, hy - 0.005)
        rim_in = rim - 0.005
        return bool(
            (
                (np.abs(pts[:, 0]) <= inset_x)
                & (np.abs(pts[:, 1]) <= inset_y)
                & (pts[:, 2] >= z_lo)
                & (pts[:, 2] <= rim_in)
            ).any()
        )

    def _record_failure(self, reason):
        if reason not in self.failure_reasons:
            self.failure_reasons.append(reason)
        current = self.process["failure"]
        if not current:
            self.process["failure"] = reason
        elif current not in HACKING_FAILURES and reason in HACKING_FAILURES:
            self.process["failure"] = reason

    @staticmethod
    def _live_lid_angle(lid, dt):
        # A moving hinge follows its parent, just as in Hinge.get_state().
        parent = getattr(lid, "parent_body", None)
        if parent is None:
            return lid.read_substep_hinge(dt)[0]
        pos, quat, *_ = parent.read_substep_kinematics(dt)
        base = Pose(tuple(pos), tuple(quat)).compose(lid.parent_relative_pose)
        pos, quat, *_ = lid.read_substep_kinematics(dt)
        w, *xyz = Pose(tuple(pos), tuple(quat)).relative_to(base).orientation_wxyz
        projection = sum(a * b for a, b in zip(xyz, lid.definition.axis))
        return 2 * atan2(-projection if w < 0 else projection, abs(w))

    def _outside_window(self, y):
        bounds = self.config.reach_y_m
        return not bounds[0] <= y < max(float(bounds[1]), 0.50)

    def _track_support(self, supported, now):
        self.unsupported_since = (
            None
            if supported
            else (now if self.unsupported_since is None else self.unsupported_since)
        )
        if self.unsupported_since is not None and now - self.unsupported_since >= 0.8 - 1e-9:
            self._record_failure("box_left_conveyor")

    def step_substep_events(self, scene, dt, sim_time_s):
        if self.process["failure"] or self._terminal_result is not None:
            return
        pos = substep_local_position(scene, self._moving_box, dt) if self._moving_box else None
        if pos is not None and pos[2] < self._lost_height:
            self._record_failure("box_lost")
            return
        # Check the cheap position samples first. Read full contacts and
        # collision geometry only once a spare has moved or delivery started.
        for name in self._monitored_parts:
            part = substep_local_position(scene, name, dt)
            if part is None:
                continue
            if part[2] < self._lost_height:
                self._record_failure("part_lost")
                return
            if (
                not self._placement_active
                and name != self.config.kit_part_id
                and dist(part, self.origins[name]) >= GRASP_DISPLACEMENT_M
            ):
                self._placement_active = True
        p, c = self.process, self.config
        if self._substeps == 1 and not p["revealed"]:
            angle = self._live_lid_angle(scene.get(c.lid_id), dt)
            if angle < min(float(c.lid_open_angle_rad), 0.80):
                self._last_lid_break_s = sim_time_s
        # At 200 Hz update consumes a pose one step later. The last pose
        # in this batch therefore belongs to the next ordinary update.
        if sim_time_s + dt > self._next_snapshot_s + 1e-9:
            return

        active = self._placement_active or self.success_since is not None
        names = (
            (c.box_id, c.lid_id, *self._monitored_parts) if active else (c.box_id, c.kit_part_id)
        )
        rows = scene.read_substep_state(names, dt, sim_time_s)["entities"]
        box = rows[c.box_id]
        supported = not self._moving_box or box["support_contact_n"].get(c.conveyor_id, 0) > 0.1
        if self._moving_box:
            self._track_support(supported, sim_time_s)
        if pos is not None and self._outside_window(pos[1]):
            self._record_failure("window_missed")
        angle = self._live_lid_angle(scene.get(c.lid_id), dt)
        if not p["failure"] and self._substeps > 1 and not p["revealed"]:
            self._advance_reveal(angle, dt, sim_time_s)
        if active:
            self._score_parts(rows, angle, supported, sim_time_s)
        elif not p["failure"]:
            # The original part must remain in the box even before reveal.
            kit = rows[c.kit_part_id]
            if not confirmed_grasp(kit) and not self.inside_box(kit, box, c.kit_part_id):
                self._record_failure("kit_part_removed")

    # ------------------------------------------------------------ score window

    def begin_score_window(self, length):
        """Batch scoring-only substep events; no hook here feeds physics."""
        if self.process["failure"] or self._terminal_result is not None:
            return None
        return ScoreWindow(self, length, self._read_kit_substep, self._apply_kit_window)

    def _read_kit_substep(self, scene, dt, now):
        """Own only this substep's scalars and rows; never keep the scene."""
        if self.process["failure"] or self._terminal_result is not None:
            return None
        c = self.config
        pos = _frozen_point(
            substep_local_position(scene, self._moving_box, dt) if self._moving_box else None
        )
        parts = {
            name: _frozen_point(substep_local_position(scene, name, dt))
            for name in self._monitored_parts
        }
        # At 200 Hz update consumes a pose one step later, so the last pose in
        # the batch belongs to the next ordinary update and only needs guards.
        late = now + dt > self._next_snapshot_s + 1e-9
        angle = None
        if self._substeps == 1 and not self.process["revealed"]:
            angle = self._live_lid_angle(scene.get(c.lid_id), dt)
        if late:
            return {"now": now, "box": pos, "parts": parts, "rows": None, "angle": angle}
        names = (c.box_id, c.lid_id, *self._monitored_parts)
        rows = scene.read_substep_state(names, dt, now)["entities"]
        frozen = {name: _frozen_entity(rows[name]) for name in names}
        if angle is None:
            angle = self._live_lid_angle(scene.get(c.lid_id), dt)
        return {
            "now": now,
            "box": pos,
            "parts": parts,
            "rows": MappingProxyType(frozen),
            "angle": angle,
        }

    def _apply_kit_window(self, frames, dt):
        for frame in frames:
            if frame is None or self.process["failure"] or self._terminal_result is not None:
                break
            self._kit_substep_frame(frame, dt)

    def _kit_substep_frame(self, frame, dt):
        """Replay one cached 5 ms observation in the original 200 Hz order."""
        now = frame["now"]
        p, c = self.process, self.config
        pos = frame["box"]
        if pos is not None and pos[2] < self._lost_height:
            self._record_failure("box_lost")
            return
        # Cheap position samples first. Full contacts and collision geometry
        # stay deferred until a spare has moved or delivery started.
        for name in self._monitored_parts:
            part = frame["parts"][name]
            if part is None:
                continue
            if part[2] < self._lost_height:
                self._record_failure("part_lost")
                return
            if (
                not self._placement_active
                and name != c.kit_part_id
                and dist(part, self.origins[name]) >= GRASP_DISPLACEMENT_M
            ):
                self._placement_active = True
        if self._substeps == 1 and not p["revealed"]:
            angle = frame["angle"]
            if angle is not None and angle < min(float(c.lid_open_angle_rad), 0.80):
                self._last_lid_break_s = now
        rows = frame["rows"]
        if rows is None:
            return
        active = self._placement_active or self.success_since is not None
        box = rows[c.box_id]
        supported = not self._moving_box or box["support_contact_n"].get(c.conveyor_id, 0) > 0.1
        if self._moving_box:
            self._track_support(supported, now)
        if pos is not None and self._outside_window(pos[1]):
            self._record_failure("window_missed")
        angle = frame["angle"]
        if not p["failure"] and self._substeps > 1 and not p["revealed"]:
            self._advance_reveal(angle, dt, now)
        if active:
            self._score_parts(rows, angle, supported, now)
        elif not p["failure"]:
            kit = rows[c.kit_part_id]
            if not confirmed_grasp(kit) and not self.inside_box(kit, box, c.kit_part_id):
                self._record_failure("kit_part_removed")

    def update(self, state, dt):
        if (
            (
                not isinstance(dt, (int, float, np.integer, np.floating))
                or isinstance(dt, (bool, np.bool_))
            )
            or not isfinite(dt)
            or dt < 0
        ):
            raise ValueError("dt must be finite and nonnegative")
        if dt == 0 or self.process["failure"] or self._terminal_result is not None:
            return ()
        c, p = self.config, self.process
        entities, now = state["entities"], state["sim_time_s"]
        self._next_snapshot_s = now + dt
        self._substeps = getattr(self, "_ruabench_decimated_substeps", 1)
        box, lid = entities[c.box_id], entities[c.lid_id]
        visuals = ()
        moving = c.get("belt_speed_m_s", 0) > 0
        supported = True
        if moving:
            support = box.get("support_contact_n")
            if support is None:
                raise ValueError("moving box requires measured conveyor support")
            supported = support.get(c.conveyor_id, 0) > 0.1
            self._track_support(supported, now)
            if box["position"][2] < c.lost_height_m:
                self._record_failure("box_lost")
            if self._outside_window(box["position"][1]):
                self._record_failure("window_missed")
            if self.belt_marks and now - self.last_visual_s >= 0.05:
                shift = (c.belt_speed_m_s * now) % 0.04
                visuals = tuple(
                    VisualCommand(
                        "belt_marks",
                        part["name"],
                        translation=(
                            part["position"][0],
                            part["position"][1] + shift,
                            part["position"][2],
                        ),
                    )
                    for part in self.belt_marks
                )
                self.last_visual_s = now

        conveyor_failed = bool(p["failure"])
        if not conveyor_failed and not p["revealed"]:
            self._advance_reveal(lid["angle_rad"], dt / self._substeps, now)
        self._score_parts(entities, lid["angle_rad"], supported, now)
        return (*visuals, *self._order_screen_commands(force=False))

    def _advance_reveal(self, angle, dt, now):
        c, p = self.config, self.process
        open_now = angle >= min(float(c.lid_open_angle_rad), 0.80)
        # Only the uninterrupted tail of this scoring interval may count.
        if self._last_lid_break_s is not None:
            p["open_s"] = max(0.0, min(dt, now - self._last_lid_break_s)) if open_now else 0.0
            self._last_lid_break_s = None
        else:
            p["open_s"] = p["open_s"] + dt if open_now else 0.0
        if p["open_s"] >= c.reveal_dwell_s - 1e-9:
            p.update(revealed=True, stage="revealed")

    def _score_parts(self, entities, angle, supported, now):
        c, p = self.config, self.process
        box, lid = entities[c.box_id], entities[c.lid_id]
        kit = entities[c.kit_part_id]
        spares = tuple(c.spare_ids)
        limits = self._box_limits()
        kit_inside = None
        if not p["failure"]:
            for spare in spares:
                item = entities[spare]
                if item["position"][2] < c.lost_height_m:
                    self._record_failure("part_lost")
                if not p["revealed"] and sqrt(
                    sum((item["position"][i] - self.origins[spare][i]) ** 2 for i in range(3))
                ) > max(c.spare_move_tolerance_m, 0.03):
                    self._record_failure("spare_taken_before_reveal")
                if (
                    spare != self.needed_id
                    and not confirmed_grasp(item)
                    and self.wrong_part_intrudes_box(item, box, spare, limits=limits)
                ):
                    self._record_failure("wrong_part_in_box")
            if kit["position"][2] < c.lost_height_m:
                self._record_failure("part_lost")
            elif not confirmed_grasp(kit):
                kit_inside = self.inside_box(kit, box, c.kit_part_id, limits=limits)
                if not kit_inside:
                    self._record_failure("kit_part_removed")
            self.lid_unsupported_since = None

        self._refresh_delivery(entities, angle, limits, kit_inside)

        window = c.get("window_s")
        if window is not None and now >= max(float(window), 28.0):
            self._record_failure("window_missed")

        if p["failure"]:
            self.success_since = None
        else:
            # The 200 Hz evaluator terminalizes on the sample where the hold
            # duration is reached, even if a fresh 5 ms contact arrived with
            # that same sample (the contact only affects the next update).
            # Lock that first terminal before recomputing readiness so a touch
            # later inside this 20 Hz batch cannot erase it.
            if (
                self.success_since is not None
                and now - self.success_since >= c.required_dwell_s - 1e-9
            ):
                self._terminal_result = (
                    TaskStatus.SUCCESS,
                    "kit_completed",
                    self._metrics_for(entities, angle, now),
                )
                self._terminal_subtasks = self._subtask_fractions(entities)
                return
            ready = (
                p["lid_closed"]
                and not any_robot_contact(box)
                and not any_robot_contact(lid)
                and not any(any_robot_contact(entities[s]) for s in spares)
            )
            if self._moving_box:
                ready = (
                    ready
                    and supported
                    and box["position"][1] - self.origins[c.box_id][1]
                    >= c.get("minimum_travel_m", 0)
                )
            self.success_since = (
                (now if self.success_since is None else self.success_since) if ready else None
            )

    def _refresh_delivery(self, entities, lid_angle, limits, kit_inside=None):
        c, p = self.config, self.process
        box, kit = entities[c.box_id], entities[c.kit_part_id]
        needed = entities[self.needed_id]
        if p["revealed"] and confirmed_grasp(needed):
            needed_moved = sqrt(
                sum(
                    (needed["position"][i] - self.origins[self.needed_id][i]) ** 2 for i in range(3)
                )
            )
            if needed_moved >= GRASP_DISPLACEMENT_M:
                self.needed_grasped = True

        delivered = (
            p["revealed"]
            and not any_robot_contact(needed)
            and relative_speed(needed, box) <= c.settled_speed_m_s
            and self.inside_box(needed, box, self.needed_id, limits=limits)
            and not any_robot_contact(kit)
            and relative_speed(kit, box) <= c.settled_speed_m_s
            and (
                self.inside_box(kit, box, c.kit_part_id, limits=limits)
                if kit_inside is None
                else kit_inside
            )
        )
        lid_closed_angle = max(float(c.get("lid_closed_angle_rad", 0.08)), 0.18)
        closed_now = abs(lid_angle) <= lid_closed_angle
        p["delivered"] = delivered
        p["lid_closed"] = bool(delivered and closed_now)
        if delivered and closed_now:
            p["stage"] = "lid_closed"
        elif delivered:
            p["stage"] = "delivered"
        elif p["revealed"] and confirmed_grasp(needed):
            p["stage"] = "filling"

    def _metrics_for(self, entities, lid_angle, now):
        p = self.process
        metrics = {
            "revealed": float(p["revealed"]),
            "delivered": float(p["delivered"]),
            "lid_closed": float(p["lid_closed"]),
            "lid_angle_rad": float(lid_angle),
        }
        if self.config.get("belt_speed_m_s", 0) > 0:
            box = entities[self.config.box_id]
            metrics.update(
                box_travel_m=float(box["position"][1] - self.origins[self.config.box_id][1]),
                conveyor_support_n=float(box["support_contact_n"].get(self.config.conveyor_id, 0)),
                window_remaining_s=float(max(float(self.config.window_s), 28.0) - now),
            )
        return metrics

    @measured_progress
    def evaluate(self, state):
        p = self.process
        if self._terminal_result is not None:
            status, reason, metrics = self._terminal_result
            return TaskResult(status, reason, dict(metrics))
        metrics = self._metrics_for(
            state["entities"],
            state["entities"][self.config.lid_id]["angle_rad"],
            state["sim_time_s"],
        )
        if p["failure"]:
            return TaskResult(TaskStatus.FAILURE, p["failure"], metrics)
        if (
            self.success_since is not None
            and state["sim_time_s"] - self.success_since >= self.config.required_dwell_s - 1e-9
        ):
            self._terminal_result = (
                TaskStatus.SUCCESS,
                "kit_completed",
                dict(metrics),
            )
            self._terminal_subtasks = self._subtask_fractions(state["entities"])
            return TaskResult(TaskStatus.SUCCESS, "kit_completed", metrics)
        return TaskResult(TaskStatus.RUNNING, metrics=metrics)

    subtask_weights = {
        "kit_revealed": 20,
        "needed_grasped": 15,
        "missing_part_delivered": 35,
        "completed_kit_closed": 20,
        "native": 10,
    }

    def _subtask_fractions(self, entities):
        c, p = self.config, self.process
        closed_and_released = (
            bool(p["delivered"])
            and bool(p["lid_closed"])
            and not any_robot_contact(entities[c.box_id])
            and not any_robot_contact(entities[c.lid_id])
            and not any_robot_contact(entities[c.kit_part_id])
            and not any(any_robot_contact(entities[s]) for s in c.spare_ids)
        )
        return {
            "kit_revealed": (20, 1.0 if p["revealed"] else 0.0),
            "needed_grasped": (15, 1.0 if self.needed_grasped else 0.0),
            "missing_part_delivered": (35, 1.0 if p["delivered"] else 0.0),
            "completed_kit_closed": (20, 1.0 if closed_and_released else 0.0),
        }

    def subtask_progress(self, state, result):
        """PR #162 subtask_score contract: {name: (weight, fraction)} with sum(weights) == 90."""
        if result.status == TaskStatus.FAILURE and result.reason in HACKING_FAILURES:
            return {
                "kit_revealed": (20, 0.0),
                "needed_grasped": (15, 0.0),
                "missing_part_delivered": (35, 0.0),
                "completed_kit_closed": (20, 0.0),
            }
        if self._terminal_subtasks is not None:
            return self._terminal_subtasks
        return self._subtask_fractions(state["entities"])
