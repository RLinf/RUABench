"""Fixed-receiver distillation with blue distillate and a physically seated snuffer.

L-DISTILL-01 process. Process state is integrated on every physics step; offline
evaluation pauses that clock only while waiting for policy planning.
"""

from collections import deque
from dataclasses import replace
from functools import cached_property
from itertools import product
from math import cos, degrees, exp, isfinite, pi, radians, sin, sqrt

import numpy as np

from ruabench.core.language import instruction_template
from ruabench.core.layout import Region2D
from ruabench.core.types import Pose
from ruabench.env.scene.physics.contacts import is_contact_grasped
from ruabench.env.scene.scene_types import VisualCommand
from ruabench.task.base import ContinuousTask, TaskResult, TaskStatus
from ruabench.task.family.reactive_control.collect_distillate.geometry import (
    liquid_entry_mesh_points,
    receiver_capacity_ml,
    volume_to_height_m,
)
from ruabench.task.family.reactive_control.collect_distillate.model import (
    DistillationShutdownModel,
)
from ruabench.task.family.reactive_control.collect_distillate.snuffer_visuals import (
    snuffer_flame_meshes,
)
from ruabench.task.family.reactive_control.collect_distillate.visuals import (
    process_visual_state,
)
from ruabench.task.shared.dwell import continuous_hold, duration_reached
from ruabench.task.shared.placement import robot_contact_force
from ruabench.task.shared.scoring import score_subtasks

SEGMENTS = {
    "0": "abcdef",
    "1": "bc",
    "2": "abdeg",
    "3": "abcdg",
    "4": "bcfg",
    "5": "acdfg",
    "6": "acdefg",
    "7": "abc",
    "8": "abcdefg",
    "9": "abcdfg",
    " ": "",
    "-": "g",
}


def cap_seating(
    cap,
    lamp,
    *,
    ledge_m=0.014,
    collar_top_m=0.098,
    xy_tolerance_m=0.0025,
    height_tolerance_m=0.003,
    opening=None,
):
    """Coverage requires upright cavity alignment AND real lamp contact.

    The mouth stays below the wick-holder top; the internal annular ledge
    rests on its collar.  Being nearby, touching a sidewall, or pressing the
    top of a solid object against a flame does not count as covering.
    """
    rotation = np.asarray(cap["rotation"], dtype=float)
    if (
        rotation.shape != (3, 3)
        or not np.all(np.isfinite(rotation))
        or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=1e-5, atol=1e-5)
        or np.linalg.det(rotation) <= 0
    ):
        return dict(
            covered=False,
            aligned=False,
            contact_n=0.0,
            xy_error_m=float("nan"),
            height_error_m=float("nan"),
            upright_cosine=float("nan"),
        )
    center = np.asarray(cap["position"], dtype=float) + rotation @ np.array([0.0, 0.0, ledge_m])
    target = np.asarray(lamp["position"], dtype=float) + np.array([0.0, 0.0, collar_top_m])
    error = center - target
    contact = float(cap.get("support_contact_n", {}).get("lamp", 0.0))
    opening_margin = xy_tolerance_m - float(np.linalg.norm(error[:2]))
    if opening is not None:
        # The wick must pass through the entire finite-thickness polygonal
        # aperture. A tilted circular cylinder cuts each cap-local plane in an
        # ellipse, so a center-distance gate cannot express actual clearance.
        lamp_rotation = np.asarray(lamp.get("rotation", np.eye(3)), dtype=float)
        if lamp_rotation.shape != (3, 3) or not np.all(np.isfinite(lamp_rotation)):
            return dict(
                covered=False,
                aligned=False,
                contact_n=contact,
                xy_error_m=float(np.linalg.norm(error[:2])),
                height_error_m=float(error[2]),
                upright_cosine=float(rotation[2, 2]),
            )
        wick_axis = rotation.T @ lamp_rotation[:, 2]
        wick_origin = rotation.T @ (
            np.asarray(lamp["position"])
            + lamp_rotation[:, 2] * collar_top_m
            - np.asarray(cap["position"])
        )
        opening_margin = float("nan")
        if (
            np.all(np.isfinite(wick_origin))
            and np.all(np.isfinite(wick_axis))
            and wick_axis[2] > 1e-6
            and np.allclose(lamp_rotation.T @ lamp_rotation, np.eye(3), rtol=1e-5, atol=1e-5)
            and np.linalg.det(lamp_rotation) > 0
        ):
            angles = np.arange(opening["sides"]) * (2 * np.pi / opening["sides"])
            normals = np.column_stack((np.cos(angles), np.sin(angles)))
            slope = wick_axis[:2] / wick_axis[2]
            heights = np.asarray([opening["low_m"], opening["high_m"]])
            centers = wick_origin[:2] + (heights - wick_origin[2])[:, None] * slope
            support = opening["wick_radius_m"] * np.sqrt(1 + (normals @ slope) ** 2)
            if opening.get("wick_sides") is not None:
                # Preserve the authored prism rather than a circumscribing
                # cylinder, which can erase genuine micron-scale clearance.
                phi = np.arange(opening["wick_sides"]) * (2 * np.pi / opening["wick_sides"])
                ring = opening["wick_radius_m"] * np.column_stack(
                    (np.cos(phi), np.sin(phi), np.zeros_like(phi))
                )
                ring = ring @ (rotation.T @ lamp_rotation).T
                section = ring[:, :2] - ring[:, 2, None] * slope
                support = np.max(section @ normals.T, axis=0)
            opening_margin = float(
                np.min(opening["aperture_radius_m"] - np.max(centers @ normals.T, axis=0) - support)
            )
    aligned = (
        float(rotation[2, 2]) > 0.985
        and isfinite(opening_margin)
        and opening_margin >= (-1e-9 if opening is not None else 0.0)
        and abs(float(error[2])) <= height_tolerance_m
    )
    seating = {
        "covered": bool(aligned and isfinite(contact) and contact > 0.005),
        "aligned": bool(aligned),
        "contact_n": contact,
        "xy_error_m": float(np.linalg.norm(error[:2])),
        "height_error_m": float(error[2]),
        "upright_cosine": float(rotation[2, 2]),
    }
    if isfinite(opening_margin):
        seating["opening_margin_m"] = opening_margin
    return seating


class DistillationShutdownTask(ContinuousTask):
    subtask_points = {
        "distillate_in_range": 50,
        "snuffer_picked_up": 10,
        "flame_extinguished": 20,
        "snuffer_released": 10,
    }
    task_id = "L-DISTILL-01"
    instruction = instruction_template("L-DISTILL-01")
    config_fields = ContinuousTask.config_fields | frozenset(
        {
            "distillation_shutdown",
            "model",
            "visual_hz",
            "receiver_min_ml",
            "receiver_max_ml",
            "collection_max_flow_ml_s",
            "collection_stability_ml",
            "cap_ledge_m",
            "lamp_collar_top_m",
            "cap_xy_tolerance_m",
            "cap_opening",
            "cap_z_tolerance_m",
            "receiver_inner_radius_m",
            "receiver_liquid_origin_m",
            "flow_origin_local_m",
            "minimum_withdrawal_m",  # Legacy recipe field; no distance scoring gate.
            "maximum_cap_speed_m_s",
            "process_visuals",
            "receiver_shape",
            "receiver_width_m",
            "receiver_depth_m",
            "receiver_straight_height_m",
            "receiver_entry_height_m",
            "receiver_entry_depth_m",
            "snuffer_flame_visual_clipping",
            "flame_source_mesh_points",
            "assembly_translation_xy_m",
            "cap_translation_xy_m",
            "assembly_yaw_deg",
            "cap_side_regions_xy_m",
        }
    )

    assembly_ids = frozenset({"apparatus", "lamp", "snuffer", "cap_pad"})
    cap_ids = frozenset({"snuffer", "cap_pad"})

    def sample_episode(self, seed):
        self._score_history = {"snuffer_picked_up": False}
        self._collection_samples = deque()
        super().sample_episode(seed)

        def sample_offset(key, default):
            bounds = self.config.get(key)
            if bounds is None:
                return default
            if len(bounds) != 2 or any(
                (
                    not isinstance(value, (int, float, np.integer, np.floating))
                    or isinstance(value, (bool, np.bool_))
                )
                or not isfinite(value)
                or value < 0
                for value in bounds
            ):
                raise ValueError(f"{key} requires two finite nonnegative bounds")
            return tuple(self.rng.uniform(-bound, bound) for bound in bounds)

        if self.assembly_ids.intersection(self.config.get("position_jitter_m", {})):
            raise ValueError("distillation assembly members must move together")
        by_id = {entity.entity_id: entity for entity in self.definitions}
        self.assembly_anchor = by_id["apparatus"].position
        angle = self.config.get("assembly_yaw_deg", 0.0)
        if (
            (
                not isinstance(angle, (int, float, np.integer, np.floating))
                or isinstance(angle, (bool, np.bool_))
            )
            or not isfinite(angle)
            or angle < 0
        ):
            raise ValueError("assembly_yaw_deg requires a finite nonnegative bound")
        for _ in range(128):
            self.assembly_offset = sample_offset("assembly_translation_xy_m", (0.0, 0.0))
            self.assembly_yaw = radians(self.rng.uniform(-angle, angle)) if angle else 0.0
            if not angle or self._assembly_on_table(by_id):
                break
        else:
            raise ValueError("assembly placement cannot keep its feet on the table")
        regions = self.config.get("cap_side_regions_xy_m")
        if regions is not None:
            if set(regions) != {"left", "right"}:
                raise ValueError("cap_side_regions_xy_m requires left and right regions")
            for bounds in regions.values():
                if (
                    len(bounds) != 2
                    or any(len(row) != 2 for row in bounds)
                    or any(
                        (
                            not isinstance(v, (int, float, np.integer, np.floating))
                            or isinstance(v, (bool, np.bool_))
                        )
                        or not isfinite(v)
                        for row in bounds
                        for v in row
                    )
                    or any(bounds[0][i] > bounds[1][i] for i in range(2))
                ):
                    raise ValueError("cap_side_regions_xy_m requires finite ordered XY corners")
            if "cap_translation_xy_m" in self.config:
                raise ValueError("choose cap_side_regions_xy_m or cap_translation_xy_m")
        self.cap_side = self.rng.choice(("left", "right")) if regions is not None else None
        independent_cap = regions is not None or "cap_translation_xy_m" in self.config
        self.cap_yaw = 0.0 if independent_cap else self.assembly_yaw

        def sample_cap():
            if regions is None:
                return sample_offset("cap_translation_xy_m", self.assembly_offset)
            lower, upper = regions[self.cap_side]
            region = Region2D(lower[0], upper[0], lower[1], upper[1])
            return tuple(
                xy - by_id["snuffer"].position[i] for i, xy in enumerate(region.sample_xy(self.rng))
            )

        self.cap_offset = sample_cap()
        if independent_cap:
            obstacles, pad_bounds = self._cap_pad_obstacles()
            self.rear_route_x = float(min(box[0][0] for box in obstacles) - 0.05)
            left_edge = min(box[0][1] for box in obstacles)
            right_edge = max(box[1][1] for box in obstacles)
            for _ in range(128):
                lower, upper = pad_bounds + np.array([*self.cap_offset, 0.0])
                outside = (
                    self.cap_side is None
                    or (self.cap_side == "left" and upper[1] + 0.002 <= left_edge)
                    or (self.cap_side == "right" and lower[1] >= right_edge + 0.002)
                )
                if outside and not any(
                    np.all(upper + 0.002 > other_lower) and np.all(other_upper + 0.002 > lower)
                    for other_lower, other_upper in obstacles
                ):
                    break
                self.cap_offset = sample_cap()
            else:
                raise ValueError("cap placement cannot place the pad clear of the apparatus")
        self.definitions = tuple(
            replace(entity, position=self._translated_point(entity.position, self.cap_offset))
            if independent_cap and entity.entity_id in self.cap_ids
            else self._assembly_entity(entity)
            if entity.entity_id in self.assembly_ids
            else entity
            for entity in self.definitions
        )
        self.origins = {entity.entity_id: entity.position for entity in self.definitions}
        self.sampled["assembly_translation_xy_m"] = list(self.assembly_offset)
        self.sampled["assembly_yaw_deg"] = degrees(self.assembly_yaw)
        self.sampled["cap_translation_xy_m"] = list(self.cap_offset)
        if self.cap_side is not None:
            self.sampled["cap_side"] = self.cap_side
            self.sampled["cap_position_m"] = list(self.origins["snuffer"])

    def _assembly_on_table(self, definitions):
        table = definitions.get("table_support")
        if table is None:
            return True
        lower, upper = next(self._part_bounds(table))
        for name in ("apparatus", "lamp"):
            for lo, hi in self._part_bounds(self._assembly_entity(definitions[name])):
                if lo[2] <= upper[2] + 0.02 and hi[2] >= upper[2] - 0.005:
                    if np.any(lo[:2] < lower[:2] + 0.005) or np.any(hi[:2] > upper[:2] - 0.005):
                        return False
        return True

    @staticmethod
    def _part_bounds(entity):
        root = Pose(
            entity.position,
            tuple(entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
        )
        for part in entity.parameters.get("parts", [entity.parameters]):
            if not part.get("collision", True) or "half_size" not in part:
                continue
            pose = root.compose(
                Pose(
                    tuple(part.get("position", (0, 0, 0))),
                    tuple(part.get("orientation_wxyz", (1, 0, 0, 0))),
                )
            )
            corners = np.array(
                [
                    pose.apply(tuple(sign[i] * part["half_size"][i] for i in range(3)))
                    for sign in product((-1, 1), repeat=3)
                ]
            )
            yield np.array([corners.min(axis=0), corners.max(axis=0)])

    def _cap_pad_obstacles(self):
        """Use transformed collider bounds, including assembly yaw, for placement."""
        definitions = {entity.entity_id: entity for entity in self.definitions}
        pad_parts = list(self._part_bounds(definitions["cap_pad"]))
        pad_bounds = np.array(
            [
                np.min([part[0] for part in pad_parts], axis=0),
                np.max([part[1] for part in pad_parts], axis=0),
            ]
        )
        obstacles = [
            box
            for name in ("apparatus", "lamp")
            for box in self._part_bounds(self._assembly_entity(definitions[name]))
        ]
        return obstacles, pad_bounds

    @staticmethod
    def _translated_point(point, offset):
        return (point[0] + offset[0], point[1] + offset[1], point[2])

    @staticmethod
    def _yaw_pose(angle):
        return Pose((0, 0, 0), (cos(angle / 2), 0, 0, sin(angle / 2)))

    def _assembly_point(self, point):
        relative = tuple(point[i] - self.assembly_anchor[i] for i in range(3))
        rotated = self._yaw_pose(self.assembly_yaw).apply(relative)
        return tuple(
            rotated[i] + self.assembly_anchor[i] + (self.assembly_offset[i] if i < 2 else 0)
            for i in range(3)
        )

    def _assembly_entity(self, entity):
        parameters = dict(entity.parameters)
        if self.assembly_yaw:
            orientation = tuple(parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
            parameters["initial_orientation_wxyz"] = (
                self._yaw_pose(self.assembly_yaw)
                .compose(Pose((0, 0, 0), orientation))
                .orientation_wxyz
            )
        return replace(
            entity, position=self._assembly_point(entity.position), parameters=parameters
        )

    def reset(self, context, rng):
        super().reset(context, rng)
        # A persistent environment does not rebuild static objects between seeds.
        for entity in self.definitions:
            if entity.entity_id in self.assembly_ids and entity.role == "static":
                context.set_initial_pose(
                    entity.entity_id,
                    entity.position,
                    entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )

    def validate_config(self):
        super().validate_config()
        required = {"snuffer", "lamp", "apparatus", "cap_pad"}
        if not required <= {e.entity_id for e in self.definitions}:
            raise ValueError("distillation shutdown requires lamp, apparatus, snuffer and cap_pad")
        if not 0 < self.config.receiver_min_ml < self.config.receiver_max_ml:
            raise ValueError("receiver target must be a positive interval")
        for key, default in (
            ("collection_max_flow_ml_s", 0.001),
            ("collection_stability_ml", 0.001),
        ):
            value = self.config.get(key, default)
            if (
                (
                    not isinstance(value, (int, float, np.integer, np.floating))
                    or isinstance(value, (bool, np.bool_))
                )
                or not isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{key} must be finite and positive")
        opening = self.config.get("cap_opening")
        if opening is not None:
            if (
                set(opening) - {"wick_sides"}
                != {"aperture_radius_m", "wick_radius_m", "low_m", "high_m", "sides"}
                or (
                    not isinstance(opening.sides, (int, np.integer))
                    or isinstance(opening.sides, (bool, np.bool_))
                )
                or opening.sides < 3
                or (
                    "wick_sides" in opening
                    and (
                        (
                            not isinstance(opening.wick_sides, (int, np.integer))
                            or isinstance(opening.wick_sides, (bool, np.bool_))
                        )
                        or opening.wick_sides < 3
                    )
                )
                or any(
                    (
                        not isinstance(
                            (dimension := opening[k]), (int, float, np.integer, np.floating)
                        )
                        or isinstance(dimension, (bool, np.bool_))
                    )
                    or not isfinite(opening[k])
                    for k in opening
                    if k not in {"sides", "wick_sides"}
                )
                or not 0 < opening.wick_radius_m < opening.aperture_radius_m
                or not 0 <= opening.low_m < opening.high_m
            ):
                raise ValueError("invalid measured snuffer aperture")
        shape = self.config.get("receiver_shape", "cylinder")
        if shape not in ("cylinder", "flat"):
            raise ValueError("unsupported receiver shape")
        if shape == "cylinder" and self.config.get("receiver_inner_radius_m", 0.006) <= 0:
            raise ValueError("receiver cavity radius must be positive")
        if shape == "flat" and self.config.receiver_max_ml > receiver_capacity_ml(
            **self.receiver_geometry()
        ):
            raise ValueError("target exceeds physical flat receiver capacity")
        if self.config.get("snuffer_flame_visual_clipping", False) and not self.config.get(
            "flame_source_mesh_points"
        ):
            raise ValueError("flame display clipping requires frozen source mesh points")

    def receiver_geometry(self):
        return {
            "width_m": self.config.get("receiver_width_m", 0.040),
            "depth_m": self.config.get("receiver_depth_m", 0.002),
            "straight_height_m": self.config.get("receiver_straight_height_m", 0.080),
            "entry_height_m": self.config.get("receiver_entry_height_m", 0.040),
            "entry_depth_m": self.config.get("receiver_entry_depth_m", 0.012),
        }

    def reset_state(self):
        self._score_history = {"snuffer_picked_up": False}
        self._collection_samples = deque()
        self.model = DistillationShutdownModel(dict(self.config.get("model", {})))
        self.latest = self.model.observe()
        self.visual_tick = -1
        self.seating = {}
        self.failure = ""
        self.process = dict(self.latest)
        self.visual_boiling_strength = 0.0
        self._last_visual_meshes = {}
        self._last_reading = None
        self._last_reading_tick = -1
        self._hidden_parts = set()
        self._last_part_scalars = {}
        self._last_process_visual_tick = -1
        self._latched_success = None
        self._provisional_hold_at = None

    def _substep_dwell(self, state):
        """Advance the cap/collection hold at physics resolution.

        The 20 Hz evaluator only samples every tenth step, so a hold completed
        and interrupted inside one control interval would otherwise be lost.
        """
        if getattr(self, "_latched_success", None) is not None:
            return
        obs = self.latest
        collection = self._collection_evidence(state)
        released, _, _ = self._cap_completion_evidence(state)
        ready = collection["collection_candidate"] and obs.get("flame_on") is False and released
        # A hold first seen inside this interval needs continuous evidence to
        # carry its start time into the next full observation.
        new_hold = getattr(self, "since", None) is None
        self.since, held = continuous_hold(
            getattr(self, "since", None),
            state["sim_time_s"],
            ready,
            self.config.required_dwell_s,
        )
        if self.since is None:
            self._provisional_hold_at = None
        elif new_hold or getattr(self, "_provisional_hold_at", None) is not None:
            self._provisional_hold_at = state["sim_time_s"]
        if held:
            result = self.evaluate(state)
            if result.status == TaskStatus.SUCCESS:
                self._latched_success = result

    def step_substep_events(self, scene, dt, sim_time_s):
        if self.failure:
            return
        from ruabench.task.shared.substep_guards import substep_local_position

        position = substep_local_position(scene, "snuffer", dt)
        if position is None:
            return
        if position[2] < 0.72:
            self.failure = "snuffer_lost"
            return
        read_state = getattr(scene, "read_substep_state", None)
        if read_state is not None:
            # Only the cap hold and collection window are sampled here. The exact
            # same post-physics observation feeds both the event and 20 Hz result.
            self._substep_dwell(read_state(("snuffer", "lamp"), dt, sim_time_s))
        if self._score_history["snuffer_picked_up"]:
            return
        reader = getattr(scene.get("snuffer"), "read_substep_contact_force", None)
        forces = reader() if reader is not None else None
        if is_contact_grasped(forces):
            self._score_history["snuffer_picked_up"] = self._picked_up(position, forces)

    def begin_score_window(self, length):
        """Batch the 5 ms snuffer reads and reduce them once per 20 Hz tick."""
        if self.failure:
            return None
        from ruabench.task.shared.scoring.score_window import ScoreWindow

        return ScoreWindow(self, length, self._read_shutdown_frame, self._shutdown_window)

    def _read_shutdown_frame(self, scene, dt, now):
        """Read one owned 5 ms observation without changing task history."""
        if self.failure:
            return None
        from ruabench.task.shared.substep_guards import substep_local_position

        position = substep_local_position(scene, "snuffer", dt)
        if position is None:
            return None
        if position[2] < 0.72:
            return position, None, now, None
        read_state = getattr(scene, "read_substep_state", None)
        state = read_state(("snuffer", "lamp"), dt, now) if read_state is not None else None
        forces = None
        if not self._score_history["snuffer_picked_up"]:
            reader = getattr(scene.get("snuffer"), "read_substep_contact_force", None)
            forces = reader() if reader is not None else None
        if state is not None:
            state = dict(state, sim_time_s=now)
        return position, state, now, forces

    def _shutdown_window(self, frames, dt):
        """Replay the interrupted hold/pickup state machine in one ordered pass."""
        if self.failure:
            return
        observed = [frame for frame in frames if frame is not None]
        lost = next((index for index, frame in enumerate(observed) if frame[0][2] < 0.72), None)
        if lost == 0:
            self.failure = "snuffer_lost"
            return
        active = observed[: len(observed) if lost is None else lost]
        in_range, stopped = self._collection_readiness()
        hold_loop = (
            getattr(self, "_latched_success", None) is None
            and in_range
            and stopped
            and self.latest.get("flame_on") is False
        )
        if not hold_loop and active:
            # With no ready substep, one pass is an exact reset of the hold.
            state = next((frame[1] for frame in active if frame[1] is not None), None)
            if state is not None:
                self._substep_dwell(state)
        for position, state, _, forces in active:
            if hold_loop and state is not None:
                self._substep_dwell(state)
                hold_loop = getattr(self, "_latched_success", None) is None
            if (
                not self._score_history["snuffer_picked_up"]
                and forces is not None
                and is_contact_grasped(forces)
            ):
                self._score_history["snuffer_picked_up"] = self._picked_up(position, forces)
        if lost is not None:
            self.failure = "snuffer_lost"

    def _picked_up(self, position, forces):
        origin = getattr(self, "origins", {}).get("snuffer")
        force = robot_contact_force({"contact_force_n": forces})
        return (
            origin is not None
            and np.all(np.isfinite(position))
            and position[2] > origin[2] + 0.02
            and isfinite(force)
            and force > 0.03
        )

    def _current_seating(self, state):
        return cap_seating(
            state["entities"]["snuffer"],
            state["entities"]["lamp"],
            ledge_m=self.config.get("cap_ledge_m", 0.014),
            collar_top_m=self.config.get("lamp_collar_top_m", 0.098),
            xy_tolerance_m=self.config.get("cap_xy_tolerance_m", 0.0025),
            height_tolerance_m=self.config.get("cap_z_tolerance_m", 0.003),
            opening=self.config.get("cap_opening"),
        )

    def update(self, state, dt):
        cap = state["entities"]["snuffer"]
        self.seating = self._current_seating(state)
        self.latest = self.model.advance(dt, covered=self.seating["covered"])
        if self.config.get("process_visuals", False):
            # Rendering-only lag represents bubbles already rising in the water.
            # It neither supplies heat nor changes any model inventory or score.
            strength = min(1.0, max(0.0, self.latest["boiling_rate_ml_s"] / 0.02111480699763))
            previous = getattr(self, "visual_boiling_strength", 0.0)
            self.visual_boiling_strength = previous + (1.0 - exp(-dt / 0.35)) * (
                strength - previous
            )
        if cap["position"][2] < 0.72:
            self.failure = "snuffer_lost"
        self.process = {**self.latest, **{"cap_" + k: v for k, v in self.seating.items()}}
        tick = int(state["sim_time_s"] * self.config.get("visual_hz", 10))
        if tick == self.visual_tick:
            return ()
        self.visual_tick = tick
        return self.visual_commands_at_capture(state)

    @cached_property
    def _flame_source_vertices(self):
        # Authored mesh vertices are constant for the lifetime of this task.
        return {
            name: tuple(tuple(float(value) for value in point) for point in points)
            for name, points in self.config.flame_source_mesh_points.items()
        }

    def visual_commands_at_reset(self, state):
        self._last_visual_meshes = {}
        self._last_reading = None
        self._last_reading_tick = -1
        self._hidden_parts = set()
        self._last_part_scalars = {}
        self._last_process_visual_tick = -1
        return self.visual_commands_at_capture(state, full=True)

    def visual_commands_at_capture(self, state, *, full=False):
        obs = self.latest
        commands = []
        last_meshes = getattr(self, "_last_visual_meshes", None)
        if last_meshes is None:
            last_meshes = self._last_visual_meshes = {}
        hidden_parts = getattr(self, "_hidden_parts", None)
        if hidden_parts is None:
            hidden_parts = self._hidden_parts = set()
        last_scalars = getattr(self, "_last_part_scalars", None)
        if last_scalars is None:
            last_scalars = self._last_part_scalars = {}

        def emit_scalar(entity_id, part_id, *, scale=None, translation=None, opacity=None):
            if opacity is not None and opacity > 1e-3:
                opacity = max(0.10, round(opacity * 5.0) / 5.0)
            key = (entity_id, part_id)
            prev = last_scalars.get(key)
            if not full and prev is not None:
                send_scale = None if scale == prev[0] else scale
                send_trans = None if translation == prev[1] else translation
                send_opac = None if opacity == prev[2] else opacity
                if send_scale is None and send_trans is None and send_opac is None:
                    return
                last_scalars[key] = (
                    prev[0] if scale is None else scale,
                    prev[1] if translation is None else translation,
                    prev[2] if opacity is None else opacity,
                )
                commands.append(
                    VisualCommand(
                        entity_id,
                        part_id,
                        scale=send_scale,
                        translation=send_trans,
                        opacity=send_opac,
                    )
                )
                return
            last_scalars[key] = (scale, translation, opacity)
            commands.append(
                VisualCommand(
                    entity_id, part_id, scale=scale, translation=translation, opacity=opacity
                )
            )

        # The reused lamp keeps its own authored material and geometry.
        if self.config.get("snuffer_flame_visual_clipping", False):
            cap, lamp = state["entities"]["snuffer"], state["entities"]["lamp"]
            for item in snuffer_flame_meshes(
                self._flame_source_vertices,
                cap["position"],
                cap["rotation"],
                lamp["position"],
                obs["flame_on"],
            ):
                pts = item["mesh_points"]
                prev_pts = last_meshes.get(item["name"])
                send_pts = None if (prev_pts is pts or prev_pts == pts) else pts
                if send_pts is not None:
                    last_meshes[item["name"]] = pts
                if full or send_pts is not None:
                    commands.append(
                        VisualCommand(
                            "lamp",
                            item["name"],
                            scale=item["scale"],
                            translation=item["translation"],
                            mesh_points=send_pts,
                        )
                    )
        else:
            flame_scale = (1.0, 1.0, 1.0) if obs["flame_on"] else (1e-6, 1e-6, 1e-6)
            for part in ("Visuals/BlueFlame", "Visuals/FlameInner"):
                emit_scalar("lamp", part, scale=flame_scale)
        read_tick = int(state["sim_time_s"])
        if full or read_tick != getattr(self, "_last_reading_tick", -1):
            self._last_reading_tick = read_tick
            reading = f"{max(0.0, min(199.9, obs['temperature_c'])):5.1f}".replace(".", "")
            prev_reading = getattr(self, "_last_reading", None)
            if full or prev_reading != reading:
                self._last_reading = reading
                for index, digit in enumerate(reading):
                    if (
                        not full
                        and prev_reading is not None
                        and len(prev_reading) == len(reading)
                        and prev_reading[index] == digit
                    ):
                        continue
                    active_segs = SEGMENTS[digit]
                    for segment in "abcdefg":
                        emit_scalar(
                            "apparatus",
                            f"digit{index}_{segment}",
                            opacity=1.0 if (segment in active_segs) else 0.04,
                        )
        flat = self.config.get("receiver_shape", "cylinder") == "flat"
        geometry = self.receiver_geometry() if flat else None
        radius = self.config.get("receiver_inner_radius_m", 0.006)
        level = (
            volume_to_height_m(obs["receiver_ml"], **geometry)
            if flat
            else obs["receiver_ml"] * 1e-6 / (pi * radius * radius)
        )
        lower_level = min(level, geometry["straight_height_m"]) if flat else level
        origin = tuple(self.config.receiver_liquid_origin_m)
        liquid_opacity = (
            0.92 if flat else 0.60 if self.config.get("process_visuals", False) else 1.0
        )
        if level > 1e-4:
            emit_scalar(
                "apparatus",
                "receiver_liquid",
                scale=(1.0, 1.0, max(lower_level, 0.002)),
                translation=origin,
                opacity=liquid_opacity if full else None,
            )
        else:
            emit_scalar(
                "apparatus",
                "receiver_liquid",
                scale=(1.0, 1.0, 0.02),
                translation=(0.0, 0.0, -50.0),
                opacity=liquid_opacity if full else None,
            )
        meniscus_scale = None
        if flat:
            entry_rise = max(0.0, level - geometry["straight_height_m"])
            top_depth = (
                geometry["depth_m"]
                + entry_rise
                * (geometry["entry_depth_m"] - geometry["depth_m"])
                / geometry["entry_height_m"]
            )
            meniscus_scale = (top_depth / geometry["depth_m"], 1.0, 1.0)
            eff_entry_h = max(entry_rise, 0.005)
            entry_key = round(eff_entry_h, 6) if entry_rise > 1e-4 else 0.0
            send_entry_pts = None
            if last_meshes.get("receiver_liquid_entry") != entry_key:
                last_meshes["receiver_liquid_entry"] = entry_key
                send_entry_pts = liquid_entry_mesh_points(
                    eff_entry_h,
                    width=geometry["width_m"],
                    depth=geometry["depth_m"],
                    entry_height=geometry["entry_height_m"],
                    entry_depth=geometry["entry_depth_m"],
                )
            entry_trans = (
                (origin[0], origin[1], origin[2] + geometry["straight_height_m"])
                if entry_rise > 1e-4
                else (0.0, 0.0, -50.0)
            )
            if (
                full
                or send_entry_pts is not None
                or last_scalars.get(("apparatus", "receiver_liquid_entry")) != entry_trans
            ):
                last_scalars[("apparatus", "receiver_liquid_entry")] = entry_trans
                commands.append(
                    VisualCommand(
                        "apparatus",
                        "receiver_liquid_entry",
                        translation=entry_trans,
                        mesh_points=send_entry_pts,
                        opacity=liquid_opacity if full else None,
                    )
                )
        if level > 1e-4:
            emit_scalar(
                "apparatus",
                "receiver_meniscus",
                translation=(origin[0], origin[1], origin[2] + level),
                scale=meniscus_scale,
                opacity=1.0 if full else None,
            )
        else:
            emit_scalar(
                "apparatus",
                "receiver_meniscus",
                translation=(0.0, 0.0, -50.0),
                scale=(1.0, 1.0, 1.0),
                opacity=1.0 if full else None,
            )
        outlet = tuple(self.config.flow_origin_local_m)
        # The flat cell has a flared inlet. Round drops enter that inlet, then
        # run down the narrow observation gap as a representative thin film.
        # No extra transport mass or delay is inserted into the process model.
        film_top = origin[2] + geometry["straight_height_m"] + 0.012 if flat else 0.0
        drop_bottom = max(origin[2] + level, film_top) if flat else origin[2] + level
        height = max(0.001, outlet[2] - drop_bottom)
        flight_s = sqrt(2 * height / 9.81)
        drop_volume = 4 / 3 * pi * 0.0018**3 * 1e6
        flow = max(obs["flow_ml_s"], 1e-9)
        # Representative drops follow actual cumulative drainage, not a
        # success animation. Liquid transport itself is a continuous model.
        age = (obs["receiver_ml"] / drop_volume % 1) * drop_volume / flow
        for index in range(8):
            part_name = f"drop_{index}"
            drop_age = age + index * drop_volume / flow
            visible = obs["flow_ml_s"] > 0.0005 and drop_age < flight_s
            if not visible:
                if full or part_name not in hidden_parts:
                    hidden_parts.add(part_name)
                    emit_scalar(
                        "apparatus",
                        part_name,
                        translation=(0.0, 0.0, -50.0),
                        scale=(0.5, 0.5, 0.5),
                        opacity=1.0 if full else None,
                    )
                continue
            hidden_parts.discard(part_name)
            z = outlet[2] - 0.5 * 9.81 * min(drop_age, flight_s) ** 2
            emit_scalar(
                "apparatus",
                part_name,
                translation=(outlet[0], outlet[1], z),
                scale=(1.0, 1.0, 1.0),
                opacity=1.0 if full else None,
            )
        if flat:
            film_height = max(0.002, film_top - origin[2] - level)
            film_activity = sqrt(min(1.0, max(0.0, obs["flow_ml_s"]) / 0.02111480699763))
            film_visible = obs["flow_ml_s"] > 0.0005 and (film_top - origin[2] - level) > 1e-4
            if not film_visible:
                if full or "stream" not in hidden_parts:
                    hidden_parts.add("stream")
                    emit_scalar(
                        "apparatus",
                        "stream",
                        translation=(0.0, 0.0, -50.0),
                        scale=(0.5, 0.5, 0.02),
                        opacity=0.65 if full else None,
                    )
            else:
                hidden_parts.discard("stream")
                emit_scalar(
                    "apparatus",
                    "stream",
                    translation=(origin[0], origin[1], origin[2] + level),
                    scale=(
                        max(0.25 * film_activity, 0.08),
                        max(0.60 * film_activity, 0.08),
                        film_height,
                    ),
                    opacity=0.65 if full else None,
                )
        else:
            if full or "stream" not in hidden_parts:
                hidden_parts.add("stream")
                emit_scalar(
                    "apparatus",
                    "stream",
                    translation=(0.0, 0.0, -50.0),
                    scale=(0.5, 0.5, 0.02),
                    opacity=0.65 if full else None,
                )
        if self.config.get("process_visuals", False):
            proc_hz = min(float(self.config.get("visual_hz", 10)), 5.0)
            proc_tick = int(state["sim_time_s"] * proc_hz)
            if full or proc_tick != getattr(self, "_last_process_visual_tick", -1):
                self._last_process_visual_tick = proc_tick
                for item in process_visual_state(
                    obs,
                    state["sim_time_s"],
                    boiling_visual_strength=getattr(self, "visual_boiling_strength", None),
                ):
                    pname = item["name"]
                    nom_opac = (
                        0.65
                        if pname.startswith("boil_bubble_")
                        else 0.38
                        if pname.startswith("boil_ripple_")
                        else 0.75
                        if pname.startswith("condense_drop_")
                        else 0.08
                    )
                    if item["opacity"] <= 0.015:
                        if full or pname not in hidden_parts:
                            hidden_parts.add(pname)
                            emit_scalar(
                                "apparatus",
                                pname,
                                translation=(0.0, 0.0, -50.0),
                                scale=(0.5, 0.5, 0.5),
                                opacity=nom_opac if full else None,
                            )
                    else:
                        hidden_parts.discard(pname)
                        env_gain = min(1.0, sqrt(max(0.15, item["opacity"] / nom_opac)))
                        emit_scalar(
                            "apparatus",
                            pname,
                            translation=tuple(item["translation"]),
                            scale=tuple(max(float(v) * env_gain, 0.08) for v in item["scale"]),
                            opacity=nom_opac if full else None,
                        )
        return tuple(commands)

    def _cap_completion_evidence(self, state):
        # Both overall completion and current placement credit use this exact
        # post-physics observation; no duplicate geometry or dwell update.
        seating = self._current_seating(state)
        cap = state["entities"]["snuffer"]
        grasped_any = bool(cap["grasped"])
        stable = (
            not grasped_any
            and np.linalg.norm(cap["velocity"]) < self.config.get("maximum_cap_speed_m_s", 0.03)
            and np.linalg.norm(cap.get("angular_velocity", [0.0, 0.0, 0.0])) < 0.30
        )
        robot_force = robot_contact_force(cap)
        robot_clear = robot_force < 0.03
        lamp_support = cap.get("support_contact_force_w", {}).get("lamp", (0.0, 0.0, 0.0))
        upward_supported = np.all(np.isfinite(lamp_support)) and float(lamp_support[2]) > 0.05
        released = seating.get("covered", False) and stable and robot_clear and upward_supported
        picked_up = grasped_any and self._picked_up(cap["position"], cap.get("contact_force_n"))
        metrics = dict(
            cap_observation_available=1.0,
            cap_contact_n=float(seating.get("contact_n", 0.0)),
            cap_xy_error_m=float(seating.get("xy_error_m", 0.0)),
            cap_released=float(not grasped_any),
            robot_contact_clear=float(robot_clear),
            lamp_upward_support_n=float(lamp_support[2]),
            cap_height_error_m=float(seating.get("height_error_m", 0.0)),
            cap_covered=float(seating.get("covered", False)),
            cap_stable=float(stable),
        )
        if "opening_margin_m" in seating:
            metrics["cap_opening_margin_m"] = seating["opening_margin_m"]
        return released, picked_up, metrics

    def _collection_readiness(self):
        """Return the timestamp-independent in-range/stopped evidence flags."""
        obs = self.latest
        received, flow = obs["receiver_ml"], obs["flow_ml_s"]
        in_range = bool(
            isfinite(received)
            and self.config.receiver_min_ml <= received <= self.config.receiver_max_ml
        )
        stopped = bool(
            isfinite(flow) and 0.0 <= flow <= self.config.get("collection_max_flow_ml_s", 0.001)
        )
        return in_range, stopped

    def _collection_evidence(self, state):
        """Confirm received liquid from a rolling window of actual observations.

        Neither the model's forecast nor its forecast-based settled flag gates
        credit or completion. Repeated reads at one timestamp do not add time.
        """
        now, received = state["sim_time_s"], self.latest["receiver_ml"]
        window = self.config.required_dwell_s
        samples = self.__dict__.setdefault("_collection_samples", deque())
        in_range, stopped = self._collection_readiness()
        candidate = in_range and stopped and isfinite(now)
        # After a slot reset the snapshot subtracts the start time, while the
        # substep clock subtracts step counts. Roundoff must not restart the hold.
        if samples and abs(now - samples[-1][0]) <= 1e-9:
            now = samples[-1][0]
        if samples and (not isfinite(now) or now < samples[-1][0]):
            samples.clear()
        if not candidate:
            samples.clear()
        else:
            if samples and now == samples[-1][0]:
                samples[-1] = (now, received)
            else:
                samples.append((now, received))
            # Keep the last observation at/before the window boundary. This
            # avoids assuming that an unobserved interval was stable.
            while len(samples) > 1 and duration_reached(now - samples[1][0], window):
                samples.popleft()
        observed_window = bool(samples and duration_reached(now - samples[0][0], window))
        duration = window if observed_window else (now - samples[0][0] if samples else 0.0)
        span = max(v for _, v in samples) - min(v for _, v in samples) if samples else 0.0
        complete = bool(
            candidate
            and observed_window
            and span <= self.config.get("collection_stability_ml", 0.001)
        )
        return {
            "collection_in_range": in_range,
            "collection_flow_stopped": stopped,
            "collection_candidate": candidate,
            "collection_dwell_s": duration,
            "collection_volume_span_ml": span,
            "collection_complete": complete,
        }

    def evaluate(self, state):
        latched = getattr(self, "_latched_success", None)
        if latched is not None:
            return latched
        last = getattr(self, "_provisional_hold_at", None)
        if last is not None and state["sim_time_s"] > last + 1e-9:
            self.since = None
        self._provisional_hold_at = None
        obs = self.latest
        metrics = {
            k: float(obs[k])
            for k in (
                "receiver_ml",
                "boiler_ml",
                "pipe_ml",
                "flow_ml_s",
                "temperature_c",
                "mass_error_ml",
                "energy_error_j",
            )
        }
        # Forecast fields are optional diagnostics, never scoring inputs.
        try:
            metrics["pending_ml_upper_bound"] = float(
                obs.get("pending_ml_upper_bound", float("nan"))
            )
        except (TypeError, ValueError):
            metrics["pending_ml_upper_bound"] = float("nan")
        failure = self.failure or obs["failure"]
        if not failure and obs["receiver_ml"] > self.config.receiver_max_ml:
            failure = "excess_distillate"
        try:
            released, picked_up, cap_metrics = self._cap_completion_evidence(state)
        except (KeyError, IndexError, TypeError, ValueError):
            if not failure:
                raise
            # A known terminal failure remains authoritative even when its
            # final cap observation is incomplete. Missing evidence cannot earn
            # current placement credit, but must not erase valid history.
            released, picked_up = False, False
            cap_metrics = {"cap_observation_available": 0.0}
        collection = self._collection_evidence(state)
        metrics.update(cap_metrics, **collection, process_settled=float(obs.get("settled") is True))
        if failure:
            result = TaskResult(TaskStatus.FAILURE, failure, metrics)
        else:
            # Run the collection window and the flame/cap dwell concurrently.
            # Overall success explicitly consumes the same collection_complete
            # boolean used for the 50-point liquid outcome.
            now = state["sim_time_s"]
            ready = collection["collection_candidate"] and obs.get("flame_on") is False and released
            self.since, held = continuous_hold(self.since, now, ready, self.config.required_dwell_s)
            metrics["overall_dwell_s"] = 0.0 if self.since is None else now - self.since
            success = collection["collection_complete"] and held
            result = TaskResult(
                TaskStatus.SUCCESS if success else TaskStatus.RUNNING,
                "distillate_collected_and_lamp_snuffed" if success else "",
                metrics,
            )
        checks = {
            "distillate_in_range": collection["collection_complete"],
            "snuffer_picked_up": picked_up,
            # Use the thermal model's latched extinction, not visual occlusion.
            "flame_extinguished": obs.get("flame_on") is False,
            "snuffer_released": released,
        }
        history = self.__dict__.setdefault("_score_history", {"snuffer_picked_up": False})
        return score_subtasks(result, checks, self.subtask_points, history=history)
