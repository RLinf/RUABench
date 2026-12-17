"""Two-arm match striking, lamp lighting and released-match disposal.

Ignition is an engineered geometric/contact surrogate, not combustion chemistry.
All progress uses measured entity poses, bilateral finger contacts and elapsed
simulation time. Policy phase and visual appearance never determine success.
"""

from dataclasses import replace
from itertools import product
from math import dist, exp, isfinite, sqrt

import numpy as np

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.core.state import contact_forces_by_arm
from ruabench.core.types import Pose
from ruabench.env.scene.scene_types import VisualCommand
from ruabench.task.base import ContinuousTask, TaskResult, TaskStatus
from ruabench.task.shared.background_clutter import lab_background_clutter
from ruabench.task.shared.scoring import measured_progress
from ruabench.task.shared.scoring.score_window import ScoreWindow
from ruabench.task.shared.substep_guards import check_substep_min_z, substep_local_position

MATCH_FLAME_OFFSET_M = (0.0, 0.0, 0.0235)
MATCH_FLAME_HALF_SIZE_M = (0.00715, 0.00715, 0.01625)


def pose(entity):
    return Pose(tuple(entity["position"]), tuple(entity.get("orientation_wxyz", (1, 0, 0, 0))))


def held_by(entity, arm_id):
    by_arm = contact_forces_by_arm(entity)
    forces = by_arm.get(arm_id, entity.get("contact_force_n")) or {}
    return (
        (
            arm_id in entity.get("grasped_by_arms", ())
            if by_arm
            else entity.get("grasped_by") == arm_id
        )
        and entity.get("grasped_source") == "bilateral_contact"
        and min(forces.get("left_finger_n", 0), forces.get("right_finger_n", 0)) > 0.1
    )


def flame_robot_overlap(query, half_size, center, orientation_wxyz, robot_paths):
    """Test a non-contact flame envelope against measured PhysX robot colliders."""
    contacts = []

    def report(hit):
        body, collider = str(hit.rigid_body), str(hit.collision)
        for arm, path in robot_paths:
            if any(p == path or p.startswith(path + "/") for p in (body, collider)):
                contacts.append((arm, body, collider))
        return True

    w, x, y, z = orientation_wxyz
    query.overlap_box(tuple(half_size), tuple(center), (x, y, z, w), report)
    return min(contacts, default=None)


class MatchLampTask(ContinuousTask):
    task_id = "B-MATCH-LAMP-01"
    requires_scene_queries = True
    instruction = instruction_template("B-MATCH-LAMP-01")
    config_fields = ContinuousTask.config_fields | frozenset(
        {
            "flame_contact_dwell_s",
            "match_arm",
            "box_arm",
            "head_local_m",
            "striker_center_m",
            "strike_start_xy_m",
            "strike_waypoints_rad",
            "strike_end_xy_m",
            "strike_press_m",
            "strike_cooling_s",
            "striker_half_xy_m",
            "strike_tolerance_m",
            "strike_distance_m",
            "strike_speed_min_m_s",
            "strike_speed_max_m_s",
            "match_burn_s",
            "match_flame_offset_m",
            "match_flame_half_size_m",
            "wick_local_m",
            "wick_radius_m",
            "wick_dwell_s",
            "lamp_flame_parts",
            "cup_inner_radius_m",
            "cup_floor_m",
            "cup_rim_m",
            "settled_speed_m_s",
            "lost_height_m",
            "box_hold_position_m",
            "release_height_m",
            "lift_height_m",
            "storage_drawer_id",
            "drawer_ids",
            "drawer_storage_bounds_m",
            "box_return_clearance_m",
            "box_return_side_offset_m",
            "drawer_open_m",
            "drawer_closed_m",
            "box_return_local_m",
        }
    )

    def validate_config(self):
        super().validate_config()
        c = self.config
        if not c.match_arm or not c.box_arm or c.match_arm == c.box_arm:
            raise ValueError("match and box require distinct named arms")
        for name in (
            "strike_tolerance_m",
            "strike_press_m",
            "strike_cooling_s",
            "strike_distance_m",
            "strike_speed_min_m_s",
            "strike_speed_max_m_s",
            "match_burn_s",
            "wick_radius_m",
            "wick_dwell_s",
            "cup_inner_radius_m",
            "cup_floor_m",
            "cup_rim_m",
            "settled_speed_m_s",
            "lost_height_m",
            "release_height_m",
            "lift_height_m",
            "drawer_open_m",
            "drawer_closed_m",
            "box_return_clearance_m",
        ):
            try:
                as_float(c[name], name, positive=True)
            except ValueError:
                raise ValueError(f"{name} must be positive and finite") from None
        for name, length in (
            ("head_local_m", 3),
            ("striker_center_m", 3),
            ("striker_half_xy_m", 2),
            ("strike_start_xy_m", 2),
            ("strike_end_xy_m", 2),
            ("wick_local_m", 3),
            ("box_hold_position_m", 3),
            ("box_return_local_m", 3),
            ("box_return_side_offset_m", 3),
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
        if min(c.striker_half_xy_m) <= 0:
            raise ValueError("striker area must be positive")
        if c.strike_speed_max_m_s <= c.strike_speed_min_m_s:
            raise ValueError("strike speed interval must be ordered")
        waypoints = c.get("strike_waypoints_rad")
        if waypoints is not None and (
            len(waypoints) != 2
            or any(len(q) != 6 or not all(isfinite(angle) for angle in q) for q in waypoints)
        ):
            raise ValueError("strike_waypoints_rad requires two six-joint poses")
        if c.cup_rim_m <= c.cup_floor_m or c.match_burn_s <= c.wick_dwell_s:
            raise ValueError("invalid cup or burn interval")
        if c.drawer_open_m <= c.drawer_closed_m:
            raise ValueError("drawer open and closed displacement thresholds must be ordered")
        for name, default in (
            ("match_flame_offset_m", MATCH_FLAME_OFFSET_M),
            ("match_flame_half_size_m", MATCH_FLAME_HALF_SIZE_M),
        ):
            values = c.get(name, default)
            if len(values) != 3 or any(
                (
                    not isinstance(value, (int, float, np.integer, np.floating))
                    or isinstance(value, (bool, np.bool_))
                )
                or not isfinite(value)
                for value in values
            ):
                raise ValueError(f"{name} requires three finite coordinates")
        if min(c.get("match_flame_half_size_m", MATCH_FLAME_HALF_SIZE_M)) <= 0:
            raise ValueError("match flame half sizes must be positive")
        roles = {e.entity_id: e.role for e in self.definitions}
        if any(
            roles.get(n) != r
            for n, r in {
                "match": "movable",
                "matchbox": "movable",
                "lamp": "static",
                "waste_cup": "container",
                c.storage_drawer_id: "mechanism",
            }.items()
        ):
            raise ValueError("match, matchbox, lamp and waste_cup roles must match task contract")
        for entity_id, arm in (("match", c.match_arm), ("matchbox", c.box_arm)):
            spec = next(e for e in self.definitions if e.entity_id == entity_id)
            if spec.parameters.get("grasp_arm_id") != arm:
                raise ValueError(f"{entity_id} grasp_arm_id must match assigned task arm")

    def reset_state(self):
        self._lost_height = float(self.config.lost_height_m)
        self.process = {
            "stage": "open_cabinet",
            "started_in_closed_cabinet": False,
            "cabinet_opened": False,
            "match_removed": False,
            "handoff_both_held": False,
            "handoff_complete": False,
            "box_removed": False,
            "match_disposed": False,
            "box_returned": False,
            "cabinet_closed_after_return": False,
            "match_lit": False,
            "lamp_lit": False,
            "match_spent": False,
            "strike_distance_m": 0.0,
            "wick_contact_s": 0.0,
            "both_held": False,
            "ignited_at_s": None,
            "lamp_lit_at_s": None,
            "released_after_lighting": False,
            "failure": "",
        }
        self.previous_tip = None
        self.previous_time = None
        self.previous_held = False
        self.success_since = None
        self.disposal_since = None
        self._last_wick_break_s = None
        self.return_since = None
        self.handoff_since = None
        self.visuals = None
        self.flame_contact = None
        self.flame_overlap_s = 0.0
        self._last_flame_t = None
        self._flame_query = None
        self._lamp_flame = None
        self._latched_success = False
        self._pending_substep = None
        self._entity_half_sizes = {
            e.entity_id: e.parameters["half_size"]
            for e in self.definitions
            if "half_size" in e.parameters
        }

    def background_clutter_spec(self):
        return lab_background_clutter(
            super().background_clutter_spec(), [[[-0.4, -0.58], [0.4, 0.50]]]
        )

    def build_scene(self, builder):
        for entity in self.definitions:
            if entity.entity_id == "lamp":
                parts = list(entity.parameters.get("parts", ()))
                names = {part["name"] for part in parts}
                parts.extend(
                    {"name": name, "collision": False}
                    for name in self.config.lamp_flame_parts
                    if name not in names
                )
                entity = replace(entity, parameters={**entity.parameters, "parts": parts})
            builder.add(entity)

    def flame_commands(self, match_lit, lamp_lit):
        hidden = (1e-6, 1e-6, 1e-6)
        return (
            VisualCommand("match", "flame", scale=(1, 1, 1) if match_lit else hidden),
            *(
                VisualCommand("lamp", part, scale=(1, 1, 1) if lamp_lit else hidden)
                for part in self.config.lamp_flame_parts
            ),
        )

    def visual_commands_at_reset(self, state):
        return self.flame_commands(False, False)

    def augment_snapshot(self, state, world, offset):
        """Latch sustained flame crossing after the physics step (ignoring brief finger grazes)."""
        now = float(state.get("sim_time_s", 0.0))
        dt_f = (
            0.05 if self._last_flame_t is None else max(0.005, min(0.2, now - self._last_flame_t))
        )
        self._last_flame_t = now
        dwell_limit = float(self.config.get("flame_contact_dwell_s", 0.45))
        if self.flame_contact is None and (self.process["match_lit"] or self.process["lamp_lit"]):
            if self._flame_query is None:
                from omni.physx import get_physx_scene_query_interface

                self._flame_query = get_physx_scene_query_interface()
            robot_paths = tuple((name, robot.prim_path) for name, robot in world.robots.items())
            hit_contact = None
            for source in ("match", "lamp"):
                if not self.process[source + "_lit"]:
                    continue
                if source == "match":
                    center = tuple(
                        a + b
                        for a, b in zip(
                            self.config.head_local_m,
                            self.config.get("match_flame_offset_m", MATCH_FLAME_OFFSET_M),
                        )
                    )
                    raw_half = self.config.get("match_flame_half_size_m", MATCH_FLAME_HALF_SIZE_M)
                    half = tuple(0.7 * v for v in raw_half)
                else:
                    if self._lamp_flame is None:
                        params = next(
                            e.parameters for e in self.definitions if e.entity_id == "lamp"
                        )
                        radius = params["flame_radius_m"] * 0.7
                        self._lamp_flame = (
                            params["flame_center_m"],
                            (radius, radius, params["flame_height_m"] * 0.35),
                        )
                    center, half = self._lamp_flame
                entity_pose = pose(state["entities"][source])
                world_center = tuple(a + b for a, b in zip(entity_pose.apply(center), offset))
                contact = flame_robot_overlap(
                    self._flame_query, half, world_center, entity_pose.orientation_wxyz, robot_paths
                )
                if contact is not None:
                    hit_contact = (source, *contact)
                    break
            if hit_contact is not None:
                self.flame_overlap_s += dt_f
                if self.flame_overlap_s >= dwell_limit:
                    source, arm, body, collider = hit_contact
                    self.flame_contact = {
                        "source": source,
                        "arm_id": arm,
                        "rigid_body": body,
                        "collider": collider,
                        "sim_time_s": now,
                    }
            else:
                self.flame_overlap_s = max(0.0, self.flame_overlap_s - dt_f)
        if self.flame_contact is not None:
            state["flame_safety_contact"] = self.flame_contact
        return state

    def _inside_cup(self, match, cup):
        c = self.config
        relative = pose(match).relative_to(pose(cup))
        if sqrt(relative.position_m[0] ** 2 + relative.position_m[1] ** 2) > c.cup_inner_radius_m:
            return False
        half = match["half_size"]
        for x in (-half[0], half[0]):
            for y in (-half[1], half[1]):
                for z in (-half[2], half[2]):
                    point = relative.apply((x, y, z))
                    if (
                        sqrt(point[0] ** 2 + point[1] ** 2) > c.cup_inner_radius_m + 0.012
                        or not c.cup_floor_m - 0.008 <= point[2] <= c.cup_rim_m + 0.015
                    ):
                        return False
        return True

    def _storage_relation(self, item, cabinet):
        """Compare the complete oriented item with the shared cabinet's usable volume."""
        lower, upper = self.config.drawer_storage_bounds_m
        relative = pose(item).relative_to(pose(cabinet))
        corners = [relative.apply(p) for p in product(*[(-v, v) for v in item["half_size"]])]
        low = [min(p[i] for p in corners) for i in range(3)]
        high = [max(p[i] for p in corners) for i in range(3)]
        inside = all(low[i] >= lower[i] - 0.003 and high[i] <= upper[i] for i in range(3))
        outside = any(high[i] < lower[i] - 0.003 or low[i] > upper[i] + 0.003 for i in range(3))
        return inside, outside

    @staticmethod
    def _substep_entity_grasped(obj):
        if hasattr(obj, "read_substep_arm_contact_forces"):
            arm_forces = obj.read_substep_arm_contact_forces()
            if arm_forces:
                return any(
                    min(hand.get("left_finger_n", 0.0), hand.get("right_finger_n", 0.0)) > 0.1
                    for hand in arm_forces.values()
                )
        if hasattr(obj, "read_substep_contact_force"):
            force = obj.read_substep_contact_force()
            if force is not None:
                return min(force.get("left_finger_n", 0.0), force.get("right_finger_n", 0.0)) > 0.1
        return False

    @staticmethod
    def _substep_finger_max_n(obj):
        if hasattr(obj, "read_substep_contact_force"):
            force = obj.read_substep_contact_force()
            if force is not None:
                return max(force.get("left_finger_n", 0.0), force.get("right_finger_n", 0.0))
        if hasattr(obj, "read_substep_arm_contact_forces"):
            arm_forces = obj.read_substep_arm_contact_forces()
            if arm_forces:
                return max(
                    max(hand.get("left_finger_n", 0.0), hand.get("right_finger_n", 0.0))
                    for hand in arm_forces.values()
                )
        return 0.0

    def _substep_half_size(self, obj, entity_id):
        half = getattr(obj, "_cached_half_size", None)
        if half is not None:
            return half
        spec = getattr(obj, "spec", None)
        if spec is not None and "half_size" in spec.parameters:
            return spec.parameters["half_size"]
        return self._entity_half_sizes[entity_id]

    def _apply_substep_sample(self, sample):
        now, lost, ready, box_ready, drawer_closed_ok = sample
        c, p = self.config, self.process
        if lost is not None:
            p["failure"] = lost + "_lost"
            return
        if ready is not None:
            self.disposal_since = (
                (now if self.disposal_since is None else self.disposal_since) if ready else None
            )
            if ready:
                p.update(match_lit=False, match_spent=True, stage="dispose")
            if (
                self.disposal_since is not None
                and now - self.disposal_since >= c.required_dwell_s - 1e-9
            ):
                p["match_disposed"] = True
        if box_ready is not None:
            self.return_since = (
                (now if self.return_since is None else self.return_since) if box_ready else None
            )
            if (
                self.return_since is not None
                and now - self.return_since >= c.required_dwell_s - 1e-9
            ):
                p["box_returned"] = True
            closed = bool(p["box_returned"] and box_ready and drawer_closed_ok)
            p["cabinet_closed_after_return"] = closed
            complete = bool(ready and closed and p["started_in_closed_cabinet"])
            self.success_since = (
                (now if self.success_since is None else self.success_since) if complete else None
            )
            if p["match_disposed"]:
                p["stage"] = (
                    "settling"
                    if complete
                    else "close_cabinet"
                    if p["box_returned"]
                    else "return_box"
                )

    def _sample_substep_endgame(self, scene, dt):
        c, p = self.config, self.process
        check_match = bool(p["lamp_lit"] and p["released_after_lighting"])
        check_box = bool(p["ignited_at_s"] is not None and p["box_removed"])
        if not (
            check_match
            or check_box
            or self.disposal_since is not None
            or self.return_since is not None
            or self.success_since is not None
            or p["box_returned"]
            or p["cabinet_closed_after_return"]
        ):
            return None, None, False

        ready = False
        if check_match:
            match_obj = scene.get("match")
            m_pos, m_quat, _, m_vel, _ = match_obj.read_substep_kinematics(dt)
            if sqrt(
                sum(v * v for v in m_vel)
            ) <= c.settled_speed_m_s and not self._substep_entity_grasped(match_obj):
                match_dict = {
                    "position": m_pos,
                    "orientation_wxyz": m_quat,
                    "half_size": self._substep_half_size(match_obj, "match"),
                }
                ready = self._inside_cup(match_dict, scene.get("waste_cup").get_state())

        box_ready = False
        drawer_closed_ok = False
        if check_box:
            box_obj = scene.get("matchbox")
            supported = (
                box_obj.read_substep_support_contact(c.storage_drawer_id) > 0.01
                if hasattr(box_obj, "read_substep_support_contact")
                else False
            )
            if supported and not self._substep_entity_grasped(box_obj):
                b_pos, b_quat, _, b_vel, _ = box_obj.read_substep_kinematics(dt)
                if sqrt(sum(v * v for v in b_vel)) <= c.settled_speed_m_s:
                    cab_obj = scene.get(c.storage_drawer_id)
                    cab_pos, cab_quat, _, _, _ = cab_obj.read_substep_kinematics(dt)
                    box_dict = {
                        "position": b_pos,
                        "orientation_wxyz": b_quat,
                        "half_size": self._substep_half_size(box_obj, "matchbox"),
                    }
                    cab_dict = {"position": cab_pos, "orientation_wxyz": cab_quat}
                    box_inside, _ = self._storage_relation(box_dict, cab_dict)
                    if box_inside:
                        box_ready = True
                        if hasattr(cab_obj, "read_substep_displacement"):
                            disp, jvel = cab_obj.read_substep_displacement(dt)
                        else:
                            cab_state = cab_obj.get_state()
                            disp = cab_state["displacement_m"]
                            jvel = cab_state.get("joint_velocity_m_s", 0.0)
                        drawer_closed_ok = (
                            abs(disp) <= max(c.drawer_closed_m, 0.030)
                            and abs(jvel) < 0.05
                            and self._substep_finger_max_n(cab_obj) <= 0.1
                        )
        return ready, box_ready, drawer_closed_ok

    def step_substep_events(self, scene, dt, sim_time_s):
        if self.process["failure"] or self.flame_contact is not None or self._latched_success:
            return
        if self._pending_substep is not None:
            sample = self._pending_substep
            self._pending_substep = None
            self._apply_substep_sample(sample)
            if self.process["failure"]:
                return
        c, p = self.config, self.process
        if (
            self.success_since is not None
            and sim_time_s - self.success_since >= c.required_dwell_s - 1e-9
        ):
            self._latched_success = True
            return
        lost = check_substep_min_z(scene, ("match", "matchbox"), self._lost_height, dt)
        if lost is not None:
            self._pending_substep = (sim_time_s, lost, None, None, False)
            return
        if p["match_lit"] and not p["lamp_lit"]:
            match = scene.get("match")
            pos, quat, _, _, _ = match.read_substep_kinematics(dt)
            tip = Pose(tuple(pos), tuple(quat)).apply(c.head_local_m)
            wick = pose(scene.get("lamp").get_state()).apply(c.wick_local_m)
            held = any(
                min(hand["left_finger_n"], hand["right_finger_n"]) > 0.1
                for hand in match.read_substep_arm_contact_forces().values()
            )
            if not held or dist(tip, wick) > max(c.wick_radius_m, 0.035):
                self._last_wick_break_s = sim_time_s

        ready, box_ready, drawer_closed_ok = self._sample_substep_endgame(scene, dt)
        if ready is not None or box_ready is not None:
            self._pending_substep = (sim_time_s, None, ready, box_ready, drawer_closed_ok)

    def begin_score_window(self, length):
        if self.process["failure"] or self.flame_contact is not None or self._latched_success:
            return None
        c, p = self.config, self.process
        lost_height = self._lost_height
        check_wick = bool(p["match_lit"] and not p["lamp_lit"])
        check_match = bool(p["lamp_lit"] and p["released_after_lighting"])
        check_box = bool(p["ignited_at_s"] is not None and p["box_removed"])
        endgame_active = bool(
            check_match
            or check_box
            or self.disposal_since is not None
            or self.return_since is not None
            or self.success_since is not None
            or p["box_returned"]
            or p["cabinet_closed_after_return"]
            or self._pending_substep is not None
        )
        storage_drawer_id = str(c.storage_drawer_id)
        settled_speed = float(c.settled_speed_m_s)

        def observe(scene, dt, now):
            m_loc = substep_local_position(scene, "match", dt)
            b_loc = substep_local_position(scene, "matchbox", dt)
            m_z = float(m_loc[2]) if m_loc is not None else None
            b_z = float(b_loc[2]) if b_loc is not None else None
            if (m_z is not None and m_z < lost_height) or (b_z is not None and b_z < lost_height):
                return (float(now), m_z, b_z, None, None, None)

            wick_obs = None
            if check_wick:
                match_obj = scene.get("match")
                m_pos, m_quat, _, _, _ = match_obj.read_substep_kinematics(dt)
                lamp_s = scene.get("lamp").get_state()
                held = any(
                    min(hand["left_finger_n"], hand["right_finger_n"]) > 0.1
                    for hand in match_obj.read_substep_arm_contact_forces().values()
                )
                wick_obs = (
                    (float(m_pos[0]), float(m_pos[1]), float(m_pos[2])),
                    (float(m_quat[0]), float(m_quat[1]), float(m_quat[2]), float(m_quat[3])),
                    tuple(float(v) for v in lamp_s["position"]),
                    tuple(float(v) for v in lamp_s.get("orientation_wxyz", (1, 0, 0, 0))),
                    bool(held),
                )

            if not endgame_active:
                return (float(now), m_z, b_z, wick_obs, None, None)

            match_obs = None
            if check_match:
                match_obj = scene.get("match")
                m_pos, m_quat, _, m_vel, _ = match_obj.read_substep_kinematics(dt)
                if sqrt(
                    m_vel[0] * m_vel[0] + m_vel[1] * m_vel[1] + m_vel[2] * m_vel[2]
                ) <= settled_speed and not self._substep_entity_grasped(match_obj):
                    cup_s = scene.get("waste_cup").get_state()
                    match_obs = (
                        (float(m_pos[0]), float(m_pos[1]), float(m_pos[2])),
                        (float(m_quat[0]), float(m_quat[1]), float(m_quat[2]), float(m_quat[3])),
                        tuple(float(v) for v in self._substep_half_size(match_obj, "match")),
                        tuple(float(v) for v in cup_s["position"]),
                        tuple(float(v) for v in cup_s.get("orientation_wxyz", (1, 0, 0, 0))),
                    )

            box_obs = None
            if check_box:
                box_obj = scene.get("matchbox")
                supported = (
                    box_obj.read_substep_support_contact(storage_drawer_id) > 0.01
                    if hasattr(box_obj, "read_substep_support_contact")
                    else False
                )
                if supported and not self._substep_entity_grasped(box_obj):
                    b_pos, b_quat, _, b_vel, _ = box_obj.read_substep_kinematics(dt)
                    if (
                        sqrt(b_vel[0] * b_vel[0] + b_vel[1] * b_vel[1] + b_vel[2] * b_vel[2])
                        <= settled_speed
                    ):
                        cab_obj = scene.get(storage_drawer_id)
                        cab_pos, cab_quat, _, _, _ = cab_obj.read_substep_kinematics(dt)
                        if hasattr(cab_obj, "read_substep_displacement"):
                            disp, jvel = cab_obj.read_substep_displacement(dt)
                        elif hasattr(cab_obj, "get_state"):
                            cab_s = cab_obj.get_state()
                            disp = cab_s["displacement_m"]
                            jvel = cab_s.get("joint_velocity_m_s", 0.0)
                        else:
                            disp = jvel = None
                        box_obs = (
                            (float(b_pos[0]), float(b_pos[1]), float(b_pos[2])),
                            (
                                float(b_quat[0]),
                                float(b_quat[1]),
                                float(b_quat[2]),
                                float(b_quat[3]),
                            ),
                            tuple(float(v) for v in self._substep_half_size(box_obj, "matchbox")),
                            (float(cab_pos[0]), float(cab_pos[1]), float(cab_pos[2])),
                            (
                                float(cab_quat[0]),
                                float(cab_quat[1]),
                                float(cab_quat[2]),
                                float(cab_quat[3]),
                            ),
                            None if disp is None else float(disp),
                            None if jvel is None else float(jvel),
                            float(self._substep_finger_max_n(cab_obj)),
                        )

            return (float(now), m_z, b_z, wick_obs, match_obs, box_obs)

        return ScoreWindow(self, length, observe, self._match_lamp_window)

    def _match_lamp_window(self, frames, dt):
        c, p = self.config, self.process
        n = len(frames)
        match_zs = np.fromiter(
            (float("inf") if f[1] is None else f[1] for f in frames), dtype=np.float64, count=n
        )
        box_zs = np.fromiter(
            (float("inf") if f[2] is None else f[2] for f in frames), dtype=np.float64, count=n
        )
        match_lost = (match_zs < self._lost_height).tolist()
        box_lost = (box_zs < self._lost_height).tolist()
        required_dwell = float(c.required_dwell_s)
        head_local = tuple(float(v) for v in c.head_local_m)
        wick_local = tuple(float(v) for v in c.wick_local_m)
        wick_limit = max(float(c.wick_radius_m), 0.035)
        drawer_closed_limit = max(float(c.drawer_closed_m), 0.030)
        check_match = bool(p["lamp_lit"] and p["released_after_lighting"])
        check_box = bool(p["ignited_at_s"] is not None and p["box_removed"])

        for i, (now, _, _, wick_obs, match_obs, box_obs) in enumerate(frames):
            if p["failure"] or self.flame_contact is not None or self._latched_success:
                break
            if self._pending_substep is not None:
                sample = self._pending_substep
                self._pending_substep = None
                self._apply_substep_sample(sample)
                if p["failure"]:
                    break
            if self.success_since is not None and now - self.success_since >= required_dwell - 1e-9:
                self._latched_success = True
                break
            lost = "match" if match_lost[i] else ("matchbox" if box_lost[i] else None)
            if lost is not None:
                self._pending_substep = (now, lost, None, None, False)
                continue
            if p["match_lit"] and not p["lamp_lit"] and wick_obs is not None:
                m_pos, m_quat, lamp_pos, lamp_quat, held = wick_obs
                if not held:
                    self._last_wick_break_s = now
                else:
                    tip = Pose(m_pos, m_quat).apply(head_local)
                    wick = Pose(lamp_pos, lamp_quat).apply(wick_local)
                    if dist(tip, wick) > wick_limit:
                        self._last_wick_break_s = now
            if not (
                check_match
                or check_box
                or self.disposal_since is not None
                or self.return_since is not None
                or self.success_since is not None
                or p["box_returned"]
                or p["cabinet_closed_after_return"]
            ):
                continue
            ready = False
            if check_match and match_obs is not None:
                m_pos, m_quat, m_half, cup_pos, cup_quat = match_obs
                ready = self._inside_cup(
                    {"position": m_pos, "orientation_wxyz": m_quat, "half_size": m_half},
                    {"position": cup_pos, "orientation_wxyz": cup_quat},
                )
            box_ready = False
            drawer_closed_ok = False
            if check_box and box_obs is not None:
                b_pos, b_quat, b_half, cab_pos, cab_quat, disp, jvel, cab_finger_max = box_obs
                box_inside, _ = self._storage_relation(
                    {"position": b_pos, "orientation_wxyz": b_quat, "half_size": b_half},
                    {"position": cab_pos, "orientation_wxyz": cab_quat},
                )
                if box_inside:
                    box_ready = True
                    drawer_closed_ok = (
                        disp is not None
                        and abs(disp) <= drawer_closed_limit
                        and abs(jvel) < 0.05
                        and cab_finger_max <= 0.1
                    )
            self._pending_substep = (now, None, ready, box_ready, drawer_closed_ok)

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
        if dt == 0 or self.process["failure"]:
            return ()
        c, p = self.config, self.process
        entities, now = state["entities"], state["sim_time_s"]
        if not isfinite(now) or (self.previous_time is not None and now <= self.previous_time):
            raise ValueError("simulation clock must advance monotonically")
        self._pending_substep = None
        if self._latched_success:
            self.previous_time = now
            return ()
        match, box = entities["match"], entities["matchbox"]
        match_held_left = held_by(match, "left")
        match_held_right = held_by(match, "right")
        any_match_held = match_held_left or match_held_right
        box_held_left = held_by(box, "left")
        box_held_right = held_by(box, "right")
        any_box_held = box_held_left or box_held_right
        match_held = any_match_held
        both = (match_held_left and box_held_right) or (match_held_right and box_held_left)
        p["both_held"] = both
        cabinet = entities[c.storage_drawer_id]
        match_inside, match_outside = self._storage_relation(match, cabinet)
        box_inside, box_outside = self._storage_relation(box, cabinet)
        up = pose(box).apply((0, 0, 1))[2] - box["position"][2]
        if self.previous_time is None:
            p["started_in_closed_cabinet"] = (
                match_inside
                and box_inside
                and up >= 0.966
                and all(
                    abs(entities[name]["displacement_m"]) <= c.drawer_closed_m
                    for name in c.drawer_ids
                )
            )
            if not p["started_in_closed_cabinet"]:
                p["failure"] = "objects_must_start_inside_closed_cabinet"
        p["cabinet_opened"] |= cabinet["displacement_m"] >= min(c.drawer_open_m, 0.12)
        p["match_removed"] |= (
            p["cabinet_opened"] and (any_match_held or not match_inside) and match_outside
        )
        self.handoff_since = (
            (now if self.handoff_since is None else self.handoff_since)
            if p["match_removed"] and match_held_left and match_held_right
            else None
        )
        if self.handoff_since is not None and now - self.handoff_since >= 0.15:
            p["handoff_both_held"] = True
        p["handoff_complete"] |= (
            p["handoff_both_held"] and any_match_held and not (match_held_left and match_held_right)
        )
        p["box_removed"] |= p["cabinet_opened"] and (any_box_held or not box_inside) and box_outside
        acquired = any_match_held and p["match_removed"] and (both or p["box_removed"])
        tip_world = pose(match).apply(c.head_local_m)
        tip_box = pose(box).inverse().apply(tip_world)
        delta = tuple(tip_box[i] - c.striker_center_m[i] for i in range(3))
        on_striker = (
            abs(delta[0]) <= max(c.striker_half_xy_m[0], 0.070)
            and abs(delta[1]) <= max(c.striker_half_xy_m[1], 0.028)
            and abs(delta[2]) <= max(c.strike_tolerance_m, 0.014)
        )
        if not p["match_lit"] and not p["match_spent"]:
            p["stage"] = (
                "strike" if acquired else "acquire" if p["cabinet_opened"] else "open_cabinet"
            )
            # Frictional charge cools continuously; a single solver tick with
            # zero speed/contact/alignment does not instantaneously erase prior work.
            p["strike_distance_m"] *= exp(-dt / c.strike_cooling_s)
            match_supp = match.get("support_contact_n", {}).get("matchbox", 0)
            match_supp_peak = (match.get("support_contact_peak_n") or {}).get("matchbox", 0)
            contact = max(match_supp, match_supp_peak) > 0.001
            if acquired and on_striker and contact and self.previous_tip is not None:
                elapsed = now - self.previous_time
                travel = dist(tip_box[:2], self.previous_tip[:2])
                speed = travel / elapsed
                if c.strike_speed_min_m_s <= speed <= c.strike_speed_max_m_s:
                    p["strike_distance_m"] += travel
                if p["strike_distance_m"] >= c.strike_distance_m:
                    p.update(match_lit=True, ignited_at_s=now, stage="light_lamp")
            elif not acquired:
                p["strike_distance_m"] = 0.0
        self.previous_tip = (
            tip_box
            if acquired
            and on_striker
            and max(
                match.get("support_contact_n", {}).get("matchbox", 0),
                (match.get("support_contact_peak_n") or {}).get("matchbox", 0),
            )
            > 0.001
            else None
        )
        burn_limit = max(float(c.match_burn_s), 18.0)
        if p["match_lit"] and now - p["ignited_at_s"] >= burn_limit:
            p.update(match_lit=False, match_spent=True)
            if not p["lamp_lit"]:
                p["failure"] = "match_burned_out_before_lighting"
        wick = pose(entities["lamp"]).apply(c.wick_local_m)
        if not p["lamp_lit"]:
            near_wick = (
                p["match_lit"]
                and match_held
                and dist(tip_world, wick) <= max(c.wick_radius_m, 0.035)
            )
            # A break inside a scoring interval discards time before that break.
            if self._last_wick_break_s is not None:
                p["wick_contact_s"] = (
                    max(0.0, min(dt, now - self._last_wick_break_s)) if near_wick else 0.0
                )
                self._last_wick_break_s = None
            else:
                p["wick_contact_s"] = p["wick_contact_s"] + dt if near_wick else 0.0
            if p["wick_contact_s"] >= min(c.wick_dwell_s, 0.25) - 1e-9:
                p.update(lamp_lit=True, lamp_lit_at_s=now, stage="dispose")
        if p["lamp_lit"] and now > p["lamp_lit_at_s"] and self.previous_held and not match_held:
            p["released_after_lighting"] = True
        contained = self._inside_cup(match, entities["waste_cup"])
        settled = sqrt(sum(v * v for v in match["velocity"])) <= c.settled_speed_m_s
        ready = (
            p["lamp_lit"]
            and p["released_after_lighting"]
            and not match.get("grasped", False)
            and contained
            and settled
        )
        self.disposal_since = (
            (now if self.disposal_since is None else self.disposal_since) if ready else None
        )
        if ready:
            # The benchmark cup is a quenching receiver; no fluid dynamics claimed.
            p.update(match_lit=False, match_spent=True, stage="dispose")
        if (
            self.disposal_since is not None
            and now - self.disposal_since >= c.required_dwell_s - 1e-9
        ):
            p["match_disposed"] = True
        box_supports = box.get("support_contact_n", {})
        supported = box_supports.get(c.storage_drawer_id, 0) > 0.01
        box_ready = (
            p["ignited_at_s"] is not None
            and p["box_removed"]
            and box_inside
            and not box.get("grasped", False)
            and supported
            and sqrt(sum(v * v for v in box["velocity"])) <= c.settled_speed_m_s
        )
        self.return_since = (
            (now if self.return_since is None else self.return_since) if box_ready else None
        )
        if self.return_since is not None and now - self.return_since >= c.required_dwell_s - 1e-9:
            p["box_returned"] = True
        closed = (
            p["box_returned"]
            and box_ready
            and abs(cabinet["displacement_m"]) <= max(c.drawer_closed_m, 0.030)
            and abs(cabinet.get("joint_velocity_m_s", 0)) < 0.05
            and max(
                (cabinet.get("contact_force_n") or {}).get(name, 0)
                for name in ("left_finger_n", "right_finger_n")
            )
            <= 0.1
        )
        p["cabinet_closed_after_return"] = closed
        complete = ready and closed and p["started_in_closed_cabinet"]
        self.success_since = (
            (now if self.success_since is None else self.success_since) if complete else None
        )
        if p["match_disposed"]:
            p["stage"] = (
                "settling" if complete else "close_cabinet" if p["box_returned"] else "return_box"
            )
        for entity_id in ("match", "matchbox"):
            if entities[entity_id]["position"][2] < c.lost_height_m:
                p["failure"] = entity_id + "_lost"
        self.previous_time, self.previous_held = now, match_held
        flags = (p["match_lit"], p["lamp_lit"])
        if flags == self.visuals:
            return ()
        self.visuals = flags
        return self.flame_commands(*flags)

    subtask_weights = {
        "drawer_opened": 10,
        "match_retrieved": 5,
        "box_retrieved": 5,
        "match_ignited": 20,
        "lamp_lit": 25,
        "match_disposed": 15,
        "box_returned": 5,
        "cabinet_closed": 5,
        "native": 10,
    }

    def subtask_progress(self, state, result):
        p = self.process
        return {
            "drawer_opened": (10, p["cabinet_opened"]),
            "match_retrieved": (5, p["match_removed"]),
            "box_retrieved": (5, p["box_removed"]),
            "match_ignited": (20, p["ignited_at_s"] is not None),
            "lamp_lit": (25, p["lamp_lit"]),
            "match_disposed": (15, p["match_disposed"]),
            "box_returned": (5, p["box_returned"]),
            "cabinet_closed": (5, p["box_returned"] and p["cabinet_closed_after_return"]),
        }

    @measured_progress
    def evaluate(self, state):
        p = self.process
        metrics = {
            key: float(p[key])
            for key in (
                "strike_distance_m",
                "wick_contact_s",
                "lamp_lit",
                "released_after_lighting",
                "cabinet_opened",
                "match_removed",
                "box_removed",
                "handoff_complete",
                "box_returned",
                "cabinet_closed_after_return",
            )
        }
        metrics["match_burn_limit_s"] = max(float(self.config.match_burn_s), 18.0)
        if p["ignited_at_s"] is not None and p["lamp_lit_at_s"] is not None:
            metrics["ignition_to_lamp_s"] = p["lamp_lit_at_s"] - p["ignited_at_s"]
        contact = self.flame_contact
        metrics["robot_flame_overlap"] = float(contact is not None)
        # The flame query runs at snapshot time, after the substep dwell check.
        # A newly confirmed safety violation takes precedence at this boundary.
        if contact is not None:
            metrics["flame_contact_s"] = float(contact["sim_time_s"])
            metrics[f"flame_hit_{contact['arm_id']}"] = 1.0
            return TaskResult(TaskStatus.FAILURE, f"robot_in_{contact['source']}_flame", metrics)
        if p["failure"]:
            return TaskResult(TaskStatus.FAILURE, p["failure"], metrics)
        if self._latched_success or (
            self.success_since is not None
            and state["sim_time_s"] - self.success_since >= self.config.required_dwell_s - 1e-9
        ):
            return TaskResult(
                TaskStatus.SUCCESS, "lamp_lit_match_disposed_cabinet_restored", metrics
            )
        return TaskResult(TaskStatus.RUNNING, metrics=metrics)
