"""Parallel dual-Panda expansion of CUP-SEARCH-01.

CUP-SEARCH-01 uses one Panda. This task keeps that arm and loads two of them
through the named-arm interface (the same robots list and arms stage added for
dual ARX5). Both arms operate in parallel. The lighter cup is opened first.
The other cup stays on the turntable once the ball is visible. The free arm
takes the ball while the arm that uncovered it puts that cup down.
"""

from collections import Counter
from dataclasses import replace
from math import cos, dist, hypot, sin

import numpy as np

from ruabench.core.language import instruction_template
from ruabench.core.state import contact_forces_by_arm, grasping_arm_ids
from ruabench.task.base import TaskResult, TaskStatus
from ruabench.task.family.target_selection.find_ball.task import Task, covers_ball
from ruabench.task.shared.predicates import grasp_contact_n, max_hand_contact_n, speed
from ruabench.task.shared.scoring.score_window import ScoreWindow

__all__ = ["DualCupSearchTask", "catcher_arm_for"]


def catcher_arm_for(hidden_cup):
    """The arm that did not lift the covering cup is free to take the ball."""
    if hidden_cup == "cup0":
        return "left"
    if hidden_cup == "cup1":
        return "right"
    raise ValueError(f"hidden cup must be cup0 or cup1, got {hidden_cup}")


def cup_lightness(entity):
    """Higher means open this cup first. Faceted RoboDojo cups read as white."""
    path = str(entity.parameters.get("usd_path", ""))
    if "faceted_inverted" in path:
        return 3
    if "ribbed_inverted" in path:
        return 1
    if "tapered_" in path:
        return 0
    return 2


def choose_first_cup(definitions):
    cups = [entity for entity in definitions if entity.entity_id in ("cup0", "cup1")]
    return max(
        cups, key=lambda entity: (cup_lightness(entity), entity.entity_id == "cup0")
    ).entity_id


class DualCupSearchTask(Task):
    task_id = "B-CUP-SEARCH-01"
    instruction = instruction_template("B-CUP-SEARCH-01")

    def clutter_table_bounds(self, placement):
        bounds = self.config.get("placement_bounds")
        if bounds is not None and bounds.robot_base_xy_m[0] > -0.50:
            # Dual-arm bases sit 0.48 m apart on the 3.5 m table; widen Y band slightly so
            # 6-8 distractors always pack cleanly outside both pedestals on every seed.
            table = np.asarray(placement.table_bounds_xy_m, dtype=float).copy()
            table[0][1] = min(table[0][1], -0.78)
            table[1][1] = max(table[1][1], 0.78)
            return table
        return super().clutter_table_bounds(placement)

    def clutter_uses_panda_reach(self) -> bool:
        bounds = self.config.get("placement_bounds")
        return not (bounds is not None and bounds.robot_base_xy_m[0] > -0.50)

    def clutter_layout(self, specs, rng):
        support, anchor, z, extra_reserved = super().clutter_layout(specs, rng)
        bounds = self.config.get("placement_bounds")
        if bounds is not None and bounds.robot_base_xy_m[0] > -0.50:
            # Reserve twin tabletop ARX5 pedestals/bases so distractors never clip them on any seed.
            base_half = np.asarray([0.14, 0.14])
            extra_reserved = [
                *extra_reserved,
                (np.asarray([-0.30, -0.24]), base_half),
                (np.asarray([-0.30, 0.24]), base_half),
            ]
        return support, anchor, z, extra_reserved

    def sample_destinations(self):
        bounds = self.config.get("placement_bounds")
        if bounds is None or bounds.robot_base_xy_m[0] <= -0.50:
            return super().sample_destinations()
        jitter = self.config.get("position_jitter_m", {})
        base = {e.entity_id: tuple(e.position) for e in self.config.entities}
        specs = {e.entity_id: e for e in self.definitions}
        moved = tuple(jitter)
        arm_bases = ((-0.30, -0.24), (-0.30, 0.24))
        rejected = Counter()
        positions = {e.entity_id: e.position for e in self.definitions}
        for attempt in range(bounds.max_attempts):
            if attempt:
                for name in moved:
                    positions[name] = tuple(
                        base[name][i] + self.rng.uniform(-jitter[name][i], jitter[name][i])
                        for i in range(3)
                    )
            reason = None
            for name in moved:
                pos, half = positions[name], specs[name].parameters["half_size"]
                if any(
                    pos[i] - half[i] < bounds.table_xy_m[i][0]
                    or pos[i] + half[i] > bounds.table_xy_m[i][1]
                    for i in (0, 1)
                ):
                    reason = "outside_table"
                elif (
                    hypot(pos[0] - bounds.robot_base_xy_m[0], pos[1] - bounds.robot_base_xy_m[1])
                    + max(half[:2])
                    > bounds.max_reach_m
                ):
                    reason = "outside_reach_envelope"
                elif (
                    name == "pad0"
                    and pos[1] > -bounds.pad_min_abs_y_m
                    or name == "pad1"
                    and pos[1] < bounds.pad_min_abs_y_m
                ):
                    reason = "pad_side_clearance"
                elif any(dist(pos[:2], arm_xy) < max(half[:2]) + 0.14 for arm_xy in arm_bases):
                    reason = "arm_base_clearance"
                elif name == "pad0" and dist(pos[:2], arm_bases[0]) > 0.48:
                    reason = "outside_arm_reach"
                elif name == "pad1" and dist(pos[:2], arm_bases[1]) > 0.48:
                    reason = "outside_arm_reach"
                elif name == "bowl" and any(dist(pos[:2], arm_xy) > 0.48 for arm_xy in arm_bases):
                    reason = "outside_arm_reach"
                if reason:
                    break
            if reason is None:
                names = (*moved, "turntable")
                for i, name in enumerate(names):
                    for other in names[i + 1 :]:
                        radii = max(specs[name].parameters["half_size"][:2]) + max(
                            specs[other].parameters["half_size"][:2]
                        )
                        if (
                            dist(positions[name][:2], positions[other][:2])
                            < radii + bounds.minimum_gap_m
                        ):
                            reason = "overlapping_footprints"
                            break
                    if reason:
                        break
            if reason is None:
                self.definitions = tuple(
                    replace(e, position=positions[e.entity_id]) for e in self.definitions
                )
                self.origins = {e.entity_id: e.position for e in self.definitions}
                self.sampled["jittered_positions"] = {n: list(positions[n]) for n in moved}
                self.sampled["placement_sampling"] = dict(
                    attempts=attempt + 1, rejected=dict(rejected)
                )
                return
            rejected[reason] += 1
        raise ValueError("no supported separated destination layout: " + str(dict(rejected)))

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.catcher_arm = catcher_arm_for(self.hidden_cup)
        self.first_cup = choose_first_cup(self.definitions)
        self.second_cup = "cup1" if self.first_cup == "cup0" else "cup0"
        self.clutter_arm = "left" if getattr(self, "clutter_support", None) == "pad1" else "right"
        clearing = set(getattr(self, "clearing_ids", ()))
        updated = []
        for entity in self.definitions:
            arm = None
            if entity.entity_id == "cup0":
                arm = "right"
            elif entity.entity_id == "cup1":
                arm = "left"
            elif entity.entity_id == "ball":
                arm = self.catcher_arm
            elif entity.entity_id in clearing:
                arm = self.clutter_arm
            if arm is None:
                updated.append(entity)
                continue
            parameters = dict(entity.parameters)
            parameters["grasp_arm_id"] = arm
            updated.append(replace(entity, parameters=parameters))
        self.definitions = tuple(updated)
        self.sampled["catcher_arm"] = self.catcher_arm
        self.sampled["first_cup"] = self.first_cup
        self.sampled["clutter_arm"] = self.clutter_arm

    def reset_state(self):
        super().reset_state()
        self.parallel_motion_s = 0.0
        self._arm_points = {}

    def state_fields(self):
        fields = dict(super().state_fields())
        fields["catcher_arm"] = getattr(self, "catcher_arm", None)
        fields["first_cup"] = getattr(self, "first_cup", None)
        fields["parallel_motion_s"] = round(getattr(self, "parallel_motion_s", 0.0), 3)
        return fields

    def update(self, state, dt):
        commands = super().update(state, dt)
        robots = state.get("robots") or {}
        previous = self._arm_points
        points = {}
        moving = {}
        for name in ("left", "right"):
            point = tuple((robots.get(name) or {}).get("finger_mid_position") or ())
            points[name] = point
            last = previous.get(name)
            speed = 0.0
            if point and last and dt > 0:
                speed = sum((point[i] - last[i]) ** 2 for i in range(3)) ** 0.5 / dt
            moving[name] = speed > 0.02
        self._arm_points = points
        if moving["left"] and moving["right"]:
            self.parallel_motion_s += dt
        if isinstance(self.process, dict):
            self.process["catcher_arm"] = self.catcher_arm
            self.process["parallel_motion_s"] = round(self.parallel_motion_s, 3)
        return commands

    @staticmethod
    def _any_arm_touching(entity, *, threshold=0.08):
        forces = entity.get("contact_force_n") or {}
        if (
            max(
                forces.get(k, 0.0)
                for k in ("robot_n", "left_finger_n", "right_finger_n", "hand_max_n")
            )
            > threshold
        ):
            return True
        for row in contact_forces_by_arm(entity).values():
            if (
                max(
                    (row or {}).get(k, 0.0)
                    for k in ("robot_n", "left_finger_n", "right_finger_n", "hand_max_n")
                )
                > threshold
            ):
                return True
        return False

    @classmethod
    def _any_arm_holding(cls, entity, state=None, *, threshold=0.08):
        if grasping_arm_ids(entity):
            return True
        forces = entity.get("contact_force_n") or {}
        if entity.get("grasped", False) and grasp_contact_n(forces) > threshold:
            return True
        for row in contact_forces_by_arm(entity).values():
            if grasp_contact_n(row or {}) > threshold:
                return True
        if state is not None:
            pos = entity.get("position")
            robots = state.get("robots") or {}
            if pos is not None:
                for robot in robots.values():
                    fm = (robot or {}).get("finger_mid_position")
                    gap = (robot or {}).get("finger_gap")
                    if (
                        fm
                        and gap is not None
                        and dist(fm, pos) < 0.045
                        and gap < 0.068
                        and cls._any_arm_touching(entity, threshold=0.04)
                    ):
                        return True
        return False

    def observe_cup_motion(self, state):
        entities = state["entities"]
        table = entities["turntable"]
        angle = table["angle_rad"]
        c, s = cos(angle), sin(angle)

        def local(position):
            x, y, z = (a - b for a, b in zip(position, table["position"]))
            return (c * x + s * y, -s * x + c * y, z)

        ball = local(entities["ball"]["position"])
        covered = False
        for name in ("cup0", "cup1"):
            cup = entities[name]
            pos = local(cup["position"])
            over_ball = covers_ball(pos, ball)
            covered |= over_ball
            touching = self._any_arm_touching(cup, threshold=0.08)
            if touching:
                self.cup_contact_start.setdefault(name, (pos, over_ball))
            anchor = self.cup_contact_start.get(name)
            if anchor is not None and dist(pos, anchor[0]) >= 0.005:
                self.moved_cups.add(name)
                if (
                    name == self.hidden_cup
                    and anchor[1]
                    and covers_ball(anchor[0], ball)
                    and not over_ball
                ):
                    self.uncovered_hidden = True
            if not touching:
                self.cup_contact_start.pop(name, None)
        self.earned_reveal |= self.uncovered_hidden and not covered

    def _observe_ball_capture(self, scene, dt, table_obj, table_pos, ball_obj, ball_pos):
        # A catch by either arm or a valid bowl landing takes priority over escape.
        arm_forces = ball_obj.read_substep_arm_contact_forces()
        contact = ball_obj.read_substep_contact_force() or {}
        ball = {
            "contact_force_by_arm_n": arm_forces,
            "contact_force_n": contact,
            "grasped": not arm_forces and grasp_contact_n(contact) > 0.1,
        }
        if self._any_arm_holding(ball):
            self.ball_captured = True
            return
        table_half = (
            getattr(table_obj, "_cached_half_size", None) or table_obj.spec.parameters["half_size"]
        )
        ball_half = (
            getattr(ball_obj, "_cached_half_size", None) or ball_obj.spec.parameters["half_size"]
        )
        support = ball_obj.read_substep_support_contact("bowl")
        if support > 0.005:
            # Pair the observed support with position and velocity from this same tick.
            ball.update(
                position=ball_pos,
                half_size=ball_half,
                velocity=ball_obj.read_substep_kinematics(dt)[3],
                support_contact_n={"bowl": support},
            )
            if self.ball_delivered(
                {"entities": {"ball": ball, "bowl": scene.get("bowl").get_state()}}
            ):
                self.ball_captured = True
                return
        # A one-finger contact can be a grasp near a closed gripper. Only the
        # complete state includes gripper poses, so defer ambiguous cases.
        if self._any_arm_touching(ball, threshold=0.04):
            return
        if self._fail_ball_escape and self._outside_turntable(
            ball_pos, ball_half, table_pos, table_half
        ):
            self.ball_escaped = True

    @staticmethod
    def _outside_turntable(ball_pos, ball_half, table_pos, table_half):
        return dist(ball_pos[:2], table_pos[:2]) - ball_half[0] > table_half[0] + 0.015

    @staticmethod
    def _substep_support_targets(name):
        return ("bowl",) if name == "ball" else ("pad0", "pad1", "turntable")

    def delivery_result(self, state, cups_safe, delivered):
        # An intervening touch interrupts a continuous release, but does not
        # invalidate placement credit at the current, genuinely released frame.
        substep_synced = (
            getattr(self, "_substep_eval_time", None) is not None
            and abs(state["sim_time_s"] - self._substep_eval_time) <= 1e-9
        )
        if self.since is not None and not substep_synced:
            for name in ("ball", "cup0", "cup1"):
                entity = state["entities"][name]
                peaks = {
                    "contact_force_n": entity.get("contact_force_peak_n"),
                    "contact_force_by_arm_n": entity.get("contact_force_peak_by_arm_n"),
                }
                if self._any_arm_touching(peaks, threshold=0.12):
                    self.since = None
                    break
        return super().delivery_result(state, cups_safe, delivered)

    def check_escape(self, state):
        ball, table = (state["entities"][n] for n in ("ball", "turntable"))
        held = self._any_arm_holding(ball, state=state)
        delivered = self.ball_delivered(state)
        outside = self._outside_turntable(
            ball["position"], ball["half_size"], table["position"], table["half_size"]
        )
        if held or delivered:
            if not self.ball_escaped:
                self.ball_captured = True
        elif self.config.get("fail_ball_escape", False) and not self.ball_captured and outside:
            self.ball_escaped = True

    @staticmethod
    def _outside_search_area(x, y, z):
        return not (-0.75 < x < 0.75 and -1.25 < y < 1.25 and 0.72 < z < 1.85)

    def _observe_search_bounds(self, scene, ball_pos, cup_positions):
        if getattr(self, "_substep_lost", False):
            return
        ox, oy, oz = getattr(getattr(scene, "loader", None), "offset", (0, 0, 0))
        for name in ("cup0", "cup1", "ball"):
            pos = ball_pos if name == "ball" else cup_positions[name]
            z = pos[2] - oz
            if not self._outside_search_area(pos[0] - ox, pos[1] - oy, z):
                continue
            if z > 0.65:
                # The full evaluator can infer a grasp from a nearby closed gripper
                # with a single contact. Defer ambiguous cases to that evaluator.
                obj = scene.get(name)
                if not hasattr(obj, "read_substep_arm_contact_forces"):
                    continue
                forces = obj.read_substep_arm_contact_forces()
                if not forces or self._any_arm_touching(
                    {"contact_force_by_arm_n": forces}, threshold=0.04
                ):
                    continue
            self._substep_lost = True
            return

    def search_failure(self, state):
        self.check_escape(state)
        self.process.update(ball_captured=self.ball_captured, ball_escaped=self.ball_escaped)
        if self.ball_escaped:
            return TaskResult(TaskStatus.FAILURE, "ball_escaped_turntable", dict(self.process))
        if getattr(self, "_substep_lost", False):
            return TaskResult(TaskStatus.FAILURE, "cup_or_ball_lost", dict(self.process))
        for name in ("cup0", "cup1", "ball"):
            ent = state["entities"][name]
            x, y, z = ent["position"]
            if self._any_arm_holding(ent, state=state) and z > 0.65:
                continue
            if self._outside_search_area(x, y, z):
                return TaskResult(TaskStatus.FAILURE, "cup_or_ball_lost", dict(self.process))
        return None

    @classmethod
    def _dual_supported(cls, state, object_id, target_id, *, radius=0.095, height=0.14):
        obj, target = state["entities"][object_id], state["entities"][target_id]
        if cls._any_arm_holding(obj, state=state) or cls._any_arm_touching(obj, threshold=0.12):
            return False
        has_contact = obj.get("support_contact_n", {}).get(target_id, 0) > 0.005 or (
            target_id in ("pad0", "pad1")
            and dist(obj["position"][:2], target["position"][:2]) < radius
            and abs(obj["position"][2] - target.get("floor_z", target["position"][2])) < 0.075
        )
        return (
            dist(obj["position"][:2], target["position"][:2]) < radius
            and abs(obj["position"][2] - target.get("floor_z", target["position"][2])) < height
            and has_contact
            and speed(obj) < 0.04
        )

    @classmethod
    def cup_safe(cls, state, name):
        return (
            cls._dual_supported(state, name, "pad" + name[-1], radius=0.10)
            or cls._dual_supported(state, name, "pad0" if name == "cup1" else "pad1", radius=0.10)
            or cls._dual_supported(state, name, "turntable", radius=0.18)
        )

    def ball_delivered(self, state):
        ball, bowl = state["entities"]["ball"], state["entities"]["bowl"]
        inside = all(
            abs(ball["position"][i] - bowl["position"][i]) + ball["half_size"][i]
            <= self.bowl_interior[i] + 0.008
            for i in range(2)
        )
        return inside and self._dual_supported(
            state,
            "ball",
            "bowl",
            radius=hypot(*bowl["half_size"][:2]) + 0.02,
            height=0.065,
        )

    def begin_score_window(self, length):
        if self.score_outcome is not None:
            return None
        fail_escape = getattr(self, "_fail_ball_escape", None)
        if fail_escape is None:
            fail_escape = self._fail_ball_escape = bool(self.config.get("fail_ball_escape", False))
        cache = {
            "fail_escape": fail_escape,
            "need_capture": not (self.ball_captured or self.ball_escaped),
            "need_cups": not (
                self.earned_reveal
                and self.revealed
                and (self.ball_captured or self.ball_escaped)
                and len(self.moved_cups) == 2
            ),
            "saw_near_bowl": getattr(self, "since", None) is not None,
            "offset": None,
            "table_half": None,
            "ball_half": None,
            "bowl_checked": False,
            "has_bowl": False,
            "bowl_pos": None,
        }

        def observe(scene, dt, now):
            table_obj = scene.get("turntable")
            if hasattr(table_obj, "read_substep_hinge"):
                table_angle = float(table_obj.read_substep_hinge(dt)[0])
            else:
                table_angle = float(table_obj.get_state()["angle_rad"])
            tpos = getattr(table_obj, "_last_substep_pos", None)
            if tpos is None:
                tpos = (
                    table_obj.spec.position
                    if hasattr(table_obj, "spec")
                    else table_obj.get_state()["position"]
                )
            table_pos = (float(tpos[0]), float(tpos[1]), float(tpos[2]))
            ball_obj = scene.get("ball")
            cup0_obj = scene.get("cup0")
            cup1_obj = scene.get("cup1")
            bp = self._read_window_pos(ball_obj, dt)
            c0p = self._read_window_pos(cup0_obj, dt)
            c1p = self._read_window_pos(cup1_obj, dt)
            ball_pos = (float(bp[0]), float(bp[1]), float(bp[2]))
            cup0_pos = (float(c0p[0]), float(c0p[1]), float(c0p[2]))
            cup1_pos = (float(c1p[0]), float(c1p[1]), float(c1p[2]))
            if cache["offset"] is None:
                off = getattr(getattr(scene, "loader", None), "offset", (0.0, 0.0, 0.0))
                cache["offset"] = (float(off[0]), float(off[1]), float(off[2]))
                th = getattr(table_obj, "_cached_half_size", None)
                if th is None:
                    th = (
                        table_obj.spec.parameters["half_size"]
                        if hasattr(table_obj, "spec")
                        else table_obj.get_state()["half_size"]
                    )
                cache["table_half"] = tuple(float(v) for v in th)
                bh = getattr(ball_obj, "_cached_half_size", None)
                if bh is None:
                    bh = (
                        ball_obj.spec.parameters["half_size"]
                        if hasattr(ball_obj, "spec")
                        else ball_obj.get_state()["half_size"]
                    )
                cache["ball_half"] = tuple(float(v) for v in bh)
            if not cache["bowl_checked"]:
                cache["bowl_checked"] = True
                try:
                    bowl_obj = scene.get("bowl")
                except KeyError:
                    bowl_obj = None
                if bowl_obj is not None:
                    cache["has_bowl"] = True
                    bwl = bowl_obj.get_state()["position"]
                    cache["bowl_pos"] = (float(bwl[0]), float(bwl[1]), float(bwl[2]))
            lost_now = False
            if not getattr(self, "_substep_lost", False):
                ox, oy, oz = cache["offset"]
                for name, pos in (("cup0", cup0_pos), ("cup1", cup1_pos), ("ball", ball_pos)):
                    z = pos[2] - oz
                    if not self._outside_search_area(pos[0] - ox, pos[1] - oy, z):
                        continue
                    if z > 0.65:
                        obj = scene.get(name)
                        if not hasattr(obj, "read_substep_arm_contact_forces"):
                            continue
                        forces = obj.read_substep_arm_contact_forces()
                        if not forces or self._any_arm_touching(
                            {"contact_force_by_arm_n": forces}, threshold=0.04
                        ):
                            continue
                    lost_now = True
                    break
            cap_snap = None
            if cache["need_capture"]:
                arm_forces = (
                    ball_obj.read_substep_arm_contact_forces()
                    if hasattr(ball_obj, "read_substep_arm_contact_forces")
                    else {}
                )
                contact = (
                    ball_obj.read_substep_contact_force()
                    if hasattr(ball_obj, "read_substep_contact_force")
                    else None
                ) or {}
                ball_info = {
                    "contact_force_by_arm_n": {
                        k: dict(v) if isinstance(v, dict) else v for k, v in arm_forces.items()
                    },
                    "contact_force_n": dict(contact),
                    "grasped": not arm_forces and grasp_contact_n(contact) > 0.1,
                }
                arm_holding = self._any_arm_holding(ball_info)
                arm_touching = False
                bowl_delivery = None
                if not arm_holding:
                    support = (
                        float(ball_obj.read_substep_support_contact("bowl"))
                        if hasattr(ball_obj, "read_substep_support_contact")
                        else 0.0
                    )
                    if support > 0.005 and cache["has_bowl"]:
                        bvel = ball_obj.read_substep_kinematics(dt)[3]
                        bowl_delivery = {
                            "entities": {
                                "ball": {
                                    **ball_info,
                                    "position": ball_pos,
                                    "half_size": cache["ball_half"],
                                    "velocity": (float(bvel[0]), float(bvel[1]), float(bvel[2])),
                                    "support_contact_n": {"bowl": support},
                                },
                                "bowl": scene.get("bowl").get_state(),
                            }
                        }
                    arm_touching = self._any_arm_touching(ball_info, threshold=0.04)
                cap_snap = (arm_holding, arm_touching, bowl_delivery)
            c0_touch = c1_touch = False
            if cache["need_cups"]:
                f0 = (
                    cup0_obj.read_substep_contact_force()
                    if hasattr(cup0_obj, "read_substep_contact_force")
                    else None
                ) or {}
                f1 = (
                    cup1_obj.read_substep_contact_force()
                    if hasattr(cup1_obj, "read_substep_contact_force")
                    else None
                ) or {}
                c0_touch = max(f0.get("robot_n", 0), max_hand_contact_n(f0)) > 0.1
                c1_touch = max(f1.get("robot_n", 0), max_hand_contact_n(f1)) > 0.1
            near_bowl = False
            if cache["has_bowl"]:
                bwl = cache["bowl_pos"]
                bh = cache["ball_half"]
                near_bowl = all(
                    abs(ball_pos[i] - bwl[i]) + bh[i] <= self.bowl_interior[i] + 0.008
                    for i in range(2)
                )
                if near_bowl:
                    cache["saw_near_bowl"] = True
            outside_now = (
                cache["fail_escape"]
                and cache["need_capture"]
                and self._outside_turntable(
                    ball_pos, cache["ball_half"], table_pos, cache["table_half"]
                )
            )
            need_delivery = cache["has_bowl"] and (
                getattr(self, "_substep_lost", False)
                or self.ball_escaped
                or lost_now
                or outside_now
                or cache["saw_near_bowl"]
            )
            delivery = self._substep_delivery_state(scene, dt, now) if need_delivery else None
            return (
                now,
                table_pos,
                table_angle,
                ball_pos,
                cup0_pos,
                cup1_pos,
                lost_now,
                cap_snap,
                c0_touch,
                c1_touch,
                cache["has_bowl"],
                near_bowl,
                delivery,
            )

        return ScoreWindow(
            self, length, observe, lambda frames, dt: self._dual_cup_window(frames, dt, cache)
        )

    def _dual_cup_window(self, frames, dt, cache):
        if self.score_outcome is not None:
            return
        fail_escape = cache["fail_escape"]
        table_half_x = cache["table_half"][0]
        ball_half_x = cache["ball_half"][0]
        tpos = np.asarray([f[1] for f in frames], dtype=np.float64)
        angles = np.asarray([f[2] for f in frames], dtype=np.float64)
        bpos = np.asarray([f[3] for f in frames], dtype=np.float64)
        c0pos = np.asarray([f[4] for f in frames], dtype=np.float64)
        c1pos = np.asarray([f[5] for f in frames], dtype=np.float64)
        d0 = np.hypot(bpos[:, 0] - c0pos[:, 0], bpos[:, 1] - c0pos[:, 1])
        d1 = np.hypot(bpos[:, 0] - c1pos[:, 0], bpos[:, 1] - c1pos[:, 1])
        covered_w = (
            ((d0 < 0.062) & (np.abs(bpos[:, 2] - c0pos[:, 2]) < 0.07))
            | ((d1 < 0.062) & (np.abs(bpos[:, 2] - c1pos[:, 2]) < 0.07))
        ).tolist()
        bt_dist = np.hypot(bpos[:, 0] - tpos[:, 0], bpos[:, 1] - tpos[:, 1])
        outside_table = ((bt_dist - ball_half_x) > (table_half_x + 0.015)).tolist()
        c = np.cos(angles)
        s = np.sin(angles)

        def to_local(p):
            dx = p[:, 0] - tpos[:, 0]
            dy = p[:, 1] - tpos[:, 1]
            dz = p[:, 2] - tpos[:, 2]
            return np.stack((c * dx + s * dy, -s * dx + c * dy, dz), axis=1).tolist()

        b_loc, c0_loc, c1_loc = to_local(bpos), to_local(c0pos), to_local(c1pos)
        for idx, frame in enumerate(frames):
            if self.score_outcome is not None:
                break
            sim_time_s = frame[0]
            lost_now, cap_snap, c0_touch, c1_touch, has_bowl, near_bowl, delivery = frame[6:]
            if lost_now:
                self._substep_lost = True
            if not self.revealed:
                self.revealed |= not covered_w[idx]
            if not (self.ball_captured or self.ball_escaped) and cap_snap is not None:
                arm_holding, arm_touching, bowl_delivery = cap_snap
                if arm_holding:
                    self.ball_captured = True
                elif bowl_delivery is not None and self.ball_delivered(bowl_delivery):
                    self.ball_captured = True
                elif not arm_touching and fail_escape and outside_table[idx]:
                    self.ball_escaped = True
            if not (
                self.earned_reveal
                and self.revealed
                and (self.ball_captured or self.ball_escaped)
                and len(self.moved_cups) == 2
            ):
                ball = tuple(b_loc[idx])
                covered = False
                for name, pos_list, touching in (
                    ("cup0", c0_loc[idx], c0_touch),
                    ("cup1", c1_loc[idx], c1_touch),
                ):
                    pos = tuple(pos_list)
                    over_ball = covers_ball(pos, ball)
                    covered |= over_ball
                    if touching:
                        self.cup_contact_start.setdefault(name, (pos, over_ball))
                    anchor = self.cup_contact_start.get(name)
                    if anchor is not None and dist(pos, anchor[0]) >= 0.005:
                        self.moved_cups.add(name)
                        if (
                            name == self.hidden_cup
                            and anchor[1]
                            and covers_ball(anchor[0], ball)
                            and not over_ball
                        ):
                            self.uncovered_hidden = True
                    if not touching:
                        self.cup_contact_start.pop(name, None)
                self.earned_reveal |= self.uncovered_hidden and not covered
            self.process.update(
                ball_revealed=self.revealed,
                ball_captured=self.ball_captured,
                ball_escaped=self.ball_escaped,
            )
            failure = None
            if self.ball_escaped:
                failure = TaskResult(
                    TaskStatus.FAILURE, "ball_escaped_turntable", dict(self.process)
                )
            elif getattr(self, "_substep_lost", False):
                failure = TaskResult(TaskStatus.FAILURE, "cup_or_ball_lost", dict(self.process))
            can_deliver = self.revealed and (self.ball_captured or not fail_escape)
            if failure is None and getattr(self, "since", None) is None:
                if not can_deliver:
                    self._substep_eval_time = sim_time_s
                    continue
                if not has_bowl:
                    continue
                if not near_bowl:
                    self._substep_eval_time = sim_time_s
                    continue
            if delivery is None:
                continue
            safe = {n: self.cup_safe(delivery, n) for n in ("cup0", "cup1")}
            delivered = self.ball_delivered(delivery)
            result = failure or self.delivery_result(delivery, all(safe.values()), delivered)
            self._substep_eval_time = sim_time_s
            if result.status != TaskStatus.RUNNING:
                self._score_result(result, safe, delivered)
                break
