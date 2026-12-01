from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
from math import cos, dist, hypot, isfinite, sin

import numpy as np

from rbench.env.scene.scene_types import BodyWrenchCommand
from rbench.experts.base import ExpertStepUnavailable
from rbench.experts.manipulation import PickPlaceSettings
from rbench.task.base import ContinuousTask as ContinuousTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.clutter import InteractionClutter as InteractionClutter
from rbench.task.shared.predicates import grasp_contact_n
from rbench.task.shared.predicates import supported as supported
from rbench.task.shared.progress_score import weighted_score
from rbench.task.tasks.cup_search_clearance import Box, select_clear_site, task_palm_boxes

__all__ = ["CupSearchTask", "Task"]


def covers_ball(cup, ball):
    return dist(ball[:2], cup[:2]) < 0.062 and abs(ball[2] - cup[2]) < 0.07


class CupSearchTask(InteractionClutter, ContinuousTask):
    sample_asset_choices = True

    task_id = "CUP-SEARCH-01"
    instruction = (
        "Lift cups as needed to find the ball. "
        "Catch it before it rolls off the turntable and put it in the bowl. "
        "Leave each cup on the turntable or its corresponding pad."
    )
    config_fields = ContinuousTask.config_fields | {
        "clutter",
        "angular_speed_rad_s",
        "drive_damping_nm_s",
        "drive_torque_limit_nm",
        "angular_acceleration_rad_s2",
        "angular_acceleration_growth_rad_s3",
        "maximum_angular_speed_rad_s",
        "fail_ball_escape",
        "placement_bounds",
        "clear_site_search_radius_m",
        "clear_site_task_palm_check",
    }

    clutter_excluded_categories = frozenset({"vessel"})
    clutter_over_support = True

    def clutter_layout(self, specs, rng):
        support = rng.choice(["pad0", "pad1"])
        entity = specs[support]
        return (
            support,
            np.asarray(entity.position[:2]),
            entity.position[2] + entity.parameters["support_height_m"],
            [],
        )

    def validate_config(self):
        super().validate_config()
        self._clear_site_radius()
        self._task_palm_check()
        start = self.config.angular_speed_rad_s
        acceleration = self.config.get("angular_acceleration_rad_s2", 0)
        growth = self.config.get("angular_acceleration_growth_rad_s3", 0)
        maximum = self.config.get("maximum_angular_speed_rad_s", start)
        if not all(isfinite(v) for v in (start, acceleration, growth, maximum)) or not (
            0 < start <= maximum and acceleration >= 0 and growth >= 0
        ):
            raise ValueError(
                "turntable speed requires 0 < start <= maximum and acceleration/growth >= 0"
            )

    def _clear_site_radius(self):
        radius = self.config.get("clear_site_search_radius_m", 0.12)
        if not isfinite(radius) or not 0.12 <= radius <= 0.32:
            raise ValueError("clear_site_search_radius_m must be finite and within [0.12, 0.32]")
        return radius

    def _task_palm_check(self):
        enabled = self.config.get("clear_site_task_palm_check", False)
        if not isinstance(enabled, bool):
            raise ValueError("clear_site_task_palm_check must be a boolean")
        return enabled

    def target_speed(self, time_s):
        start = getattr(self, "_ang_speed", None)
        if start is None:
            start = float(self.config.angular_speed_rad_s)
            accel = float(self.config.get("angular_acceleration_rad_s2", 0))
            growth = float(self.config.get("angular_acceleration_growth_rad_s3", 0))
            maximum = float(self.config.get("maximum_angular_speed_rad_s", start))
        else:
            accel = self._ang_accel
            growth = self._ang_growth
            maximum = self._ang_max
        elapsed = max(0.0, time_s)
        return min(maximum, start + accel * elapsed + 0.5 * growth * elapsed * elapsed)

    def asset_choice_compatible(self, entity_id, choice, selected):
        if entity_id not in ("cup0", "cup1"):
            return True
        return all(
            choice["parameters"].get("usd_path") != asset["usd_path"]
            for name, asset in selected.items()
            if name in ("cup0", "cup1")
        )

    def sample_destinations(self):
        bounds = self.config.get("placement_bounds")
        if bounds is None:
            return
        jitter = self.config.get("position_jitter_m", {})
        base = {e.entity_id: tuple(e.position) for e in self.config.entities}
        specs = {e.entity_id: e for e in self.definitions}
        moved = tuple(jitter)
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
        self.sample_destinations()
        self.hidden_cup = self.rng.choice(("cup0", "cup1"))
        location = self.origins[self.hidden_cup]
        self.definitions = tuple(
            replace(e, position=(location[0], location[1], 0.869)) if e.entity_id == "ball" else e
            for e in self.definitions
        )
        self.sampled["hidden_cup"] = self.hidden_cup
        self.bowl_interior = next(e for e in self.definitions if e.entity_id == "bowl").parameters[
            "interior_half_size"
        ]
        self.sample_clutter(seed)

    def reset_state(self):
        self.revealed = False
        self.turning = False
        self.ball_captured = False
        self.ball_escaped = False
        self.process = {"ball_revealed": False, "turning": False}
        self._expert_clear_sites = {}
        self._expert_clear_site_audit = {}
        self._expert_clear_site_generation = 0
        ang_speed = self.config.get("angular_speed_rad_s")
        self._ang_speed = float(ang_speed) if ang_speed is not None else None
        self._ang_accel = float(self.config.get("angular_acceleration_rad_s2", 0))
        self._ang_growth = float(self.config.get("angular_acceleration_growth_rad_s3", 0))
        ang_max = self.config.get("maximum_angular_speed_rad_s", self._ang_speed)
        self._ang_max = float(ang_max) if ang_max is not None else None
        drive_damping = self.config.get("drive_damping_nm_s")
        self._drive_damping = float(drive_damping) if drive_damping is not None else None
        drive_limit = self.config.get("drive_torque_limit_nm")
        self._drive_torque_limit = float(drive_limit) if drive_limit is not None else None
        self._fail_ball_escape = bool(self.config.get("fail_ball_escape", False))

    def state_fields(self):
        fields = super().state_fields()
        if self._expert_clear_site_audit:
            fields["expert_clear_sites"] = deepcopy(self._expert_clear_site_audit)
        return fields

    def expert_step(self, step, state):
        step = super().expert_step(step, state)
        item_id = step.get("object_id")
        if not (
            step.get("skill") == "place"
            and step.get("target_query") == "clutter_clear_site"
            and item_id in self.clearing_ids
        ):
            return step
        # A new place (including after a regrasp) must use its new held transform.
        # Repeated destination queries within this place keep one stable target.
        self._expert_clear_site_generation += 1
        self._expert_clear_sites.pop(item_id, None)
        audit = {
            "generation": self._expert_clear_site_generation,
            "selection_time_s": float(state["sim_time_s"]),
            "original_target_m": list(self.clear_targets[item_id]),
        }
        self._expert_clear_site_audit[item_id] = audit
        if not state["entities"][item_id].get("grasped", False):
            audit["status"] = "object_not_held"
            raise ExpertStepUnavailable(f"CUP clearance object {item_id} is not held")
        # Match the final settings merge in sequence.manipulation, including
        # the root height resolved by InteractionClutter.expert_step above.
        settings = asdict(
            PickPlaceSettings(
                **{
                    **step.get("settings", {}),
                    **step.get("settings_by_object", {}).get(item_id, {}),
                    **self.expert_manipulation_settings(step),
                }
            )
        )
        footprints, palm_boxes = [], []
        for spec in self.definitions:
            name = spec.entity_id
            if name in {"panda", "table_support"}:
                continue
            measured = state["entities"][name]
            if self._task_palm_check() and name not in self.clutter_entries:
                palm_boxes.extend(task_palm_boxes(spec, measured))
            if name in {"ball", "ball0", "gate0"}:
                continue
            orientation = measured["orientation_wxyz"]
            if name in self.clutter_entries:
                bounds = self.clutter_entries[name]["bounds_m"]
            else:
                half = list(spec.parameters["half_size"])
                if len(half) == 2:
                    # A mechanism's declared XY envelope does not rotate with
                    # the turntable's physical yaw (see shared.clutter.footprint).
                    half.append(spec.parameters.get("support_height_m", 0.1))
                    orientation = spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
                bounds = [np.negative(half), half]
            box = Box(
                name,
                tuple(map(tuple, bounds)),
                tuple(measured["position"]),
                tuple(orientation),
            )
            footprints.append(box)
            if name in self.clutter_entries:
                palm_boxes.append(box)
        placement = self.config.clutter.placement
        table = np.asarray(placement.table_bounds_xy_m, dtype=float)
        interior = [table[0] + placement.edge_clearance_m, table[1] - placement.edge_clearance_m]
        support = next(e for e in self.definitions if e.entity_id == self.clutter_support)
        selection = select_clear_site(
            state=state,
            item_id=item_id,
            original_target=self.clear_targets[item_id],
            settings=settings,
            item_bounds_m=self.clutter_entries[item_id]["bounds_m"],
            footprint_obstacles=footprints,
            clutter_boxes=palm_boxes,
            table_interior_xy_m=interior,
            anchor_xy_m=support.position[:2],
            clear_anchor_xy_m=self.clutter_anchor,
            # Distance ordering preserves every original 12 cm candidate first.
            # Only the candidate domain grows; all table/reach/clearance gates stay.
            radius_m=self._clear_site_radius(),
        )
        selection["original_search_radius_m"] = 0.12
        selection["expanded_search_used"] = selection["checked_count"] > 441
        selection["palm_obstacle_ids"] = sorted(
            {box.identity for box in palm_boxes if box.identity != item_id}
        )
        selection["task_palm_check"] = self._task_palm_check()
        audit.update(selection)
        if selection["status"] != "selected":
            raise ExpertStepUnavailable(
                f"CUP clearance has no safe local candidate for {item_id} "
                f"after {selection['checked_count']} checks"
            )
        self._expert_clear_sites[item_id] = tuple(selection["selected_target_m"])
        return step

    def expert_target(self, name, state, context, step):
        if name == "clutter_clear_site":
            item_id = step["object_id"]
            if item_id not in self._expert_clear_sites:
                raise ValueError("CUP clearance target queried before a successful place selection")
            position = self._expert_clear_sites[item_id]
            return dict(position=list(position), floor_z=position[2], velocity=[0, 0, 0])
        return super().expert_target(name, state, context, step)

    def update(self, state, dt):
        self.update_clutter(state)
        self.turning = True
        ball = state["entities"]["ball"]
        covered = any(
            covers_ball(state["entities"][n]["position"], ball["position"])
            for n in ("cup0", "cup1")
        )
        self.revealed |= not covered
        self.check_escape(state)
        table = state["entities"]["turntable"]
        target = self.target_speed(state["sim_time_s"])
        self.process = {
            "ball_revealed": self.revealed,
            "turning": self.turning,
            "target_angular_speed_rad_s": target,
            "actual_angular_speed_rad_s": table["angular_velocity_rad_s"],
            "ball_captured": self.ball_captured,
            "ball_escaped": self.ball_escaped,
        }
        damping = getattr(self, "_drive_damping", None)
        if damping is None:
            damping = float(self.config.drive_damping_nm_s)
        limit = getattr(self, "_drive_torque_limit", None)
        if limit is None:
            limit = float(self.config.drive_torque_limit_nm)
        torque = damping * (target - table["angular_velocity_rad_s"])
        if torque > limit:
            torque = limit
        elif torque < -limit:
            torque = -limit
        return (BodyWrenchCommand("turntable", torque_nm=(0, 0, torque)),)

    def check_escape(self, state):
        ball, table = (state["entities"][n] for n in ("ball", "turntable"))
        forces = ball.get("contact_force_n", {})
        held = ball.get("grasped", False) and grasp_contact_n(forces) > 0.1
        radius = table["half_size"][0]
        outside = dist(ball["position"][:2], table["position"][:2]) - ball["half_size"][0] > radius
        fail_escape = getattr(self, "_fail_ball_escape", None)
        if fail_escape is None:
            fail_escape = bool(self.config.get("fail_ball_escape", False))
        if fail_escape and not self.ball_captured and outside:
            self.ball_escaped = True
        # A later catch cannot erase an earlier escape. After a legitimate grasp,
        # the existing lost-object and released bowl-support checks govern delivery.
        if held and not self.ball_escaped:
            self.ball_captured = True

    def expert_manipulation_settings(self, step):
        if step.get("skill") != "place" or step.get("object_id") != "ball":
            return {}
        specs = {e.entity_id: e for e in self.definitions}
        bowl, ball = specs["bowl"].parameters, specs["ball"].parameters
        opening = 2 * min(bowl["interior_half_size"][:2])
        release_width = step.get("settings", {}).get("release_width_m", 0.07)
        if opening > release_width + 0.010:
            return {}
        # Release above a narrow rim, keeping the original hand collision rules.
        # The ball must still fall into the real cavity, settle and be released.
        rim_above_floor = 2 * bowl["half_size"][2] - bowl.get("support_height_m", 0)
        return {"placement_root_height_m": rim_above_floor + ball["half_size"][2] + 0.008}

    def expert_targets(self, selector, state, completed, context):
        if selector == "unchecked_cups":
            if self.revealed:
                return [], True
            return [
                dict(key=n, object_id=n, target_id="pad" + n[-1]) for n in ("cup0", "cup1")
            ], False
        return super().expert_targets(selector, state, completed, context)

    def expert_condition(self, name, state, context, condition):
        if name == "ball_visible":
            return self.revealed
        if name == "ball_delivered":
            return self.ball_delivered(state)
        return super().expert_condition(name, state, context, condition)

    def ball_delivered(self, state):
        ball, bowl = state["entities"]["ball"], state["entities"]["bowl"]
        inside = all(
            abs(ball["position"][i] - bowl["position"][i]) + ball["half_size"][i]
            <= self.bowl_interior[i]
            for i in range(2)
        )
        return inside and supported(
            state, "ball", "bowl", radius=hypot(*bowl["half_size"][:2]), height=0.05
        )

    def search_failure(self, state):
        self.check_escape(state)
        self.process.update(ball_captured=self.ball_captured, ball_escaped=self.ball_escaped)
        if self.ball_escaped:
            return TaskResult(TaskStatus.FAILURE, "ball_escaped_turntable", dict(self.process))
        for name in ("cup0", "cup1", "ball"):
            x, y, z = state["entities"][name]["position"]
            if not (-0.6 < x < 0.6 and -0.65 < y < 0.65 and 0.77 < z < 1.8):
                return TaskResult(TaskStatus.FAILURE, "cup_or_ball_lost")
        return None

    @staticmethod
    def cup_safe(state, name):
        return supported(state, name, "pad" + name[-1], radius=0.07) or supported(
            state, name, "turntable", radius=0.17
        )

    def delivery_result(self, state, cups_safe, delivered):
        return self.held_success(
            state,
            self.revealed
            and (self.ball_captured or not self.config.get("fail_ball_escape", False))
            and cups_safe
            and delivered,
            "hidden_ball_delivered",
        )

    def evaluate(self, state):
        failure = self.search_failure(state)
        if failure is not None:
            return failure
        cups_safe = all(self.cup_safe(state, n) for n in ("cup0", "cup1"))
        return self.delivery_result(state, cups_safe, self.ball_delivered(state))

    def video_labels(self, state):
        return (
            f"Find the hidden ball | t={state['sim_time_s']:.1f}s | Platform: {'TURNING' if self.turning else 'STOPPED'}",
            f"Speed: {state['entities']['turntable']['angular_velocity_rad_s']:.2f} rad/s | Revealed: {self.revealed} | Captured: {self.ball_captured} | Escaped: {self.ball_escaped}",
        )


class Task(CupSearchTask):
    """Scored basic task. Composite tasks reuse the unscored search process above."""

    run_to_task_terminal = True
    subtask_weights = {
        "revealed": 20,
        "captured": 30,
        "cups_safe": 10,
        "delivered": 30,
        "success": 10,
    }

    def reset_state(self):
        super().reset_state()
        self.moved_cups = set()
        self.cup_contact_start = {}
        self.uncovered_hidden = False
        self.earned_reveal = False
        self.score_outcome = None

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
            forces = cup.get("contact_force_n") or {}
            touching = (
                max(forces.get(key, 0) for key in ("robot_n", "left_finger_n", "right_finger_n"))
                > 0.1
            )
            if touching:
                self.cup_contact_start.setdefault(name, (pos, over_ball))
            anchor = self.cup_contact_start.get(name)
            # Only displacement relative to the rotating platform during real robot
            # contact qualifies. Check the release sample as well as contact samples.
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

    def evaluate(self, state):
        if self.score_outcome is not None:
            return self.score_outcome
        failure = self.search_failure(state)
        self.observe_cup_motion(state)
        safe = {n: self.cup_safe(state, n) for n in ("cup0", "cup1")}
        delivered = self.ball_delivered(state)
        result = failure or self.delivery_result(state, all(safe.values()), delivered)
        checks = {
            "revealed": self.earned_reveal,
            "captured": self.ball_captured,
            "cups_safe": bool(self.moved_cups) and all(safe.values()),
            "delivered": delivered and not self.ball_escaped,
            "success": result.status == TaskStatus.SUCCESS,
        }
        score, metrics = weighted_score(result.status, self.subtask_weights, checks)
        details = {**self.process, **result.metrics, **metrics}
        for n in safe:
            details[f"{n}_moved"] = n in self.moved_cups
            details[f"{n}_safe"] = safe[n]
        scored = TaskResult(result.status, result.reason, details, score)
        if scored.status != TaskStatus.RUNNING:
            self.score_outcome = scored
        return scored
