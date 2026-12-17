from collections import Counter
from dataclasses import replace
from math import cos, dist, hypot, isfinite, sin

import numpy as np

from ruabench.core.geom import xy_distance
from ruabench.core.language import instruction_template
from ruabench.env.scene.physics.contacts import is_contact_grasped
from ruabench.env.scene.scene_types import BodyWrenchCommand
from ruabench.task.base import ContinuousTask as ContinuousTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.clutter import InteractionClutter as InteractionClutter
from ruabench.task.shared.predicates import grasp_contact_n, max_hand_contact_n
from ruabench.task.shared.predicates import supported as supported
from ruabench.task.shared.scoring import weighted_score
from ruabench.task.shared.scoring.score_window import ScoreWindow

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
                            xy_distance(positions[name], positions[other])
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
        self._substep_lost = False
        self.turning = False
        self.ball_captured = False
        self.ball_escaped = False
        self.process = {"ball_revealed": False, "turning": False}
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
        return super().state_fields()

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
        self._substep_target_speed = target
        self._substep_sim_time_s = state["sim_time_s"]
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

    def step_substep_forces(self, scene, dt):
        table = scene.get("turntable")
        _, omega, _, _ = table.read_substep_hinge(dt)
        sim_time = getattr(self, "_substep_sim_time_s", None)
        if sim_time is not None:
            target = self.target_speed(sim_time)
            self._substep_sim_time_s = sim_time + dt
        else:
            target = getattr(self, "_substep_target_speed", 0.0)
        damping = getattr(self, "_drive_damping", None)
        if damping is None:
            damping = self._drive_damping = float(self.config.drive_damping_nm_s)
        limit = getattr(self, "_drive_torque_limit", None)
        if limit is None:
            limit = self._drive_torque_limit = float(self.config.drive_torque_limit_nm)
        torque = damping * (target - omega)
        if torque > limit:
            torque = limit
        elif torque < -limit:
            torque = -limit
        table.apply_wrench((0.0, 0.0, 0.0), (0.0, 0.0, float(torque)))

    @staticmethod
    def _read_substep_pos(obj, dt):
        fn = getattr(obj, "read_substep_position", None)
        if fn is not None:
            return fn(dt)
        return obj.read_substep_kinematics(dt)[0]

    @staticmethod
    def _read_window_pos(obj, dt):
        body = getattr(obj, "body", None)
        if (
            body is not None
            and getattr(body, "device", None) == "cpu"
            and getattr(body, "_ruabench_fast_cache", None) is not None
            and hasattr(obj, "read_substep_kinematics")
        ):
            return obj.read_substep_kinematics(dt)[0]
        if hasattr(obj, "read_substep_position"):
            return obj.read_substep_position(dt)
        if hasattr(obj, "read_substep_kinematics"):
            return obj.read_substep_kinematics(dt)[0]
        return obj.get_state()["position"]

    @staticmethod
    def _inside_search_bounds(x, y, z):
        return -0.6 < x < 0.6 and -0.65 < y < 0.65 and 0.77 < z < 1.8

    def _observe_search_bounds(self, scene, ball_pos, cup_positions):
        ox, oy, oz = getattr(getattr(scene, "loader", None), "offset", (0, 0, 0))
        for x, y, z in (ball_pos, *cup_positions.values()):
            if not self._inside_search_bounds(x - ox, y - oy, z - oz):
                self._substep_lost = True
                break

    def _observe_substep_search(self, scene, dt, *, need_cups=False):
        """Read minimal substep kinematics/contact and update reveal/capture/escape latches."""
        table_obj = scene.get("turntable")
        if need_cups:
            table_angle, _, _, _ = table_obj.read_substep_hinge(dt)
        else:
            table_angle = 0.0
        table_pos = getattr(table_obj, "_last_substep_pos", table_obj.spec.position)
        ball_obj = scene.get("ball")
        ball_pos = self._read_substep_pos(ball_obj, dt)
        cup_positions = {
            name: self._read_substep_pos(scene.get(name), dt) for name in ("cup0", "cup1")
        }
        self._observe_search_bounds(scene, ball_pos, cup_positions)
        if not self.revealed:
            covered = any(covers_ball(cup_positions[n], ball_pos) for n in ("cup0", "cup1"))
            self.revealed |= not covered
        if not (self.ball_captured or self.ball_escaped):
            self._observe_ball_capture(scene, dt, table_obj, table_pos, ball_obj, ball_pos)
        return table_pos, table_angle, ball_pos, cup_positions

    def _observe_ball_capture(self, scene, dt, table_obj, table_pos, ball_obj, ball_pos):
        ball_forces = (
            ball_obj.read_substep_contact_force()
            if hasattr(ball_obj, "read_substep_contact_force")
            else None
        ) or {}
        held = grasp_contact_n(ball_forces) > 0.1
        fail_escape = getattr(self, "_fail_ball_escape", None)
        if fail_escape is None:
            fail_escape = self._fail_ball_escape = bool(self.config.get("fail_ball_escape", False))
        if fail_escape:
            table_half = (
                getattr(table_obj, "_cached_half_size", None)
                or table_obj.spec.parameters["half_size"]
            )
            ball_half = (
                getattr(ball_obj, "_cached_half_size", None)
                or ball_obj.spec.parameters["half_size"]
            )
            if dist(ball_pos[:2], table_pos[:2]) - ball_half[0] > table_half[0]:
                self.ball_escaped = True
        if held and not self.ball_escaped:
            self.ball_captured = True

    def step_substep_events(self, scene, dt, sim_time_s):
        self._observe_substep_search(scene, dt, need_cups=False)

    def check_escape(self, state):
        ball, table = (state["entities"][n] for n in ("ball", "turntable"))
        forces = ball.get("contact_force_n") or {}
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
            if getattr(self, "_substep_lost", False) or not self._inside_search_bounds(x, y, z):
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
        return self.delivery_result(state, self.cups_safe(state), self.ball_delivered(state))

    def cups_safe(self, state):
        return all(self.cup_safe(state, name) for name in ("cup0", "cup1"))


class Task(CupSearchTask):
    """Scored basic task. Composite tasks reuse the unscored search process above."""

    instruction = instruction_template("CUP-SEARCH-01")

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
        self._substep_eval_time = None

    def _observe_cup_motion_raw(self, table_pos, angle, ball_pos, cup_positions, cup_forces):
        c, s = cos(angle), sin(angle)

        def local(position):
            x, y, z = (a - b for a, b in zip(position, table_pos))
            return (c * x + s * y, -s * x + c * y, z)

        ball = local(ball_pos)
        covered = False
        for name in ("cup0", "cup1"):
            pos = local(cup_positions[name])
            over_ball = covers_ball(pos, ball)
            covered |= over_ball
            forces = cup_forces.get(name) or {}
            touching = max(forces.get("robot_n", 0), max_hand_contact_n(forces)) > 0.1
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

    @staticmethod
    def _substep_support_targets(name):
        return ("bowl",) if name == "ball" else ("pad" + name[-1], "turntable")

    def observe_substep_process(self, scene, dt):
        table_pos, table_angle, ball_pos, cup_positions = self._observe_substep_search(
            scene, dt, need_cups=True
        )
        if not (
            self.earned_reveal
            and self.revealed
            and (self.ball_captured or self.ball_escaped)
            and len(self.moved_cups) == 2
        ):
            cup_forces = {}
            for name in ("cup0", "cup1"):
                cup_obj = scene.get(name)
                cup_forces[name] = (
                    cup_obj.read_substep_contact_force()
                    if hasattr(cup_obj, "read_substep_contact_force")
                    else None
                ) or {}
            self._observe_cup_motion_raw(
                table_pos, table_angle, ball_pos, cup_positions, cup_forces
            )
        return ball_pos

    def _substep_delivery_state(self, scene, dt, sim_time_s):
        try:
            bowl = scene.get("bowl")
        except KeyError:
            return None
        if bowl is None:
            return None
        entities = {
            "bowl": bowl.get_state(),
            "pad0": scene.get("pad0").get_state(),
            "pad1": scene.get("pad1").get_state(),
            "turntable": scene.get("turntable").get_state(),
        }
        for name in ("ball", "cup0", "cup1"):
            obj = scene.get(name)
            pos, _, _, velocity, _ = obj.read_substep_kinematics(dt)
            targets = self._substep_support_targets(name)
            support = (
                {n: obj.read_substep_support_contact(n) for n in targets}
                if hasattr(obj, "read_substep_support_contact")
                else {}
            )
            force = (
                obj.read_substep_contact_force()
                if hasattr(obj, "read_substep_contact_force")
                else None
            )
            arm_forces = (
                obj.read_substep_arm_contact_forces()
                if hasattr(obj, "read_substep_arm_contact_forces")
                else {}
            )
            ent = {
                "position": pos,
                "velocity": velocity,
                "support_contact_n": support,
                "contact_force_n": force,
                "contact_force_peak_n": force,
                "grasped": (
                    (not arm_forces and is_contact_grasped(force)) if force is not None else False
                ),
            }
            if arm_forces:
                ent["contact_force_by_arm_n"] = arm_forces
                ent["contact_force_peak_by_arm_n"] = arm_forces
            entities[name] = ent
        ball = scene.get("ball")
        entities["ball"]["half_size"] = (
            getattr(ball, "_cached_half_size", None) or ball.spec.parameters["half_size"]
        )
        return {"sim_time_s": sim_time_s, "entities": entities}

    def _score_result(self, result, safe, delivered):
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

    def step_substep_events(self, scene, dt, sim_time_s):
        if self.score_outcome is not None:
            return
        ball_pos = self.observe_substep_process(scene, dt)
        self.process.update(
            ball_revealed=self.revealed,
            ball_captured=self.ball_captured,
            ball_escaped=self.ball_escaped,
        )
        failure = None
        if self.ball_escaped:
            failure = TaskResult(TaskStatus.FAILURE, "ball_escaped_turntable", dict(self.process))
        elif getattr(self, "_substep_lost", False):
            failure = TaskResult(TaskStatus.FAILURE, "cup_or_ball_lost", dict(self.process))
        fail_escape = getattr(self, "_fail_ball_escape", None)
        if fail_escape is None:
            fail_escape = bool(self.config.get("fail_ball_escape", False))
        can_deliver = self.revealed and (self.ball_captured or not fail_escape)
        if failure is None and getattr(self, "since", None) is None:
            if not can_deliver:
                self._substep_eval_time = sim_time_s
                return
            try:
                bowl_obj = scene.get("bowl")
            except KeyError:
                return
            if bowl_obj is None:
                return
            bowl_pos = bowl_obj.get_state()["position"]
            ball_obj = scene.get("ball")
            ball_half = (
                getattr(ball_obj, "_cached_half_size", None)
                or ball_obj.spec.parameters["half_size"]
            )
            if not all(
                abs(ball_pos[i] - bowl_pos[i]) + ball_half[i] <= self.bowl_interior[i] + 0.008
                for i in range(2)
            ):
                self._substep_eval_time = sim_time_s
                return
        state = self._substep_delivery_state(scene, dt, sim_time_s)
        if state is None:
            return
        safe = {n: self.cup_safe(state, n) for n in ("cup0", "cup1")}
        delivered = self.ball_delivered(state)
        result = failure or self.delivery_result(state, all(safe.values()), delivered)
        self._substep_eval_time = sim_time_s
        if result.status != TaskStatus.RUNNING:
            self._score_result(result, safe, delivered)

    def observe_cup_motion(self, state):
        entities = state["entities"]
        table = entities["turntable"]
        self._observe_cup_motion_raw(
            table["position"],
            table["angle_rad"],
            entities["ball"]["position"],
            {name: entities[name]["position"] for name in ("cup0", "cup1")},
            {name: entities[name].get("contact_force_n") or {} for name in ("cup0", "cup1")},
        )

    def evaluate(self, state):
        if self.score_outcome is not None:
            return self.score_outcome
        failure = self.search_failure(state)
        self.observe_cup_motion(state)
        substep_synced = (
            getattr(self, "_substep_eval_time", None) is not None
            and abs(state["sim_time_s"] - self._substep_eval_time) <= 1e-9
        )
        eval_state = state
        if substep_synced:
            entities = dict(state["entities"])
            for name in ("ball", "cup0", "cup1"):
                ent = entities[name]
                if "contact_force_peak_n" in ent:
                    entities[name] = {**ent, "contact_force_peak_n": ent.get("contact_force_n")}
            eval_state = {**state, "entities": entities}
        safe = {n: self.cup_safe(eval_state, n) for n in ("cup0", "cup1")}
        delivered = self.ball_delivered(eval_state)
        result = failure or self.delivery_result(eval_state, all(safe.values()), delivered)
        return self._score_result(result, safe, delivered)

    def prepare_process_window(self):
        """Snapshot monotonic search-process flags for a single scoring window."""
        fail_escape = getattr(self, "_fail_ball_escape", None)
        if fail_escape is None:
            fail_escape = self._fail_ball_escape = bool(self.config.get("fail_ball_escape", False))
        return {
            "fail_escape": fail_escape,
            "need_capture": not (self.ball_captured or self.ball_escaped),
            "need_cups": not (
                self.earned_reveal
                and self.revealed
                and (self.ball_captured or self.ball_escaped)
                and len(self.moved_cups) == 2
            ),
            "offset": None,
            "table_half": None,
            "ball_half": None,
        }

    def observe_process_frame(self, scene, dt, cache):
        """Capture one minimal immutable 5ms search-process observation."""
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
        bpos = self._read_window_pos(ball_obj, dt)
        c0pos = self._read_window_pos(cup0_obj, dt)
        c1pos = self._read_window_pos(cup1_obj, dt)
        ball_pos = (float(bpos[0]), float(bpos[1]), float(bpos[2]))
        cup0_pos = (float(c0pos[0]), float(c0pos[1]), float(c0pos[2]))
        cup1_pos = (float(c1pos[0]), float(c1pos[1]), float(c1pos[2]))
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
        ball_held = False
        if cache["need_capture"]:
            bf = (
                ball_obj.read_substep_contact_force()
                if hasattr(ball_obj, "read_substep_contact_force")
                else None
            ) or {}
            ball_held = grasp_contact_n(bf) > 0.1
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
        return (table_pos, table_angle, ball_pos, cup0_pos, cup1_pos, ball_held, c0_touch, c1_touch)

    @staticmethod
    def precompute_process_window(proc_frames, cache):
        """Vectorize search bounds, cover, escape distance, and turntable-local transforms."""
        ox, oy, oz = cache["offset"]
        table_half_x = cache["table_half"][0]
        ball_half_x = cache["ball_half"][0]
        tpos = np.asarray([f[0] for f in proc_frames], dtype=np.float64)
        angles = np.asarray([f[1] for f in proc_frames], dtype=np.float64)
        bpos = np.asarray([f[2] for f in proc_frames], dtype=np.float64)
        c0pos = np.asarray([f[3] for f in proc_frames], dtype=np.float64)
        c1pos = np.asarray([f[4] for f in proc_frames], dtype=np.float64)
        pts = np.stack((bpos, c0pos, c1pos), axis=1)
        px = pts[:, :, 0] - ox
        py = pts[:, :, 1] - oy
        pz = pts[:, :, 2] - oz
        inside = (-0.6 < px) & (px < 0.6) & (-0.65 < py) & (py < 0.65) & (0.77 < pz) & (pz < 1.8)
        oob = (~inside.all(axis=1)).tolist()
        d0 = np.hypot(bpos[:, 0] - c0pos[:, 0], bpos[:, 1] - c0pos[:, 1])
        d1 = np.hypot(bpos[:, 0] - c1pos[:, 0], bpos[:, 1] - c1pos[:, 1])
        cov0 = (d0 < 0.062) & (np.abs(bpos[:, 2] - c0pos[:, 2]) < 0.07)
        cov1 = (d1 < 0.062) & (np.abs(bpos[:, 2] - c1pos[:, 2]) < 0.07)
        covered_w = (cov0 | cov1).tolist()
        bt_dist = np.hypot(bpos[:, 0] - tpos[:, 0], bpos[:, 1] - tpos[:, 1])
        outside_table = ((bt_dist - ball_half_x) > table_half_x).tolist()
        c = np.cos(angles)
        s = np.sin(angles)

        def to_local(p):
            dx = p[:, 0] - tpos[:, 0]
            dy = p[:, 1] - tpos[:, 1]
            dz = p[:, 2] - tpos[:, 2]
            return np.stack((c * dx + s * dy, -s * dx + c * dy, dz), axis=1).tolist()

        return (oob, covered_w, outside_table, to_local(bpos), to_local(c0pos), to_local(c1pos))

    def apply_process_frame(self, proc_frame, pre, idx, fail_escape):
        """Apply one ordered substep from a precomputed search-process window."""
        oob, covered_w, outside_table, b_loc, c0_loc, c1_loc = pre
        if oob[idx]:
            self._substep_lost = True
        if not self.revealed:
            self.revealed |= not covered_w[idx]
        if not (self.ball_captured or self.ball_escaped):
            if fail_escape and outside_table[idx]:
                self.ball_escaped = True
            if proc_frame[5] and not self.ball_escaped:
                self.ball_captured = True
        if not (
            self.earned_reveal
            and self.revealed
            and (self.ball_captured or self.ball_escaped)
            and len(self.moved_cups) == 2
        ):
            ball = tuple(b_loc[idx])
            covered = False
            for name, pos_list, touching in (
                ("cup0", c0_loc[idx], proc_frame[6]),
                ("cup1", c1_loc[idx], proc_frame[7]),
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

    def begin_score_window(self, length):
        if self.score_outcome is not None:
            return None
        cache = self.prepare_process_window()
        cache["saw_near_bowl"] = getattr(self, "since", None) is not None
        cache["bowl_checked"] = False
        cache["has_bowl"] = False
        cache["bowl_pos"] = None

        def observe(scene, dt, now):
            pf = self.observe_process_frame(scene, dt, cache)
            tpos, _, bpos, c0pos, c1pos, _, _, _ = pf
            ox, oy, oz = cache["offset"]
            oob_now = not (
                self._inside_search_bounds(bpos[0] - ox, bpos[1] - oy, bpos[2] - oz)
                and self._inside_search_bounds(c0pos[0] - ox, c0pos[1] - oy, c0pos[2] - oz)
                and self._inside_search_bounds(c1pos[0] - ox, c1pos[1] - oy, c1pos[2] - oz)
            )
            outside_now = (
                cache["fail_escape"]
                and cache["need_capture"]
                and dist(bpos[:2], tpos[:2]) - cache["ball_half"][0] > cache["table_half"][0]
            )
            if not cache["bowl_checked"]:
                cache["bowl_checked"] = True
                try:
                    bowl_obj = scene.get("bowl")
                except KeyError:
                    bowl_obj = None
                if bowl_obj is not None:
                    cache["has_bowl"] = True
                    bp = bowl_obj.get_state()["position"]
                    cache["bowl_pos"] = (float(bp[0]), float(bp[1]), float(bp[2]))
            near_bowl = False
            if cache["has_bowl"]:
                bp = cache["bowl_pos"]
                bh = cache["ball_half"]
                near_bowl = all(
                    abs(bpos[i] - bp[i]) + bh[i] <= self.bowl_interior[i] + 0.008 for i in range(2)
                )
                if near_bowl:
                    cache["saw_near_bowl"] = True
            need_delivery = cache["has_bowl"] and (
                getattr(self, "_substep_lost", False)
                or self.ball_escaped
                or oob_now
                or outside_now
                or cache["saw_near_bowl"]
            )
            delivery = self._substep_delivery_state(scene, dt, now) if need_delivery else None
            return (now, pf, cache["has_bowl"], near_bowl, delivery)

        return ScoreWindow(
            self, length, observe, lambda frames, dt: self._cup_search_window(frames, dt, cache)
        )

    def _cup_search_window(self, frames, dt, cache):
        if self.score_outcome is not None:
            return
        fail_escape = cache["fail_escape"]
        pre = self.precompute_process_window([f[1] for f in frames], cache)
        for idx, (sim_time_s, pf, has_bowl, near_bowl, delivery) in enumerate(frames):
            if self.score_outcome is not None:
                break
            self.apply_process_frame(pf, pre, idx, fail_escape)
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

    def capture_cups_parked_frame(self, scene, dt):
        """Capture immutable cup and pad state for post-release cup-parking checks."""
        entities = {}
        for name in ("cup0", "cup1"):
            pad_name = "pad" + name[-1]
            try:
                obj, pad = scene.get(name), scene.get(pad_name)
            except KeyError:
                return None
            if obj is None or pad is None:
                return None
            cpos, _, crot, cvel, _ = obj.read_substep_kinematics(dt)
            if crot is None and hasattr(obj, "get_state"):
                crot = obj.get_state().get("rotation")
            if crot is None:
                crot = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
            cforce = (
                obj.read_substep_contact_force()
                if hasattr(obj, "read_substep_contact_force")
                else None
            )
            cforce_copy = dict(cforce) if cforce is not None else None
            csup = (
                float(obj.read_substep_support_contact(pad_name))
                if hasattr(obj, "read_substep_support_contact")
                else 0.0
            )
            entities[pad_name] = pad.get_state()
            entities[name] = {
                "position": (float(cpos[0]), float(cpos[1]), float(cpos[2])),
                "velocity": (float(cvel[0]), float(cvel[1]), float(cvel[2])),
                "rotation": tuple(tuple(float(v) for v in row) for row in crot),
                "grasped": is_contact_grasped(cforce_copy) if cforce_copy is not None else False,
                "contact_force_n": cforce_copy,
                "contact_force_peak_n": cforce_copy,
                "support_contact_n": {pad_name: csup},
            }
        return {"entities": entities}
