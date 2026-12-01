"""Experimental long-horizon tasks using continuous source-task processes."""

from dataclasses import replace
from math import cos, dist, isfinite, sin

import numpy as np

from rbench.task.base import TaskResult, TaskStatus
from rbench.task.language import instruction_template
from rbench.task.shared.background_clutter import entity_bounds
from rbench.task.shared.composition import merge_scene, source_config
from rbench.task.shared.predicates import supported
from rbench.task.shared.subscores import score_subtasks
from rbench.task.shared.wire_basket import basket_supports_ball
from rbench.task.tasks.ball_reflect import ReboundTask
from rbench.task.tasks.cup_search import Task as CupSearchTask


class CupBounceTask(ReboundTask):
    run_to_task_terminal = True
    evaluate_before_state_fields = True
    retain_partial_score_on_expert_failure = True
    subtask_points = {
        "revealed": 10,
        "captured": 10,
        "loaded": 20,
        "cups_parked": 10,
        "bounce": 20,
        "collected": 20,
    }
    _history_keys = ("robot_contact_history", "robot_indirect_contact_history")
    # The gate sets a deadline for loading the ball; the board can be positioned later.
    require_board_before_release = False
    config_fields = ReboundTask.config_fields | {"rebound_offset_xy_m", "composite_layout"}
    task_id = "CUP-BOUNCE-01"
    instruction = instruction_template("CUP-BOUNCE-01")

    def __init__(self, config):
        search_config = source_config("CUP-SEARCH-01")
        search_config.clutter = None
        if config.get("composite_layout"):
            # Validate the final pads instead of sampling unused source targets.
            # Older frozen configurations retain their original RNG consumption.
            search_config.placement_bounds = None
            search_config.position_jitter_m = {}
        for entity in search_config.entities:
            if entity.entity_id in {"turntable", "cup0", "cup1", "ball"}:
                entity.position = [
                    entity.position[0] - 0.08,
                    entity.position[1] + 0.40,
                    entity.position[2],
                ]
            elif entity.entity_id == "pad1":
                entity.position = [-0.32, 0.30, entity.position[2]]
        self.search = CupSearchTask(search_config)
        super().__init__(config)

    def sample_episode(self, seed):
        self.search.sample_episode(seed)
        # Keep revealed-ball travel time short without changing the rotating
        # platform's speed or the loss boundary.
        from random import Random

        rng = Random(seed + 9041)
        pads = {
            f"pad{i}": (-0.33 + rng.uniform(-0.005, 0.005), y + rng.uniform(-0.005, 0.005))
            for i, y in enumerate((0.28, 0.52))
        }
        self.search.definitions = tuple(
            replace(e, position=(*pads[e.entity_id], e.position[2]))
            if e.entity_id in pads
            else replace(e, position=(-0.28, 0.73, e.position[2]))
            if e.entity_id == "bowl"
            else e
            for e in self.search.definitions
        )
        for e in self.search.definitions:
            if e.entity_id in {*pads, "bowl"}:
                self.search.origins[e.entity_id] = e.position
                self.search.sampled["jittered_positions"][e.entity_id] = list(e.position)
        super().sample_episode(seed)
        collector = next(e for e in self.definitions if e.entity_id == "collector")
        self.collector_bounds = collector.parameters.get(
            "interior_bounds_xy_m", [[-half, half] for half in self.collector_interior[:2]]
        )
        self.collector_contact_tolerance = collector.parameters.get(
            "interior_contact_tolerance_m", 0.0
        )
        self.collector_wire_capsules = self._wire_capsules(
            collector.parameters.get("interior_wire_capsules_m")
        )
        self.definitions = tuple(
            replace(e, position=(-0.28, -0.32, e.position[2]))
            if e.entity_id in self.board_ids
            else e
            for e in self.definitions
        )
        offset = tuple(self.config.get("rebound_offset_xy_m", (0, 0)))
        moving = {"ramp", "collector", "gate0", self.config.ball_id, *self.board_ids}
        self.definitions = tuple(
            replace(
                e, position=(e.position[0] + offset[0], e.position[1] + offset[1], e.position[2])
            )
            if e.entity_id in moving
            else e
            for e in self.definitions
        )
        ball = next(e for e in self.definitions if e.entity_id == self.config.ball_id)
        hidden = next(e for e in self.search.definitions if e.entity_id == "ball")
        self.loading_position = ball.position
        # One body, with the rebound material, starts under the selected cup.
        ball = replace(
            ball,
            entity_id="ball",
            position=hidden.position,
            parameters={
                **ball.parameters,
                "rigid_properties": {
                    **hidden.parameters.get("rigid_properties", {}),
                    **ball.parameters.get("rigid_properties", {}),
                },
                "support_contacts": ["turntable", "bowl", "ramp", *self.board_ids, "collector"],
                "robot_contact": True,
                "collider_contacts": True,
                "indirect_robot_contact": True,
            },
        )
        self.definitions = tuple(
            ball if e.entity_id == self.config.ball_id else e for e in self.definitions
        )
        self.search.definitions = tuple(
            ball if e.entity_id == "ball" else e for e in self.search.definitions
        )
        self.search.sampled.setdefault("selected_assets", {})["ball"] = {
            "asset_id": ball.asset_id,
            "usd_path": ball.parameters.get("usd_path"),
        }
        self.loaded = False
        self.load_since = None
        self.sampled["search"] = dict(self.search.sampled)
        self.sampled["hidden_ball_position_m"] = ball.position
        self.sampled["rebound_offset_xy_m"] = list(offset)
        self.sample_combined_layout(seed)

    def sample_combined_layout(self, seed):
        """Keep the launch assembly rigid; reject unsafe final prop footprints."""
        from random import Random

        spec = self.config.get("composite_layout")
        if not spec:
            return
        rng = Random(f"{seed}:CUP-BOUNCE-01/layout")
        shift = [rng.uniform(-v, v) for v in spec.assembly_jitter_xy_m]
        moving = {"ramp", "collector", "gate0"}
        self.definitions = tuple(
            replace(e, position=(e.position[0] + shift[0], e.position[1] + shift[1], e.position[2]))
            if e.entity_id in moving
            else e
            for e in self.definitions
        )
        self.loading_position = (
            self.loading_position[0] + shift[0],
            self.loading_position[1] + shift[1],
            self.loading_position[2],
        )
        table = np.asarray(spec.table_bounds_xy_m)
        margin = float(spec.edge_clearance_m)
        all_specs = {e.entity_id: e for e in (*self.definitions, *self.search.definitions)}
        table_center = np.asarray(all_specs["turntable"].position[:2])
        table_radius = max(all_specs["turntable"].parameters["half_size"][:2])
        pads = {}
        for name in ("pad0", "pad1"):
            original = all_specs[name]
            region = spec.pad_regions_xy_m[name]
            for _ in range(256):
                xy = [rng.uniform(region[0][i], region[1][i]) for i in range(2)]
                candidate = replace(original, position=(*xy, original.position[2]))
                lo, hi = entity_bounds(candidate)
                radius = max(original.parameters["half_size"][:2])
                if np.any(lo[:2] < table[0] + margin) or np.any(hi[:2] > table[1] - margin):
                    continue
                # Turntable and cork pads are circular collision shapes, not rectangles.
                if np.linalg.norm(np.asarray(xy) - table_center) < table_radius + radius + margin:
                    continue
                if any(dist(xy, p.position[:2]) < 2 * radius + margin for p in pads.values()):
                    continue
                pads[name] = candidate
                break
            else:
                raise ValueError(f"CUP-BOUNCE: cannot place supported separated {name}")
        self.search.definitions = tuple(pads.get(e.entity_id, e) for e in self.search.definitions)
        for name, item in pads.items():
            self.search.origins[name] = item.position
            self.search.sampled["jittered_positions"][name] = list(item.position)
        boards = {}
        for original in self.definitions:
            if original.entity_id not in self.board_ids:
                continue
            region = spec.board_region_xy_m
            for _ in range(256):
                yaw = rng.uniform(-spec.board_yaw_jitter_rad, spec.board_yaw_jitter_rad)
                xy = [rng.uniform(region[0][i], region[1][i]) for i in range(2)]
                candidate = replace(
                    original,
                    position=(*xy, original.position[2]),
                    parameters={
                        **original.parameters,
                        "initial_orientation_wxyz": [cos(yaw / 2), 0, 0, sin(yaw / 2)],
                    },
                )
                lo, hi = entity_bounds(candidate)
                if np.any(lo[:2] < table[0] + margin) or np.any(hi[:2] > table[1] - margin):
                    continue
                # Leave the flight / eventual rebound placement corridor clear.
                corridor = np.asarray(spec.flight_reserved_xy_m) + shift
                if np.all(lo[:2] < corridor[1] + margin) and np.all(hi[:2] > corridor[0] - margin):
                    continue
                boards[original.entity_id] = candidate
                break
            else:
                raise ValueError("CUP-BOUNCE: cannot place supported board outside flight path")
        self.definitions = tuple(boards.get(e.entity_id, e) for e in self.definitions)
        self.origins = {e.entity_id: e.position for e in self.definitions}
        self.sampled["search"] = dict(self.search.sampled)
        self.sampled["composite_layout"] = {
            "assembly_shift_xy_m": shift,
            "loading_position_m": list(self.loading_position),
            "pads": {n: list(e.position) for n, e in pads.items()},
            "boards": {
                n: {
                    "position_m": list(e.position),
                    "orientation_wxyz": list(e.parameters["initial_orientation_wxyz"]),
                }
                for n, e in boards.items()
            },
        }

    def build_scene(self, builder):
        merge_scene(
            builder, self.definitions, self.search.definitions, {"panda", "table_support", "ball"}
        )

    def scene_spec(self):
        scene = super().scene_spec()
        names = {
            row["entity_id"]
            for row in scene.sampled.get("background_clutter", {}).get("objects", ())
        }
        # The ball enables global indirect-contact tracking. Each movable relay
        # also needs reports: two passive props colliding can otherwise hide a
        # robot-driven chain before the final prop reaches the ball.
        return replace(
            scene,
            entities=tuple(
                replace(
                    e, parameters={**e.parameters, "passive_contacts": False, "allow_sleep": False}
                )
                if e.entity_id in names
                else e
                for e in scene.entities
            ),
        )

    def reset(self, context, rng):
        super().reset(context, rng)
        self.search.reset(context, rng)
        if self.config.get("composite_layout"):
            # Position-only resampling can reuse the existing physical scene.
            # ContinuousTask resets dynamic bodies, so restore these fixtures too.
            for entity in (*self.definitions, *self.search.definitions):
                if entity.entity_id in {"ramp", "collector", "pad0", "pad1"}:
                    context.set_initial_pose(
                        entity.entity_id,
                        entity.position,
                        entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                    )
        self.loaded, self.load_since = False, None

    def reset_state(self):
        super().reset_state()
        self.loaded = False
        self.load_since = None
        self.release_verified = False
        self.release_contact_counts = None
        self._loading_contact_counts = None
        self._board_contacts = set()
        self._board_ready_before = set()
        self._board_sample_time = None
        self._score_history = dict.fromkeys(self.subtask_points, False)
        self._failure = ""
        self.terminal = None
        self.since = None

    @staticmethod
    def _finite_body(body):
        return all(
            np.asarray(body.get(key, ())).shape == shape
            and np.isfinite(np.asarray(body[key], dtype=float)).all()
            for key, shape in (("position", (3,)), ("velocity", (3,)), ("rotation", (3, 3)))
        )

    @staticmethod
    def _released(body):
        force = (body.get("contact_force_n") or {}).get("robot_n", float("nan"))
        return body.get("grasped") is False and isfinite(force) and 0 <= force < 0.05

    @staticmethod
    def _upward(body, support):
        force = body.get("support_contact_force_w", {}).get(support, ())
        return len(force) == 3 and all(isfinite(v) for v in force) and force[2] > 0.005

    def _contact_counts(self, state):
        counts = []
        for key in self._history_keys:
            if key not in state:
                return None
            value = state[key].get("ball", {}).get("physics_steps", 0)
            if type(value) is not int or value < 0:
                return None
            counts.append(value)
        return tuple(counts)

    def _loading_ready(self, state):
        ball = state["entities"]["ball"]
        return (
            self.search.earned_reveal
            and self.search.ball_captured
            and self._finite_body(ball)
            and self._released(ball)
            and self._upward(ball, "ramp")
            and dist(ball["position"], self.loading_position) < 0.025
            and np.linalg.norm(ball["velocity"]) < 0.025
        )

    def _cups_parked(self, state):
        return all(
            self._finite_body(state["entities"][name])
            and self._released(state["entities"][name])
            and supported(state, name, "pad" + name[-1], radius=0.07)
            for name in ("cup0", "cup1")
        )

    @staticmethod
    def _wire_capsules(value):
        if value is None:
            return None  # Older frozen configurations retain their rectangular geometry.
        capsules = np.asarray(value, dtype=float)
        if (
            capsules.ndim != 2
            or capsules.shape[1] != 7
            or not len(capsules)
            or not np.isfinite(capsules).all()
            or np.any(capsules[:, 6] <= 0)
            or np.any(np.sum((capsules[:, 3:6] - capsules[:, :3]) ** 2, axis=1) <= 1e-12)
        ):
            raise ValueError("collector wires require finite nonzero segments and positive radii")
        return capsules

    def collector_contains_sphere(self, local, radius):
        """Retain the sphere inside the basket while respecting actual wire gaps."""
        bounds, tolerance = self.collector_bounds, self.collector_contact_tolerance
        capsules = getattr(self, "collector_wire_capsules", None)
        if capsules is None:
            return all(
                bounds[i][0] - tolerance - 1e-9 <= local[i] - radius
                and local[i] + radius <= bounds[i][1] + tolerance + 1e-9
                for i in (0, 1)
            )
        # The low entry lip is below the widest part of a resting sphere.
        # Use the centre there and retain the measured three-sided wire clearance.
        if not (
            bounds[0][0] <= local[0] <= bounds[0][1] and bounds[1][0] <= local[1] <= bounds[1][1]
        ):
            return False
        start, delta = capsules[:, :3], capsules[:, 3:6] - capsules[:, :3]
        fraction = np.clip(
            np.sum((local - start) * delta, axis=1) / np.sum(delta * delta, axis=1), 0, 1
        )
        distance = np.linalg.norm(local - start - fraction[:, None] * delta, axis=1)
        # 0.1 micrometre handles rounding of the conservative capsule fit.
        # Physical contact tolerance remains the separately configured 1 mm.
        return bool(np.all(distance + 1e-7 >= radius + capsules[:, 6] - tolerance))

    def ball_collected(self, state):
        ball, basket = (state["entities"][name] for name in ("ball", "collector"))
        if not self._finite_body(ball) or not self._finite_body(basket) or not self._released(ball):
            return False
        radius = max(ball["half_size"])
        rotation = np.asarray(basket["rotation"])
        local = rotation.T @ (np.asarray(ball["position"]) - basket["position"])
        return (
            isfinite(radius)
            and radius > 0
            and self.collector_contains_sphere(local, radius)
            and basket_supports_ball(state, "ball", local, radius)
            and np.linalg.norm(ball["velocity"]) < 0.025
        )

    def _observe(self, state):
        if self.terminal is not None:
            return False
        self.search.observe_cup_motion(state)
        failure = self.search.search_failure(state)
        if failure is not None:
            self._failure = self._failure or failure.reason
        now = state["sim_time_s"]
        counts = self._contact_counts(state)
        if not self.released:
            ready = counts is not None and self._loading_ready(state)
            if (
                counts is not None
                and self._loading_contact_counts is not None
                and counts != self._loading_contact_counts
            ):
                # A brief regrasp between observations restarts the loading dwell.
                self.load_since = None
            self._loading_contact_counts = counts
            self.load_since = (
                (now if self.load_since is None else self.load_since) if ready else None
            )
            self.loaded = self.load_since is not None and now - self.load_since >= 0.3 - 1e-9
        elif self.release_contact_counts is not None:
            ball = state["entities"]["ball"]
            force = (ball.get("contact_force_n") or {}).get("robot_n", float("nan"))
            if ball.get("grasped", False) or (isfinite(force) and force > 0):
                self._failure = self._failure or "ball_manipulated_after_release"
            if counts is not None:
                if any(n > old for n, old in zip(counts, self.release_contact_counts, strict=True)):
                    self._failure = self._failure or "ball_manipulated_after_release"
                elif any(
                    n < old for n, old in zip(counts, self.release_contact_counts, strict=True)
                ):
                    self._failure = self._failure or "contact_history_reset_during_episode"
        trustworthy = counts is not None and not self._failure
        if trustworthy:
            checks = {
                "revealed": self.search.earned_reveal,
                "captured": self.search.earned_reveal and self.search.ball_captured,
                "loaded": self.loaded,
                "cups_parked": self.search.earned_reveal and self._cups_parked(state),
                "bounce": self.release_verified and bool(self.bounced),
                "collected": self.release_verified and self.ball_collected(state),
            }
            for key, passed in checks.items():
                self._score_history[key] |= bool(passed)
        return trustworthy

    def update(self, state, dt):
        search_commands = self.search.update(state, dt)
        trustworthy = self._observe(state)
        launching = not self.released and state["sim_time_s"] >= self.config.release_start_s
        forces = state["entities"]["ball"].get("support_contact_n", {})
        contacts = {
            name
            for name in self.board_ids
            if isfinite(forces.get(name, 0)) and forces.get(name, 0) > self.impact_force_n
        }
        now = state["sim_time_s"]
        adjacent_sample = (
            self._board_sample_time is not None
            and isfinite(dt)
            and dt > 0
            and 0 < now - self._board_sample_time <= dt + 1e-9
        )
        ready_now = {
            name
            for name in self.board_ids
            if trustworthy
            and self._finite_body(state["entities"][name])
            and self._released(state["entities"][name])
            and self.board_released(state, name)
        }
        if launching:
            self.release_contact_counts = self._contact_counts(state)
            self.release_verified = (
                self.loaded and not self._failure and self.release_contact_counts is not None
            )
            if not self.release_verified:
                self._failure = self._failure or "ball_not_loaded_before_release"
        prior_bounces = set(self.bounced)
        commands = super().update(state, dt)
        # Only fresh, released-board impacts after the gate command earn credit.
        # Pre-gate contact and releasing a held board during contact do not qualify.
        # A valid impact can accelerate the board above its resting speed limit.
        # Accept its immediately preceding physical-step support/release evidence,
        # never stale history; current robot release is still required.
        valid = {
            name
            for name in contacts - self._board_contacts
            if not launching
            and self.release_verified
            and trustworthy
            and self._finite_body(state["entities"][name])
            and self._released(state["entities"][name])
            and (name in ready_now or (adjacent_sample and name in self._board_ready_before))
        }
        self._board_ready_before = ready_now - contacts
        self._board_sample_time = now
        self.bounced = prior_bounces | valid
        self.process = {**self.process, "bounced": len(self.bounced)}
        self._board_contacts = contacts
        self.handled = bool(self._failure)
        self._observe(state)
        return (*search_commands, *commands)

    def evaluate(self, state):
        if self.terminal is not None:
            return self.terminal
        trustworthy = self._observe(state)
        ready = (
            trustworthy
            and self.release_verified
            and self.ball_collected(state)
            and self._cups_parked(state)
        )
        result = self.held_success(state, ready, "loaded_ball_collected")
        if not ready and state["sim_time_s"] > self.config.release_start_s + 12:
            self._failure = self._failure or "single_shot_missed"
        if self._failure:
            result = TaskResult(TaskStatus.FAILURE, self._failure)
        result = score_subtasks(
            replace(
                result,
                metrics={
                    **result.metrics,
                    "loaded": self.loaded,
                    "release_verified": self.release_verified,
                    "contact_history_available": trustworthy,
                    "bounced": len(self.bounced),
                    "stable_s": 0 if self.since is None else state["sim_time_s"] - self.since,
                },
            ),
            self._score_history,
            self.subtask_points,
        )
        if result.status != TaskStatus.RUNNING:
            self.terminal = result
        return result

    def video_labels(self, state):
        return (
            f"Reveal, load and collect the same ball | t={state['sim_time_s']:.1f}s",
            f"Revealed: {self.search.revealed} | Captured: {self.search.ball_captured} | Loaded: {self.loaded}",
            *super().video_labels(state)[1:],
        )

    def state_fields(self):
        return {
            **super().state_fields(),
            "search_revealed": self.search.revealed,
            "search_captured": self.search.ball_captured,
            "loaded": self.loaded,
            "load_since": self.load_since,
            "release_verified": self.release_verified,
            "composite_milestones": dict(self._score_history),
        }

    def expert_targets(self, selector, state, completed, context):
        if selector == "remaining_cups":
            return [
                dict(key=name, object_id=name, target_id="pad" + name[-1])
                for name in ("cup0", "cup1")
                if not supported(state, name, "pad" + name[-1], radius=0.07)
            ], True
        if selector == "unchecked_cups":
            return self.search.expert_targets(selector, state, completed, context)
        return super().expert_targets(selector, state, completed, context)

    def expert_condition(self, name, state, context, condition):
        if name == "ball_visible":
            return self.search.expert_condition(name, state, context, condition)
        if name == "ball_loaded":
            return self.loaded
        return super().expert_condition(name, state, context, condition)

    def expert_target(self, name, state, context, step):
        if name == "ball_side_entry":
            return (-0.05, self.loading_position[1] + 0.01, 1.12)
        if name == "rebound_site":
            # Calibrated with the unchanged board foot and ball contacts. Loading
            # can leave a lateral offset inside the permitted ramp region.
            entities = state["entities"]
            floor = entities["table_support"]["floor_z"]
            return {
                "position": [
                    entities["ball"]["position"][0] - 0.0127,
                    entities["collector"]["position"][1] + 0.025,
                    floor,
                ],
                "floor_z": floor,
                "velocity": [0, 0, 0],
            }
        if name == "loading_site":
            ball = state["entities"]["ball"]
            return {
                **state["entities"]["ramp"],
                "position": (
                    self.loading_position[0],
                    self.loading_position[1],
                    self.loading_position[2],
                ),
                "floor_z": self.loading_position[2] - ball["half_size"][2],
                "velocity": [0, 0, 0],
            }
        return super().expert_target(name, state, context, step)

    def expert_step(self, step, state):
        if step.get("skill") == "grasp" and step.get("object_id") == "ball":
            from math import atan2, pi

            base = next(e for e in self.definitions if e.role == "robot").position
            entity = state["entities"]["ball"]
            ball, velocity = entity["position"], entity["velocity"]
            step = {
                **step,
                "settings": {
                    **step.get("settings", {}),
                    "gripper_yaw_rad": atan2(ball[1] - base[1], ball[0] - base[0]) + pi / 2,
                    "symmetric_grasp_yaw": True,
                    # The long cross-table approach and final short descent
                    # have different intercept horizons. A 1.5 s prediction
                    # during the final descent overshoots the rolling ball.
                    "pre_grasp_waypoints_m": [
                        [ball[0] + 1.5 * velocity[0], ball[1] + 1.5 * velocity[1], ball[2] + 0.035]
                    ],
                    "pickup_prediction_limit_s": 0.25,
                    "grasp_position_bias_limit_m": 0.006,
                },
            }
        if step.get("target_query") == "ball_side_entry":
            step = {
                **step,
                # A round ball has no required delivery orientation. Preserve the
                # measured grasp to avoid folding the Panda wrist into its forearm.
                "orientation_wxyz": state["entities"]["ball"]["orientation_wxyz"],
                # Sphere rotation is unobservable task-wise and may slip in two fingers.
                "orientation_tolerance_rad": 3.15,
            }
        return super().expert_step(step, state)
