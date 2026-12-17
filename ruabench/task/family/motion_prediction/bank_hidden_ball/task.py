"""Experimental long-horizon tasks using continuous source-task processes."""

from dataclasses import replace
from math import dist, isfinite

import numpy as np

from ruabench.core.geom import quat_from_yaw
from ruabench.core.language import instruction_template
from ruabench.env.scene.physics.contacts import is_contact_grasped
from ruabench.task.base import TaskResult, TaskStatus
from ruabench.task.family.motion_prediction.bank_ball.task import ReboundTask
from ruabench.task.family.target_selection.find_ball.task import Task as CupSearchTask
from ruabench.task.shared.background_clutter import entity_bounds
from ruabench.task.shared.composition import merge_scene, source_config
from ruabench.task.shared.predicates import supported
from ruabench.task.shared.scoring import score_subtasks
from ruabench.task.shared.scoring.score_window import ScoreWindow
from ruabench.task.shared.wire_basket import basket_supports_ball


class CupBounceTask(ReboundTask):
    run_to_task_terminal = True
    evaluate_before_state_fields = True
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
            ball
            if e.entity_id == "ball"
            else replace(
                e,
                parameters={
                    **e.parameters,
                    "solver_position_iteration_count": 16,
                    "solver_velocity_iteration_count": 1,
                },
            )
            if e.entity_id == "turntable"
            else replace(
                e,
                parameters={
                    **e.parameters,
                    "solver_position_iteration_count": 4,
                    "solver_velocity_iteration_count": 1,
                    "simplify_concave_collider": "flat_foot",
                },
            )
            if e.entity_id == "bowl"
            else replace(
                e,
                parameters={
                    **e.parameters,
                    "solver_position_iteration_count": 4,
                    "solver_velocity_iteration_count": 1,
                    "simplify_convex_collider": True,
                },
            )
            if e.entity_id in {"pad0", "pad1"}
            else replace(
                e,
                parameters={
                    **e.parameters,
                    "solver_position_iteration_count": 4,
                    "solver_velocity_iteration_count": 1,
                },
            )
            if e.entity_id in {"cup0", "cup1"}
            else e
            for e in self.search.definitions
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
                qw, _, _, qz = quat_from_yaw(yaw)
                xy = [rng.uniform(region[0][i], region[1][i]) for i in range(2)]
                candidate = replace(
                    original,
                    position=(*xy, original.position[2]),
                    parameters={
                        **original.parameters,
                        "initial_orientation_wxyz": [qw, 0, 0, qz],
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
        # robot-driven chain before the final prop reaches the ball. Sleeping
        # bodies wake automatically on impact and still fire PhysxContactReportAPI.
        return replace(
            scene,
            entities=tuple(
                replace(
                    e,
                    parameters={
                        **e.parameters,
                        "passive_contacts": False,
                        "allow_sleep": True,
                        "simplify_convex_collider": True,
                    },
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
        self._last_observe = None
        self._substep_eval_time = None

    @staticmethod
    def _finite_body(body):
        pos = body.get("position")
        vel = body.get("velocity")
        rot = body.get("rotation")
        if pos is None or vel is None or rot is None:
            return False
        if isinstance(pos, np.ndarray) and pos.shape != (3,):
            return False
        if isinstance(vel, np.ndarray) and vel.shape != (3,):
            return False
        if isinstance(rot, np.ndarray) and rot.shape != (3, 3):
            return False
        try:
            if len(pos) != 3 or len(vel) != 3 or len(rot) != 3:
                return False
            if not (
                isfinite(pos[0])
                and isfinite(pos[1])
                and isfinite(pos[2])
                and isfinite(vel[0])
                and isfinite(vel[1])
                and isfinite(vel[2])
            ):
                return False
            r0, r1, r2 = rot[0], rot[1], rot[2]
            return (
                len(r0) == 3
                and len(r1) == 3
                and len(r2) == 3
                and isfinite(r0[0])
                and isfinite(r0[1])
                and isfinite(r0[2])
                and isfinite(r1[0])
                and isfinite(r1[1])
                and isfinite(r1[2])
                and isfinite(r2[0])
                and isfinite(r2[1])
                and isfinite(r2[2])
            )
        except (TypeError, ValueError):
            return False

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
            if (
                not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_))
            ) or value < 0:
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
        now = state["sim_time_s"]
        guard_key = (
            now,
            id(state),
            self.released,
            self.release_verified,
            len(self.bounced),
            self._failure,
            self.search.earned_reveal,
            self.search.ball_captured,
        )
        cached = getattr(self, "_last_observe", None)
        if cached is not None and cached[0] == guard_key:
            return cached[1]
        self.search.observe_cup_motion(state)
        failure = self.search.search_failure(state)
        if failure is not None:
            self._failure = self._failure or failure.reason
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
            ball_forces = ball.get("contact_force_n") or {}
            force = ball_forces.get("robot_n", float("nan"))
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
        guard_key_after = (
            now,
            id(state),
            self.released,
            self.release_verified,
            len(self.bounced),
            self._failure,
            self.search.earned_reveal,
            self.search.ball_captured,
        )
        self._last_observe = (guard_key_after, trustworthy)
        return trustworthy

    def update(self, state, dt):
        search_commands = self.search.update(state, dt)
        trustworthy = self._observe(state)
        launching = not self.released and state["sim_time_s"] >= self.config.release_start_s
        ball_entity = state["entities"]["ball"]
        inst_forces = ball_entity.get("support_contact_n", {})
        contacts = {
            name
            for name in self.board_ids
            if isfinite(inst_forces.get(name, 0)) and inst_forces.get(name, 0) > self.impact_force_n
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

    def step_substep_forces(self, scene, dt):
        self.search.step_substep_forces(scene, dt)
        super().step_substep_forces(scene, dt)

    def _observe_substep_post_release_manipulation(self, scene, ball_obj):
        ball_force = (
            ball_obj.read_substep_contact_force()
            if hasattr(ball_obj, "read_substep_contact_force")
            else None
        )
        if ball_force is not None:
            robot_n = ball_force.get("robot_n", float("nan"))
            if is_contact_grasped(ball_force) or (isfinite(robot_n) and robot_n > 0):
                self._failure = self._failure or "ball_manipulated_after_release"
                self.handled = True
                return ball_force
        pairs_tracker = getattr(scene, "contact_pairs", None)
        if (
            pairs_tracker is not None
            and self.released
            and self.release_contact_counts is not None
            and not self._failure
            and hasattr(pairs_tracker, "get_robot_contacts")
            and hasattr(pairs_tracker, "get_robot_indirect_contacts")
        ):
            rc = (pairs_tracker.get_robot_contacts() or {}).get("ball", {}).get("physics_steps", 0)
            ric = (
                (pairs_tracker.get_robot_indirect_contacts() or {})
                .get("ball", {})
                .get("physics_steps", 0)
            )
            counts = (rc, ric)
            if any(n > old for n, old in zip(counts, self.release_contact_counts, strict=True)):
                self._failure = self._failure or "ball_manipulated_after_release"
                self.handled = True
            elif any(n < old for n, old in zip(counts, self.release_contact_counts, strict=True)):
                self._failure = self._failure or "contact_history_reset_during_episode"
                self.handled = True
        return ball_force

    def _substep_ball_collected(self, scene, dt, ball_obj, ball_force):
        if ball_force is None or not hasattr(ball_obj, "read_substep_kinematics"):
            return False
        bgrasped = is_contact_grasped(ball_force)
        robot_n = ball_force.get("robot_n", float("nan"))
        if bgrasped or not (isfinite(robot_n) and 0 <= robot_n < 0.05):
            return False
        bpos, _, brot, bvel, _ = ball_obj.read_substep_kinematics(dt)
        if not (bvel[0] * bvel[0] + bvel[1] * bvel[1] + bvel[2] * bvel[2] < 0.025 * 0.025):
            return False
        if brot is None and hasattr(ball_obj, "get_state"):
            brot = ball_obj.get_state().get("rotation")
        if brot is None:
            brot = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        basket = scene.get("collector").get_state()
        support_n, support_w = self.read_substep_support(ball_obj, "collector")
        half_size = (
            getattr(ball_obj, "_cached_half_size", None) or ball_obj.spec.parameters["half_size"]
        )
        pairs_tracker = getattr(scene, "contact_pairs", None)
        pairs = (
            pairs_tracker.get_pairs()
            if pairs_tracker is not None and hasattr(pairs_tracker, "get_pairs")
            else ()
        )
        sub_state = {
            "entities": {
                "ball": {
                    "position": bpos,
                    "velocity": bvel,
                    "rotation": brot,
                    "half_size": half_size,
                    "grasped": bgrasped,
                    "contact_force_n": ball_force,
                    "support_contact_n": {"collector": support_n},
                    "support_contact_force_w": {"collector": support_w},
                },
                "collector": basket,
            },
            "contact_pairs": pairs,
        }
        return self.ball_collected(sub_state)

    def _substep_cups_parked(self, scene, dt):
        entities = {}
        for name in ("cup0", "cup1"):
            pad_name = "pad" + name[-1]
            try:
                obj = scene.get(name)
                pad = scene.get(pad_name)
            except KeyError:
                return False
            if obj is None or pad is None:
                return False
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
            cgrasped = is_contact_grasped(cforce) if cforce is not None else False
            csup = (
                obj.read_substep_support_contact(pad_name)
                if hasattr(obj, "read_substep_support_contact")
                else 0.0
            )
            entities[pad_name] = pad.get_state()
            entities[name] = {
                "position": cpos,
                "velocity": cvel,
                "rotation": crot,
                "grasped": cgrasped,
                "contact_force_n": cforce,
                "contact_force_peak_n": cforce,
                "support_contact_n": {pad_name: csup},
            }
        return self._cups_parked({"entities": entities})

    def _latch_terminal(self, result, sim_time_s, *, trustworthy=True):
        scored = score_subtasks(
            replace(
                result,
                metrics={
                    **result.metrics,
                    "loaded": self.loaded,
                    "release_verified": self.release_verified,
                    "contact_history_available": trustworthy,
                    "bounced": len(self.bounced),
                    "stable_s": 0 if self.since is None else sim_time_s - self.since,
                },
            ),
            self._score_history,
            self.subtask_points,
        )
        if scored.status != TaskStatus.RUNNING:
            self.terminal = scored
        return scored

    def _observe_substep_bounce(self, scene, dt, sim_time_s):
        """Evaluate same-substep board release + impact causality at 200Hz."""
        if self.terminal is not None or not self.release_verified or self._failure:
            return
        ball_obj = scene.get(self.config.ball_id)
        if hasattr(ball_obj, "read_substep_contact_force"):
            ball_force = ball_obj.read_substep_contact_force()
            if ball_force is not None:
                robot_n = ball_force.get("robot_n", float("nan"))
                grasped = is_contact_grasped(ball_force)
                if grasped or (isfinite(robot_n) and robot_n > 0):
                    self._failure = self._failure or "ball_manipulated_after_release"
                    self.handled = True
                    return
        ox, oy, oz = getattr(getattr(scene, "loader", None), "offset", (0.0, 0.0, 0.0))
        table_obj = scene.get("table_support")
        table_spec = getattr(table_obj, "spec", None)
        if table_spec is not None and hasattr(table_spec, "position"):
            floor_z = (
                table_spec.position[2]
                - oz
                + (getattr(table_spec, "parameters", None) or {}).get("support_height_m", 0.0)
            )
        else:
            floor_z = table_obj.get_state()["floor_z"] - oz
        adjacent_sample = (
            self._board_sample_time is not None
            and isfinite(dt)
            and dt > 0
            and 0 < sim_time_s - self._board_sample_time <= dt + 1e-9
        )
        new_contacts = set()
        new_ready = set()
        valid = set()
        for name in self.board_ids:
            impact_n = (
                ball_obj.read_substep_support_contact(name)
                if hasattr(ball_obj, "read_substep_support_contact")
                else 0.0
            )
            in_contact = isfinite(impact_n) and impact_n > self.impact_force_n
            if in_contact:
                new_contacts.add(name)
            board_obj = scene.get(name)
            bpos, _, brot, blin, _ = board_obj.read_substep_kinematics(dt)
            if brot is None and hasattr(board_obj, "get_state"):
                brot = board_obj.get_state().get("rotation")
            finite_board = (
                brot is not None
                and all(isfinite(v) for v in (*bpos, *blin))
                and all(isfinite(v) for row in brot for v in row)
            )
            bforce = (
                board_obj.read_substep_contact_force()
                if hasattr(board_obj, "read_substep_contact_force")
                else None
            ) or {}
            brobot = bforce.get("robot_n", float("nan"))
            bgrasped = is_contact_grasped(bforce)
            board_released_now = not bgrasped and isfinite(brobot) and 0 <= brobot < 0.05
            bsup = (
                board_obj.read_substep_support_contact("table_support")
                if hasattr(board_obj, "read_substep_support_contact")
                else 0.0
            )
            bspeed = (blin[0] * blin[0] + blin[1] * blin[1] + blin[2] * blin[2]) ** 0.5
            ready_now = (
                finite_board
                and board_released_now
                and isfinite(bsup)
                and bsup > 0.05
                and abs((bpos[2] - oz) - floor_z) < 0.006
                and brot[2][2] > 0.98
                and bspeed < 0.02
            )
            if ready_now:
                new_ready.add(name)
            if (
                in_contact
                and name not in self._board_contacts
                and finite_board
                and board_released_now
                and (ready_now or (adjacent_sample and name in self._board_ready_before))
            ):
                valid.add(name)
        self._board_ready_before = new_ready - new_contacts
        self._board_contacts = new_contacts
        self._board_sample_time = sim_time_s
        if valid:
            self.bounced = set(self.bounced) | valid
            self.process = {**self.process, "bounced": len(self.bounced)}

    def step_substep_events(self, scene, dt, sim_time_s):
        if self.terminal is not None:
            return
        if hasattr(self.search, "observe_substep_process"):
            self.search.observe_substep_process(scene, dt)
        else:
            self.search.step_substep_events(scene, dt, sim_time_s)
        if getattr(self.search, "ball_escaped", False):
            self._failure = self._failure or "ball_escaped_turntable"
        elif getattr(self.search, "_substep_lost", False):
            self._failure = self._failure or "cup_or_ball_lost"
        ball_obj = scene.get(self.config.ball_id)
        ball_force = None
        if self.release_verified or (self.released and self.release_contact_counts is not None):
            ball_force = self._observe_substep_post_release_manipulation(scene, ball_obj)
        if self._failure:
            self.handled = True
            self._substep_eval_time = sim_time_s
            self._latch_terminal(TaskResult(TaskStatus.FAILURE, self._failure), sim_time_s)
            return
        self._score_history["revealed"] |= bool(self.search.earned_reveal)
        self._score_history["captured"] |= bool(
            self.search.earned_reveal and self.search.ball_captured
        )
        self._score_history["loaded"] |= bool(self.loaded)
        self._score_history["bounce"] |= bool(self.release_verified and bool(self.bounced))
        if not self.release_verified:
            self._substep_eval_time = sim_time_s
            return
        collected = self._substep_ball_collected(scene, dt, ball_obj, ball_force)
        if collected:
            self._score_history["collected"] = True
        if collected or (self.search.earned_reveal and not self._score_history["cups_parked"]):
            cups_parked = self._substep_cups_parked(scene, dt)
            if self.search.earned_reveal and cups_parked:
                self._score_history["cups_parked"] = True
        else:
            cups_parked = False
        ready = collected and cups_parked
        if ready:
            result = self.held_success({"sim_time_s": sim_time_s}, True, "loaded_ball_collected")
        else:
            self.since = None
            result = TaskResult(TaskStatus.RUNNING)
            if sim_time_s > self.config.release_start_s + 12:
                self._failure = self._failure or "single_shot_missed"
                result = TaskResult(TaskStatus.FAILURE, self._failure)
        self._substep_eval_time = sim_time_s
        if result.status != TaskStatus.RUNNING:
            self._latch_terminal(result, sim_time_s)
            return
        if not self._is_window_end(sim_time_s):
            self._observe_substep_bounce(scene, dt, sim_time_s)
            if self.release_verified and not self._failure and self.bounced:
                self._score_history["bounce"] = True

    def evaluate(self, state):
        if self.terminal is not None:
            return self.terminal
        substep_synced = (
            getattr(self, "_substep_eval_time", None) is not None
            and abs(state["sim_time_s"] - self._substep_eval_time) <= 1e-9
        )
        eval_state = state
        if substep_synced:
            entities = dict(state["entities"])
            for name in ("cup0", "cup1"):
                ent = entities.get(name)
                if ent is not None and "contact_force_peak_n" in ent:
                    entities[name] = {**ent, "contact_force_peak_n": ent.get("contact_force_n")}
            eval_state = {**state, "entities": entities}
        trustworthy = self._observe(eval_state)
        ready = (
            trustworthy
            and self.release_verified
            and self.ball_collected(eval_state)
            and self._cups_parked(eval_state)
        )
        result = self.held_success(eval_state, ready, "loaded_ball_collected")
        if not ready and state["sim_time_s"] > self.config.release_start_s + 12:
            self._failure = self._failure or "single_shot_missed"
        if self._failure:
            result = TaskResult(TaskStatus.FAILURE, self._failure)
        return self._latch_terminal(result, state["sim_time_s"], trustworthy=trustworthy)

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

    def begin_score_window(self, length):
        if self.terminal is not None or not hasattr(self.search, "prepare_process_window"):
            return None
        search_cache = self.search.prepare_process_window()
        ball_id = self.config.ball_id
        release_verified = bool(self.release_verified)
        check_post_rel = release_verified or (
            bool(self.released) and self.release_contact_counts is not None
        )
        cups_already_parked = bool(self._score_history.get("cups_parked", False))
        cache = {"ball_half": None, "floor_z": None, "oz": None}

        def observe(scene, dt, now):
            pf = self.search.observe_process_frame(scene, dt, search_cache)
            post_rel = collect_snap = cups_snap = bounce_snap = None
            if check_post_rel:
                ball_obj = scene.get(ball_id)
                bf = (
                    ball_obj.read_substep_contact_force()
                    if hasattr(ball_obj, "read_substep_contact_force")
                    else None
                )
                bf_copy = dict(bf) if bf is not None else None
                pt = getattr(scene, "contact_pairs", None)
                pair_counts = None
                if (
                    pt is not None
                    and self.released
                    and self.release_contact_counts is not None
                    and hasattr(pt, "get_robot_contacts")
                    and hasattr(pt, "get_robot_indirect_contacts")
                ):
                    rc = (pt.get_robot_contacts() or {}).get("ball", {}).get("physics_steps", 0)
                    ric = (
                        (pt.get_robot_indirect_contacts() or {})
                        .get("ball", {})
                        .get("physics_steps", 0)
                    )
                    pair_counts = (int(rc), int(ric))
                post_rel = (bf_copy, pair_counts)
                if release_verified:
                    collect_snap = self.capture_collector_ball_frame(
                        scene, dt, ball_obj, bf_copy, cache
                    )
                    if collect_snap is not None or not cups_already_parked:
                        cups_snap = self.search.capture_cups_parked_frame(scene, dt)
                    if not self._is_window_end(now):
                        bounce_snap = self.capture_bounce_boards(scene, dt, ball_obj, cache)
            return (now, pf, post_rel, collect_snap, cups_snap, bounce_snap)

        return ScoreWindow(
            self,
            length,
            observe,
            lambda frames, dt: self._bounce_window(frames, dt, search_cache, cache),
        )

    def _bounce_window(self, frames, dt, search_cache, cache):
        if self.terminal is not None:
            return
        pre = self.search.precompute_process_window([f[1] for f in frames], search_cache)
        fail_escape = search_cache["fail_escape"]
        board_speeds = self.vectorize_board_speeds(frames, 5, 4)
        for idx, (sim_time_s, pf, post_rel, collect_snap, cups_snap, bounce_snap) in enumerate(
            frames
        ):
            if self.terminal is not None:
                break
            self.search.apply_process_frame(pf, pre, idx, fail_escape)
            if getattr(self.search, "ball_escaped", False):
                self._failure = self._failure or "ball_escaped_turntable"
            elif getattr(self.search, "_substep_lost", False):
                self._failure = self._failure or "cup_or_ball_lost"
            if post_rel is not None:
                bf, pair_counts = post_rel
                if bf is not None:
                    rn = bf.get("robot_n", float("nan"))
                    if is_contact_grasped(bf) or (isfinite(rn) and rn > 0):
                        self._failure = self._failure or "ball_manipulated_after_release"
                        self.handled = True
                        pair_counts = None
                if (
                    pair_counts is not None
                    and self.released
                    and self.release_contact_counts is not None
                    and not self._failure
                ):
                    rel_counts = self.release_contact_counts
                    if any(n > old for n, old in zip(pair_counts, rel_counts, strict=True)):
                        self._failure = self._failure or "ball_manipulated_after_release"
                        self.handled = True
                    elif any(n < old for n, old in zip(pair_counts, rel_counts, strict=True)):
                        self._failure = self._failure or "contact_history_reset_during_episode"
                        self.handled = True
            if self._failure:
                self.handled = True
                self._substep_eval_time = sim_time_s
                self._latch_terminal(TaskResult(TaskStatus.FAILURE, self._failure), sim_time_s)
                break
            self._score_history["revealed"] |= bool(self.search.earned_reveal)
            self._score_history["captured"] |= bool(
                self.search.earned_reveal and self.search.ball_captured
            )
            self._score_history["loaded"] |= bool(self.loaded)
            self._score_history["bounce"] |= bool(self.release_verified and bool(self.bounced))
            if not self.release_verified:
                self._substep_eval_time = sim_time_s
                continue
            collected = collect_snap is not None and self.ball_collected(collect_snap)
            if collected:
                self._score_history["collected"] = True
            if collected or (self.search.earned_reveal and not self._score_history["cups_parked"]):
                cups_parked = cups_snap is not None and self._cups_parked(cups_snap)
                if self.search.earned_reveal and cups_parked:
                    self._score_history["cups_parked"] = True
            else:
                cups_parked = False
            if collected and cups_parked:
                result = self.held_success(
                    {"sim_time_s": sim_time_s}, True, "loaded_ball_collected"
                )
            else:
                self.since = None
                result = TaskResult(TaskStatus.RUNNING)
                if sim_time_s > self.config.release_start_s + 12:
                    self._failure = self._failure or "single_shot_missed"
                    result = TaskResult(TaskStatus.FAILURE, self._failure)
            self._substep_eval_time = sim_time_s
            if result.status != TaskStatus.RUNNING:
                self._latch_terminal(result, sim_time_s)
                break
            if bounce_snap is not None and self.release_verified and not self._failure:
                oz, floor_z = cache["oz"], cache["floor_z"]
                adjacent = (
                    self._board_sample_time is not None
                    and isfinite(dt)
                    and dt > 0
                    and 0 < sim_time_s - self._board_sample_time <= dt + 1e-9
                )
                new_contacts, new_ready, valid = set(), set(), set()
                for name, impact_n, bpos, brot, blin, brobot, bgrasped, bsup in bounce_snap:
                    in_contact = isfinite(impact_n) and impact_n > self.impact_force_n
                    if in_contact:
                        new_contacts.add(name)
                    finite_board = (
                        brot is not None
                        and all(isfinite(v) for v in (*bpos, *blin))
                        and all(isfinite(v) for row in brot for v in row)
                    )
                    board_rel = not bgrasped and isfinite(brobot) and 0 <= brobot < 0.05
                    ready_now = (
                        finite_board
                        and board_rel
                        and isfinite(bsup)
                        and bsup > 0.05
                        and abs((bpos[2] - oz) - floor_z) < 0.006
                        and brot[2][2] > 0.98
                        and board_speeds[(idx, name)] < 0.02
                    )
                    if ready_now:
                        new_ready.add(name)
                    if (
                        in_contact
                        and name not in self._board_contacts
                        and finite_board
                        and board_rel
                        and (ready_now or (adjacent and name in self._board_ready_before))
                    ):
                        valid.add(name)
                self._board_ready_before = new_ready - new_contacts
                self._board_contacts = new_contacts
                self._board_sample_time = sim_time_s
                if valid:
                    self.bounced = set(self.bounced) | valid
                    self.process = {**self.process, "bounced": len(self.bounced)}
                    self._score_history["bounce"] = True
