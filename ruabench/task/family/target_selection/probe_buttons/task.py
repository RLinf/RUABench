from dataclasses import replace
from functools import cached_property, partial
from math import isfinite

import numpy as np

from ruabench.core.config import as_bool
from ruabench.core.language import instruction_template
from ruabench.env.scene.scene_types import (
    JointAngleCommand,
    JointPositionCommand,
    VisualCommand,
    configured_entities,
)
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.placement import (
    collision_geometry,
    delivery_metrics,
    hand_contact_force,
    measure_robot_contacts,
    placement_checks,
    placement_ready,
    robot_contact_force,
)
from ruabench.task.shared.scoring import score_subtasks
from ruabench.task.shared.scoring.score_window import ScoreWindow

__all__ = ["Task"]


class Task(BaseTask):
    task_id = "W-U12"
    subtask_points = {"button_triggered": 20, "correct_route_seen": 30}

    instruction = instruction_template("W-U12")

    config_fields = frozenset(
        (
            "button_colors",
            "drop_position",
            "entities",
            "mechanism_kind",
            "pickup_jitter_m",
            "probe_mapping",
            "probe_release_delay_s",
            "release_s",
            "required_dwell_s",
            "reception",
            "capture",
            "timeout_s",
        )
    )

    def validate_config(self):
        super().validate_config()
        ids = {e["entity_id"] for e in self.config.entities}
        required = {"ball", "release_gate", "table_support"}
        required |= {"diverter", "button0", "button1", "slot0", "slot1"}
        if not required <= ids:
            raise ValueError("gravity task requires declared mechanism entities")
        try:
            as_bool(self.config.probe_mapping, "probe_mapping")
        except ValueError:
            raise ValueError("mapping probe requires routing task") from None
        if any(
            not isfinite(v) or v < 0
            for v in (self.config.release_s, self.config.probe_release_delay_s)
        ):
            raise ValueError("release times must be nonnegative")
        if len(self.config.drop_position) != 3 or any(
            not isfinite(v) for v in self.config.drop_position
        ):
            raise ValueError("drop position requires finite xyz")
        reception = self.config.get("reception")
        if reception is not None:
            required = {"inner_half_size_m", "floor_m", "ball_radius_m"}
            if not required <= set(reception) or set(reception) - required - {
                "rim_m",
                "contact_tolerance_m",
                "collision_mesh",
            }:
                raise ValueError("reception requires measured box cavity and ball geometry")
            if (
                len(reception.inner_half_size_m) != 2
                or any(
                    not isfinite(v) or v <= 0
                    for v in (*reception.inner_half_size_m, reception.ball_radius_m)
                )
                or not isfinite(reception.floor_m)
                or not isfinite(reception.get("rim_m", 0.022))
                or reception.get("rim_m", 0.022) <= reception.floor_m
                or not isfinite(reception.get("contact_tolerance_m", 0.001))
                or reception.get("contact_tolerance_m", 0.001) < 0
            ):
                raise ValueError("invalid routing receiver geometry")
            if "collision_mesh" in reception and not isinstance(reception.collision_mesh, str):
                raise ValueError("receiver collision_mesh must be an asset-library path")
        capture = self.config.get("capture", {})
        if set(capture) - {
            "required_support_s",
            "landing_tolerance_m",
            "maximum_vertical_speed_m_s",
        } or any(not isfinite(v) or v <= 0 for v in capture.values()):
            raise ValueError("invalid routing capture confirmation")

    @property
    def reception(self):
        return self.config.get(
            "reception",
            {
                "inner_half_size_m": [0.0877, 0.0720],
                "floor_m": 0.0044,
                "ball_radius_m": 0.014,
            },
        )

    @cached_property
    def _ball_geometry(self):
        radius = self.reception["ball_radius_m"]
        return collision_geometry({"parts": [{"shape": "sphere", "half_size": [radius] * 3}]})

    @cached_property
    def _receiver_cavity(self):
        from ruabench.env.scene.assets import asset_root
        from ruabench.task.family.target_selection.probe_buttons.cavity import load_cavity

        return load_cavity(
            asset_root() / self.reception["collision_mesh"],
            self.reception["ball_radius_m"],
            self.reception.get("contact_tolerance_m", 0.001),
        )

    def __init__(self, config):
        self.config, self.sampled = config, {}
        self.sample_episode(self.configured_seed)

    def _observe_ball_handling(self, state):
        # Sample pre-physics and post-physics: release cannot erase handling.
        # Unknown sensors block scoring but do not prove manipulation.
        if getattr(self, "_ball_manipulated", False):
            return
        ball = state["entities"]["ball"]
        if ball.get("grasped") is True:
            self._ball_manipulated = True
            return
        peak_contact = ball.get("contact_force_peak_n")
        force = robot_contact_force(
            {**ball, "contact_force_n": peak_contact} if peak_contact is not None else ball
        )
        if isfinite(force) and force > 0.01:
            self._ball_manipulated = True
            return

        def positive_steps(value):
            try:
                return not isinstance(value, bool) and isfinite(value) and value > 0
            except TypeError:
                return False

        history = state.get("robot_contact_history", {}).get("ball", {})
        indirect = state.get("robot_indirect_contact_history", {}).get("ball", {})
        if positive_steps(history.get("physics_steps", 0)) or positive_steps(
            indirect.get("physics_steps", 0)
        ):
            self._ball_manipulated = True
            return

        pairs = state.get("contact_pairs", ())
        pair_history = state.get("contact_pair_history", ())
        if not pairs and not pair_history:
            return

        ball_path, robot_paths = self._contact_roots
        from ruabench.env.scene.physics.contact_chains import below, robot_contact_chains

        def direct_pair(pair):
            return (
                isinstance(pair, (list, tuple))
                and len(pair) == 2
                and any(below(path, ball_path) for path in pair)
                and any(below(path, root) for path in pair for root in robot_paths)
            )

        if any(direct_pair(pair) for pair in pairs) or any(
            positive_steps(record.get("physics_steps", 0)) and direct_pair(record.get("pair"))
            for record in pair_history
        ):
            self._ball_manipulated = True
            return

        if not pairs:
            return
        # Live runtime supplies step-resolved history, including generated clutter.
        # Current-pair fallback also supports replay states without that history.
        # Skip chain graph construction unless at least one pair touches the robot.
        if not any(
            isinstance(pair, (list, tuple))
            and len(pair) == 2
            and any(below(path, root) for path in pair for root in robot_paths)
            for pair in pairs
        ):
            return
        movable = dict(self._configured_movable_paths)
        for name, item in state["entities"].items():
            if item.get("role") in {"movable", "movable_container"} and item.get("prim_path"):
                movable[name] = item["prim_path"]
        if "ball" in robot_contact_chains(pairs, {"ball": ball_path}, robot_paths, movable):
            self._ball_manipulated = True

    @cached_property
    def _configured_movable_paths(self):
        return {
            item["entity_id"]: item.get("prim_path") or f"/World/Objects/{item['entity_id']}"
            for item in self.config.get("entities", ())
            if item["role"] in {"movable", "movable_container"}
        }

    @cached_property
    def _contact_roots(self):
        # Runtime localizes each environment's paths back to /World. Match
        # complete prim ancestry, never a hand-specific link name or substring.
        entities = self.config.get("entities", ())
        ball = next((e for e in entities if e["entity_id"] == "ball"), {})
        robots = tuple(
            e.get("prim_path") or "/World/Robot" for e in entities if e["role"] == "robot"
        )
        return ball.get("prim_path") or "/World/Objects/ball", robots or ("/World/Robot",)

    def _receiver_checks(self, ball, target, name):
        reception = self.reception
        tolerance = reception.get("contact_tolerance_m", 0.001)
        capture = self.config.get("capture", {})
        checks = placement_checks(
            ball,
            target,
            name,
            geometry=self._ball_geometry,
            inner_half=reception["inner_half_size_m"],
            floor_m=reception["floor_m"],
            tolerance_m=tolerance,
            speed_m_s=float("inf"),
            angular_speed_rad_s=float("inf"),
        )
        frame = np.asarray(target["rotation"])
        surface_contact = False
        surface_clearance = float("nan")
        has_collision_mesh = bool(reception.get("collision_mesh"))
        if has_collision_mesh:
            center = frame.T @ (np.asarray(ball["position"]) - np.asarray(target["position"]))
            margin = self._receiver_cavity.margin(
                center, reception["floor_m"], reception.get("rim_m", 0.022)
            )
            checks.update(inside=bool(isfinite(margin) and margin >= -tolerance), margin_m=margin)
            surface_clearance = self._receiver_cavity.surface_clearance(center)
            surface_contact = bool(
                checks["inside"]
                and isfinite(surface_clearance)
                and -tolerance <= surface_clearance <= tolerance
            )
        velocity = np.asarray(ball["velocity"]) - np.asarray(target.get("velocity", (0, 0, 0)))
        vertical_speed = float(np.dot(velocity, frame[:, 2]))
        bottom = checks["bottom_error_m"]
        support_known = (
            name in ball.get("support_contact_n", {})
            and isfinite(checks["support_n"])
            and checks["support_n"] >= 0
            and isfinite(checks["upward_support_n"])
        )
        # The top normally protrudes above the shallow rim. Known zero force
        # can also be a sleeping contact, so distinguish flight geometrically.
        # Missing/invalid observations still cannot establish retention.
        retained = bool(
            checks["inside"]
            and checks["stable"]
            and checks["released"]
            and support_known
            and -tolerance
            <= bottom
            <= reception.get("rim_m", 0.022) - reception["floor_m"] + tolerance
        )
        # Use collider contact for mesh receivers, including their sloped walls.
        # Receivers without a mesh use the nominal floor and measured support.
        landing_contact = (
            surface_contact
            if has_collision_mesh
            else checks["supported"] and abs(bottom) <= capture.get("landing_tolerance_m", 0.003)
        )
        landed = bool(
            retained
            and landing_contact
            and abs(vertical_speed) < capture.get("maximum_vertical_speed_m_s", 0.08)
        )
        checks.update(
            retained=retained,
            landed=landed,
            support_known=support_known,
            vertical_speed_m_s=vertical_speed,
            surface_contact=surface_contact,
            surface_clearance_m=surface_clearance,
            landing_contact=landing_contact,
        )
        return checks

    def _table_checks(self, ball, table):
        # A supported sphere may overhang the table. Only receivers require
        # containment of the entire horizontal envelope.
        return placement_checks(
            ball,
            table,
            "table_support",
            geometry=self._ball_geometry,
            full_containment=False,
            angular_speed_rad_s=float("inf"),
        )

    def _check_active_landing(self, scene, dt, sim_time_s):
        """Track residence and final support separately, including recovery between ticks."""

        def read_state(names, contacts=False):
            return scene.read_substep_state(names, dt, sim_time_s, contacts=contacts)

        def history():
            reader = getattr(scene, "contact_pairs", None)
            captured = {}
            if hasattr(reader, "get_robot_contacts"):
                captured["robot_contact_history"] = reader.get_robot_contacts()
            if hasattr(reader, "get_robot_indirect_contacts"):
                captured["robot_indirect_contact_history"] = reader.get_robot_indirect_contacts()
            return captured

        self._advance_landing(sim_time_s, read_state, history=history)

    def _landing_name(self, failure):
        branch = 0 if self.target_branch < 0 else 1
        if failure == "missed_route":
            return "table_support"
        return f"slot{1 - branch if failure else branch}"

    def _landing_horizon_s(self, length, dt):
        return max(0.0, (length - 1) * dt)

    def _landing_near_dwell(self, sim_time_s, horizon_s):
        def near(since, required):
            return required <= horizon_s + 1e-9 or (
                since is not None and sim_time_s - since >= required - horizon_s - 1e-9
            )

        required_support = self.config.get("capture", {}).get("required_support_s", 0.1)
        return near(self.since, self.config.required_dwell_s) and near(
            self._support_since, required_support
        )

    def _advance_landing(self, sim_time_s, read_state, *, history=None):
        failure = getattr(self, "_failure_candidate", "")
        ready = getattr(self, "press_count", 0) > 0 and sim_time_s >= self.release_time()
        if not failure and not ready:
            return
        name = self._landing_name(failure)
        entities = read_state(("ball", name))["entities"]
        ball, surface = entities["ball"], entities[name]
        if name == "table_support":
            landed = placement_ready(self._table_checks(ball, surface))
        else:
            checks = self._receiver_checks(ball, surface, name)
            landed = checks["landed"]
            if not failure and not checks["retained"]:
                self.since = None
        if not landed:
            if failure:
                self._failure_candidate = ""
                self._failure_since = None
            else:
                self._support_since = None
        elif not failure and ready:
            if self.since is None:
                self.since = sim_time_s
            if self._support_since is None:
                self._support_since = sim_time_s
            if (
                sim_time_s - self.since >= self.config.required_dwell_s - 1e-8
                and sim_time_s - self._support_since
                >= self.config.get("capture", {}).get("required_support_s", 0.1) - 1e-8
            ):
                names = ("ball", "slot0", "slot1", "table_support")
                # The first complete dwell can precede the regular scene read.
                # Include contact evidence up to this step, never a later one.
                state = read_state(names, True)
                if history is not None:
                    state.update(history())
                self.evaluate(state)

    def _press_buttons(self, scene, dt, sim_time_s):
        """Apply press commands immediately; their effect is consumed by the next substep."""
        for i in range(2):
            button = scene.get(f"button{i}")
            q, _ = button.read_substep_displacement(dt)
            if not isfinite(q):
                continue
            if q < 0.003:
                self.armed[i] = True
            if q > 0.006 and self.armed[i]:
                force = (
                    button.read_substep_contact_force()
                    if hasattr(button, "read_substep_contact_force")
                    else None
                ) or {}
                if hand_contact_force(force) > 0.01:
                    self.angle_target = (-1 if i == 0 else 1) * self._mapping * 0.45
                    self.press_count += 1
                    self.first_probe = sim_time_s if self.first_probe is None else self.first_probe
                    self.armed[i] = False
                    cmd = JointAngleCommand("diverter", self.angle_target)
                    if hasattr(scene, "apply_devices"):
                        scene.apply_devices((cmd,))
                    else:
                        scene.get("diverter").set_joint_angle(self.angle_target)

    def begin_score_window(self, length):
        if getattr(self, "terminal", None):
            return None

        def observe(scene, dt, now):
            return self._read_gravity_step(scene, dt, now, self._landing_horizon_s(length, dt))

        return ScoreWindow(self, length, observe, self._gravity_window)

    def _read_gravity_step(self, scene, dt, now, horizon_s):
        from ruabench.task.shared.substep_guards import substep_local_position

        position = substep_local_position(scene, "ball", dt)
        self._press_buttons(scene, dt, now)
        failure = getattr(self, "_failure_candidate", "")
        ready = getattr(self, "press_count", 0) > 0 and now >= self.release_time()
        frame = {
            "sim_time_s": now,
            "ball_z": None if position is None else position[2],
            "press_count": getattr(self, "press_count", 0),
            "state": None,
            "history": None,
        }
        if failure or ready:
            if self._landing_near_dwell(now, horizon_s):
                state = scene.read_substep_state(
                    ("ball", "slot0", "slot1", "table_support"), dt, now, contacts=True
                )
                reader = getattr(scene, "contact_pairs", None)
                history = {}
                if hasattr(reader, "get_robot_contacts"):
                    history["robot_contact_history"] = reader.get_robot_contacts()
                if hasattr(reader, "get_robot_indirect_contacts"):
                    history["robot_indirect_contact_history"] = reader.get_robot_indirect_contacts()
                frame["state"], frame["history"] = state, history
            elif failure:
                frame["state"] = scene.read_substep_state(
                    ("ball", "slot0", "slot1", "table_support"), dt, now
                )
            else:
                frame["state"] = scene.read_substep_state(("ball", self._landing_name("")), dt, now)
        return frame

    def _captured_frame_state(self, frame, names, contacts=False):
        state = frame["state"]
        if contacts:
            return state
        return {
            "sim_time_s": frame["sim_time_s"],
            "entities": {name: state["entities"][name] for name in names},
        }

    @staticmethod
    def _captured_frame_history(frame):
        return frame["history"] or {}

    def _gravity_window(self, frames, dt):
        final_press_count = getattr(self, "press_count", 0)
        try:
            for frame in frames:
                if getattr(self, "terminal", None):
                    break
                ball_z = frame["ball_z"]
                if ball_z is not None:
                    self._substep_min_z = min(getattr(self, "_substep_min_z", float("inf")), ball_z)
                self.press_count = frame["press_count"]
                if frame["state"] is not None:
                    self._advance_landing(
                        frame["sim_time_s"],
                        partial(self._captured_frame_state, frame),
                        history=partial(self._captured_frame_history, frame),
                    )
        finally:
            self.press_count = final_press_count

    def step_substep_events(self, scene, dt, sim_time_s):
        """Latch brief button presses at 200Hz so sub-50ms taps cannot fall between eval ticks."""
        from ruabench.task.shared.substep_guards import substep_local_position

        if getattr(self, "terminal", None):
            return
        position = substep_local_position(scene, "ball", dt)
        if position is not None:
            self._substep_min_z = min(getattr(self, "_substep_min_z", float("inf")), position[2])
        self._press_buttons(scene, dt, sim_time_s)
        self._check_active_landing(scene, dt, sim_time_s)

    def update(self, state, dt):
        self._observe_ball_handling(state)
        commands = []
        for i in range(2):
            button = state["entities"][f"button{i}"]
            q = button["displacement_m"]
            force = button.get("contact_force_n") or {}
            if not isfinite(q):
                continue
            if q < 0.003:
                self.armed[i] = True
            if q > 0.006 and hand_contact_force(force) > 0.01 and self.armed[i]:
                self.angle_target = (-1 if i == 0 else 1) * self._mapping * 0.45
                self.press_count += 1
                self.first_probe = (
                    state["sim_time_s"] if self.first_probe is None else self.first_probe
                )
                self.armed[i] = False
                commands.append(JointAngleCommand("diverter", self.angle_target))
        gate = min(0.10, max(0.0, state["sim_time_s"] - self.release_time()) * 0.10)
        if gate != self.last_gate:
            commands.append(JointPositionCommand("release_gate", gate))
            self.last_gate = gate
        return tuple(commands)

    def _scored_result(self, state, result):
        # Use measured vane position, never the command target. One valid
        # observation earns the milestone even if a later press reverses it.
        angle = state["entities"].get("diverter", {}).get("angle_rad", float("nan"))
        checks = {
            "button_triggered": getattr(self, "press_count", 0) > 0,
            "correct_route_seen": isfinite(angle)
            and abs(angle) > 0.2
            and (-1 if angle > 0 else 1) == self.target_branch,
        }
        history = self.__dict__.setdefault(
            "_score_history", dict.fromkeys(self.subtask_points, False)
        )
        return score_subtasks(result, checks, self.subtask_points, history=history)

    def evaluate(self, state):
        if self.terminal:
            return self.terminal
        now, ball = state["sim_time_s"], state["entities"]["ball"]
        branch = 0 if self.target_branch < 0 else 1
        self._observe_ball_handling(state)
        checks = {
            name: self._receiver_checks(ball, state["entities"][name], name)
            for name in (f"slot{branch}", f"slot{1 - branch}")
        }
        target = checks[f"slot{branch}"]
        process_valid = getattr(self, "press_count", 0) > 0 and now >= self.release_time()
        ready = target["landed"] and process_valid
        wrong = checks[f"slot{1 - branch}"]["landed"] and now >= self.release_time()
        table = state["entities"].get("table_support")
        on_table = False
        if (
            table is not None
            and now >= self.release_time()
            and ball.get("support_contact_n", {}).get("table_support", 0.0) > 0.01
        ):
            table_checks = self._table_checks(ball, table)
            checks["table_support"] = table_checks
            on_table = placement_ready(table_checks)
        floor = (
            table.get("floor_z", table["position"][2])
            if table is not None
            else min(state["entities"][name]["position"][2] for name in ("slot0", "slot1"))
        )
        # A transient wall/rim touch is not arrival. Confirm a released, landed wrong
        # destination briefly before ending the episode. Falling below the table
        # is still immediately terminal; this is not an unlimited recovery mode.
        candidate = "wrong_branch" if wrong else "missed_route" if on_table else ""
        if ready or not candidate:
            self._failure_since = None
            self._failure_candidate = ""
        elif getattr(self, "_failure_candidate", "") != candidate:
            self._failure_candidate = candidate
            self._failure_since = now
        failure_since = getattr(self, "_failure_since", None)
        reason = (
            "missed_route"
            if min(ball["position"][2], getattr(self, "_substep_min_z", float("inf")))
            < floor - 0.01
            else (
                candidate
                if failure_since is not None and now - failure_since >= 0.15 - 1e-8
                else ""
            )
        )
        metrics = delivery_metrics(checks)
        metrics["wrong_destination_dwell_s"] = 0.0 if failure_since is None else now - failure_since
        metrics.update(
            button_triggered=getattr(self, "press_count", 0) > 0,
            release_time_reached=now >= self.release_time(),
            ball_manipulated=getattr(self, "_ball_manipulated", False),
        )
        if getattr(self, "_ball_manipulated", False):
            reason = "ball_manipulated"
        if reason:
            self.terminal = self._scored_result(
                state, TaskResult(TaskStatus.FAILURE, reason, metrics)
            )
            return self.terminal
        if not process_valid or not target["retained"]:
            self.since = None
        elif self.since is None and ready:
            self.since = now
        # In-bin flight preserves residence but resets final landing evidence;
        # weak force alone does not erase confirmed geometric wall contact.
        support_since = getattr(self, "_support_since", None)
        self._support_since = (now if support_since is None else support_since) if ready else None
        self.caught_at = self.since
        metrics["dwell_s"] = 0.0 if self.since is None else now - self.since
        metrics["support_dwell_s"] = (
            0.0 if self._support_since is None else now - self._support_since
        )
        required_support = self.config.get("capture", {}).get("required_support_s", 0.1)
        if (
            self.since is not None
            and now - self.since >= self.config.required_dwell_s - 1e-8
            and self._support_since is not None
            and now - self._support_since >= required_support - 1e-8
        ):
            self.terminal = self._scored_result(
                state, TaskResult(TaskStatus.SUCCESS, "routed", metrics)
            )
            return self.terminal
        return self._scored_result(state, TaskResult(TaskStatus.RUNNING, metrics=metrics))

    def state_fields(self):
        return {
            "gravity": dict(
                kind=self.config.mechanism_kind,
                target_branch=self.target_branch,
                probe_mapping=self.config.probe_mapping,
                first_probe_s=self.first_probe,
                release_s=self.release_time(),
                press_count=self.press_count,
                angle_target_rad=self.angle_target,
                caught_at_s=self.caught_at,
                stable_since_s=self._support_since,
                retained_since_s=self.since,
                ball_manipulated=self._ball_manipulated,
                drop_position=list(self.config.drop_position),
            )
        }

    def sample_episode(self, seed):
        self._score_history = dict.fromkeys(self.subtask_points, False)
        self.begin_episode(seed)
        self.episode_seed = seed
        rng = self.rng
        self.target_branch = rng.choice((-1, 1))
        self._mapping = rng.choice((-1, 1)) if self.config.probe_mapping else 1
        self.sampled = {"target_branch": self.target_branch}
        self.since, self.first_probe, self.caught_at = None, None, None
        self.angle_target, self.press_count, self.last_gate = 0.0, 0, None
        self.armed = [True, True]
        self.terminal = None
        self._support_since = None
        self._ball_manipulated = False
        self._failure_since = None
        self._failure_candidate = ""
        self.instruction = self.instructions[0]
        self.sampled["yellow_bin"] = "slot0" if self.target_branch < 0 else "slot1"
        self.sampled["release_s"] = self.config.release_s
        track = next(e for e in self.config.entities if e["entity_id"] == "track")
        choices = track["parameters"].get("asset_choices", ())
        self.track_index = self.rng.randrange(len(choices)) if choices else None
        selected = choices[self.track_index]["parameters"] if choices else track["parameters"]
        self.sampled["selected_assets"] = {"track": {"usd_path": selected["usd_path"]}}
        colors = self.rng.sample(list(self.config.button_colors), 2)
        self.button_colors = {f"button{i}": tuple(color) for i, color in enumerate(colors)}
        self.sampled["button_colors"] = self.button_colors
        if self.task_id == "W-U12":
            from ruabench.task.shared.clutter import sample_clutter as sample_clutter

            entities = configured_entities(self.task_id, self.config.entities)
            self._clutter_entities, self.sampled["desk_clutter"] = sample_clutter(
                entities,
                self.rng,
                self.task_id,
                position_sampler=_desk_clutter_position,
                reserved=DESK_CLUTTER_RESERVED,
            )

    def build_scene(self, builder):
        entities = configured_entities(self.task_id, self.config.entities)
        if self.task_id == "W-U12":
            entities = self._clutter_entities
        bins = {e.entity_id: e for e in entities if e.entity_id in {"slot0", "slot1"}}
        for entity in measure_robot_contacts(entities, ("ball",)):
            if entity.entity_id == "ball":
                entity = replace(
                    entity,
                    parameters={
                        **entity.parameters,
                        "collider_contacts": True,
                        "indirect_robot_contact": True,
                    },
                )
            if self.target_branch > 0 and entity.entity_id in bins:
                other = bins["slot1" if entity.entity_id == "slot0" else "slot0"]
                entity = replace(entity, parameters=other.parameters, asset_id=other.asset_id)
            if entity.entity_id == "track" and self.track_index is not None:
                choice = entity.parameters["asset_choices"][self.track_index]
                entity = replace(
                    entity, asset_id=choice["asset_id"], parameters=choice["parameters"]
                )
            builder.add(entity)

    def reset(self, context, rng):
        self._substep_min_z = float("inf")
        self._score_history = dict.fromkeys(self.subtask_points, False)
        for name, e in context.entity_specs.items():
            if e.role in {"movable", "movable_container", "mechanism"}:
                context.set_initial_pose(
                    name, e.position, e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
                )
        for name in context.entity_specs:
            if name in self.button_colors:
                context.get(name).apply_visual(
                    VisualCommand(name, "moving/Source", color=self.button_colors[name])
                )

    def release_time(self):
        return self.config.release_s


DESK_CLUTTER_RESERVED = [(-0.1, -0.29, 0.045, 0.045), (-0.1, 0.29, 0.045, 0.045)]


def _desk_clutter_position(rng, half, records, count):
    hx, hy = half
    x = rng.uniform(-0.35 + hx, 0.23 - hx)
    sign = rng.choice((-1, 1))
    if len(records) == count - 1 and records:
        existing = {r["bbox_center_xy_m"][1] > 0 for r in records}
        if len(existing) == 1:
            sign = -1 if True in existing else 1
    y = sign * rng.uniform(0.25 + hy, 0.585 - hy)
    return None if x + hx > -0.04 and abs(y) - hy < 0.30 else (x, y)
