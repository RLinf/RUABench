from copy import deepcopy
from dataclasses import replace
from functools import cached_property
from math import isfinite

import numpy as np

from rbench.env.scene.scene_types import (
    JointAngleCommand,
    JointPositionCommand,
    VisualCommand,
    configured_entities,
)
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.language import instruction_template
from rbench.task.shared.placement import (
    collision_geometry,
    delivery_metrics,
    hand_contact_force,
    measure_robot_contacts,
    placement_checks,
    placement_ready,
    robot_contact_force,
)
from rbench.task.shared.subscores import score_subtasks

__all__ = ["Task"]


class Task(BaseTask):
    task_id = "W-U12"
    retain_partial_score_on_expert_failure = True
    subtask_points = {"button_triggered": 20, "correct_route_seen": 30}

    instruction = instruction_template("W-U12")

    def expert_targets(self, selector, state, completed, context):
        if selector != "routing_buttons":
            return super().expert_targets(selector, state, completed, context)
        g = state["gravity"]
        angle = state["entities"]["diverter"]["angle_rad"]
        if abs(angle) > 0.2 and (-1 if angle > 0 else 1) == g["target_branch"] and completed:
            return [], True
        first = 0 if g["probe_mapping"] or g["target_branch"] > 0 else 1
        selected = 1 - first if completed else first
        return [dict(key=f"{g['press_count']}:{selected}", target_id=f"button{selected}")], False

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
        if type(self.config.probe_mapping) is not bool:
            raise ValueError("mapping probe requires routing task")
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
        from rbench.env.scene.assets import asset_root
        from rbench.task.shared.cavity import load_cavity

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
        ball = state["entities"]["ball"]
        force = robot_contact_force(ball)
        ball_path, robot_paths = self._contact_roots
        from rbench.env.scene.contact_chains import below, robot_contact_chains

        def positive_steps(value):
            try:
                return not isinstance(value, bool) and isfinite(value) and value > 0
            except TypeError:
                return False

        def direct_pair(pair):
            return (
                isinstance(pair, (list, tuple))
                and len(pair) == 2
                and any(below(path, ball_path) for path in pair)
                and any(below(path, root) for path in pair for root in robot_paths)
            )

        pairs = state.get("contact_pairs", ())
        touching = any(direct_pair(pair) for pair in pairs)
        direct_history = any(
            positive_steps(record.get("physics_steps", 0)) and direct_pair(record.get("pair"))
            for record in state.get("contact_pair_history", ())
        )
        indirect = state.get("robot_indirect_contact_history", {}).get("ball", {})
        # Live runtime supplies step-resolved history, including generated clutter.
        # Current-pair fallback also supports replay states without that history.
        movable = {
            item["entity_id"]: item.get("prim_path") or f"/World/Objects/{item['entity_id']}"
            for item in self.config.get("entities", ())
            if item["role"] in {"movable", "movable_container"}
        }
        movable.update(
            {
                name: item["prim_path"]
                for name, item in state["entities"].items()
                if item.get("role") in {"movable", "movable_container"} and item.get("prim_path")
            }
        )
        via_tool = "ball" in robot_contact_chains(pairs, {"ball": ball_path}, robot_paths, movable)
        history = state.get("robot_contact_history", {}).get("ball", {})
        steps = history.get("physics_steps", 0)
        if (
            ball.get("grasped") is True
            or (isfinite(force) and force > 0.01)
            or touching
            or positive_steps(steps)
            or direct_history
            or via_tool
            or positive_steps(indirect.get("physics_steps", 0))
        ):
            self._ball_manipulated = True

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
            table_checks = placement_checks(
                ball,
                table,
                "table_support",
                geometry=self._ball_geometry,
                # A supported sphere may overhang a table edge. Only receivers
                # require containment of its entire horizontal envelope.
                full_containment=False,
                angular_speed_rad_s=float("inf"),
            )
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
            if ball["position"][2] < floor - 0.01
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
            "gravity": deepcopy(
                dict(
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
            from rbench.task.shared.clutter import sample_clutter as sample_clutter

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

    def video_labels(self, state):
        remaining = max(0, self.release_time() - state["sim_time_s"])
        side = "left" if self.target_branch < 0 else "right"
        return (
            f"{self.task_id} | Yellow bin: {side} | t={state['sim_time_s']:.2f}s",
            f"Release in {remaining:.1f}s | presses: {self.press_count} | vane: {state['entities']['diverter']['angle_rad']:.3f} rad",
        )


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
