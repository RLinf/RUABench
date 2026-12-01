from copy import deepcopy
from dataclasses import replace
from math import atan2, cos, dist, pi, sin

import numpy as np
from omegaconf import OmegaConf

from rbench.env.scene.scene_types import BodyWrenchCommand, JointPositionCommand
from rbench.task.base import ContinuousTask as ContinuousTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.clutter import InteractionClutter as InteractionClutter
from rbench.task.shared.clutter import distributed_position as distributed_position
from rbench.task.shared.clutter import footprint
from rbench.task.shared.clutter import overlap as overlap
from rbench.task.shared.cumulative_score import CumulativeSubtaskScore
from rbench.task.shared.predicates import speed as speed
from rbench.task.shared.wire_basket import basket_supports_ball

__all__ = ["BallReflectTask"]

# Clear a rebound site and choose a physically suitable freestanding board.


class ReboundTask(InteractionClutter, ContinuousTask):
    sample_asset_choices = True
    require_board_before_release = True
    impact_force_n = 0.003

    task_id = "BALL-REFLECT-01"
    instruction = "Clear the occupied rebound area, choose a suitable board, and place it before the ball is released so the ball bounces into the basket."
    config_fields = ContinuousTask.config_fields | {"release_start_s", "ball_id", "clutter"}

    def clutter_layout(self, specs, rng):
        anchor = np.asarray([specs["ramp"].position[0], specs["collector"].position[1]])
        return "table_support", anchor, 0.8, self.ball_exclusion_boxes(specs)

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.collector_interior = next(
            e for e in self.definitions if e.entity_id == "collector"
        ).parameters["interior_half_size"]
        self.board_ids = ["reflector"]
        if self.config.get("clutter"):
            rng = self.rng
            original = next(e for e in self.definitions if e.entity_id == "reflector")
            declaration = next(e for e in self.config.entities if e.entity_id == "reflector")
            choices = OmegaConf.to_container(declaration.parameters.asset_choices, resolve=True)
            remaining = [
                a for a in choices if a["parameters"]["usd_path"] != original.parameters["usd_path"]
            ]
            other = rng.choice(remaining)
            placement = self.config.clutter.placement
            table = np.asarray(placement.table_bounds_xy_m, dtype=float)
            interior = np.asarray(
                [table[0] + placement.edge_clearance_m, table[1] - placement.edge_clearance_m]
            )
            specs = {e.entity_id: e for e in self.definitions}
            obstacles = [
                footprint(e)
                for e in self.definitions
                if e.entity_id
                not in {"panda", "table_support", self.config.ball_id, "gate0", "reflector"}
            ]
            obstacles += self.ball_exclusion_boxes(specs)
            # Keep the small functional clearing object off either candidate board.
            site = np.asarray([specs["ramp"].position[0], specs["collector"].position[1]])
            obstacles.append((site, np.asarray([0.12, 0.12])))
            # Keep a reachable landing patch for the functional clearing object.
            # Candidate boards must not occupy the only strip near the robot.
            obstacles.append((np.asarray([-0.25, 0.38]), np.asarray([0.10, 0.12])))
            boards = []
            for name, source in [
                ("reflector", dict(asset_id=original.asset_id, parameters=original.parameters)),
                ("reflector_other", other),
            ]:
                accepted = None
                for _ in range(64):
                    yaw = rng.uniform(-pi, pi)
                    p = deepcopy(source["parameters"])
                    p["initial_orientation_wxyz"] = [cos(yaw / 2), 0, 0, sin(yaw / 2)]
                    if name == "reflector_other":
                        p["allow_sleep"] = True
                        p["solver_position_iteration_count"] = 1
                        p["solver_velocity_iteration_count"] = 1
                    candidate = replace(
                        original,
                        entity_id=name,
                        asset_id=source["asset_id"],
                        parameters=p,
                        position=(0, 0, original.position[2]),
                    )
                    offset, half = footprint(candidate)
                    accepted = distributed_position(
                        rng,
                        half,
                        interior,
                        obstacles,
                        [footprint(b) for b in boards],
                        placement.minimum_gap_m,
                    )
                    if accepted is not None:
                        xy, _ = accepted
                        boards.append(
                            replace(
                                candidate,
                                position=(
                                    float(xy[0] - offset[0]),
                                    float(xy[1] - offset[1]),
                                    original.position[2],
                                ),
                            )
                        )
                        break
                if accepted is None:
                    raise ValueError(
                        "no supported candidate-board placement outside the ball corridor"
                    )
            self.definitions = tuple(
                e for e in self.definitions if e.entity_id != "reflector"
            ) + tuple(boards)
            self.board_ids = [b.entity_id for b in boards]
            self.definitions = tuple(
                replace(
                    e,
                    parameters={
                        **e.parameters,
                        "support_contacts": ["ramp", *self.board_ids, "collector"],
                    },
                )
                if e.entity_id == self.config.ball_id
                else e
                for e in self.definitions
            )
            self.sampled["board_candidates"] = [
                {
                    "entity_id": b.entity_id,
                    "usd_path": str(b.parameters["usd_path"]),
                    "width_m": 2 * b.parameters["half_size"][1],
                    "position_m": list(b.position),
                    "orientation_wxyz": list(b.parameters["initial_orientation_wxyz"]),
                }
                for b in boards
            ]
        # A dense random draw can still be un-packable. Resample the clutter
        # layout, keeping both boards and all declared task objects/counts.
        # Do not silently drop props or accept intersecting geometry.
        for attempt in range(16):
            try:
                self.sample_clutter(seed)
                self.sampled["clutter_layout_attempts"] = attempt + 1
                break
            except ValueError as error:
                if (
                    str(error)
                    not in {
                        "cannot pack declared interaction clutter without overlap",
                        "no supported clearance destination for functional clutter",
                    }
                    or attempt == 15
                ):
                    raise

    def ball_exclusion_boxes(self, specs):
        """Initial boards and ordinary clutter must not preempt the shot corridor."""
        anchor = np.asarray([specs["ramp"].position[0], specs["collector"].position[1]])
        collector = specs["collector"].position
        return [
            (np.asarray([anchor[0], 0.0]), np.asarray([0.045, 0.24])),
            (
                np.asarray([(anchor[0] + collector[0]) / 2, anchor[1]]),
                np.asarray([abs(anchor[0] - collector[0]) / 2, 0.045]),
            ),
        ]

    def reset_state(self):
        self.selected_board = None
        self.eligible_boards = {}
        self.cleared_at_release = False
        self.contacts_at_release = set()
        self.touched_after_launch = set()
        self.bounced = set()
        self.released = 0
        self.handled = False
        self._last_gate_cmd = None
        self._process_key = (0, 0, None)
        self.process = {"released": 0, "bounced": 0, "selected_board": None}

    def update(self, state, dt):
        self.update_clutter(state)
        ball = state["entities"][self.config.ball_id]
        self.handled |= (ball.get("contact_force_n") or {}).get("robot_n", 0) > 0.05
        board_forces = ball.get("support_contact_n", {})
        if not self.released and state["sim_time_s"] >= self.config.release_start_s:
            self.released = 1
            if not self.require_board_before_release:
                self.eligible_boards = dict.fromkeys(self.board_ids)
            elif all(self.clutter_cleared(state, n) for n in self.clearing_ids):
                self.cleared_at_release = True
                for name in self.board_ids:
                    if self.board_released(state, name):
                        # This snapshot precedes the gate command. An existing contact
                        # must end before this board can register a post-release impact.
                        if board_forces.get(name, 0) > self.impact_force_n:
                            self.contacts_at_release.add(name)
                        board = state["entities"][name]
                        self.eligible_boards[name] = (
                            tuple(board["position"]),
                            np.array(board["rotation"]),
                        )
        for name in self.board_ids:
            board = state["entities"][name]
            if board.get("grasped", False):
                self.selected_board = name
            if name not in self.eligible_boards:
                continue
            launch_pose = self.eligible_boards[name]
            if launch_pose is not None and name not in self.bounced:
                touching = self._touching_board(board)
                if touching:
                    self.touched_after_launch.add(name)
                if name in self.touched_after_launch:
                    if self._board_repositioned(board, launch_pose):
                        del self.eligible_boards[name]
                        continue
                    if not touching and speed(board) < 0.02:
                        self.touched_after_launch.discard(name)
                if board.get("grasped", False):
                    continue
            impact_force = board_forces.get(name, 0)
            if impact_force <= self.impact_force_n:
                self.contacts_at_release.discard(name)
            elif impact_force > self.impact_force_n and name not in self.contacts_at_release:
                self.bounced.add(name)
                self.selected_board = name
        proc_key = (self.released, len(self.bounced), self.selected_board)
        if proc_key != getattr(self, "_process_key", None):
            self._process_key = proc_key
            self.process = {
                "released": self.released,
                "bounced": proc_key[1],
                "selected_board": self.selected_board,
            }
        if (
            not self.released
            and self.selected_board == "reflector_other"
            and state["sim_time_s"] >= self.config.release_start_s - 2 * dt
        ):
            return (BodyWrenchCommand("reflector_other", (0.0, 0.0, -1e-4), (0.0, 0.0, 0.0)),)
        if getattr(self, "_last_gate_cmd", None) == self.released:
            return ()
        self._last_gate_cmd = self.released
        if self.released:
            return (
                JointPositionCommand("gate0", 0.12),
                BodyWrenchCommand(self.config.ball_id, (0.0, 0.0, -1e-4), (0.0, 0.0, 0.0)),
            )
        return (JointPositionCommand("gate0", 0),)

    def state_fields(self):
        audit = getattr(self, "clutter_audit", None)
        key = (id(self.process), id(audit))
        cached = getattr(self, "_cached_state_fields", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        from rbench.task.base import _copy_state_fields

        fields = {"process": dict(self.process), "interaction_clutter": audit}
        self._cached_state_fields = (key, fields)
        self._cached_world_extra = (fields, _copy_state_fields(fields))
        return fields

    @staticmethod
    def _touching_board(board):
        force = board.get("contact_force_n") or {}
        return board.get("grasped", False) or force.get("robot_n", 0) >= 0.05

    @staticmethod
    def _board_repositioned(board, launch_pose):
        position, rotation = launch_pose
        # For two rotation matrices their elementwise dot product is 1 + 2 cos(angle).
        # Allow 1 cm of translation and the same angular slack as the upright check.
        cos_angle = (np.vdot(rotation, board["rotation"]) - 1) / 2
        return dist(position, board["position"]) > 0.01 or cos_angle < 0.98

    def board_released(self, state, name=None):
        board = state["entities"][name or self.selected_board or "reflector"]
        floor = state["entities"]["table_support"]["floor_z"]
        return (
            not self._touching_board(board)
            and board.get("support_contact_n", {}).get("table_support", 0) > 0.05
            and abs(board["position"][2] - floor) < 0.006
            and board["rotation"][2][2] > 0.98
            and speed(board) < 0.02
        )

    def expert_condition(self, name, state, context, condition):
        if name == "board_released":
            return self.board_released(state)
        if name == "shot_finished":
            return state["sim_time_s"] > self.config.release_start_s + 12
        return super().expert_condition(name, state, context, condition)

    def expert_target(self, name, state, context, step):
        if name == "rebound_site":
            if self.config.get("clutter"):
                return dict(
                    position=self.rebound_position,
                    floor_z=self.rebound_position[2],
                    velocity=[0, 0, 0],
                )
            entities = state["entities"]
            floor = entities["table_support"]["floor_z"]
            return dict(
                position=[
                    entities["ramp"]["position"][0],
                    entities["collector"]["position"][1],
                    floor,
                ],
                floor_z=floor,
                velocity=[0, 0, 0],
            )
        return super().expert_target(name, state, context, step)

    def choose_board(self, state):
        specs = {e.entity_id: e for e in self.definitions}
        ramp, collector = state["entities"]["ramp"], state["entities"]["collector"]
        objects = [
            replace(
                e,
                position=tuple(state["entities"][e.entity_id]["position"]),
                parameters={
                    **e.parameters,
                    "initial_orientation_wxyz": state["entities"][e.entity_id]["orientation_wxyz"],
                },
            )
            for e in self.definitions
            if e.entity_id in self.clutter_entries or e.entity_id in self.board_ids
        ]
        choices = []
        for board in self.board_ids:
            obstacles = [e for e in objects if e.entity_id != board]
            for offset in [0, -0.012, 0.012, -0.025, 0.025]:
                position = [ramp["position"][0], collector["position"][1] + offset, 0.8]
                incoming = np.asarray(position[:2]) - ramp["position"][:2]
                incoming /= np.linalg.norm(incoming)
                outgoing = np.asarray(collector["position"][:2]) - position[:2]
                outgoing /= np.linalg.norm(outgoing)
                normal = incoming - outgoing
                yaw = (
                    atan2(normal[1], normal[0])
                    + specs[board].parameters.get("rebound_yaw_bias_rad", 0)
                    + 0.10471975511965977  # Expert placement calibration: six degrees.
                ) % pi
                candidate = replace(
                    specs[board],
                    position=tuple(position),
                    parameters={
                        **specs[board].parameters,
                        "initial_orientation_wxyz": [cos(yaw / 2), 0, 0, sin(yaw / 2)],
                    },
                )
                box = footprint(candidate)
                if any(overlap(box, footprint(e), 0.007) for e in obstacles):
                    continue
                clearance = min(
                    (
                        dist(box[0], footprint(e)[0]) - max(footprint(e)[1]) - max(box[1])
                        for e in obstacles
                    ),
                    default=1,
                )
                score = (
                    clearance
                    + 0.5 * specs[board].parameters["half_size"][1]
                    - 0.03 * dist(state["entities"][board]["position"][:2], position[:2])
                )
                choices.append(
                    (
                        (specs[board].parameters["half_size"][1], -abs(offset), score),
                        board,
                        position,
                        yaw,
                    )
                )
        if not choices:
            raise ValueError("no collision-clear rebound placement for either candidate board")
        _, self.selected_board, self.rebound_position, self.rebound_yaw = max(
            choices, key=lambda c: c[0]
        )

    def expert_step(self, step, state):
        step = super().expert_step(step, state)
        if self.config.get("clutter") and step.get("object_id") == "reflector":
            if self.selected_board is None:
                self.choose_board(state)
            step = deepcopy(step)
            step["object_id"] = self.selected_board
            if step.get("skill") == "place":
                step["settings"]["placement_yaw_rad"] = self.rebound_yaw
                step["settings"].update(
                    require_precise_placement=True,
                    placement_tolerance_m=0.002,
                    placement_orientation_tolerance_rad=0.017453292519943295,
                )
        return step

    def ball_collected(self, state):
        ball = state["entities"][self.config.ball_id]
        basket = state["entities"]["collector"]
        return (
            all(
                abs(ball["position"][i] - basket["position"][i]) + ball["half_size"][i]
                <= self.collector_interior[i]
                for i in (0, 1)
            )
            and abs(ball["position"][2] - basket["floor_z"] - ball["half_size"][2]) < 0.008
            and ball.get("support_contact_n", {}).get("collector", 0) > 0.005
            and speed(ball) < 0.025
        )

    def collected_after_rebound(self, state):
        return self.released == 1 and bool(self.bounced) and self.ball_collected(state)

    def rebound_result(self, state, hit, cleared):
        if self.handled or state["entities"][self.config.ball_id].get("grasped", False):
            return TaskResult(TaskStatus.FAILURE, "direct_ball_handling")
        if not hit and state["sim_time_s"] > self.config.release_start_s + 12:
            return TaskResult(TaskStatus.FAILURE, "single_shot_missed")
        return self.held_success(
            state,
            hit and any(self.board_released(state, name) for name in self.bounced) and cleared,
            "rebounded_ball_collected",
            {"shots": self.released, "bounced": len(self.bounced)},
        )

    def video_labels(self, state):
        remaining = max(0, self.config.release_start_s - state["sim_time_s"])
        return (
            f"Place the board and bounce the ball into the basket | t={state['sim_time_s']:.1f}s",
            f"Release in: {remaining:.1f}s | Released: {self.released}/1 | Board contact: {bool(self.bounced)}",
        )


class BallReflectTask(CumulativeSubtaskScore, ReboundTask):
    subtask_weights = {"cleared": 30, "bounce": 40, "collected": 20, "native": 10}

    def build_scene(self, builder):
        for entity in self.definitions:
            if entity.entity_id == self.config.ball_id:
                entity = replace(
                    entity,
                    parameters={
                        **entity.parameters,
                        "rigid_properties": {
                            **entity.parameters.get("rigid_properties", {}),
                            "linear_damping": 0.2,
                            "angular_damping": 0.05,
                        },
                        "robot_contact": True,
                        "collider_contacts": True,
                        "indirect_robot_contact": True,
                    },
                )
            builder.add(entity)

    def ball_collected(self, state):
        ball_id = self.config.ball_id
        ball = state["entities"][ball_id]
        basket = state["entities"]["collector"]
        if not speed(ball) < 0.025:
            return False

        local = np.asarray(basket["rotation"]).T @ (
            np.asarray(ball["position"]) - basket["position"]
        )
        # Inner face of the entry lip and the three wire walls of the wire/v2 basket, in metres.
        if not (-0.101 <= local[0] <= 0.0978587 and -0.0978 <= local[1] <= 0.0978):
            return False

        return basket_supports_ball(state, ball_id, local, max(ball["half_size"]))

    def reset_state(self):
        super().reset_state()
        self.reset_scores()

    def track_ball_handling(self, state):
        name = self.config.ball_id
        ball = state["entities"][name]
        force = ball.get("contact_force_n") or {}
        self.handled |= (
            ball.get("grasped", False)
            or force.get("robot_n", 0) > 0
            or any(
                state.get(key, {}).get(name, {}).get("physics_steps", 0) > 0
                for key in ("robot_contact_history", "robot_indirect_contact_history")
            )
        )

        if self.handled:
            self._achieved_subtasks.clear()

    def update(self, state, dt):
        self.track_ball_handling(state)
        return super().update(state, dt)

    def check_subtasks(self, state):
        self.track_ball_handling(state)
        self._score_metrics = {"shots": self.released, "bounced": len(self.bounced)}
        if self.handled:
            return dict.fromkeys(self.subtask_weights, False), "direct_ball_handling"
        cleared = all(self.clutter_cleared(state, n) for n in self.clearing_ids)
        collected = self.ball_collected(state)
        # Release, clearing and rebound are not prerequisites for terminal collection.
        result = self.held_success(state, collected, "ball_collected")
        if not collected and state["sim_time_s"] > self.config.release_start_s + 12:
            result = TaskResult(TaskStatus.FAILURE, "single_shot_missed")
        return {
            "cleared": bool(self.clearing_ids)
            and (self.cleared_at_release if self.released else cleared),
            "bounce": bool(self.bounced),
            "collected": collected,
            "native": result.status == TaskStatus.SUCCESS,
        }, result.reason if result.status == TaskStatus.FAILURE else ""

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["native"]:
            return TaskStatus.SUCCESS, "ball_collected"
        return TaskStatus.RUNNING, ""
