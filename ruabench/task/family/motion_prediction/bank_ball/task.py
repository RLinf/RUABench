from copy import deepcopy
from dataclasses import replace
from math import cos, dist, isfinite, pi, sin

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.language import instruction_template
from ruabench.env.scene.physics.contacts import is_contact_grasped
from ruabench.env.scene.scene_types import BodyWrenchCommand, JointPositionCommand
from ruabench.task.base import ContinuousTask as ContinuousTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.clutter import InteractionClutter as InteractionClutter
from ruabench.task.shared.clutter import distributed_position as distributed_position
from ruabench.task.shared.clutter import footprint
from ruabench.task.shared.clutter import overlap as overlap
from ruabench.task.shared.predicates import speed as speed
from ruabench.task.shared.scoring import CumulativeSubtaskScore
from ruabench.task.shared.scoring.score_window import ScoreWindow
from ruabench.task.shared.wire_basket import basket_supports_ball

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
        self._substep_wake_schedule = {}
        self._substep_wake_idx = 0
        self._window_end_time_s = None
        self._process_key = (0, 0, None)
        self.process = {"released": 0, "bounced": 0, "selected_board": None}

    _ball_handling_threshold = 0.05

    def update(self, state, dt):
        self.update_clutter(state)
        ball = state["entities"][self.config.ball_id]
        ball_robot_forces = ball.get("contact_force_peak_n") or ball.get("contact_force_n") or {}
        self.handled |= ball_robot_forces.get("robot_n", 0) > 0.05
        board_forces = ball.get("support_contact_n") or {}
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
            # Substep events already record impacts after launch. An unsorted
            # peak could instead belong to a board touched before launch.
            inst_force = board_forces.get(name, 0)
            if inst_force > self.impact_force_n and name not in self.contacts_at_release:
                self.bounced.add(name)
                self.selected_board = name
            if inst_force <= self.impact_force_n:
                self.contacts_at_release.discard(name)
        proc_key = (self.released, len(self.bounced), self.selected_board)
        if proc_key != getattr(self, "_process_key", None):
            self._process_key = proc_key
            self.process = {
                "released": self.released,
                "bounced": proc_key[1],
                "selected_board": self.selected_board,
            }
        substeps = getattr(self, "_ruabench_decimated_substeps", 1)
        step_dt = dt / substeps if substeps > 1 else dt
        self._window_end_time_s = state["sim_time_s"] + dt if dt > 0 else None
        self._substep_wake_schedule = {}
        self._substep_wake_idx = 0
        if (
            not self.released
            and self.selected_board == "reflector_other"
            and state["sim_time_s"] + (dt - step_dt)
            >= self.config.release_start_s - 2 * step_dt - 1e-9
        ):
            wake = BodyWrenchCommand("reflector_other", (0.0, 0.0, -1e-4), (0.0, 0.0, 0.0))
            if substeps > 1:
                t0 = state["sim_time_s"]
                for sub in range(substeps):
                    t_sub = t0 + sub * step_dt
                    if (
                        t_sub >= self.config.release_start_s - 2 * step_dt - 1e-9
                        and t_sub < self.config.release_start_s - 1e-9
                    ):
                        self._substep_wake_schedule[sub] = (wake,)
                if getattr(self, "_last_gate_cmd", None) == self.released:
                    return ()
                self._last_gate_cmd = self.released
                return (JointPositionCommand("gate0", 0),)
            return (wake,)
        if getattr(self, "_last_gate_cmd", None) == self.released:
            return ()
        self._last_gate_cmd = self.released
        if self.released:
            wake = BodyWrenchCommand(self.config.ball_id, (0.0, 0.0, -1e-4), (0.0, 0.0, 0.0))
            if substeps > 1:
                self._substep_wake_schedule[0] = (wake,)
                return (JointPositionCommand("gate0", 0.12),)
            return (
                JointPositionCommand("gate0", 0.12),
                wake,
            )
        return (JointPositionCommand("gate0", 0),)

    def step_substep_forces(self, scene, dt):
        """Apply single-physics-step wake-up wrenches on their exact 200Hz substeps."""
        idx = getattr(self, "_substep_wake_idx", 0)
        self._substep_wake_idx = idx + 1
        for cmd in getattr(self, "_substep_wake_schedule", {}).get(idx, ()):
            obj = scene.get(cmd.entity_id)
            body = getattr(obj, "body", None)
            if getattr(body, "_ruabench_refresh_batched_wrench_pose", False):
                body.update(dt)
            obj.apply_wrench(cmd.force_n, cmd.torque_nm)

    def _is_window_end(self, sim_time_s):
        end = getattr(self, "_window_end_time_s", None)
        return end is not None and sim_time_s >= end - 1e-9

    @staticmethod
    def read_substep_support(obj, support_name):
        if hasattr(obj, "read_substep_contacts"):
            _, support_vecs = obj.read_substep_contacts(None)
            vec = (support_vecs or {}).get(support_name)
            if vec is not None:
                norm = (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]) ** 0.5
                return norm, vec
        if hasattr(obj, "read_substep_support_contact_force_w"):
            vec = obj.read_substep_support_contact_force_w(support_name)
            if vec is not None and len(vec) == 3:
                norm = (
                    obj.read_substep_support_contact(support_name)
                    if hasattr(obj, "read_substep_support_contact")
                    else (vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2]) ** 0.5
                )
                return norm, vec
        norm = (
            obj.read_substep_support_contact(support_name)
            if hasattr(obj, "read_substep_support_contact")
            else None
        )
        st = obj.get_state() if hasattr(obj, "get_state") else {}
        vec = (st.get("support_contact_force_w") or {}).get(support_name)
        if norm is None:
            norm = (st.get("support_contact_n") or {}).get(support_name, 0.0)
        if vec is None and norm and norm > 0:
            vec = (0.0, 0.0, float(norm))
        return norm, vec or ()

    def _observe_substep_ball_handling(self, scene):
        ball_obj = scene.get(self.config.ball_id)
        if hasattr(ball_obj, "read_substep_contact_force"):
            ball_force = ball_obj.read_substep_contact_force()
            if ball_force is not None:
                bgrasped = is_contact_grasped(ball_force)
                if bgrasped or ball_force.get("robot_n", 0) > self._ball_handling_threshold:
                    self.handled = True
                    if hasattr(self, "_achieved_subtasks"):
                        self._achieved_subtasks.clear()

    def _observe_substep_rebound_boards(self, scene, dt, sim_time_s):
        if not self.released or not self.eligible_boards:
            return
        ball_obj = scene.get(self.config.ball_id)
        ox, oy, oz = getattr(getattr(scene, "loader", None), "offset", (0.0, 0.0, 0.0))
        for name in self.board_ids:
            if name not in self.eligible_boards:
                continue
            board_obj = scene.get(name)
            bpos, _, brot, blin, _ = board_obj.read_substep_kinematics(dt)
            if brot is None and hasattr(board_obj, "get_state"):
                brot = board_obj.get_state().get("rotation")
            local_pos = (bpos[0] - ox, bpos[1] - oy, bpos[2] - oz)
            bforce = (
                board_obj.read_substep_contact_force()
                if hasattr(board_obj, "read_substep_contact_force")
                else None
            ) or {}
            bgrasped = is_contact_grasped(bforce)
            if bgrasped:
                self.selected_board = name
            touching = bgrasped or bforce.get("robot_n", 0) >= 0.05
            launch_pose = self.eligible_boards[name]
            if launch_pose is not None and name not in self.bounced:
                if touching:
                    self.touched_after_launch.add(name)
                if name in self.touched_after_launch:
                    if brot is not None and self._board_repositioned(
                        {"position": local_pos, "rotation": brot}, launch_pose
                    ):
                        del self.eligible_boards[name]
                        continue
                    bspeed = (blin[0] * blin[0] + blin[1] * blin[1] + blin[2] * blin[2]) ** 0.5
                    if not touching and bspeed < 0.02:
                        self.touched_after_launch.discard(name)
                if bgrasped:
                    continue
            impact_n = (
                ball_obj.read_substep_support_contact(name)
                if hasattr(ball_obj, "read_substep_support_contact")
                else 0.0
            )
            if impact_n > self.impact_force_n and name not in self.contacts_at_release:
                self.bounced.add(name)
                self.selected_board = name
            if impact_n <= self.impact_force_n:
                self.contacts_at_release.discard(name)
        proc_key = (self.released, len(self.bounced), self.selected_board)
        if proc_key != getattr(self, "_process_key", None):
            self._process_key = proc_key
            self.process = {
                "released": self.released,
                "bounced": proc_key[1],
                "selected_board": self.selected_board,
            }

    def step_substep_events(self, scene, dt, sim_time_s):
        """Evaluate same-substep board eligibility, holding, and impact at 200Hz."""
        self._observe_substep_ball_handling(scene)
        if not self._is_window_end(sim_time_s):
            self._observe_substep_rebound_boards(scene, dt, sim_time_s)

    def state_fields(self):
        audit = getattr(self, "clutter_audit", None)
        key = (id(self.process), id(audit))
        cached = getattr(self, "_cached_state_fields", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        from ruabench.task.base import copy_state_fields as _copy_state_fields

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
            and (board.get("support_contact_n") or {}).get("table_support", 0) > 0.05
            and abs(board["position"][2] - floor) < 0.006
            and board["rotation"][2][2] > 0.98
            and speed(board) < 0.02
        )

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
            and (ball.get("support_contact_n") or {}).get("collector", 0) > 0.005
            and speed(ball) < 0.025
        )

    def collected_after_rebound(self, state):
        return self.released == 1 and bool(self.bounced) and self.ball_collected(state)

    def rebound_result(self, state, hit, cleared):
        ball = state["entities"][self.config.ball_id]
        if self.handled or ball.get("grasped", False):
            return TaskResult(TaskStatus.FAILURE, "direct_ball_handling")
        if not hit and state["sim_time_s"] > self.config.release_start_s + 12:
            return TaskResult(TaskStatus.FAILURE, "single_shot_missed")
        return self.held_success(
            state,
            hit and any(self.board_released(state, name) for name in self.bounced) and cleared,
            "rebounded_ball_collected",
            {"shots": self.released, "bounced": len(self.bounced)},
        )

    @staticmethod
    def vectorize_board_speeds(frames, board_slot, vel_slot):
        """Compute Euclidean board linear speeds across captured window frames in one batch."""
        vel_keys = []
        vel_rows = []
        for idx, frame in enumerate(frames):
            snaps = frame[board_slot]
            if snaps:
                for row in snaps:
                    vel_keys.append((idx, row[0]))
                    vel_rows.append(row[vel_slot])
        if not vel_rows:
            return {}
        arr = np.asarray(vel_rows, dtype=np.float64)
        norms = np.sqrt((arr * arr).sum(axis=1)).tolist()
        return dict(zip(vel_keys, norms, strict=True))

    def capture_bounce_boards(self, scene, dt, ball_obj, cache):
        """Capture immutable board kinematics, contacts, and ball-board impact for one substep."""
        if cache["oz"] is None:
            off = getattr(getattr(scene, "loader", None), "offset", (0.0, 0.0, 0.0))
            oz = float(off[2])
            cache["oz"] = oz
            t_obj = scene.get("table_support")
            t_spec = getattr(t_obj, "spec", None)
            if t_spec is not None and hasattr(t_spec, "position"):
                cache["floor_z"] = (
                    t_spec.position[2]
                    - oz
                    + (getattr(t_spec, "parameters", None) or {}).get("support_height_m", 0.0)
                )
            else:
                cache["floor_z"] = t_obj.get_state()["floor_z"] - oz
        rows = []
        for name in self.board_ids:
            impact_n = (
                float(ball_obj.read_substep_support_contact(name))
                if hasattr(ball_obj, "read_substep_support_contact")
                else 0.0
            )
            b_obj = scene.get(name)
            bpos, _, brot, blin, _ = b_obj.read_substep_kinematics(dt)
            if brot is None and hasattr(b_obj, "get_state"):
                brot = b_obj.get_state().get("rotation")
            brot_t = (
                tuple(tuple(float(v) for v in row) for row in brot) if brot is not None else None
            )
            bforce = (
                b_obj.read_substep_contact_force()
                if hasattr(b_obj, "read_substep_contact_force")
                else None
            ) or {}
            bsup = (
                float(b_obj.read_substep_support_contact("table_support"))
                if hasattr(b_obj, "read_substep_support_contact")
                else 0.0
            )
            rows.append(
                (
                    name,
                    impact_n,
                    (float(bpos[0]), float(bpos[1]), float(bpos[2])),
                    brot_t,
                    (float(blin[0]), float(blin[1]), float(blin[2])),
                    bforce.get("robot_n", float("nan")),
                    is_contact_grasped(bforce),
                    bsup,
                )
            )
        return tuple(rows)

    def capture_collector_ball_frame(self, scene, dt, ball_obj, ball_force, cache):
        """Capture immutable ball/collector snapshot when ball is released and slow."""
        if ball_force is None or not hasattr(ball_obj, "read_substep_kinematics"):
            return None
        bgrasped = is_contact_grasped(ball_force)
        rn = ball_force.get("robot_n", float("nan"))
        if bgrasped or not (isfinite(rn) and 0 <= rn < 0.05):
            return None
        bp, _, brot, bv, _ = ball_obj.read_substep_kinematics(dt)
        if bv[0] * bv[0] + bv[1] * bv[1] + bv[2] * bv[2] >= 0.025 * 0.025:
            return None
        if brot is None and hasattr(ball_obj, "get_state"):
            brot = ball_obj.get_state().get("rotation")
        if brot is None:
            brot = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        try:
            collector = scene.get("collector")
        except KeyError:
            return None
        if collector is None:
            return None
        sup_n, sup_w = self.read_substep_support(ball_obj, "collector")
        if cache["ball_half"] is None:
            bh = getattr(ball_obj, "_cached_half_size", None)
            if bh is None:
                bh = (
                    ball_obj.spec.parameters["half_size"]
                    if hasattr(ball_obj, "spec")
                    else ball_obj.get_state()["half_size"]
                )
            cache["ball_half"] = tuple(float(v) for v in bh)
        pt = getattr(scene, "contact_pairs", None)
        pairs_list = (
            tuple(p for p in pt.get_pairs() if "/Objects/ball/" in p[0] or "/Objects/ball/" in p[1])
            if pt is not None and hasattr(pt, "get_pairs")
            else ()
        )
        return {
            "entities": {
                "ball": {
                    "position": (float(bp[0]), float(bp[1]), float(bp[2])),
                    "velocity": (float(bv[0]), float(bv[1]), float(bv[2])),
                    "rotation": tuple(tuple(float(v) for v in row) for row in brot),
                    "half_size": cache["ball_half"],
                    "grasped": bgrasped,
                    "contact_force_n": ball_force,
                    "support_contact_n": {"collector": float(sup_n)},
                    "support_contact_force_w": {"collector": tuple(float(v) for v in sup_w)},
                },
                "collector": collector.get_state(),
            },
            "contact_pairs": pairs_list,
        }


class BallReflectTask(CumulativeSubtaskScore, ReboundTask):
    instruction = instruction_template("BALL-REFLECT-01")
    subtask_weights = {"cleared": 30, "bounce": 40, "collected": 20, "native": 10}
    _ball_handling_threshold = 0.0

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
        self._terminal_outcome = None
        self._substep_eval_time = None

    def _observe_substep_ball_handling(self, scene):
        super()._observe_substep_ball_handling(scene)
        if self.handled:
            return
        pairs = getattr(scene, "contact_pairs", None)
        if pairs is None:
            return
        ball_id = self.config.ball_id
        for getter in ("get_robot_contacts", "get_robot_indirect_contacts"):
            fn = getattr(pairs, getter, None)
            if fn is not None and (fn() or {}).get(ball_id, {}).get("physics_steps", 0) > 0:
                self.handled = True
                self._achieved_subtasks.clear()
                return

    def _observe_substep_clearing(self, scene, dt, sim_time_s):
        # Historical clearing credit is independent of the actual gate-time
        # prerequisite. Never unlock a board using an earlier clearing event.
        if (
            self.released
            or self.handled
            or not self.clearing_ids
            or "cleared" in self._achieved_subtasks
            or sim_time_s >= self.config.release_start_s
        ):
            return
        offset = getattr(getattr(scene, "loader", None), "offset", (0.0, 0.0, 0.0))
        pairs = getattr(scene, "contact_pairs", None)
        state = {"entities": {}}
        for name in self.clearing_ids:
            obj = scene.get(name)
            force = obj.read_substep_contact_force()
            if force is None or is_contact_grasped(force) or force.get("robot_n", 0) >= 0.05:
                return
            pos, _, _, vel, _ = obj.read_substep_kinematics(dt)
            support = obj.read_substep_support_contact("table_support")
            state["entities"][name] = {
                "position": tuple(p - d for p, d in zip(pos, offset)),
                "velocity": vel,
                "contact_force_n": force,
                "support_contact_n": {"table_support": support},
            }
            if support <= 0.02 and pairs is not None:
                state["contact_pairs"] = pairs.get_pairs()
            if not self.clutter_cleared(state, name):
                return
        self.record_achieved_subtasks({"cleared": True})

    def _substep_ball_collected(self, scene, dt):
        ball_id = self.config.ball_id
        ball_obj = scene.get(ball_id)
        if not hasattr(ball_obj, "read_substep_kinematics"):
            return False
        bpos, _, _, bvel, _ = ball_obj.read_substep_kinematics(dt)
        if bvel[0] * bvel[0] + bvel[1] * bvel[1] + bvel[2] * bvel[2] >= 0.025 * 0.025:
            return False
        try:
            collector = scene.get("collector")
        except KeyError:
            return False
        if collector is None:
            return False
        basket = collector.get_state()
        local = np.asarray(basket["rotation"]).T @ (np.asarray(bpos) - basket["position"])
        if not (-0.101 <= local[0] <= 0.0978587 and -0.0978 <= local[1] <= 0.0978):
            return False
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
                ball_id: {
                    "position": bpos,
                    "velocity": bvel,
                    "half_size": half_size,
                    "support_contact_n": {"collector": support_n},
                    "support_contact_force_w": {"collector": support_w},
                },
                "collector": basket,
            },
            "contact_pairs": pairs,
        }
        return self.ball_collected(sub_state)

    def _latch_substep_terminal(self, status, reason, checks):
        self._score_metrics = {"shots": self.released, "bounced": len(self.bounced)}
        score, metrics = self.calculate_score(checks, status)
        self._terminal_outcome = TaskResult(status, reason, metrics=metrics, score=score)

    def step_substep_events(self, scene, dt, sim_time_s):
        if getattr(self, "_terminal_outcome", None) is not None:
            return
        self._observe_substep_ball_handling(scene)
        if self.handled:
            self._achieved_subtasks.clear()
            self._latch_substep_terminal(
                TaskStatus.FAILURE,
                "direct_ball_handling",
                dict.fromkeys(self.subtask_weights, False),
            )
            return
        self._observe_substep_clearing(scene, dt, sim_time_s)
        if self.bounced:
            self.record_achieved_subtasks({"bounce": True})
        collected = self._substep_ball_collected(scene, dt)
        if collected:
            self.record_achieved_subtasks({"collected": True})
            if not hasattr(self, "since"):
                self.since = None
            result = self.held_success({"sim_time_s": sim_time_s}, True, "ball_collected")
        else:
            self.since = None
            result = TaskResult(TaskStatus.RUNNING)
            if sim_time_s > self.config.release_start_s + 12:
                result = TaskResult(TaskStatus.FAILURE, "single_shot_missed")
        self._substep_eval_time = sim_time_s
        if result.status != TaskStatus.RUNNING:
            cleared_now = bool(self.clearing_ids) and (
                self.cleared_at_release if self.released else "cleared" in self._achieved_subtasks
            )
            checks = {
                "cleared": cleared_now,
                "bounce": bool(self.bounced),
                "collected": collected,
                "native": result.status == TaskStatus.SUCCESS,
            }
            self._latch_substep_terminal(result.status, result.reason, checks)
            return
        if not self._is_window_end(sim_time_s):
            self._observe_substep_rebound_boards(scene, dt, sim_time_s)

    def track_ball_handling(self, state):
        name = self.config.ball_id
        ball = state["entities"][name]
        force = ball.get("contact_force_peak_n") or ball.get("contact_force_n") or {}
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

    def evaluate(self, state):
        if getattr(self, "_terminal_outcome", None) is not None:
            return self._terminal_outcome
        result = super().evaluate(state)
        if result.status != TaskStatus.RUNNING:
            self._terminal_outcome = result
        return result

    def begin_score_window(self, length):
        if getattr(self, "_terminal_outcome", None) is not None:
            return None
        ball_id = self.config.ball_id
        ball_path = f"/Objects/{ball_id}/"
        release_start_s = float(self.config.release_start_s)
        released = bool(self.released)
        can_clear = (
            not released
            and not self.handled
            and bool(self.clearing_ids)
            and "cleared" not in self._achieved_subtasks
        )
        has_eligible_boards = released and bool(self.eligible_boards)
        cache = {
            "offset": None,
            "collector_checked": False,
            "has_collector": False,
            "collector_static": False,
            "collector_state": None,
            "ball_half": None,
        }

        def observe(scene, dt, now):
            ball_obj = scene.get(ball_id)
            handled_now = False
            if not self.handled:
                if hasattr(ball_obj, "read_substep_contact_force"):
                    ball_force = ball_obj.read_substep_contact_force()
                    if ball_force is not None and (
                        is_contact_grasped(ball_force)
                        or ball_force.get("robot_n", 0) > self._ball_handling_threshold
                    ):
                        handled_now = True
                if not handled_now:
                    pairs = getattr(scene, "contact_pairs", None)
                    if pairs is not None:
                        for getter in ("get_robot_contacts", "get_robot_indirect_contacts"):
                            fn = getattr(pairs, getter, None)
                            if (
                                fn is not None
                                and (fn() or {}).get(ball_id, {}).get("physics_steps", 0) > 0
                            ):
                                handled_now = True
                                break
            clearing_snap = None
            if can_clear and now < release_start_s:
                if cache["offset"] is None:
                    off = getattr(getattr(scene, "loader", None), "offset", (0.0, 0.0, 0.0))
                    cache["offset"] = (float(off[0]), float(off[1]), float(off[2]))
                ox, oy, oz = cache["offset"]
                pairs = getattr(scene, "contact_pairs", None)
                c_entities = {}
                c_pairs = None
                ok = True
                for name in self.clearing_ids:
                    obj = scene.get(name)
                    force = (
                        obj.read_substep_contact_force()
                        if hasattr(obj, "read_substep_contact_force")
                        else None
                    )
                    if (
                        force is None
                        or is_contact_grasped(force)
                        or force.get("robot_n", 0) >= 0.05
                    ):
                        ok = False
                        break
                    pos, _, _, vel, _ = obj.read_substep_kinematics(dt)
                    support = (
                        float(obj.read_substep_support_contact("table_support"))
                        if hasattr(obj, "read_substep_support_contact")
                        else 0.0
                    )
                    c_entities[name] = {
                        "position": (float(pos[0]) - ox, float(pos[1]) - oy, float(pos[2]) - oz),
                        "velocity": (float(vel[0]), float(vel[1]), float(vel[2])),
                        "contact_force_n": dict(force),
                        "support_contact_n": {"table_support": support},
                    }
                    if (
                        support <= 0.02
                        and pairs is not None
                        and hasattr(pairs, "get_pairs")
                        and c_pairs is None
                    ):
                        c_pairs = tuple(pairs.get_pairs())
                if ok:
                    clearing_snap = {"entities": c_entities}
                    if c_pairs is not None:
                        clearing_snap["contact_pairs"] = c_pairs
            collect_snap = None
            if hasattr(ball_obj, "read_substep_kinematics"):
                bp, _, _, bv, _ = ball_obj.read_substep_kinematics(dt)
                bpos = (float(bp[0]), float(bp[1]), float(bp[2]))
                bvel = (float(bv[0]), float(bv[1]), float(bv[2]))
                if bvel[0] * bvel[0] + bvel[1] * bvel[1] + bvel[2] * bvel[2] < 0.025 * 0.025:
                    if not cache["collector_checked"]:
                        cache["collector_checked"] = True
                        try:
                            col = scene.get("collector")
                        except KeyError:
                            col = None
                        if col is not None:
                            cache["has_collector"] = True
                            cache["collector_static"] = getattr(col, "body", None) is None
                            if cache["collector_static"]:
                                cache["collector_state"] = col.get_state()
                    if cache["has_collector"]:
                        basket = (
                            cache["collector_state"]
                            if cache["collector_static"]
                            else scene.get("collector").get_state()
                        )
                        rot = basket["rotation"]
                        b_p = basket["position"]
                        dx = bpos[0] - b_p[0]
                        dy = bpos[1] - b_p[1]
                        dz = bpos[2] - b_p[2]
                        lx = rot[0][0] * dx + rot[1][0] * dy + rot[2][0] * dz
                        ly = rot[0][1] * dx + rot[1][1] * dy + rot[2][1] * dz
                        if -0.101 <= lx <= 0.0978587 and -0.0978 <= ly <= 0.0978:
                            support_n, support_w = self.read_substep_support(ball_obj, "collector")
                            if cache["ball_half"] is None:
                                bh = getattr(ball_obj, "_cached_half_size", None)
                                if bh is None:
                                    bh = (
                                        ball_obj.spec.parameters["half_size"]
                                        if hasattr(ball_obj, "spec")
                                        else ball_obj.get_state()["half_size"]
                                    )
                                cache["ball_half"] = tuple(float(v) for v in bh)
                            pairs_tracker = getattr(scene, "contact_pairs", None)
                            pairs_list = (
                                tuple(
                                    pair
                                    for pair in pairs_tracker.get_pairs()
                                    if ball_path in pair[0] or ball_path in pair[1]
                                )
                                if pairs_tracker is not None and hasattr(pairs_tracker, "get_pairs")
                                else ()
                            )
                            collect_snap = {
                                "entities": {
                                    ball_id: {
                                        "position": bpos,
                                        "velocity": bvel,
                                        "half_size": cache["ball_half"],
                                        "support_contact_n": {"collector": float(support_n)},
                                        "support_contact_force_w": {
                                            "collector": tuple(float(v) for v in support_w)
                                        },
                                    },
                                    "collector": basket,
                                },
                                "contact_pairs": pairs_list,
                            }
            board_snaps = None
            if has_eligible_boards and not self._is_window_end(now):
                if cache["offset"] is None:
                    off = getattr(getattr(scene, "loader", None), "offset", (0.0, 0.0, 0.0))
                    cache["offset"] = (float(off[0]), float(off[1]), float(off[2]))
                ox, oy, oz = cache["offset"]
                rows = []
                for name in self.board_ids:
                    if name not in self.eligible_boards:
                        continue
                    board_obj = scene.get(name)
                    bp, _, brot, blin, _ = board_obj.read_substep_kinematics(dt)
                    if brot is None and hasattr(board_obj, "get_state"):
                        brot = board_obj.get_state().get("rotation")
                    brot_t = (
                        tuple(tuple(float(v) for v in row) for row in brot)
                        if brot is not None
                        else None
                    )
                    local_pos = (float(bp[0]) - ox, float(bp[1]) - oy, float(bp[2]) - oz)
                    bvel_t = (float(blin[0]), float(blin[1]), float(blin[2]))
                    bforce = (
                        board_obj.read_substep_contact_force()
                        if hasattr(board_obj, "read_substep_contact_force")
                        else None
                    ) or {}
                    bgrasped = is_contact_grasped(bforce)
                    touching = bgrasped or bforce.get("robot_n", 0) >= 0.05
                    impact_n = (
                        float(ball_obj.read_substep_support_contact(name))
                        if hasattr(ball_obj, "read_substep_support_contact")
                        else 0.0
                    )
                    rows.append((name, local_pos, brot_t, bvel_t, bgrasped, touching, impact_n))
                board_snaps = tuple(rows)
            return (now, handled_now, clearing_snap, collect_snap, board_snaps)

        return ScoreWindow(self, length, observe, self._reflect_window)

    def _reflect_window(self, frames, dt):
        if getattr(self, "_terminal_outcome", None) is not None:
            return
        board_speeds = self.vectorize_board_speeds(frames, 4, 3)
        for idx, (sim_time_s, handled_now, clearing_snap, collect_snap, board_snaps) in enumerate(
            frames
        ):
            if getattr(self, "_terminal_outcome", None) is not None:
                break
            if handled_now or self.handled:
                self.handled = True
                self._achieved_subtasks.clear()
                self._latch_substep_terminal(
                    TaskStatus.FAILURE,
                    "direct_ball_handling",
                    dict.fromkeys(self.subtask_weights, False),
                )
                break
            if (
                clearing_snap is not None
                and not self.released
                and not self.handled
                and self.clearing_ids
                and "cleared" not in self._achieved_subtasks
                and sim_time_s < self.config.release_start_s
                and all(self.clutter_cleared(clearing_snap, name) for name in self.clearing_ids)
            ):
                self.record_achieved_subtasks({"cleared": True})
            if self.bounced:
                self.record_achieved_subtasks({"bounce": True})
            collected = collect_snap is not None and self.ball_collected(collect_snap)
            if collected:
                self.record_achieved_subtasks({"collected": True})
                if not hasattr(self, "since"):
                    self.since = None
                result = self.held_success({"sim_time_s": sim_time_s}, True, "ball_collected")
            else:
                self.since = None
                result = TaskResult(TaskStatus.RUNNING)
                if sim_time_s > self.config.release_start_s + 12:
                    result = TaskResult(TaskStatus.FAILURE, "single_shot_missed")
            self._substep_eval_time = sim_time_s
            if result.status != TaskStatus.RUNNING:
                cleared_now = bool(self.clearing_ids) and (
                    self.cleared_at_release
                    if self.released
                    else "cleared" in self._achieved_subtasks
                )
                checks = {
                    "cleared": cleared_now,
                    "bounce": bool(self.bounced),
                    "collected": collected,
                    "native": result.status == TaskStatus.SUCCESS,
                }
                self._latch_substep_terminal(result.status, result.reason, checks)
                break
            if board_snaps is not None and self.released and self.eligible_boards:
                for name, local_pos, brot, _, bgrasped, touching, impact_n in board_snaps:
                    if name not in self.eligible_boards:
                        continue
                    if bgrasped:
                        self.selected_board = name
                    launch_pose = self.eligible_boards[name]
                    if launch_pose is not None and name not in self.bounced:
                        if touching:
                            self.touched_after_launch.add(name)
                        if name in self.touched_after_launch:
                            if brot is not None and self._board_repositioned(
                                {"position": local_pos, "rotation": brot}, launch_pose
                            ):
                                del self.eligible_boards[name]
                                continue
                            if not touching and board_speeds[(idx, name)] < 0.02:
                                self.touched_after_launch.discard(name)
                        if bgrasped:
                            continue
                    if impact_n > self.impact_force_n and name not in self.contacts_at_release:
                        self.bounced.add(name)
                        self.selected_board = name
                    if impact_n <= self.impact_force_n:
                        self.contacts_at_release.discard(name)
                proc_key = (self.released, len(self.bounced), self.selected_board)
                if proc_key != getattr(self, "_process_key", None):
                    self._process_key = proc_key
                    self.process = {
                        "released": self.released,
                        "bounced": proc_key[1],
                        "selected_board": self.selected_board,
                    }
