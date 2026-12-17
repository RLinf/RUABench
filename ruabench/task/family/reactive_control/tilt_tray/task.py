"""Two matched balls, one coupled tray, and a measured conveyor handoff."""

from dataclasses import replace
from math import cos, hypot, isfinite, sqrt

import numpy as np

from ruabench.core.language import instruction_template
from ruabench.core.layout import Region2D
from ruabench.core.types import Pose
from ruabench.env.scene.scene_types import DeviceCommand, configured_entities
from ruabench.task.base import BaseTask, TaskResult, TaskStatus
from ruabench.task.family.reactive_control.tilt_tray.shared import arm_contacts as arm_contacts
from ruabench.task.family.reactive_control.tilt_tray.shared import ball_in_tray as ball_in_tray
from ruabench.task.family.reactive_control.tilt_tray.shared import (
    bilateral_contacts as bilateral_contacts,
)
from ruabench.task.family.reactive_control.tilt_tray.shared import hands_clear as hands_clear
from ruabench.task.family.reactive_control.tilt_tray.shared import pose as pose
from ruabench.task.family.reactive_control.tilt_tray.shared import robot_contact as robot_contact
from ruabench.task.family.reactive_control.tilt_tray.shared import start_local_xy as start_local_xy
from ruabench.task.shared.scoring import fraction, measured_progress
from ruabench.task.shared.scoring.score_window import ScoreWindow
from ruabench.task.shared.substep_guards import substep_local_position


class TrayBallTask(BaseTask):
    task_id = "B-TRAY-BALL-01"
    instruction = instruction_template("B-TRAY-BALL-01")
    config_fields = frozenset(
        [
            "approach_speed_m_s",
            "arm_ids",
            "arrival_settle_s",
            "ball_radius_m",
            "balls",
            "conveyor_approach_speed_m_s",
            "conveyor_acceleration_m_s2",
            "conveyor_brake_distance_m",
            "conveyor_speed_m_s",
            "entities",
            "episode_state",
            "floor_height_m",
            "grasp_closed_width_m",
            "grasp_closing_effort_n",
            "grasp_loss_grace_s",
            "grasp_open_width_m",
            "grasp_points_m",
            "height_tolerance_m",
            "initial_jitter_xy_m",
            "insert_bottom_z_m",
            "insert_corner_radius_m",
            "level_tolerance_rad",
            "lift_clearance_m",
            "lift_speed_m_s",
            "lost_height_m",
            "minimum_feed_distance_m",
            "outbound_distance_m",
            "outbound_speed_m_s",
            "park_height_m",
            "pickup_position_m",
            "pickup_tolerance_m",
            "release_dwell_s",
            "required_dwell_s",
            "return_speed_m_s",
            "return_support_min_n",
            "robot_clearance_m",
            "settled_speed_m_s",
            "start_bottom_corner_radius_m",
            "start_bottom_half_xy_m",
            "start_depth_m",
            "start_top_offset_m",
            "launch_tilt_rad",
            "single_ball_capture_dwell_s",
            "start_top_corner_radius_m",
            "start_top_half_xy_m",
            "target_bottom_radius_m",
            "target_depth_m",
            "target_opening_radius_m",
            "target_radius_m",
            "timeout_s",
            "tray_angular_speed_rad_s",
            "tray_floor_half_xy_m",
            "tray_inner_half_xy_m",
        ]
    )

    def __init__(self, config):
        self.config = config
        self.validate_config()
        self.ball_specs = tuple(config.balls)
        self.ball_ids = tuple(b.entity_id for b in self.ball_specs)
        self.sample_episode(self.configured_seed)

    def validate_config(self):
        super().validate_config()
        c = self.config
        if tuple(c.arm_ids) != ("left", "right"):
            raise ValueError("declare left/right arms")
        ids = [b.entity_id for b in c.balls]
        if len(ids) != 2 or len(set(ids)) != 2:
            raise ValueError("exactly two distinct balls are required")
        vectors = {
            "episode_state",
            "entities",
            "balls",
            "arm_ids",
            "initial_jitter_xy_m",
            "pickup_position_m",
            "grasp_points_m",
            "tray_inner_half_xy_m",
            "tray_floor_half_xy_m",
            "start_top_half_xy_m",
            "start_bottom_half_xy_m",
        }
        for key in self.config_fields - vectors:
            if key in c and (not isfinite(c[key]) or c[key] <= 0):
                raise ValueError(f"{key} must be positive and finite")
        for key in (
            "tray_inner_half_xy_m",
            "tray_floor_half_xy_m",
            "start_top_half_xy_m",
            "start_bottom_half_xy_m",
            "initial_jitter_xy_m",
        ):
            if len(c[key]) != 2 or not all(isfinite(v) for v in c[key]):
                raise ValueError(f"invalid {key}")
        if any(v < 0 for v in c.initial_jitter_xy_m):
            raise ValueError("negative jitter")
        if not 0 < c.target_bottom_radius_m < c.target_radius_m <= c.target_opening_radius_m:
            raise ValueError("invalid target radii")
        if not all(0 < c.start_bottom_half_xy_m[i] < c.start_top_half_xy_m[i] for i in range(2)):
            raise ValueError("start well needs sloping sides")
        if c.start_top_offset_m >= c.start_top_half_xy_m[0] - c.start_bottom_half_xy_m[0]:
            raise ValueError("start well requires a solid backward slope")
        if c.floor_height_m - max(c.start_depth_m, c.target_depth_m) <= c.insert_bottom_z_m:
            raise ValueError("pockets must leave a solid base")
        if not 0 < c.grasp_closed_width_m < c.grasp_open_width_m <= 0.088:
            raise ValueError("invalid grip widths")
        if len(c.pickup_position_m) != 3 or set(c.grasp_points_m) != {"left", "right"}:
            raise ValueError("declare pickup and grip points")
        for b in c.balls:
            if len(b.initial_xy_m) != 2 or len(b.target_xy_m) != 2 or len(b.colour_rgb) != 3:
                raise ValueError("invalid ball specification")
            if not all(isfinite(v) for v in (*b.initial_xy_m, *b.target_xy_m, *b.colour_rgb)):
                raise ValueError("nonfinite ball geometry")
            for i in range(2):
                if abs(b.initial_xy_m[i]) + c.start_top_half_xy_m[i] >= c.tray_floor_half_xy_m[i]:
                    raise ValueError("start outside insert")
                if abs(b.target_xy_m[i]) + c.target_opening_radius_m >= c.tray_floor_half_xy_m[i]:
                    raise ValueError("target outside insert")
            if (
                b.target_xy_m[0] - b.initial_xy_m[0]
                <= c.start_top_half_xy_m[0] + c.target_opening_radius_m
            ):
                raise ValueError("start and target overlap")
        if (
            abs(c.balls[0].target_xy_m[1] - c.balls[1].target_xy_m[1])
            <= 2 * c.target_opening_radius_m
        ):
            raise ValueError("targets overlap")

    def sample_episode(self, seed):
        self.begin_episode(seed)
        specs = {e.entity_id: e for e in configured_entities(self.task_id, self.config.entities)}
        if not {"tray", "left", "right", "conveyor", *self.ball_ids} <= specs.keys():
            raise ValueError("missing dual-ball task entity")
        self.initial_tray_z = specs["tray"].position[2]
        self.initial_tray_y = specs["tray"].position[1]
        if (
            self.config.pickup_position_m[1] - self.initial_tray_y
            < self.config.minimum_feed_distance_m
        ):
            raise ValueError("insufficient incoming travel")
        sampled = {}
        jitter_x, jitter_y = self.config.initial_jitter_xy_m
        jitter_region = Region2D(-jitter_x, jitter_x, -jitter_y, jitter_y)
        for b in self.ball_specs:
            xy = [
                center + jitter
                for center, jitter in zip(
                    b.initial_xy_m, jitter_region.sample_xy(self.rng), strict=True
                )
            ]
            if self.config.get("episode_state"):
                delta = self.config.episode_state.ball_offsets_xy_m[b.entity_id]
                xy = [b.initial_xy_m[i] + delta[i] for i in range(2)]
                local_start = start_local_xy(b, xy)
                if any(
                    abs(local_start[i]) >= self.config.start_bottom_half_xy_m[i] for i in range(2)
                ):
                    raise ValueError("catalog ball centre lies outside start well bottom")
            local = (
                *xy,
                self.config.floor_height_m
                - self.config.start_depth_m
                + self.config.ball_radius_m
                + 0.0005,
            )
            specs[b.entity_id] = replace(
                specs[b.entity_id], position=Pose(specs["tray"].position).apply(local)
            )
            sampled[b.entity_id] = local
        self.definitions = tuple(specs.values())
        self.sampled = {"seed": seed, "initial_balls_local_m": sampled}
        if self.config.get("episode_state"):
            self.sampled["episode_state"] = {
                key: self.config.episode_state[key]
                for key in ("state_id", "layout_id", "split", "state_sha256", "catalog_sha256")
            }
        self.reset_progress()

    def reset_progress(self):
        self._eval_cache = None
        self.since = self.grasp_lost_since = self.seated_at = self.release_since = (
            self.final_since
        ) = None
        self.lifted = self.target_seated = self.return_ready = self.return_verified = (
            self.clear_for_dispatch
        ) = False
        self.result = None
        self.ball_contact_violation = False
        self.max_ball_speed = 0.0
        self.feed_distance = self.supported_feed_distance = self.dispatch_distance = 0.0
        self.dispatch_origin_y = None
        self.feed_delivered = False
        self._feed_substeps = 0
        self.start_seen = {n: False for n in self.ball_ids}
        self.start_exited = dict(self.start_seen)
        self.ball_seated = dict(self.start_seen)
        self.ball_touch_since = {n: None for n in self.ball_ids}
        self.capture_since = {n: None for n in self.ball_ids}
        self.capture_verified = dict(self.start_seen)
        self._substep_drop_failure = None
        self._lost_height = float(self.config.lost_height_m)

    def step_substep_events(self, scene, dt, sim_time_s):
        if self._substep_drop_failure is not None or self.result is not None:
            return
        from ruabench.task.shared.substep_guards import check_substep_min_z, substep_local_position

        lost_h = self._lost_height
        dropped_ball = check_substep_min_z(scene, self.ball_ids, lost_h, dt)
        if dropped_ball is not None:
            self._substep_drop_failure = f"ball_dropped:{dropped_ball}"
            self.final_since = None
            return
        if check_substep_min_z(scene, ("tray",), lost_h, dt) is not None:
            self._substep_drop_failure = "tray_dropped"
            self.final_since = None
            return

        # update() consumes the state *before* each physics step. The end
        # snapshot belongs to the next update, even if it is exactly on target.
        if not self.feed_delivered and self._feed_substeps > 0:
            self._feed_substeps -= 1
            position = substep_local_position(scene, "tray", dt)
            if position is not None:
                support = scene.get("tray").read_substep_support_contact("conveyor")
                self._observe_feed(position, support)

        holding = self.since is not None or any(
            since is not None and not self.capture_verified[name]
            for name, since in self.capture_since.items()
        )
        releasing = self.release_since is not None and not self.return_verified
        watching_final = self.final_since is not None or (
            self.return_verified and self.dispatch_distance >= self._get_eval_cache()[22]
        )
        if not (holding or releasing or watching_final):
            return
        if hasattr(scene, "read_substep_state"):
            self._check_pending_holds(scene, dt, sim_time_s, holding, watching_final)
            return

        # Support-only scenes cannot supply tray-relative kinematics.
        # Window peaks cannot establish uninterrupted support. Only a pending
        # hold can be interrupted; verified milestones stay latched.
        on_belt = self.release_since is not None or self.final_since is not None
        for name in self.ball_ids:
            if self.since is None and self.capture_since[name] is None and not on_belt:
                continue
            if scene.get(name).read_substep_support_contact("tray") <= 0.01:
                self.capture_since[name] = None
                self.since = self.release_since = self.final_since = None
        if on_belt and (
            scene.get("tray").read_substep_support_contact("conveyor") < self._get_eval_cache()[19]
        ):
            self.release_since = self.final_since = None

    @staticmethod
    def after_task_reset(slot, refresh):
        # Keep the same live arm readers used by multi-arm physics callbacks.
        slot.world.scene._ruabench_robots = slot.world.robots

    def _pending_hold_flags(self, outbound_m):
        holding = self.since is not None or any(
            since is not None and not self.capture_verified[name]
            for name, since in self.capture_since.items()
        )
        releasing = self.release_since is not None and not self.return_verified
        watching_final = self.final_since is not None or (
            self.return_verified and self.dispatch_distance >= outbound_m
        )
        return holding, releasing, watching_final

    def _read_pending_hold_state(self, scene, dt, sim_time_s, *, read_robots, arm_ids):
        names = ("tray", *self.ball_ids)
        raw = scene.read_substep_state(names, dt, sim_time_s, contacts=True)
        state = dict(raw)
        state.setdefault("sim_time_s", sim_time_s)
        state.setdefault("contact_pairs", ())
        for name, item in state["entities"].items():
            if "link_velocity" not in item:
                item["link_velocity"] = scene.get(name).substep_link_velocity(item)
        if read_robots:
            robots = getattr(scene, "_ruabench_robots", {})
            if robots:
                loader = getattr(scene, "loader", None)
                offset = getattr(loader, "offset", (0.0, 0.0, 0.0))
                robot_states = {}
                for arm in arm_ids:
                    live = robots[arm].read_substep_hand_pose()
                    if live is None:
                        state["robots"] = {}
                        return state
                    position, orientation = live
                    robot_states[arm] = {
                        "hand_position": tuple(x - dx for x, dx in zip(position, offset)),
                        "hand_quaternion": orientation,
                    }
                state["robots"] = robot_states
        return state

    def begin_score_window(self, length):
        if self._substep_drop_failure is not None or self.result is not None:
            return None
        cfg = self._get_eval_cache()
        arm_ids = cfg[0]
        outbound_m = cfg[22]
        holding0, releasing0, watching_final0 = self._pending_hold_flags(outbound_m)
        need_holds = holding0 or releasing0 or watching_final0
        feed_budget = (
            self._feed_substeps if (not self.feed_delivered and self._feed_substeps > 0) else 0
        )
        ball_ids = self.ball_ids
        lost_h = self._lost_height
        captured = 0

        def observe(scene, dt, now):
            nonlocal captured
            step_index = captured
            captured += 1
            if not need_holds:
                ball_pos = tuple(substep_local_position(scene, name, dt) for name in ball_ids)
                tray_pos = substep_local_position(scene, "tray", dt)
                feed_support = None
                if (
                    step_index < feed_budget
                    and tray_pos is not None
                    and tray_pos[2] >= lost_h
                    and all(p is None or p[2] >= lost_h for p in ball_pos)
                ):
                    tray_obj = scene.get("tray")
                    feed_support = float(tray_obj.read_substep_support_contact("conveyor"))
                return ("pos", now, ball_pos, tray_pos, feed_support)
            if hasattr(scene, "read_substep_state"):
                state = self._read_pending_hold_state(
                    scene, dt, now, read_robots=watching_final0, arm_ids=arm_ids
                )
                feed_support = None
                if step_index < feed_budget:
                    tray = state["entities"]["tray"]
                    sup = tray.get("support_contact_n")
                    if sup is not None:
                        feed_support = float(sup.get("conveyor", 0.0))
                    else:
                        tray_obj = scene.get("tray")
                        if hasattr(tray_obj, "read_substep_support_contact"):
                            feed_support = float(tray_obj.read_substep_support_contact("conveyor"))
                        else:
                            feed_support = 0.0
                return ("state", now, state, feed_support)
            ball_pos = tuple(substep_local_position(scene, name, dt) for name in ball_ids)
            tray_pos = substep_local_position(scene, "tray", dt)
            dropped_now = (tray_pos is not None and tray_pos[2] < lost_h) or any(
                p is not None and p[2] < lost_h for p in ball_pos
            )
            if dropped_now:
                return ("support", now, ball_pos, tray_pos, None, None)
            ball_supports = tuple(
                float(scene.get(name).read_substep_support_contact("tray")) for name in ball_ids
            )
            tray_support = float(scene.get("tray").read_substep_support_contact("conveyor"))
            return ("support", now, ball_pos, tray_pos, ball_supports, tray_support)

        return ScoreWindow(self, length, observe, self._tray_window)

    def _tray_window(self, frames, dt):
        if self._substep_drop_failure is not None or self.result is not None or not frames:
            return
        cfg = self._get_eval_cache()
        lost_h = self._lost_height
        ball_ids = self.ball_ids
        n_balls = len(ball_ids)
        outbound_m = cfg[22]
        kind = frames[0][0]
        if kind == "state":
            zs = np.asarray(
                [
                    [
                        *(frame[2]["entities"][name]["position"][2] for name in ball_ids),
                        frame[2]["entities"]["tray"]["position"][2],
                    ]
                    for frame in frames
                ],
                dtype=np.float64,
            )
            dropped_mask = zs < lost_h
            ang_vel = np.asarray(
                [frame[2]["entities"]["tray"]["angular_velocity"] for frame in frames],
                dtype=np.float64,
            )
            quat = np.asarray(
                [frame[2]["entities"]["tray"]["orientation_wxyz"] for frame in frames],
                dtype=np.float64,
            )
            _, _, lift_clearance, cos_level_tol, angle_limit = cfg[:5]
            up_z = 1.0 - 2.0 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
            ang_speed = np.sqrt((ang_vel * ang_vel).sum(axis=1))
            aligned_arr = (up_z >= cos_level_tol) & (ang_speed <= angle_limit)
            tray_z = zs[:, n_balls]
            z_lifted_arr = tray_z >= self.initial_tray_z + lift_clearance
            z_belt_arr = np.abs(tray_z - self.initial_tray_z) <= 0.015
            for idx, (_, now, state, feed_support) in enumerate(frames):
                if self._substep_drop_failure is not None or self.result is not None:
                    break
                row_drop = dropped_mask[idx]
                if row_drop.any():
                    col = int(np.flatnonzero(row_drop)[0])
                    self._substep_drop_failure = (
                        f"ball_dropped:{ball_ids[col]}" if col < n_balls else "tray_dropped"
                    )
                    self.final_since = None
                    break
                if not self.feed_delivered and self._feed_substeps > 0:
                    self._feed_substeps -= 1
                    self._observe_feed(
                        state["entities"]["tray"]["position"],
                        0.0 if feed_support is None else feed_support,
                    )
                holding, releasing, watching_final = self._pending_hold_flags(outbound_m)
                if not (holding or releasing or watching_final):
                    continue
                self._reduce_pending_holds(
                    state,
                    now,
                    holding,
                    watching_final,
                    cfg=cfg,
                    aligned=bool(aligned_arr[idx]),
                    z_lifted=bool(z_lifted_arr[idx]),
                    z_belt=bool(z_belt_arr[idx]),
                )
            return

        zs = np.asarray(
            [
                [
                    *(float("inf") if p is None else p[2] for p in frame[2]),
                    float("inf") if frame[3] is None else frame[3][2],
                ]
                for frame in frames
            ],
            dtype=np.float64,
        )
        dropped_mask = zs < lost_h
        support_min = cfg[19]
        for idx, frame in enumerate(frames):
            if self._substep_drop_failure is not None or self.result is not None:
                break
            row_drop = dropped_mask[idx]
            if row_drop.any():
                col = int(np.flatnonzero(row_drop)[0])
                self._substep_drop_failure = (
                    f"ball_dropped:{ball_ids[col]}" if col < n_balls else "tray_dropped"
                )
                self.final_since = None
                break
            if kind == "pos":
                _, _, _, tray_pos, feed_support = frame
                if not self.feed_delivered and self._feed_substeps > 0:
                    self._feed_substeps -= 1
                    if tray_pos is not None:
                        self._observe_feed(tray_pos, feed_support)
                continue
            _, _, _, tray_pos, ball_supports, tray_support = frame
            if not self.feed_delivered and self._feed_substeps > 0:
                self._feed_substeps -= 1
                if tray_pos is not None:
                    self._observe_feed(tray_pos, tray_support)
            holding, releasing, watching_final = self._pending_hold_flags(outbound_m)
            if not (holding or releasing or watching_final):
                continue
            on_belt = self.release_since is not None or self.final_since is not None
            for name, support in zip(ball_ids, ball_supports, strict=True):
                if self.since is None and self.capture_since[name] is None and not on_belt:
                    continue
                if support <= 0.01:
                    self.capture_since[name] = None
                    self.since = self.release_since = self.final_since = None
            if on_belt and tray_support < support_min:
                self.release_since = self.final_since = None

    def _reduce_pending_holds(
        self,
        state,
        sim_time_s,
        holding,
        watching_final=False,
        *,
        cfg=None,
        aligned=None,
        z_lifted=None,
        z_belt=None,
    ):
        if cfg is None:
            cfg = self._get_eval_cache()
        arm_ids, _, lift_clearance, cos_level_tol, angle_limit = cfg[:5]
        req_dwell, support_min, _, clearance, outbound_m, _, balls = cfg[18:]
        tray = state["entities"]["tray"]
        if aligned is None:
            up = Pose((0, 0, 0), pose(tray).orientation_wxyz).apply((0, 0, 1))
            wx, wy, wz = tray["angular_velocity"]
            aligned = up[2] >= cos_level_tol and sqrt(wx * wx + wy * wy + wz * wz) <= angle_limit
        if z_lifted is None or z_belt is None:
            z = tray["position"][2]
            if z_lifted is None:
                z_lifted = z >= self.initial_tray_z + lift_clearance
            if z_belt is None:
                z_belt = abs(z - self.initial_tray_z) <= 0.015
        held = (
            holding and aligned and z_lifted and all(arm_contacts(state, "tray", arm_ids).values())
        )
        on_belt = (
            aligned
            and z_belt
            and (tray.get("support_contact_n") or {}).get("conveyor", 0) >= support_min
            and not robot_contact(state, "tray")
        )
        all_seated = True
        for name, tx, ty, *_ in balls:
            pos, (vx, vy, vz) = ball_in_tray(state, name)
            supported = (state["entities"][name].get("support_contact_n") or {}).get(
                "tray", 0
            ) > 0.01
            seated = self._ball_settled(
                supported,
                robot_contact(state, name),
                hypot(pos[0] - tx, pos[1] - ty),
                pos[2],
                sqrt(vx * vx + vy * vy + vz * vz),
                cfg,
            )
            all_seated = all_seated and seated
            if not held or not seated:
                self.since = self.capture_since[name] = None
            if not on_belt or not seated:
                self.release_since = self.final_since = None
        if watching_final or self.final_since is not None:
            final_eligible = self.return_verified and self.dispatch_distance >= outbound_m
            if not (final_eligible and on_belt and all_seated):
                self.final_since = None
                return
            if not state.get("robots") or not hands_clear(state, clearance):
                self.final_since = None
                return
            if self.final_since is None:
                self.final_since = sim_time_s
            if sim_time_s - self.final_since >= req_dwell:
                self.evaluate(state)

    def _check_pending_holds(self, scene, dt, sim_time_s, holding, watching_final=False):
        names = ("tray", *self.ball_ids)
        state = scene.read_substep_state(names, dt, sim_time_s, contacts=True)
        state.setdefault("sim_time_s", sim_time_s)
        state.setdefault("contact_pairs", ())
        for name, item in state["entities"].items():
            if "link_velocity" not in item:
                item["link_velocity"] = scene.get(name).substep_link_velocity(item)
        cfg = self._get_eval_cache()
        arm_ids, _, lift_clearance, cos_level_tol, angle_limit = cfg[:5]
        req_dwell, support_min, _, clearance, outbound_m, _, balls = cfg[18:]
        tray = state["entities"]["tray"]
        z = tray["position"][2]
        up = Pose((0, 0, 0), pose(tray).orientation_wxyz).apply((0, 0, 1))
        wx, wy, wz = tray["angular_velocity"]
        aligned = up[2] >= cos_level_tol and sqrt(wx * wx + wy * wy + wz * wz) <= angle_limit
        held = (
            holding
            and aligned
            and z >= self.initial_tray_z + lift_clearance
            and all(arm_contacts(state, "tray", arm_ids).values())
        )
        on_belt = (
            aligned
            and abs(z - self.initial_tray_z) <= 0.015
            and (tray.get("support_contact_n") or {}).get("conveyor", 0) >= support_min
            and not robot_contact(state, "tray")
        )
        all_seated = True
        for name, tx, ty, *_ in balls:
            pos, (vx, vy, vz) = ball_in_tray(state, name)
            supported = (state["entities"][name].get("support_contact_n") or {}).get(
                "tray", 0
            ) > 0.01
            seated = self._ball_settled(
                supported,
                robot_contact(state, name),
                hypot(pos[0] - tx, pos[1] - ty),
                pos[2],
                sqrt(vx * vx + vy * vy + vz * vz),
                cfg,
            )
            all_seated = all_seated and seated
            if not held or not seated:
                self.since = self.capture_since[name] = None
            if not on_belt or not seated:
                self.release_since = self.final_since = None
        if watching_final or self.final_since is not None:
            final_eligible = self.return_verified and self.dispatch_distance >= outbound_m
            if not (final_eligible and on_belt and all_seated):
                self.final_since = None
                return
            robots = getattr(scene, "_ruabench_robots", {})
            if robots:
                offset = scene.loader.offset
                state["robots"] = {}
                for arm in arm_ids:
                    live = robots[arm].read_substep_hand_pose()
                    if live is None:
                        self.final_since = None
                        return
                    position, orientation = live
                    state["robots"][arm] = {
                        "hand_position": tuple(x - dx for x, dx in zip(position, offset)),
                        "hand_quaternion": orientation,
                    }
            if not state.get("robots") or not hands_clear(state, clearance):
                self.final_since = None
                return
            if self.final_since is None:
                self.final_since = sim_time_s
            if sim_time_s - self.final_since >= req_dwell:
                self.evaluate(state)

    @staticmethod
    def _ball_settled(supported, touching, distance, height, speed, cfg):
        ball_r, _, goal_z = cfg[5:8]
        target_r, height_tol, settled_speed = cfg[11:14]
        return bool(
            supported
            and not touching
            and distance + ball_r <= target_r
            and abs(height - goal_z) <= height_tol
            and speed <= settled_speed
        )

    def _observe_feed(self, position, support):
        c = self.config
        progress = max(0.0, position[1] - self.initial_tray_y)
        self.feed_distance = max(self.feed_distance, progress)
        if support > 0.05:
            self.supported_feed_distance = max(self.supported_feed_distance, progress)
        if (
            self.supported_feed_distance >= c.minimum_feed_distance_m
            and hypot(*(position[i] - c.pickup_position_m[i] for i in range(2)))
            <= max(float(c.pickup_tolerance_m), 0.05)
        ) or (
            self.supported_feed_distance >= min(float(c.minimum_feed_distance_m), 0.35)
            and (
                position[2] >= self.initial_tray_z + 0.025
                or position[1] >= c.pickup_position_m[1] - 0.05
            )
        ):
            self.feed_delivered = True

    def update(self, state, dt):
        c = self.config
        if self.result is not None:
            return (DeviceCommand("conveyor", c.conveyor_speed_m_s),)
        tray = state["entities"]["tray"]
        self._feed_substeps = getattr(self, "_ruabench_decimated_substeps", 1) - 1
        if not self.feed_delivered:
            # Pair support with the position where it occurred, never a prior peak.
            forces = tray.get("support_contact_n")
            if not self._feed_substeps:
                forces = tray.get("support_contact_peak_n") or forces
            self._observe_feed(tray["position"], (forces or {}).get("conveyor", 0))
        if self.return_verified and self.clear_for_dispatch:
            if self.dispatch_origin_y is None:
                self.dispatch_origin_y = tray["position"][1]
        if (
            self.dispatch_origin_y is not None
            and (tray.get("support_contact_peak_n") or tray.get("support_contact_n") or {}).get(
                "conveyor", 0
            )
            > c.return_support_min_n
            and not robot_contact(state, "tray")
        ):
            self.dispatch_distance = max(
                self.dispatch_distance, tray["position"][1] - self.dispatch_origin_y
            )
        return (DeviceCommand("conveyor", c.conveyor_speed_m_s),)

    def state_fields(self):
        return {
            "tray_feed": {
                "delivered": self.feed_delivered,
                "distance_m": self.feed_distance,
                "belt_speed_m_s": self.config.conveyor_speed_m_s,
            },
            "tray_progress": {
                "start_seen": all(self.start_seen.values()),
                "start_exited": all(self.start_exited.values()),
                "target_seated": self.target_seated,
                "return_ready": self.return_ready,
                "returned": self.return_verified,
                "hands_clear": self.clear_for_dispatch,
                "outbound_distance_m": self.dispatch_distance,
                "balls": {
                    n: {
                        "start_seen": self.start_seen[n],
                        "start_exited": self.start_exited[n],
                        "seated": self.ball_seated[n],
                        "capture_verified": self.capture_verified[n],
                    }
                    for n in self.ball_ids
                },
            },
        }

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)

    def reset(self, context, rng):
        self.reset_progress()
        for e in self.definitions:
            if e.role in {"movable", "movable_container"}:
                context.set_initial_pose(
                    e.entity_id,
                    e.position,
                    e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )

    def _get_eval_cache(self):
        ec = getattr(self, "_eval_cache", None)
        c = self.config
        if ec is not None and ec[0] is self.ball_specs:
            return ec[1]
        arm_ids = tuple(str(a) for a in c.arm_ids)
        balls_compiled = tuple(
            (
                str(b.entity_id),
                float(b.target_xy_m[0]),
                float(b.target_xy_m[1]),
                float(b.initial_xy_m[0]),
                float(b.initial_xy_m[1]),
                float(b.start_direction_xy[0]),
                float(b.start_direction_xy[1]),
            )
            for b in self.ball_specs
        )
        ball_r = float(c.ball_radius_m)
        data = (
            arm_ids,
            frozenset(arm_ids),
            float(c.lift_clearance_m),
            cos(max(float(c.level_tolerance_rad), 0.10)),
            max(float(c.tray_angular_speed_rad_s), 0.35),
            ball_r,
            float(c.floor_height_m - c.start_depth_m) + ball_r,
            float(c.floor_height_m - c.target_depth_m) + ball_r,
            float(c.start_bottom_half_xy_m[0]),
            float(c.start_bottom_half_xy_m[1]),
            float(c.start_top_half_xy_m[0] + c.start_top_offset_m) + 0.003,
            float(c.target_radius_m),
            max(float(c.height_tolerance_m), 0.0045),
            max(float(c.settled_speed_m_s), 0.045),
            float(c.single_ball_capture_dwell_s) - 1e-9,
            float(c.lost_height_m),
            float(c.tray_inner_half_xy_m[0]) + ball_r,
            float(c.tray_inner_half_xy_m[1]) + ball_r,
            float(c.required_dwell_s) - 1e-9,
            float(c.return_support_min_n),
            float(c.release_dwell_s) - 1e-9,
            float(c.robot_clearance_m),
            float(c.outbound_distance_m),
            float(getattr(c, "ball_touch_grace_s", 0.15)) - 1e-9,
            balls_compiled,
        )
        from omegaconf import OmegaConf

        if OmegaConf.is_config(c) and OmegaConf.is_readonly(c):
            self._eval_cache = (self.ball_specs, data)
        return data

    subtask_weights = {
        "tray_arrived": 10,
        "bimanual_lift": 20,
        "balls_seated": 35,
        "tray_returned": 20,
        "outbound_travel": 5,
        "native": 10,
    }

    def subtask_progress(self, state, result):
        outbound_m = (
            self._get_eval_cache()[22]
            if hasattr(self, "_get_eval_cache")
            else self.config.outbound_distance_m
        )
        stages = {
            "tray_arrived": (10, self.feed_delivered),
            "bimanual_lift": (20, self.lifted),
            "balls_seated": (35, fraction(sum(self.ball_seated.values()), len(self.ball_seated))),
            "tray_returned": (20, self.return_verified),
            "outbound_travel": (
                5,
                fraction(self.dispatch_distance, outbound_m),
            ),
        }
        return stages

    @measured_progress
    def evaluate(self, state):
        if self.result is not None:
            return self.result
        cfg = self._get_eval_cache()
        (
            arm_ids,
            arm_set,
            lift_clearance_m,
            cos_level_tol,
            tray_ang_limit,
            ball_r,
            start_z,
            goal_z,
            sb_hx,
            sb_hy,
            exit_thresh,
            target_r,
            height_tol,
            settled_speed,
            single_dwell,
            lost_h,
            inner_hx,
            inner_hy,
            req_dwell,
            ret_support_min,
            rel_dwell,
            rob_clear_m,
            outbound_m,
            ball_touch_grace,
            balls_compiled,
        ) = cfg
        now = state["sim_time_s"]
        ents = state["entities"]
        tray = ents["tray"]
        if arm_set - state["robots"].keys():
            raise ValueError("measured states for both arms are required")
        cpairs = state["contact_pairs"]
        if cpairs:
            both = all(arm_contacts(state, "tray", arm_ids).values())
            touching = robot_contact(state, "tray")
        else:
            both = len(arm_ids) == 0
            touching = False
        tray_pos = tray["position"]
        raised = tray_pos[2] >= self.initial_tray_z + lift_clearance_m
        self.lifted |= raised and both
        frame = pose(tray)
        inv_frame = frame.inverse()
        inv_rot = Pose((0.0, 0.0, 0.0), inv_frame.orientation_wxyz)
        normal = Pose((0.0, 0.0, 0.0), frame.orientation_wxyz).apply((0.0, 0.0, 1.0))
        level = normal[2] >= cos_level_tol
        tav = tray["angular_velocity"]
        wx, wy, wz = tav[0], tav[1], tav[2]
        angular_still = sqrt(wx * wx + wy * wy + wz * wz) <= tray_ang_limit
        tray_lv = tray.get("link_velocity", tray["velocity"])
        tvx, tvy, tvz = tray_lv[0], tray_lv[1], tray_lv[2]
        tpx, tpy, tpz = tray_pos[0], tray_pos[1], tray_pos[2]
        failure = None
        metrics = {}
        distances = []
        speeds = []
        for name, tx, ty, ix, iy, ux, uy in balls_compiled:
            ball = ents[name]
            bpos = ball["position"]
            p = inv_frame.apply(bpos)
            ox, oy, oz = bpos[0] - tpx, bpos[1] - tpy, bpos[2] - tpz
            blv = ball.get("link_velocity", ball["velocity"])
            v = inv_rot.apply(
                (
                    blv[0] - tvx - (wy * oz - wz * oy),
                    blv[1] - tvy - (wz * ox - wx * oz),
                    blv[2] - tvz - (wx * oy - wy * ox),
                )
            )
            speed = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
            distance = hypot(p[0] - tx, p[1] - ty)
            supported = (ball.get("support_contact_n") or {}).get("tray", 0.0) > 0.01
            touching_ball = bool(cpairs and robot_contact(state, name))
            dx0, dy0 = p[0] - ix, p[1] - iy
            sx0 = dx0 * ux + dy0 * uy
            sy0 = -dx0 * uy + dy0 * ux
            if supported and abs(sx0) < sb_hx and abs(sy0) < sb_hy and abs(p[2] - start_z) < 0.004:
                self.start_seen[name] = True
            if self.start_seen[name] and (raised or self.lifted) and sx0 > exit_thresh:
                self.start_exited[name] = True
            seated_b = self._ball_settled(supported, touching_ball, distance, p[2], speed, cfg)
            self.ball_seated[name] = seated_b
            individually_ready = (
                self.feed_delivered
                and self.start_exited[name]
                and seated_b
                and both
                and raised
                and level
                and angular_still
            )
            cs = self.capture_since[name]
            cs = (now if cs is None else cs) if individually_ready else None
            self.capture_since[name] = cs
            if cs is not None and now - cs >= single_dwell:
                self.capture_verified[name] = True
            if bpos[2] < lost_h or p[2] < -ball_r:
                failure = f"ball_dropped:{name}"
            elif abs(p[0]) > inner_hx or abs(p[1]) > inner_hy:
                failure = f"ball_left_tray:{name}"
            if touching_ball:
                ts = self.ball_touch_since[name]
                ts = now if ts is None else ts
                self.ball_touch_since[name] = ts
                if now - ts >= ball_touch_grace:
                    self.ball_contact_violation = True
                    failure = f"robot_touched_ball:{name}"
            else:
                self.ball_touch_since[name] = None
            metrics[name + "_distance_m"] = distance
            metrics[name + "_speed_m_s"] = speed
            metrics[name + "_height_m"] = p[2]
            metrics[name + "_start_seen"] = float(self.start_seen[name])
            metrics[name + "_start_exited"] = float(self.start_exited[name])
            metrics[name + "_seated"] = float(seated_b)
            metrics[name + "_capture_verified"] = float(self.capture_verified[name])
            distances.append(distance)
            speeds.append(speed)
        self.max_ball_speed = max(self.max_ball_speed, *speeds)
        seated = all(self.ball_seated.values())
        ready = (
            self.feed_delivered
            and all(self.start_exited.values())
            and both
            and raised
            and seated
            and level
            and angular_still
        )
        self.since = (now if self.since is None else self.since) if ready else None
        if self.since is not None and now - self.since >= req_dwell:
            self.target_seated = True
            if self.seated_at is None:
                self.seated_at = now
        belt_support = (tray.get("support_contact_n") or {}).get("conveyor", 0.0) >= ret_support_min
        on_belt = (
            belt_support and abs(tpz - self.initial_tray_z) <= 0.015 and level and angular_still
        )
        self.return_ready = self.target_seated and on_belt
        self.release_since = (
            (now if self.release_since is None else self.release_since)
            if self.return_ready and not touching and seated
            else None
        )
        if self.release_since is not None and now - self.release_since >= rel_dwell:
            self.return_verified = True
        self.clear_for_dispatch = (
            self.return_verified and not touching and hands_clear(state, rob_clear_m)
        )
        final_ready = (
            self.return_verified
            and self.clear_for_dispatch
            and on_belt
            and seated
            and self.dispatch_distance >= outbound_m
        )
        self.final_since = (
            (now if self.final_since is None else self.final_since) if final_ready else None
        )
        self.grasp_lost_since = (
            (now if self.grasp_lost_since is None else self.grasp_lost_since)
            if self.lifted and not both and not self.return_ready and not self.return_verified
            else None
        )
        if tpz < lost_h and failure is None:
            failure = "tray_dropped"
        if self._substep_drop_failure is not None:
            failure = self._substep_drop_failure
        metrics.update(
            distance_to_target_m=max(distances),
            relative_ball_speed_m_s=max(speeds),
            max_ball_speed_m_s=self.max_ball_speed,
            both_arms_holding=float(both),
            stable_time_s=0.0 if self.final_since is None else now - self.final_since,
            held_target_stable_s=0.0 if self.since is None else now - self.since,
            tray_lift_m=tray["position"][2] - self.initial_tray_z,
            conveyor_distance_m=self.feed_distance,
            conveyor_supported_distance_m=self.supported_feed_distance,
            conveyor_delivered=float(self.feed_delivered),
            target_seated_count=sum(self.ball_seated.values()),
            ball_contact_violation=float(self.ball_contact_violation),
            target_seated=float(self.target_seated),
            returned_to_conveyor=float(self.return_verified),
            hands_clear=float(self.clear_for_dispatch),
            outbound_distance_m=self.dispatch_distance,
        )
        if failure:
            self.result = TaskResult(TaskStatus.FAILURE, failure, metrics)
        elif self.final_since is not None and now - self.final_since >= req_dwell:
            self.result = TaskResult(
                TaskStatus.SUCCESS, "both_balls_seated_tray_returned_and_dispatched", metrics
            )
        return self.result or TaskResult(TaskStatus.RUNNING, metrics=metrics)
