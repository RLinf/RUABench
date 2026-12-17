from dataclasses import replace
from math import atan2, cos, expm1, hypot, pi, sin, sqrt, tan

import numpy as np

from ruabench.core.language import instruction_template
from ruabench.core.layout import Region2D
from ruabench.env.scene.objects.window_kinematics import live_kinematics
from ruabench.env.scene.physics.contacts import is_contact_grasped
from ruabench.env.scene.scene_types import configured_entities
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.clutter import (
    choose_clutter,
    clutter_overlaps,
    layout_clutter,
    record_clutter,
)
from ruabench.task.shared.domain.basket_recovery import (
    BASKET_LAYOUT_DEFAULTS as _BASKET_LAYOUT_DEFAULTS,
)
from ruabench.task.shared.domain.basket_recovery import BasketRecoveryBase, inside_polygon
from ruabench.task.shared.domain.basket_recovery import exit_time as _exit_time
from ruabench.task.shared.dwell import duration_reached
from ruabench.task.shared.predicates import grasp_contact_n, max_hand_contact_n
from ruabench.task.shared.scoring.score_window import ScoreWindow
from ruabench.task.shared.substep_guards import substep_local_position

_inside_polygon = inside_polygon


__all__ = ["BasketRecoveryTask", "_exit_time"]

# Timed, independently aimed tabletop projectiles with physical recovery.


class BasketRecoveryTask(BasketRecoveryBase):
    instruction = instruction_template("BASKET-RECOVER-01")

    def reset_state(self):
        super().reset_state()
        self._pending_ball_samples = 0
        self._decimated_eval = False
        self._latched_result = None

    def update(self, state, dt):
        substeps = getattr(self, "_ruabench_decimated_substeps", 1)
        if substeps > 1:
            self._decimated_eval = True
        if getattr(self, "_latched_result", None) is not None:
            self._pending_ball_samples = 0
            return ()
        self._pending_ball_samples = max(0, substeps - 1)
        return super().update(state, dt)

    def evaluate(self, state):
        if getattr(self, "_latched_result", None) is not None:
            return self._latched_result
        result = super().evaluate(state)
        if getattr(self, "_decimated_eval", False) and result.status != TaskStatus.RUNNING:
            self._latched_result = result
        return result

    def step_substep_events(self, scene, dt, sim_time_s):
        if getattr(self, "_latched_result", None) is not None:
            return
        self._decimated_eval = True
        super().step_substep_events(scene, dt, sim_time_s)
        # Dense updates read the previous physics state. Leave the final sample
        # to the next update so crossing on the boundary cannot fail early.
        if getattr(self, "_pending_ball_samples", 0) <= 0:
            return
        self._pending_ball_samples -= 1
        active = self.released - self.missed
        if active:
            state = scene.read_substep_state(("basket", *active), dt, sim_time_s)
            # The dense judgement observes recovery before the next update
            # records fresh catches. A single lost support can restart the hold.
            if self.since is not None or len(self.caught) >= self.config.required_count:
                stable = sum(self.recovered(state, name) for name in active)
                if stable < self.config.required_count or not self.basket_ready(state):
                    self.since = None
                elif self.since is None:
                    self.since = sim_time_s
            lost = self._basket_lost or state["entities"]["basket"]["position"][2] < 0.6
            if lost:
                self._basket_lost = True
            complete = (
                not lost
                and self.since is not None
                and duration_reached(sim_time_s - self.since, self.config.required_dwell_s)
            )
            failed = not complete and (
                self.config.shot_count - len(self.missed) < self.config.required_count
                or sim_time_s >= self.config.timeout_s
                or lost
            )
            if complete or failed:
                self._latched_result = super().evaluate(state)
                return
            self.observe_released_balls(state, active)
            return
        self.since = None
        if (
            self.config.shot_count - len(self.missed) < self.config.required_count
            or sim_time_s >= self.config.timeout_s
            or self._basket_lost
        ):
            state = scene.read_substep_state(("basket",), dt, sim_time_s)
            self._latched_result = super().evaluate(state)

    def begin_score_window(self, length):
        if getattr(self, "_latched_result", None) is not None:
            return None
        pending = max(0, int(getattr(self, "_pending_ball_samples", 0)))
        active_names = tuple(sorted(self.released - self.missed))
        timeout_s = float(self.config.timeout_s)
        insufficient_at_start = (
            self.config.shot_count - len(self.missed) < self.config.required_count
        )
        saw_basket_lost = bool(self._basket_lost)
        step_index = 0

        def observe(scene, dt, sim_time_s):
            nonlocal step_index, saw_basket_lost
            now = float(sim_time_s)
            guard_z = _basket_guard_z(scene, dt)
            next_lost = saw_basket_lost or (guard_z is not None and guard_z < 0.6)
            if step_index >= pending:
                saw_basket_lost = next_lost
                step_index += 1
                return (now, guard_z, None, None)
            if not active_names:
                basket_pose = None
                if next_lost or insufficient_at_start or now >= timeout_s:
                    basket_pose = _read_native_basket_pose(scene, dt)
                    if basket_pose is None:
                        st = scene.read_substep_state(("basket",), dt, now)
                        basket_pose = _extract_basket_pose(st["entities"]["basket"])
                saw_basket_lost = next_lost
                step_index += 1
                return (now, guard_z, basket_pose, ())
            basket_pose = _read_native_basket_pose(scene, dt)
            balls = None
            if basket_pose is not None and hasattr(scene, "get"):
                loader = getattr(scene, "loader", None)
                ox, oy, oz = getattr(loader, "offset", (0.0, 0.0, 0.0))
                robot_state = getattr(scene, "_substep_robot_contacts", None)
                native_rows = []
                for name in active_names:
                    try:
                        obj = scene.get(name)
                    except KeyError:
                        native_rows = None
                        break
                    if (
                        obj is None
                        or getattr(obj, "body", None) is None
                        or not callable(getattr(obj, "read_substep_kinematics", None))
                        or not callable(getattr(obj, "read_substep_contact_force", None))
                        or not callable(getattr(obj, "read_substep_support_contact", None))
                        or getattr(obj, "spec", None) is None
                        or "half_size" not in getattr(obj.spec, "parameters", {})
                    ):
                        native_rows = None
                        break
                    native_rows.append(_read_single_ball_native(obj, dt, robot_state, ox, oy, oz))
                if native_rows is not None:
                    balls = tuple(native_rows)
            if balls is None:
                st = scene.read_substep_state(("basket", *active_names), dt, now)
                basket_pose = _extract_basket_pose(st["entities"]["basket"])
                entities = st["entities"]
                balls = tuple(_extract_single_ball_from_state(entities[n]) for n in active_names)
            saw_basket_lost = next_lost
            step_index += 1
            return (now, guard_z, basket_pose, balls)

        return ScoreWindow(
            self,
            length,
            observe,
            lambda frames, dt: self._reduce_score_window(frames, dt, active_names),
        )

    def _reduce_score_window(self, frames, dt, active_names):
        if getattr(self, "_latched_result", None) is not None:
            return
        sample_indices = [
            i
            for i, frame in enumerate(frames)
            if frame[2] is not None and frame[3] is not None and len(frame[3]) > 0
        ]
        if sample_indices:
            n_samples = len(sample_indices)
            n_balls = len(active_names)
            bpos = np.empty((n_samples, 3), dtype=np.float64)
            brot = np.empty((n_samples, 3, 3), dtype=np.float64)
            pos = np.empty((n_samples, n_balls, 3), dtype=np.float64)
            vel = np.empty((n_samples, n_balls, 3), dtype=np.float64)
            radii = np.empty((n_samples, n_balls), dtype=np.float64)
            grasped = np.empty((n_samples, n_balls), dtype=np.bool_)
            grasp_n = np.empty((n_samples, n_balls), dtype=np.float64)
            max_hand_n = np.empty((n_samples, n_balls), dtype=np.float64)
            robot_n = np.empty((n_samples, n_balls), dtype=np.float64)
            basket_sup_n = np.empty((n_samples, n_balls), dtype=np.float64)
            for row, fi in enumerate(sample_indices):
                bp, br = frames[fi][2]
                bpos[row] = bp
                brot[row] = br
                for j, ball in enumerate(frames[fi][3]):
                    pos[row, j] = ball[0]
                    vel[row, j] = ball[1]
                    radii[row, j] = ball[2]
                    grasped[row, j] = ball[3]
                    grasp_n[row, j] = ball[4]
                    max_hand_n[row, j] = ball[5]
                    robot_n[row, j] = ball[6]
                    basket_sup_n[row, j] = ball[7]
            dx = pos[:, :, 0] - bpos[:, 0:1]
            dy = pos[:, :, 1] - bpos[:, 1:2]
            dz = pos[:, :, 2] - bpos[:, 2:3]
            lx = brot[:, 0:1, 0] * dx + brot[:, 1:2, 0] * dy + brot[:, 2:3, 0] * dz
            ly = brot[:, 0:1, 1] * dx + brot[:, 1:2, 1] * dy + brot[:, 2:3, 1] * dz
            lz = brot[:, 0:1, 2] * dx + brot[:, 1:2, 2] * dy + brot[:, 2:3, 2] * dz
            ix, iy, iz = (float(v) for v in self.basket.parameters["interior_half_size"])
            support_h = float(self.basket.parameters["support_height_m"])
            lo_x, hi_x = lx - radii, lx + radii
            lo_y, hi_y = ly - radii, ly + radii
            lo_z, hi_z = lz - radii, lz + radii
            contains_mask = (
                (lo_x >= -ix - 0.002)
                & (hi_x <= ix + 0.002)
                & (lo_y >= -iy - 0.002)
                & (hi_y <= iy + 0.002)
                & (lo_z >= support_h - 0.004)
                & (hi_z <= iz + 0.01)
            )
            above_mask = (
                (lo_x >= -ix)
                & (hi_x <= ix)
                & (lo_y >= -iy)
                & (hi_y <= iy)
                & (lo_z >= support_h - 0.004)
            ).tolist()
            vx, vy, vz = vel[:, :, 0], vel[:, :, 1], vel[:, :, 2]
            speed_ok = np.sqrt(vx * vx + vy * vy + vz * vz) < 0.035
            phys_rec = (
                contains_mask
                & (basket_sup_n > 0.03)
                & (~grasped)
                & (robot_n < 0.05)
                & (max_hand_n < 0.1)
                & speed_ok
            ).tolist()
            bx0, bx1, by0, by1 = (float(v) for v in self.config.pickup_bounds_xy_m)
            oob_mask = (
                (pos[:, :, 2] < 0.6)
                | ~((pos[:, :, 0] >= bx0) & (pos[:, :, 0] <= bx1))
                | ~((pos[:, :, 1] >= by0) & (pos[:, :, 1] <= by1))
            ).tolist()
            catch_hit = (grasped & (grasp_n > 0.1)).tolist()
            grasped_list = grasped.tolist()
            table_z = float(self.config.table_z_m)
            basket_ready_list = (
                (brot[:, 2, 2] > 0.97) & (np.abs(bpos[:, 2] - table_z) < 0.005)
            ).tolist()
            basket_lost_list = (bpos[:, 2] < 0.6).tolist()
            sample_row_of = {fi: row for row, fi in enumerate(sample_indices)}
        else:
            sample_row_of = {}

        shot_ids = frozenset(shot["object_id"] for shot in self.sampled["shots"])
        valid_shot = tuple(name in shot_ids for name in active_names)
        required_count = self.config.required_count
        required_dwell_s = self.config.required_dwell_s
        shot_count = self.config.shot_count
        timeout_s = self.config.timeout_s
        missed = self.missed
        caught = self.caught

        for fi, (now, guard_z, basket_pose, balls) in enumerate(frames):
            if getattr(self, "_latched_result", None) is not None:
                return
            self._decimated_eval = True
            if not self._basket_lost and guard_z is not None and guard_z < 0.6:
                self._basket_lost = True
            if getattr(self, "_pending_ball_samples", 0) <= 0:
                continue
            self._pending_ball_samples -= 1
            live_indices = [j for j, name in enumerate(active_names) if name not in missed]
            if live_indices:
                row = sample_row_of[fi]
                if self.since is not None or len(caught) >= required_count:
                    stable = sum(
                        valid_shot[j] and active_names[j] in caught and phys_rec[row][j]
                        for j in live_indices
                    )
                    if stable < required_count or not basket_ready_list[row]:
                        self.since = None
                    elif self.since is None:
                        self.since = now
                lost = self._basket_lost or basket_lost_list[row]
                if lost:
                    self._basket_lost = True
                complete = (
                    not lost
                    and self.since is not None
                    and duration_reached(now - self.since, required_dwell_s)
                )
                failed = not complete and (
                    shot_count - len(missed) < required_count or now >= timeout_s or lost
                )
                if complete or failed:
                    state = _build_single_terminal_state(
                        now, basket_pose, active_names, live_indices, balls
                    )
                    self._latched_result = super().evaluate(state)
                    return
                for j in live_indices:
                    name = active_names[j]
                    if catch_hit[row][j]:
                        caught.add(name)
                    if name in missed or (valid_shot[j] and name in caught and phys_rec[row][j]):
                        continue
                    if (
                        not grasped_list[row][j]
                        and not (name in caught and above_mask[row][j])
                        and oob_mask[row][j]
                    ):
                        missed.add(name)
                continue
            self.since = None
            if shot_count - len(missed) < required_count or now >= timeout_s or self._basket_lost:
                state = _build_single_terminal_state(now, basket_pose, (), (), ())
                self._latched_result = super().evaluate(state)
                return

    def sample_episode(self, seed):
        self.begin_episode(seed)
        rng = self.rng
        source = configured_entities(self.task_id, self.config.entities)
        ball_order = []
        selected = []
        self.selected_asset_paths = {}
        for entity in source:
            choices = entity.parameters.get("asset_choices")
            if choices and not entity.entity_id.startswith("decoy_"):
                if entity.entity_id == "basket":
                    choice = rng.choice(choices)
                elif entity.entity_id.startswith("ball"):
                    if not ball_order:
                        ball_order = list(range(len(choices)))
                        rng.shuffle(ball_order)
                    choice = choices[ball_order.pop()]
                else:
                    choice = rng.choice(choices)
                entity = replace(
                    entity, asset_id=choice["asset_id"], parameters=dict(choice["parameters"])
                )
            self.selected_asset_paths[entity.entity_id] = entity.parameters.get("usd_path")
            selected.append(entity)
        jitter = self.config.get("initial_position_jitter_xy_m", (0.0, 0.0))
        original = {e.entity_id: e for e in selected if e.entity_id in {"basket", "launcher"}}
        for attempt in range(256):
            placed = {
                name: replace(
                    e,
                    position=tuple(
                        e.position[i] + rng.uniform(-jitter[i], jitter[i])
                        if i < 2
                        else e.position[i]
                        for i in range(3)
                    ),
                )
                for name, e in original.items()
            }
            basket, launcher = placed["basket"], placed["launcher"]
            hx, hy = basket_xy_half_size(basket)
            # Keep the receiver outside the firing fan, including a ball-radius margin.
            fan_left = launcher.position[0] - max(
                0.0, basket.position[1] + hy - launcher.position[1]
            ) * tan(self.config.angle_range_rad[1])
            if basket.position[0] + hx + 0.018 + 0.005 < fan_left:
                break
        else:
            raise ValueError("no clear receiver/launcher layout within the configured XY jitter")
        self.initial_positions = {name: list(e.position) for name, e in placed.items()}
        self.position_offsets = {
            name: [e.position[i] - original[name].position[i] for i in range(3)]
            for name, e in placed.items()
        }
        self.definitions = tuple(placed.get(e.entity_id, e) for e in selected)

        self.definitions, decoys = basket_decoys(self.definitions, self.rng, self.config)
        self.basket = next(e for e in self.definitions if e.entity_id == "basket")
        self.launcher = next(e for e in self.definitions if e.entity_id == "launcher")
        low, high = self.config.angle_range_rad
        initial = rng.uniform(low, high)
        shots = []
        previous = initial
        order = []
        span = high - low
        bands = (
            (low, low + 0.125 * span),
            (low + 0.4375 * span, low + 0.5625 * span),
            (high - 0.125 * span, high),
        )
        for i in range(self.config.shot_count):
            if i % 3 == 0:
                order = [0, 1, 2]
                rng.shuffle(order)
                if i and order[0] == shots[-1]["sector"]:
                    order[0], order[1] = order[1], order[0]
            sector = order[i % 3]
            a, b = bands[sector]
            candidates = [rng.uniform(a, b) for _ in range(40)]
            angle = next(
                (
                    v
                    for v in candidates
                    if i == 0 or abs(v - previous) >= self.config.minimum_angle_gap_rad
                ),
                max((a, b), key=lambda v: abs(v - previous)),
            )
            previous = angle
            direction = (-sin(angle), cos(angle))
            origin = self.launcher.position
            # Calibrate the usable window from a fully emerged 36 mm ball.
            outlet = self.config.outlet_front_local_y_m + 0.018
            position = [origin[j] + outlet * direction[j] for j in (0, 1)]
            bounds = self.config.pickup_bounds_xy_m
            distances = [
                (bounds[2 * j + int(direction[j] > 0)] - position[j]) / direction[j]
                for j in (0, 1)
                if abs(direction[j]) > 1e-8
            ]
            distance = min(d for d in distances if d > 0)
            calibrated_speed = min(
                self.config.launch_speed_m_s,
                distance * 0.025 / -expm1(-0.025 * self.config.nominal_window_s),
            )
            # A cosine taper speeds up central directions without a zone boundary jump.
            centre_distance = abs(angle - (low + high) / 2) / (0.125 * span)
            centre_weight = 0.5 * (1 + cos(pi * min(1.0, centre_distance)))
            speed_multiplier = 1 + self.config.get("center_speed_boost", 0.0) * centre_weight
            calibrated_speed *= speed_multiplier
            shots.append(
                {
                    "object_id": f"ball{i}",
                    "time_s": self.config.release_start_s + i * self.config.release_interval_s,
                    "angle_rad": angle,
                    "sector": sector,
                    "speed_m_s": calibrated_speed,
                    "speed_multiplier": speed_multiplier,
                }
            )
        self.sampled = {
            "seed": seed,
            "selected_asset_paths": dict(self.selected_asset_paths),
            "initial_positions_m": dict(self.initial_positions),
            "position_offsets_m": dict(self.position_offsets),
            "layout_sample_attempts": attempt + 1,
            "initial_yaw_rad": initial,
            "shots": shots,
            "ball_rigid_properties": {f"ball{i}": {"linear_damping": 0.025} for i in range(5)},
            "decoys": decoys,
        }
        self.definitions = tuple(
            replace(e, parameters={**e.parameters, "initial_angle_rad": initial})
            if e.entity_id == "launcher"
            else e
            for e in self.definitions
        )
        self.containment_points = {}
        self.reset_state()


def basket_xy_half_size(basket):
    w, x, y, z = basket.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
    yaw = atan2(2 * (w * z + x * y), 1 - 2 * (y**2 + z**2))
    hx, hy = basket.parameters["half_size"][:2]
    c, s = abs(cos(yaw)), abs(sin(yaw))
    return c * hx + s * hy, s * hx + c * hy


def basket_decoys(definitions, rng, config):
    settings = layout_clutter(_BASKET_LAYOUT_DEFAULTS, config.get("decoy_layout", {}))
    banks = [e for e in definitions if e.entity_id.startswith("decoy_")]
    ball = [e for e in banks if e.entity_id.startswith("decoy_ball")]
    items = [e for e in banks if e.entity_id.startswith("decoy_item")]
    for pool, bounds in ((ball, settings.ball_count), (items, settings.item_count)):
        if not 0 <= bounds[0] <= bounds[1] <= len(pool):
            raise ValueError("basket decoy count exceeds declared asset bank")
    selected = [
        choose_clutter(e, rng)
        for e in rng.sample(ball, rng.randint(*settings.ball_count))
        + rng.sample(items, rng.randint(*settings.item_count))
    ]
    selected.sort(
        key=lambda e: (
            not e.entity_id.startswith("decoy_ball"),
            -max(e.parameters["half_size"][:2]),
        )
    )
    base = [e for e in definitions if not e.entity_id.startswith("decoy_")]
    basket = next(e for e in base if e.entity_id == "basket")
    launcher = next(e for e in base if e.entity_id == "launcher")
    boxes = [(basket.position[:2], basket_xy_half_size(basket))]
    # The launcher sweeps: reserve its full XY circumradius, not just its unrotated box.
    sweep_radius = sqrt(sum(v * v for v in launcher.parameters["half_size"][:2]))
    boxes.append((launcher.position[:2], (sweep_radius, sweep_radius)))
    basket_half_y = boxes[0][1][1]
    for _layout_attempt in range(64):
        occupied = list(boxes)
        placed = []
        for e in selected:
            h = e.parameters["half_size"]
            half = (h[0], h[1])
            is_ball = e.entity_id.startswith("decoy_ball")
            for _ in range(1000):
                margin = (
                    settings.ball_negative_x_margin_m if is_ball else settings.negative_x_margin_m
                )
                xlo, xhi = settings.x_bounds_m[0] + h[0] + margin, settings.x_bounds_m[1] - h[0]
                ylo, yhi = settings.y_bounds_m[0] + h[1], settings.y_bounds_m[1] - h[1]
                if is_ball:
                    # Keep decoy balls beside the basket, outside the firing corridor.
                    xlo = max(xlo, basket.position[0] - settings.ball_side_spread_m)
                    xhi = min(xhi, basket.position[0] + settings.ball_side_spread_m)
                    ylo = max(
                        ylo, basket.position[1] + basket_half_y + h[1] + settings.ball_side_gap_m[0]
                    )
                    yhi = min(
                        yhi, basket.position[1] + basket_half_y + h[1] + settings.ball_side_gap_m[1]
                    )
                if xlo > xhi or ylo > yhi:
                    break
                x, y = Region2D(xlo, xhi, ylo, yhi).sample_xy(rng)
                angle = max(abs(v) for v in config.angle_range_rad)
                fan_width = max(0, y + h[1] - launcher.position[1]) * tan(angle)
                fan_left, fan_right = (
                    launcher.position[0] - fan_width,
                    launcher.position[0] + fan_width,
                )
                outside_fan = (
                    x + h[0] + settings.launch_clearance_m < fan_left
                    or x - h[0] - settings.launch_clearance_m > fan_right
                )
                if not outside_fan or clutter_overlaps(
                    (x, y), half, occupied, settings.object_clearance_m
                ):
                    continue
                e = replace(
                    e, position=(x, y, config.table_z_m + h[2] + settings.spawn_clearance_m)
                )
                placed.append(e)
                occupied.append(((x, y), half))
                break
            else:
                break
            if len(placed) == 0 or placed[-1].entity_id != e.entity_id:
                break
        if len(placed) == len(selected):
            return tuple(base + placed), record_clutter(placed)
    raise ValueError("Unable to place basket-side decoys outside the launcher sweep and firing fan")


def _basket_guard_z(scene, dt):
    if not hasattr(scene, "get"):
        return None
    pos = substep_local_position(scene, "basket", dt)
    return None if pos is None else float(pos[2])


def _extract_basket_pose(entity, ox=0.0, oy=0.0, oz=0.0):
    p = entity["position"]
    r = entity["rotation"]
    return (
        (float(p[0]) - ox, float(p[1]) - oy, float(p[2]) - oz),
        (
            (float(r[0][0]), float(r[0][1]), float(r[0][2])),
            (float(r[1][0]), float(r[1][1]), float(r[1][2])),
            (float(r[2][0]), float(r[2][1]), float(r[2][2])),
        ),
    )


def _read_ball_pos_vel(obj, dt, ox, oy, oz):
    body = getattr(obj, "body", None)
    idx = getattr(obj, "body_index", 0)
    if (
        body is not None
        and getattr(body, "_ruabench_batched", False)
        and (
            not getattr(body, "_ruabench_refresh_batched_wrench_pose", False)
            or (
                getattr(body, "root_physx_view", None) is not None
                and getattr(body, "device", None) == "cpu"
            )
        )
    ):
        view = getattr(body, "root_physx_view", None)
        if view is not None:
            tf, vel = live_kinematics(body, view, idx)
            return (
                (float(tf[0]) - ox, float(tf[1]) - oy, float(tf[2]) - oz),
                (float(vel[0]), float(vel[1]), float(vel[2])),
            )
    pos, _, _, lin, _ = obj.read_substep_kinematics(dt)
    return (
        (float(pos[0]) - ox, float(pos[1]) - oy, float(pos[2]) - oz),
        (float(lin[0]), float(lin[1]), float(lin[2])),
    )


def _read_native_basket_pose(scene, dt):
    if not hasattr(scene, "get") or getattr(scene, "loader", None) is None:
        return None
    try:
        basket = scene.get("basket")
    except KeyError:
        return None
    if basket is None:
        return None
    ox, oy, oz = getattr(scene.loader, "offset", (0.0, 0.0, 0.0))
    if getattr(basket, "body", None) is None:
        if not callable(getattr(basket, "get_state", None)):
            return None
        return _extract_basket_pose(basket.get_state(), ox, oy, oz)
    if not callable(getattr(basket, "read_substep_kinematics", None)):
        return None
    pos, _, rot, _, _ = basket.read_substep_kinematics(dt)
    return (
        (float(pos[0]) - ox, float(pos[1]) - oy, float(pos[2]) - oz),
        (
            (float(rot[0][0]), float(rot[0][1]), float(rot[0][2])),
            (float(rot[1][0]), float(rot[1][1]), float(rot[1][2])),
            (float(rot[2][0]), float(rot[2][1]), float(rot[2][2])),
        ),
    )


def _read_single_ball_native(obj, dt, robot_state, ox, oy, oz):
    pos, vel = _read_ball_pos_vel(obj, dt, ox, oy, oz)
    half = getattr(obj, "_cached_half_size", None)
    if half is None:
        half = obj.spec.parameters["half_size"]
    radius = float(half[0]) if hasattr(half, "__getitem__") else float(half)
    if getattr(obj, "dexterous_contact_arms", None):
        contact, support = obj.read_substep_contacts(robot_state)
        sup_vec = support.get("basket")
        basket_sup_n = float(hypot(*sup_vec)) if sup_vec is not None else 0.0
    else:
        contact = obj.read_substep_contact_force(robot_state)
        basket_sup_n = float(obj.read_substep_support_contact("basket", robot_state))
    grasped = bool(is_contact_grasped(contact))
    grasp_n = float(grasp_contact_n(contact))
    max_hand_n = float(max_hand_contact_n(contact))
    robot_n = float((contact or {}).get("robot_n", 0.0))
    return (pos, vel, radius, grasped, grasp_n, max_hand_n, robot_n, basket_sup_n)


def _extract_single_ball_from_state(ent):
    p = ent["position"]
    v = ent["velocity"]
    half = ent["half_size"]
    radius = float(half[0]) if hasattr(half, "__getitem__") else float(half)
    grasped = bool(ent.get("grasped", False))
    force = ent.get("contact_force_n") or {}
    grasp_n = float(grasp_contact_n(force))
    max_hand_n = float(max_hand_contact_n(force))
    robot_n = float(force.get("robot_n", 0.0))
    basket_sup_n = float((ent.get("support_contact_n") or {}).get("basket", 0.0))
    return (
        (float(p[0]), float(p[1]), float(p[2])),
        (float(v[0]), float(v[1]), float(v[2])),
        radius,
        grasped,
        grasp_n,
        max_hand_n,
        robot_n,
        basket_sup_n,
    )


def _build_single_terminal_state(now, basket_pose, active_names, live_indices, balls):
    bpos, brot = basket_pose
    entities = {"basket": {"position": bpos, "rotation": brot}}
    for j in live_indices:
        pos, vel, radius, grasped, grasp_n, max_hand_n, robot_n, basket_sup_n = balls[j]
        entities[active_names[j]] = {
            "position": pos,
            "velocity": vel,
            "half_size": (radius, radius, radius),
            "grasped": grasped,
            "contact_force_n": {
                "engagement_n": grasp_n,
                "hand_max_n": max_hand_n,
                "robot_n": robot_n,
            },
            "support_contact_n": {"basket": basket_sup_n},
        }
    return {"sim_time_s": now, "entities": entities}
