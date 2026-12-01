from dataclasses import replace
from math import atan2, cos, expm1, isfinite, log1p, pi, sin, sqrt, tan

from rbench.env.scene.scene_types import BodyReleaseCommand, JointAngleCommand, configured_entities
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.clutter import _choose, _layout, _overlaps, _record
from rbench.task.shared.predicates import grasp_contact_n, max_hand_contact_n
from rbench.task.shared.subtask_score import WeightedSubtaskScore

__all__ = ["BasketRecoveryTask", "_exit_time"]

# Timed, independently aimed tabletop projectiles with physical recovery.


def _inside_polygon(point, polygon, tolerance=1e-8):
    signs = [
        (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
        for a, b in zip(polygon, (*polygon[1:], polygon[0]))
    ]
    return all(v >= -tolerance for v in signs) or all(v <= tolerance for v in signs)


def _exit_time(point, velocity, polygon, damping):
    if not _inside_polygon(point, polygon):
        return 0.0
    times = []
    for a, b in zip(polygon, (*polygon[1:], polygon[0])):
        edge = [b[i] - a[i] for i in (0, 1)]
        delta = [a[i] - point[i] for i in (0, 1)]
        det = velocity[0] * edge[1] - velocity[1] * edge[0]
        if abs(det) < 1e-10:
            continue
        t = (delta[0] * edge[1] - delta[1] * edge[0]) / det
        u = (delta[0] * velocity[1] - delta[1] * velocity[0]) / det
        if t > 1e-8 and -1e-8 <= u <= 1 + 1e-8:
            times.append(t)
    linear = min(times, default=float("inf"))
    if damping and damping * linear >= 1:
        return float("inf")
    return -log1p(-damping * linear) / damping if damping else linear


class BasketRecoveryTask(WeightedSubtaskScore, BaseTask):
    task_id = "BASKET-RECOVER-01"
    instruction = (
        "Catch at least three of the five balls released by the sweeping launcher, "
        "and place them in the basket before the round ends."
    )
    config_fields = frozenset(
        {
            "entities",
            "decoy_layout",
            "initial_position_jitter_xy_m",
            "shot_count",
            "required_count",
            "release_start_s",
            "release_interval_s",
            "last_recovery_s",
            "required_dwell_s",
            "timeout_s",
            "table_z_m",
            "angle_range_rad",
            "minimum_angle_gap_rad",
            "outlet_local_m",
            "outlet_front_local_y_m",
            "launch_speed_m_s",
            "center_speed_boost",
            "nominal_window_s",
            "pickup_bounds_xy_m",
            "intercept_lead_s",
            "initial_intercept_lead_s",
        }
    )

    def __init__(self, config):
        self.config = config
        self.sample_episode(self.configured_seed)

    def validate_config(self):
        super().validate_config()
        c = self.config
        if c.required_count != 3 or c.shot_count != 5:
            raise ValueError("basket recovery requires three recovered balls from five shots")
        if c.release_interval_s <= 0 or c.launch_speed_m_s <= 0:
            raise ValueError("launch speed and interval must be positive")
        if not isfinite(c.get("center_speed_boost", 0.0)) or c.get("center_speed_boost", 0.0) < 0:
            raise ValueError("centre speed boost must be finite and nonnegative")
        jitter = c.get("initial_position_jitter_xy_m", (0.0, 0.0))
        if len(jitter) != 2 or any(not isfinite(v) or v < 0 for v in jitter):
            raise ValueError("initial XY jitter requires two finite nonnegative ranges")
        if (
            c.timeout_s
            != c.release_start_s + (c.shot_count - 1) * c.release_interval_s + c.last_recovery_s
        ):
            raise ValueError("round deadline must include the final recovery window")

    def sample_episode(self, seed):
        self.begin_episode(seed)
        rng = self.rng
        source = configured_entities(self.task_id, self.config.entities)
        rng = self.rng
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
        rng = self.rng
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
            q = basket.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
            yaw = atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
            half = basket.parameters["half_size"]
            hx = abs(cos(yaw)) * half[0] + abs(sin(yaw)) * half[1]
            hy = abs(sin(yaw)) * half[0] + abs(cos(yaw)) * half[1]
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

    def reset_state(self):
        self.released = set()
        self.missed = set()
        self.caught = set()
        self.stable_since = {}
        self.since = None
        self.release_events = []

    def build_scene(self, builder):
        for e in self.definitions:
            builder.add(e)

    def reset(self, context, rng):
        self.reset_state()
        for e in self.definitions:
            if e.role in {"movable", "mechanism"}:
                context.set_initial_pose(
                    e.entity_id,
                    e.position,
                    e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )

    def head_angle(self, now):
        # Between emission headings, keep sweeping to an extreme before returning.
        knots = [(0, self.sampled["initial_yaw_rad"])]
        low, high = self.config.angle_range_rad
        for i, s in enumerate(self.sampled["shots"]):
            if i:
                prev = self.sampled["shots"][i - 1]
                extreme = high if prev["angle_rad"] < 0 else low
                knots.append(((prev["time_s"] + s["time_s"]) / 2, extreme))
            knots.append((s["time_s"], s["angle_rad"]))
        knots.append((self.config.timeout_s, low if knots[-1][1] > 0 else high))
        for (t0, a0), (t1, a1) in zip(knots, knots[1:]):
            if now <= t1:
                u = max(0, min(1, (now - t0) / (t1 - t0)))
                u = u * u * (3 - 2 * u)
                return a0 + (a1 - a0) * u
        return knots[-1][1]

    def update(self, state, dt):
        now = state["sim_time_s"]
        commands = [JointAngleCommand("launcher", self.head_angle(now))]
        newly_released = set()
        for s in self.sampled["shots"]:
            name = s["object_id"]
            if name in self.released or now < s["time_s"]:
                continue
            # Use the measured physical head direction, not its commanded target.
            head = state["entities"]["launcher"]
            r = head["rotation"]
            local = self.config.outlet_local_m
            pos = tuple(
                head["position"][i] + sum(r[i][j] * local[j] for j in range(3)) for i in range(3)
            )
            v = tuple(s["speed_m_s"] * r[i][1] if i < 2 else 0.0 for i in range(3))
            radius = state["entities"][name]["half_size"][0]
            commands.append(BodyReleaseCommand(name, pos, v, (-v[1] / radius, v[0] / radius, 0.0)))
            self.released.add(name)
            newly_released.add(name)
            self.release_events.append(
                {
                    "object_id": name,
                    "time_s": now,
                    "position_m": pos,
                    "linear_m_s": v,
                    "actual_angle_rad": atan2(-r[0][1], r[1][1]),
                }
            )
        for name in self.released - newly_released:
            obj = state["entities"][name]
            force = obj.get("contact_force_n") or {}
            if obj.get("grasped", False) and grasp_contact_n(force) > 0.1:
                self.caught.add(name)
            if name in self.missed or self.recovered(state, name):
                continue
            if (
                not obj.get("grasped", False)
                and not (name in self.caught and self.above_receiver(state, name))
                and (
                    obj["position"][2] < 0.6
                    or any(
                        not self.config.pickup_bounds_xy_m[2 * i]
                        <= obj["position"][i]
                        <= self.config.pickup_bounds_xy_m[2 * i + 1]
                        for i in (0, 1)
                    )
                )
            ):
                self.missed.add(name)
        return tuple(commands)

    def _basket_bounds(self, state, item_id):
        obj, basket = state["entities"][item_id], state["entities"]["basket"]
        delta = [obj["position"][i] - basket["position"][i] for i in range(3)]
        local = [sum(basket["rotation"][k][i] * delta[k] for k in range(3)) for i in range(3)]
        radius = obj["half_size"][0]
        return [v - radius for v in local], [v + radius for v in local]

    def contains(self, state, item_id):
        lower, upper = self._basket_bounds(state, item_id)
        inside = self.basket.parameters["interior_half_size"]
        return (
            all(-inside[i] - 0.002 <= lower[i] and upper[i] <= inside[i] + 0.002 for i in (0, 1))
            and lower[2] >= self.basket.parameters["support_height_m"] - 0.004
            and upper[2] <= inside[2] + 0.01
        )

    def basket_ready(self, state):
        basket = state["entities"]["basket"]
        return (
            basket["rotation"][2][2] > 0.97
            and abs(basket["position"][2] - self.config.table_z_m) < 0.005
        )

    def above_receiver(self, state, name):
        lower, upper = self._basket_bounds(state, name)
        half = self.basket.parameters["interior_half_size"]
        return (
            all(-half[i] <= lower[i] and upper[i] <= half[i] for i in (0, 1))
            and lower[2] >= self.basket.parameters["support_height_m"] - 0.004
        )

    def recovered(self, state, name):
        if (
            name not in {shot["object_id"] for shot in self.sampled["shots"]}
            or name not in self.released
            or name in self.missed
            or name not in self.caught
        ):
            return False
        obj = state["entities"][name]
        f = obj.get("contact_force_n") or {}
        return (
            self.contains(state, name)
            and obj.get("support_contact_n", {}).get("basket", 0) > 0.03
            and not obj.get("grasped", False)
            and f.get("robot_n", 0) < 0.05
            and max_hand_contact_n(f) < 0.1
            and sqrt(sum(v * v for v in obj["velocity"])) < 0.035
        )

    def urgency(self, state, name):
        obj = state["entities"][name]
        b = self.config.pickup_bounds_xy_m
        polygon = ((b[0], b[2]), (b[1], b[2]), (b[1], b[3]), (b[0], b[3]))
        return _exit_time(obj["position"], obj["velocity"], polygon, 0.025)

    def intercept_horizon(self, state):
        height = state["robot"]["finger_mid_position"][2]
        return (
            self.config.initial_intercept_lead_s
            if height > self.config.table_z_m + 0.20
            else self.config.intercept_lead_s
        )

    def expert_targets(self, selector, state, completed, context):
        if selector != "launched_balls":
            return super().expert_targets(selector, state, completed, context)
        targets = []
        for n in sorted(
            self.released - self.missed - set(completed), key=lambda n: self.urgency(state, n)
        ):
            if self.recovered(state, n):
                continue
            obj = state["entities"][n]
            front = self.config.outlet_front_local_y_m
            if front is not None:
                head = state["entities"]["launcher"]
                local_y = sum(
                    (obj["position"][i] - head["position"][i]) * head["rotation"][i][1]
                    for i in range(3)
                )
                # Keep the gripper outside the housing while the ball exits.
                if local_y - obj["half_size"][0] <= front + 0.002:
                    continue
            if abs(obj["position"][2] - self.config.table_z_m - obj["half_size"][2]) > 0.012:
                continue
            horizon = min(self.intercept_horizon(state), 0.7 * self.urgency(state, n))
            lead = -expm1(-0.025 * horizon) / 0.025
            targets.append(
                {
                    "key": n,
                    "object_id": n,
                    "intercept_position_m": [
                        obj["position"][i] + obj["velocity"][i] * lead for i in (0, 1)
                    ]
                    + [obj["position"][2] + 0.038],
                    # Keep the open-finger corridor along the dominant rolling direction.
                    "gripper_yaw_rad": -1.5707963267948966,
                }
            )
        done = (
            len([n for n in self.released if self.recovered(state, n)])
            >= self.config.required_count
        )
        return targets, done or state["sim_time_s"] >= self.config.timeout_s

    def expert_target(self, name, state, context, step):
        if name == "recovery_slot":
            dest = dict(state["entities"]["basket"])
            count = sum(self.recovered(state, n) for n in self.released)
            local_offset = (-0.055, 0.0, 0.055)[min(2, count)]
            dest["placement_offset_m"] = [local_offset * dest["rotation"][i][0] for i in (0, 1)]
            return dest
        if name == "ball_lift":
            obj = state["entities"][step["object_id"]]
            return [*obj["position"][:2], self.config.table_z_m + 0.30]
        if name == "ball_intercept":
            obj = state["entities"][step["object_id"]]
            if sqrt(sum(v * v for v in obj["velocity"][:2])) < 0.01:
                return [*obj["position"][:2], obj["position"][2] + 0.04]
            key = "intercept_" + step["object_id"]
            cached = context.setdefault(
                key, {"point": list(step["position_m"]), "velocity": list(obj["velocity"][:2])}
            )
            before, current = cached["velocity"], obj["velocity"][:2]
            norms = sqrt(sum(v * v for v in before) * sum(v * v for v in current))
            passed = sum((obj["position"][i] - cached["point"][i]) * current[i] for i in (0, 1)) > 0
            if passed or (
                norms > 1e-8 and sum(a * b for a, b in zip(before, current)) / norms < 0.985
            ):
                drag = self.sampled["ball_rigid_properties"][step["object_id"]]["linear_damping"]
                horizon = min(
                    self.intercept_horizon(state), 0.7 * self.urgency(state, step["object_id"])
                )
                lead = -expm1(-drag * horizon) / drag if drag else horizon
                limits = self.config.pickup_bounds_xy_m
                cached["point"] = [
                    min(
                        limits[2 * i + 1] - 0.002,
                        max(limits[2 * i] + 0.002, obj["position"][i] + obj["velocity"][i] * lead),
                    )
                    for i in (0, 1)
                ] + [obj["position"][2] + 0.038]
                cached["velocity"] = list(current)
            return list(cached["point"])
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        if name == "ball_lifted":
            return (
                self.expert_condition("ball_held", state, context, condition)
                and state["entities"][condition["object_id"]]["position"][2]
                > self.config.table_z_m + self.basket.parameters["opening_z_m"] + 0.04
            )
        if name == "ball_stopped":
            obj = state["entities"][condition["object_id"]]
            return (
                self.expert_condition("ball_held", state, context, condition)
                and sqrt(sum(v * v for v in obj["velocity"])) < 0.01
                and sqrt(sum(v * v for v in obj["angular_velocity"][:2])) * obj["half_size"][0]
                < 0.015
            )
        if name in {"ball_held", "ball_lifted"}:
            obj = state["entities"][condition["object_id"]]
            forces = obj.get("contact_force_n") or {}
            return (
                obj.get("grasped", False)
                and min(forces.get("left_finger_n", 0), forces.get("right_finger_n", 0)) > 0.1
                and (name == "ball_held" or obj["position"][2] > self.config.table_z_m + 0.04)
            )
        if name == "intercept_ready":
            obj = state["entities"][condition["object_id"]]
            finger = state["robot"]["finger_mid_position"]
            delta = [obj["position"][i] - finger[i] for i in (0, 1)]
            velocity = obj["velocity"][:2]
            speed = sqrt(sum(v * v for v in velocity))
            if abs(finger[2] - obj["position"][2] - 0.04) > 0.003:
                return False
            if speed < 0.01:
                return sqrt(sum(v * v for v in delta)) < 0.008
            along = sum(delta[i] * velocity[i] for i in (0, 1)) / speed
            across = abs(delta[0] * velocity[1] - delta[1] * velocity[0]) / speed
            closing_distance = max(0, state["robot"]["finger_gap"] - 2 * obj["half_size"][0])
            lead = closing_distance / condition["closing_speed_m_s"]
            return -speed * lead <= along <= 0.002 and across < 0.006
        if name == "recovered":
            return self.recovered(state, condition["object_id"])
        return super().expert_condition(name, state, context, condition)

    subtask_weights = {"R1": 30, "R2": 30, "R3": 30, "R4": 10}

    def check_subtasks(self, state):
        now = state["sim_time_s"]
        stable = sorted(name for name in self.released if self.recovered(state, name))
        self._score_metrics = {
            "released_count": len(self.released),
            "recovered_count": len(stable),
            "recovered_ids": stable,
            "required_count": self.config.required_count,
            "missed_count": len(self.missed),
            "caught_count": len(self.caught),
        }
        enough = len(stable) >= self.config.required_count and self.basket_ready(state)
        self.since = (now if self.since is None else self.since) if enough else None
        complete = self.since is not None and now - self.since >= self.config.required_dwell_s
        checks = {f"R{i}": len(stable) >= i for i in range(1, 4)}
        checks["R4"] = complete
        # Preserve the existing success-before-failure precedence.
        failure = ""
        if not complete:
            if self.config.shot_count - len(self.missed) < self.config.required_count:
                failure = "insufficient_remaining_balls"
            elif now >= self.config.timeout_s:
                failure = "round_finished"
            elif state["entities"]["basket"]["position"][2] < 0.6:
                failure = "basket_lost"
        return checks, failure

    def verify(self, state, checked):
        checks, failure = checked
        if checks["R4"]:
            return TaskStatus.SUCCESS, "three_balls_recovered"
        return (TaskStatus.FAILURE, failure) if failure else (TaskStatus.RUNNING, "")

    def state_fields(self):
        return {
            "launcher_recovery": {
                "released": sorted(self.released),
                "missed": sorted(self.missed),
                "caught": sorted(self.caught),
                "release_events": list(self.release_events),
            }
        }

    def video_labels(self, state):
        count = sum(self.recovered(state, n) for n in self.released)
        next_time = next(
            (s["time_s"] for s in self.sampled["shots"] if s["object_id"] not in self.released),
            None,
        )
        return (
            f"Catch 3 of 5 balls and place in basket | t={state['sim_time_s']:.1f}s",
            f"Released: {len(self.released)}/5 | Caught: {len(self.caught)} | In basket: {count}/3 | Missed: {len(self.missed)}",
            f"Next release: {next_time if next_time is not None else 'none'}s | Round deadline: 53s",
        )


_BASKET_LAYOUT_DEFAULTS = {
    "ball_count": [2, 2],
    "ball_negative_x_margin_m": 0.08,
    "item_count": [3, 4],
    "launch_clearance_m": 0.04,
    "ball_side_gap_m": [0.025, 0.10],
    "ball_side_spread_m": 0.065,
    "negative_x_margin_m": 0.005,
    "object_clearance_m": 0.02,
    "spawn_clearance_m": 0.0005,
    "x_bounds_m": [-0.4, 0.35],
    "y_bounds_m": [-0.45, 0.46],
}


def basket_decoys(definitions, rng, config):
    settings = _layout(_BASKET_LAYOUT_DEFAULTS, config.get("decoy_layout", {}))
    banks = [e for e in definitions if e.entity_id.startswith("decoy_")]
    ball = [e for e in banks if e.entity_id.startswith("decoy_ball")]
    items = [e for e in banks if e.entity_id.startswith("decoy_item")]
    for pool, bounds in ((ball, settings.ball_count), (items, settings.item_count)):
        if not 0 <= bounds[0] <= bounds[1] <= len(pool):
            raise ValueError("basket decoy count exceeds declared asset bank")
    selected = [
        _choose(e, rng)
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
    q = basket.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
    yaw = atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    h = basket.parameters["half_size"]
    boxes = [
        (
            basket.position[:2],
            (
                abs(cos(yaw)) * h[0] + abs(sin(yaw)) * h[1],
                abs(sin(yaw)) * h[0] + abs(cos(yaw)) * h[1],
            ),
        )
    ]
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
                x, y = rng.uniform(xlo, xhi), rng.uniform(ylo, yhi)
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
                if not outside_fan or _overlaps(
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
            return tuple(base + placed), _record(placed)
    raise ValueError("Unable to place basket-side decoys outside the launcher sweep and firing fan")
