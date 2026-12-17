"""Common recovery behavior and containment geometry for basket tasks."""

from math import atan2, log1p, sqrt

from ruabench.core.config import as_float, as_vec
from ruabench.env.scene.scene_types import BodyReleaseCommand, JointAngleCommand
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.dwell import duration_reached
from ruabench.task.shared.predicates import grasp_contact_n, max_hand_contact_n
from ruabench.task.shared.scoring import WeightedSubtaskScore


def inside_polygon(point, polygon, tolerance=1e-8):
    signs = [
        (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
        for a, b in zip(polygon, (*polygon[1:], polygon[0]))
    ]
    return all(v >= -tolerance for v in signs) or all(v <= tolerance for v in signs)


def exit_time(point, velocity, polygon, damping):
    if not inside_polygon(point, polygon):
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


class BasketRecoveryBase(WeightedSubtaskScore, BaseTask):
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
        try:
            as_float(c.get("center_speed_boost", 0.0), "centre speed boost", non_negative=True)
        except ValueError:
            raise ValueError("centre speed boost must be finite and nonnegative") from None
        try:
            jitter = as_vec(tuple(c.get("initial_position_jitter_xy_m", (0.0, 0.0))), 2, "jitter")
            if min(jitter) < 0:
                raise ValueError
        except (TypeError, ValueError):
            raise ValueError("initial XY jitter requires two finite nonnegative ranges") from None
        if (
            c.timeout_s
            != c.release_start_s + (c.shot_count - 1) * c.release_interval_s + c.last_recovery_s
        ):
            raise ValueError("round deadline must include the final recovery window")

    def reset_state(self):
        self._basket_lost = False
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

    def step_substep_events(self, scene, dt, sim_time_s):
        from ruabench.task.shared.substep_guards import check_substep_min_z

        if not self._basket_lost:
            self._basket_lost = check_substep_min_z(scene, ("basket",), 0.6, dt) is not None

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
        self.observe_released_balls(state, self.released - newly_released)
        return tuple(commands)

    def observe_released_balls(self, state, names):
        for name in names:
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

    def basket_bounds(self, state, item_id):
        obj, basket = state["entities"][item_id], state["entities"]["basket"]
        delta = [obj["position"][i] - basket["position"][i] for i in range(3)]
        local = [sum(basket["rotation"][k][i] * delta[k] for k in range(3)) for i in range(3)]
        radius = obj["half_size"][0]
        return [v - radius for v in local], [v + radius for v in local]

    _basket_bounds = basket_bounds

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
        lost = getattr(self, "_basket_lost", False)
        complete = (
            not lost
            and self.since is not None
            and duration_reached(now - self.since, self.config.required_dwell_s)
        )
        checks = {f"R{i}": len(stable) >= i for i in range(1, 4)}
        checks["R4"] = complete
        # Preserve the existing success-before-failure precedence.
        failure = ""
        if not complete:
            if self.config.shot_count - len(self.missed) < self.config.required_count:
                failure = "insufficient_remaining_balls"
            elif now >= self.config.timeout_s:
                failure = "round_finished"
            elif lost or state["entities"]["basket"]["position"][2] < 0.6:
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


BASKET_LAYOUT_DEFAULTS = {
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
