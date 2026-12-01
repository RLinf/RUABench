from dataclasses import replace
from math import cos, dist, pi, sin, sqrt

from rbench.env.scene.objects import _rotation_matrix
from rbench.env.scene.scene_types import BodyWrenchCommand, VisualCommand
from rbench.task.base import ContinuousTask as ContinuousTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.clutter import _lid_wind_clutter_footprint, overlaps
from rbench.task.shared.clutter import add_clutter as add_clutter
from rbench.task.shared.cumulative_score import CumulativeSubtaskScore
from rbench.task.shared.predicates import speed as speed

__all__ = [
    "COVERAGE_RADIUS_FRACTION",
    "SCREEN_UP_COSINE_MIN",
    "WindShieldTask",
    "coverage",
    "coverage_samples",
    "sample_separated_lateral",
    "small_panel_separation_guard",
]

# Keep balls in place with a released shield under a bounded wind model.


COVERAGE_RADIUS_FRACTION = 0.65
SCREEN_UP_COSINE_MIN = 0.98
ROBOT_BALL_FORCE_TOLERANCE_N = 1e-6


def sample_separated_lateral(rng, bounds, gap, previous):
    """Sample admissible intervals directly even when the feasible strip is narrow."""
    intervals = [tuple(bounds)]
    exclusions = [(value - gap, value + gap) for value in previous]
    if gap and not previous:
        exclusions = [(-gap / 2, gap / 2)]
    for low, high in exclusions:
        intervals = [
            part
            for a, b in intervals
            for part in ((a, min(b, low)), (max(a, high), b))
            if part[1] > part[0]
        ]
    if not intervals:
        raise ValueError("ball lateral range has no separated placement")
    low, high = rng.choices(intervals, weights=[b - a for a, b in intervals])[0]
    return rng.uniform(low, high)


def small_panel_separation_guard(blocking_boxes, ball_radii, displacement_limit_m, margin_m):
    """Bound all accepted upright poses, full yaw and allowed ball displacement."""
    if not blocking_boxes or len(ball_radii) != 2 or margin_m <= 0:
        raise ValueError(
            "small-panel separation requires blocking bounds, two balls and a positive margin"
        )
    low = [min(box[0][i] for box in blocking_boxes) for i in range(3)]
    high = [max(box[1][i] for box in blocking_boxes) for i in range(3)]
    dx, dy, height = [high[i] - low[i] for i in range(3)]
    # For any horizontal world direction, local vertical contribution is bounded
    # by sin(tilt); the local horizontal contribution cannot exceed the diagonal.
    span = sqrt(dx * dx + dy * dy) + height * sqrt(1 - SCREEN_UP_COSINE_MIN**2)
    ray_offsets = COVERAGE_RADIUS_FRACTION * sum(ball_radii)
    return {
        "small_panel_span_bound_m": span,
        "ray_offset_sum_m": ray_offsets,
        "allowed_gap_reduction_m": 2 * displacement_limit_m,
        "margin_m": margin_m,
        "required_initial_gap_m": span + ray_offsets + 2 * displacement_limit_m + margin_m,
        "screen_up_cosine_min": SCREEN_UP_COSINE_MIN,
    }


def coverage(shield, target, blocking_boxes, radius_m, wind_direction_xy, max_distance_m=0.8):
    """Sample five upstream rays against the actual wind-blocking panel."""
    return (
        sum(
            coverage_samples(
                shield, target, blocking_boxes, radius_m, wind_direction_xy, max_distance_m
            )
        )
        / 5
    )


def coverage_samples(
    shield, target, blocking_boxes, radius_m, wind_direction_xy, max_distance_m=0.8
):
    return list(
        _coverage_hits(shield, target, blocking_boxes, radius_m, wind_direction_xy, max_distance_m)
    )


def _coverage_hits(shield, target, blocking_boxes, radius_m, wind_direction_xy, max_distance_m=0.8):
    rotation = shield["rotation"]
    position = shield["position"]
    offset = radius_m * COVERAGE_RADIUS_FRACTION
    dx, dy = wind_direction_xy[:2]
    dz_wind = wind_direction_xy[2] if len(wind_direction_xy) == 3 else 0
    horizontal = sqrt(dx * dx + dy * dy)
    lateral_axis = (-dy / horizontal, dx / horizontal, 0) if horizontal > 1e-10 else (1, 0, 0)
    vertical_axis = (
        dy * lateral_axis[2] - dz_wind * lateral_axis[1],
        dz_wind * lateral_axis[0] - dx * lateral_axis[2],
        dx * lateral_axis[1] - dy * lateral_axis[0],
    )
    direction = [
        -dx * rotation[0][i] - dy * rotation[1][i] - dz_wind * rotation[2][i] for i in range(3)
    ]
    for lateral, dz in ((0, 0), (-offset, 0), (offset, 0), (0, -offset), (0, offset)):
        point = [
            target[i] + lateral * lateral_axis[i] + dz * vertical_axis[i] - position[i]
            for i in range(3)
        ]
        local = [
            sum((row0 * point[0], row1 * point[1], row2 * point[2]))
            for row0, row1, row2 in zip(*rotation)
        ]
        for lower, upper in blocking_boxes:
            near, far = 0.0, max_distance_m
            for value, delta, lo, hi in zip(local, direction, lower, upper):
                if abs(delta) < 1e-10:
                    if not lo <= value <= hi:
                        far = -1
                        break
                else:
                    a, b = (lo - value) / delta, (hi - value) / delta
                    if b < a:
                        a, b = b, a
                    near, far = max(near, a), min(far, b)
                    if near > far:
                        break
            if far >= near:
                yield True
                break
        else:
            yield False


class WindShieldTask(CumulativeSubtaskScore, ContinuousTask):
    sample_asset_choices = False

    task_id = "WIND-SHIELD-01"
    instruction = (
        "Choose and position a suitable screen to keep both balls at their initial positions when the fan starts. "
        "Any change in the position of either ball during the episode fails the task."
    )
    config_fields = ContinuousTask.config_fields | {
        "ball_ids",
        "ball_displacement_limit_m",
        "wind_start_s",
        "wind_field",
        "ball_spawn",
        "table_bounds_xy_m",
        "floor_z_m",
        "panel_spawn",
    }

    def sample_episode(self, seed):
        super().sample_episode(seed)
        # Fan housing, guard and base form one free body. The rotor remains
        # collision-free visual geometry, so starting it cannot propel the fan.
        self.definitions = tuple(
            replace(
                e,
                parameters={
                    **e.parameters,
                    "mass_kg": 1.2,
                    "rigid_properties": {
                        "create_body": True,
                        "preserve_authored_colliders": True,
                        "linear_damping": 0.5,
                        "angular_damping": 1.0,
                    },
                    "solver_position_iteration_count": 16,
                    "solver_velocity_iteration_count": 4,
                    "physics_material": {
                        "static_friction": 0.6,
                        "dynamic_friction": 0.5,
                        "restitution": 0,
                    },
                    "support_contacts": ["table_support"],
                    "robot_contact": True,
                },
            )
            if e.entity_id == "fan"
            else e
            for e in self.definitions
        )
        specs = {e.entity_id: e for e in self.definitions}
        self.blocking_boxes = specs["shield"].parameters["wind_blocking_boxes_m"]
        fan = specs["fan"]
        self.sampled["selected_assets"] = {
            e.entity_id: {"asset_id": e.asset_id, "usd_path": e.parameters.get("usd_path")}
            for e in self.definitions
            if e.entity_id in {"fan", "shield", *self.config.ball_ids}
        }
        self.rotor = fan.parameters["fan_rotor"]
        self.rotor_pivot = fan.parameters.get("fan_rotor_pivot_m", (0, 0, 0))
        outlet = self.outlet_local = fan.parameters["wind_outlet"]
        rotation = _rotation_matrix(fan.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        self.outlet = [
            fan.position[i] + sum(rotation[i][j] * outlet["position_m"][j] for j in range(3))
            for i in range(3)
        ]
        direction = [
            sum(rotation[i][j] * outlet["direction"][j] for j in range(3)) for i in range(3)
        ]
        length = sqrt(sum(v * v for v in direction))
        self.jet_direction = [v / length for v in direction]
        if abs(self.jet_direction[2]) > 1e-6:
            raise ValueError("wind shield currently requires a horizontal outlet axis")
        self.wind_direction = self.jet_direction[:2]
        self.outlet_radius = outlet["radius_m"]
        positions = {}
        spawn = self.config.ball_spawn
        xmin, xmax, ymin, ymax = self.config.table_bounds_xy_m
        gap = spawn.get("minimum_lateral_separation_m", 0)
        guard = None
        if "small_shield" in specs:
            guard = small_panel_separation_guard(
                specs["small_shield"].parameters["wind_blocking_boxes_m"],
                [specs[key].parameters["half_size"][0] for key in self.config.ball_ids],
                self.config.ball_displacement_limit_m,
                spawn.small_shield_separation_margin_m,
            )
            gap = max(gap, guard["required_initial_gap_m"])
            if gap > spawn.lateral_m[1] - spawn.lateral_m[0]:
                raise ValueError(
                    "ball lateral range cannot exclude the selected small panel with the required margin"
                )
            guard["effective_initial_gap_m"] = gap
        for name in self.config.ball_ids:
            radius = specs[name].parameters["half_size"][0]
            for _ in range(256):
                distance = self.rng.uniform(*spawn.distance_m)
                dx, dy = self.wind_direction
                previous = [
                    -(other[0] - self.outlet[0]) * dy + (other[1] - self.outlet[1]) * dx
                    for other in positions.values()
                ]
                lateral = sample_separated_lateral(self.rng, spawn.lateral_m, gap, previous)
                position = [
                    self.outlet[0] + dx * distance - dy * lateral,
                    self.outlet[1] + dy * distance + dx * lateral,
                    self.config.floor_z_m + radius,
                ]
                lateral_separated = all(
                    abs(-(position[0] - other[0]) * dy + (position[1] - other[1]) * dx) >= gap
                    for other in positions.values()
                )
                separated = all(
                    dist(position, other)
                    >= radius + specs[key].parameters["half_size"][0] + spawn.clearance_m
                    for key, other in positions.items()
                )
                if (
                    separated
                    and lateral_separated
                    and xmin + radius <= position[0] <= xmax - radius
                    and ymin + radius <= position[1] <= ymax - radius
                    and self.local_air_velocity(position) != (0, 0, 0)
                ):
                    positions[name] = position
                    break
            else:
                raise ValueError(
                    "ball spawn region cannot fit the protected balls inside the wind field"
                )
        self.definitions = tuple(
            replace(e, position=tuple(positions[e.entity_id])) if e.entity_id in positions else e
            for e in self.definitions
        )
        panel_settings = self.config.get("panel_spawn")
        if panel_settings:
            self.definitions, panel_poses = sample_panels(
                self.definitions,
                self.rng,
                panel_settings,
                dict(
                    outlet=self.outlet,
                    direction=self.wind_direction,
                    radius=self.outlet_radius,
                    spread=self.config.wind_field.spread,
                    length=self.config.wind_field.length_m,
                ),
            )
            self.sampled["panel_poses"] = panel_poses
        self.definitions, clutter = add_clutter(
            self.definitions,
            self.rng,
            self.task_id,
            allowed=lambda rect: outside_wind(
                rect,
                **dict(
                    outlet=self.outlet,
                    direction=self.wind_direction,
                    radius=self.outlet_radius,
                    spread=self.config.wind_field.spread,
                    length=self.config.wind_field.length_m,
                ),
            ),
        )
        self.origins = {e.entity_id: e.position for e in self.definitions}
        self.shield_ids = tuple(
            e.entity_id for e in self.definitions if "wind_blocking_boxes_m" in e.parameters
        )
        self.shield_boxes = {
            e.entity_id: e.parameters["wind_blocking_boxes_m"]
            for e in self.definitions
            if e.entity_id in self.shield_ids
        }
        self.sampled["desk_clutter"] = clutter
        self.sampled["ball_positions_m"] = positions
        if guard is not None:
            a, b = [positions[key] for key in self.config.ball_ids]
            dx, dy = self.wind_direction
            actual_gap = abs(-(a[0] - b[0]) * dy + (a[1] - b[1]) * dx)
            guard["actual_initial_gap_m"] = actual_gap
            guard["remaining_margin_m"] = (
                actual_gap
                - guard["allowed_gap_reduction_m"]
                - guard["ray_offset_sum_m"]
                - guard["small_panel_span_bound_m"]
            )
            if guard["remaining_margin_m"] < guard["margin_m"]:
                raise ValueError("sampled balls violate the small-panel exclusion margin")
            self.sampled["small_panel_separation"] = guard

    def local_air_velocity(self, position):
        field = self.config.wind_field
        delta = [position[i] - self.outlet[i] for i in range(3)]
        axial = sum(delta[i] * self.jet_direction[i] for i in range(3))
        if not 0 < axial < field.length_m:
            return (0, 0, 0)
        radial = sqrt(max(0, sum(v * v for v in delta) - axial * axial))
        radius = self.outlet_radius + field.spread * axial
        if radial >= radius:
            return (0, 0, 0)
        speed = (
            field.speed_m_s
            * (1 - (radial / radius) ** 4)
            / (1 + (axial / field.decay_length_m) ** 2)
        )
        return tuple(speed * value for value in self.jet_direction)

    def update_fan_pose(self, fan):
        """The outlet follows the measured housing pose after contact or tipping."""
        rotation = fan["rotation"]
        outlet = self.outlet_local
        self.outlet = [
            fan["position"][i] + sum(rotation[i][j] * outlet["position_m"][j] for j in range(3))
            for i in range(3)
        ]
        direction = [
            sum(rotation[i][j] * outlet["direction"][j] for j in range(3)) for i in range(3)
        ]
        length = sqrt(sum(v * v for v in direction))
        self.jet_direction = [v / length for v in direction]
        self.wind_direction = self.jet_direction[:2]

    def reset_state(self):
        self.wind_on = False
        self.manually_held = False
        self.ball_start_positions = None
        self.protected_since = {}
        self.reset_scores()
        self.ball_max_displacement = {name: 0.0 for name in self.config.ball_ids}
        self.process = {"wind_on": False, "protected": False, "coverage": [], "air_speed_m_s": []}

    def reset(self, context, rng):
        super().reset(context, rng)
        context.set_state_reader(self.read_ball_robot_contacts)

    def read_ball_robot_contacts(self, scene, entities, robot_state):
        for name in self.config.ball_ids:
            obj = scene.get(name)
            sensor = obj.contact
            if sensor is None:
                continue
            view = sensor.contact_physx_view
            forces, _, _, _, counts, starts = view.get_contact_data(dt=sensor._sim_physics_dt)
            row = obj.contact_index * sensor.num_bodies
            first_robot_link = view.filter_count - obj.robot_filter_count
            # Filters begin with the fingers and end with other robot links.
            # Sum magnitudes before taking the net force to detect opposing contacts.
            load = 0.0
            for index, (start, count) in enumerate(zip(starts[row].tolist(), counts[row].tolist())):
                if count and (index < 2 or index >= first_robot_link):
                    load += float(abs(forces[start : start + count]).sum())
            entities[name]["robot_contact_load_n"] = load

    def track_ball_displacement(self, state):
        if self.ball_start_positions is None:
            # The first task update sees the settled state before the first action.
            self.ball_start_positions = {
                name: tuple(state["entities"][name]["position"]) for name in self.config.ball_ids
            }
        for name, origin in self.ball_start_positions.items():
            distance = dist(state["entities"][name]["position"], origin)
            self.ball_max_displacement[name] = max(self.ball_max_displacement[name], distance)
        return any(
            distance > self.config.ball_displacement_limit_m
            for distance in self.ball_max_displacement.values()
        )

    def sample_wind(self, state):
        self.update_fan_pose(state["entities"]["fan"])
        self.wind_on = state["sim_time_s"] >= self.config.wind_start_s
        wind = {}
        for name in self.config.ball_ids:
            ball = state["entities"][name]
            position = ball["position"]
            ray_length = sum(
                (position[i] - self.outlet[i]) * self.jet_direction[i] for i in range(3)
            )
            hits = {
                key: coverage_samples(
                    state["entities"][key],
                    position,
                    self.shield_boxes[key],
                    ball["half_size"][0],
                    self.jet_direction,
                    max_distance_m=ray_length,
                )
                for key in self.shield_ids
                if ray_length > 0
            }
            shadow = sum(any(ray) for ray in zip(*hits.values())) / 5
            contributors = tuple(key for key, rays in hits.items() if any(rays))
            air = self.local_air_velocity(position) if self.wind_on else (0, 0, 0)
            wind[name] = air, shadow, contributors
        return wind

    def record_wind(self, state, wind, moved, origins):
        elapsed = max(0.0, state["sim_time_s"] - self.config.wind_start_s)
        angle = self.rotor["speed_rad_s"] * elapsed
        self.process = {
            "wind_on": self.wind_on,
            "coverage": [wind[name][1] for name in self.config.ball_ids],
            "air_speed_m_s": [
                sqrt(sum(v * v for v in wind[name][0])) for name in self.config.ball_ids
            ],
            "ball_displacement_m": [
                dist(state["entities"][name]["position"], origins[name])
                for name in self.config.ball_ids
            ],
            "ball_max_displacement_m": [
                self.ball_max_displacement[name] for name in self.config.ball_ids
            ],
            "ball_displacement_limit_m": self.config.ball_displacement_limit_m,
            "fan_angle_rad": angle,
            "fan_speed_rad_s": self.rotor["speed_rad_s"] if self.wind_on else 0,
        }
        self.process["protected"] = self.protection_ready(state, balls_moved=moved, wind=wind)
        return angle

    def update(self, state, dt):
        moved = self.track_ball_displacement(state)
        wind = self.sample_wind(state)
        angle = self.record_wind(state, wind, moved, self.ball_start_positions)
        half_angle = angle / 2
        sine = sin(half_angle)
        quaternion = (cos(half_angle), *(v * sine for v in self.rotor["axis"]))
        rotation = _rotation_matrix(quaternion)
        # Imported blade geometry is slightly offset from its authored origin.
        # Keep its hub fixed while rotating, rather than orbiting that origin.
        translation = tuple(
            self.rotor_pivot[i] - sum(rotation[i][j] * self.rotor_pivot[j] for j in range(3))
            for i in range(3)
        )
        commands = [
            VisualCommand(
                "fan", self.rotor["part_id"], orientation_wxyz=quaternion, translation=translation
            )
        ]
        for name, (air, shadow, _) in wind.items():
            ball = state["entities"][name]
            force = (0, 0, 0)
            if any(air):
                relative = [air[i] * (1 - shadow) - ball["velocity"][i] for i in range(3)]
                relative_speed = sqrt(sum(v * v for v in relative))
                radius = ball["half_size"][0]
                coefficient = (
                    0.5
                    * self.config.wind_field.air_density_kg_m3
                    * self.config.wind_field.drag_coefficient
                    * pi
                    * radius
                    * radius
                )
                force = tuple(coefficient * relative_speed * v for v in relative)
            commands.append(BodyWrenchCommand(name, force))
        return tuple(commands)

    def screen_released(self, state, name="shield"):
        shield = state["entities"][name]
        floor = state["entities"]["table_support"]["floor_z"]
        return (
            not shield.get("grasped", False)
            and (shield.get("contact_force_n") or {}).get("robot_n", 0) < 0.05
            and shield.get("support_contact_n", {}).get("table_support", 0) > 0.05
            and abs(shield["position"][2] - floor) < 0.006
            and shield["rotation"][2][2] > SCREEN_UP_COSINE_MIN
            and speed(shield) < 0.02
        )

    def screen_contributors_ready(self, state, contributors):
        return (
            bool(contributors)
            and all(self.screen_released(state, key) for key in contributors)
            and all(
                state["entities"][key].get("support_contact_n", {}).get(name, 0) < 0.02
                for key in contributors
                for name in self.config.ball_ids
            )
        )

    def protection_ready(self, state, *, balls_moved=None, wind=None):
        for name in self.config.ball_ids:
            ball = state["entities"][name]
            forces = ball.get("contact_force_n") or {}
            self.manually_held |= (
                ball.get("grasped", False)
                or max(
                    ball.get("robot_contact_load_n", 0),
                    forces.get("robot_n", 0),
                    forces.get("left_finger_n", 0),
                    forces.get("right_finger_n", 0),
                )
                > ROBOT_BALL_FORCE_TOLERANCE_N
            )
        if self.manually_held:
            return False
        if balls_moved is None:
            balls_moved = self.track_ball_displacement(state)
        if wind is None:
            wind = self.sample_wind(state)
        return not balls_moved and all(
            any(air) and self.screen_contributors_ready(state, contributors)
            for air, _, contributors in wind.values()
        )

    def expert_target(self, name, state, context, step):
        if name == "windbreak_site":
            fan = state["entities"]["fan"]["position"]
            floor = state["entities"]["table_support"]["floor_z"]
            return dict(
                position=[fan[i] + 0.24 * self.wind_direction[i] for i in (0, 1)] + [floor],
                floor_z=floor,
                velocity=[0, 0, 0],
            )
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        if name == "screen_released":
            return self.screen_released(state)
        if name == "wind_protected":
            return self.protection_ready(state)
        return super().expert_condition(name, state, context, condition)

    @property
    def subtask_weights(self):
        return {
            **{f"screen_{name}": 15 for name in self.config.ball_ids},
            **{f"protect_{name}": 30 for name in self.config.ball_ids},
            "native": 10,
        }

    def check_subtasks(self, state):
        moved = self.track_ball_displacement(state)
        wind = self.sample_wind(state)
        self.record_wind(state, wind, moved, self.ball_start_positions)
        failure = "protected_ball_moved" if moved else ""
        self._score_metrics = {
            "wind_on": int(self.wind_on),
            "ball_displacement_limit_m": self.config.ball_displacement_limit_m,
            **{
                f"{name}_max_displacement_m": value
                for name, value in self.ball_max_displacement.items()
            },
        }
        if self.manually_held:
            self.since = None
            self.protected_since.clear()
            return dict.fromkeys(self.subtask_weights, False), "protected_ball_manually_held"
        now = state["sim_time_s"]
        checks = {}
        for name, (air, _, contributors) in wind.items():
            screened = self.screen_contributors_ready(state, contributors)
            protected = (
                screened
                and any(air)
                and self.ball_max_displacement[name] <= self.config.ball_displacement_limit_m
            )
            if not protected:
                self.protected_since.pop(name, None)
            else:
                self.protected_since.setdefault(name, now)
            since = self.protected_since.get(name)
            checks[f"screen_{name}"] = screened
            checks[f"protect_{name}"] = (
                since is not None and now - since >= self.config.required_dwell_s
            )
        if not failure:
            ready = self.process["protected"]
            self.since = (now if self.since is None else self.since) if ready else None
        checks["native"] = (
            not failure
            and self.since is not None
            and now - self.since >= self.config.required_dwell_s
        )
        return checks, failure

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["native"]:
            return TaskStatus.SUCCESS, "balls_protected"
        return TaskStatus.RUNNING, ""

    def video_labels(self, state):
        return (
            f"Protect both balls | t={state['sim_time_s']:.1f}s | Wind: {'ON' if self.wind_on else 'OFF'}",
            f"Protection ready: {self.process['protected']} | Shield coverage: {self.process['coverage']}",
            f"Max movement (mm): {[round(1000 * self.ball_max_displacement[n], 2) for n in self.config.ball_ids]} | Limit: {1000 * self.config.ball_displacement_limit_m:g} mm",
            f"Local air speed (m/s): {[round(v, 2) for v in self.process.get('air_speed_m_s', [])]}",
        )


def outside_wind(rect, outlet, direction, radius, spread, length):
    x, y, hx, hy = rect
    return not wind_intersects_polygon(
        [(x - hx, y - hy), (x + hx, y - hy), (x + hx, y + hy), (x - hx, y + hy)],
        outlet,
        direction,
        radius,
        spread,
        length,
    )


def wind_intersects_polygon(points, outlet, direction, radius, spread, length, margin=0.025):
    """Clip a convex footprint against the expanded horizontal wind cone."""
    dx, dy = direction
    polygon = [
        ((x - outlet[0]) * dx + (y - outlet[1]) * dy, -(x - outlet[0]) * dy + (y - outlet[1]) * dx)
        for x, y in points
    ]
    for a, b, c in (
        (1, 0, 0),
        (-1, 0, length),
        (spread, -1, radius + margin),
        (spread, 1, radius + margin),
    ):
        if not polygon:
            return False
        clipped = []
        for first, second in zip(polygon, polygon[1:] + polygon[:1]):
            f = a * first[0] + b * first[1] + c
            g = a * second[0] + b * second[1] + c
            if f >= 0:
                clipped.append(first)
            if (f >= 0) != (g >= 0):
                t = f / (f - g)
                clipped.append(tuple(first[i] + t * (second[i] - first[i]) for i in range(2)))
        polygon = clipped
    return bool(polygon)


def panel_corners(x, y, yaw, half):
    c, s = cos(yaw), sin(yaw)
    return [
        (x + c * a - s * b, y + s * a + c * b)
        for a, b in (
            (-half[0], -half[1]),
            (half[0], -half[1]),
            (half[0], half[1]),
            (-half[0], half[1]),
        )
    ]


def sample_panels(entities, rng, settings, wind):
    """Both panel identities use the same feasible-pose test and random order."""
    specs = {e.entity_id: e for e in entities}
    keys = ["shield", "small_shield"]
    rng.shuffle(keys)
    common_half = settings.common_half_xy_m
    fan = _lid_wind_clutter_footprint(specs["fan"])
    xmin, xmax, ymin, ymax = settings.region_xy_m
    table = settings.table_bounds_xy_m
    robot = settings.robot_base_xy_m
    for layout_attempt in range(32):
        specs = {e.entity_id: e for e in entities}
        records = []
        for key in keys:
            entity = specs[key]
            for _ in range(3000):
                x, y = rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)
                yaw = rng.uniform(-settings.yaw_degrees, settings.yaw_degrees) * pi / 180
                points = panel_corners(x, y, yaw, common_half)
                if any(
                    not (
                        table[0] + 0.005 <= px <= table[1] - 0.005
                        and table[2] + 0.005 <= py <= table[3] - 0.005
                    )
                    for px, py in points
                ):
                    continue
                hx = max(abs(px - x) for px, py in points)
                hy = max(abs(py - y) for px, py in points)
                if overlaps((x, y, hx, hy), fan, 0.02):
                    continue
                if (x - robot[0]) ** 2 + (y - robot[1]) ** 2 > settings.max_pickup_radius_m**2:
                    continue
                if wind_intersects_polygon(points, **wind):
                    continue
                c, sn = abs(cos(yaw)), abs(sin(yaw))
                half = entity.parameters["half_size"]
                actual = (x, y, c * half[0] + sn * half[1], sn * half[0] + c * half[1])
                if any(overlaps(actual, r["footprint_xy_m"], 0.035) for r in records):
                    continue
                q = (cos(yaw / 2), 0, 0, sin(yaw / 2))
                specs[key] = replace(
                    entity,
                    position=(x, y, entity.position[2]),
                    parameters={**entity.parameters, "initial_orientation_wxyz": q},
                )
                records.append(
                    {
                        "entity_id": key,
                        "position_m": [x, y, entity.position[2]],
                        "yaw_degrees": yaw * 180 / pi,
                        "orientation_wxyz": list(q),
                        "footprint_xy_m": list(actual),
                    }
                )
                break
            else:
                break
        else:
            return tuple(specs.values()), records
    raise ValueError("Cannot sample both wind panels from their common feasible region")
