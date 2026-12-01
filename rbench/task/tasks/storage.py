from copy import deepcopy
from dataclasses import replace
from math import atan2, ceil, cos, hypot, pi, radians, sin, sqrt

from rbench.env.scene.scene_types import VisualCommand, configured_entities
from rbench.motion.types import Pose
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.clutter import _choose, _layout, _overlaps, _record
from rbench.task.shared.cumulative_score import CumulativeSubtaskScore
from rbench.task.shared.predicates import max_hand_contact_n

__all__ = ["ColdRetrieveTask"]

# Cold cabinet retrieval with visible food and temperature exposure.


class ColdRetrieveTask(CumulativeSubtaskScore, BaseTask):
    """A rigid cold cabinet with a scaled lumped-temperature exposure model."""

    task_id = "COLD-RETRIEVE-01"
    instruction = "Retrieve the bottled drink from inside the cold cabinet, place it upright on the delivery mat, and close the cold cabinet before the remaining food warms above 10 degrees Celsius."
    config_fields = frozenset(
        {
            "entities",
            "decoy_layout",
            "thermal_display_offset_m",
            "pickup_approach_offset_m",
            "target_id",
            "door_ids",
            "door_open_angle_rad",
            "door_closed_angle_rad",
            "retained_ids",
            "initial_temperature_c",
            "ambient_temperature_c",
            "temperature_limit_c",
            "warming_time_constant_s",
            "cooling_time_constant_s",
            "pickup_jitter_m",
            "food_slots_m",
            "food_slot_depth_ranges_m",
            "target_slot_x_ranges_m",
            "cabinet_jitter_m",
            "delivery_jitter_m",
            "delivery_edge_inset_m",
            "delivery_upright_tolerance_deg",
            "target_depth_m",
            "target_slot_ids",
            "food_yaw_jitter_rad",
            "retained_asset_ids",
            "retained_unique_assets",
            "required_dwell_s",
            "timeout_s",
        }
    )

    def __init__(self, config):
        self.config = config
        self.sample_episode(self.configured_seed)

    def sample_episode(self, seed):
        self.begin_episode(seed)

        rng = self.rng
        definitions = configured_entities(self.task_id, self.config.entities)
        by_id = {e.entity_id: e for e in definitions}
        shell = by_id["cabinet"]
        q = shell.parameters["initial_orientation_wxyz"]
        cabinet_yaw = 2 * atan2(q[3], q[0])
        c, s = cos(cabinet_yaw), sin(cabinet_yaw)
        rotation = ((c, -s, 0), (s, c, 0), (0, 0, 1))
        cabinet_offset = [rng.uniform(-j, j) for j in self.config.cabinet_jitter_m]
        delivery_offset = [rng.uniform(-j, j) for j in self.config.delivery_jitter_m]
        for name, offset in (
            ("cabinet", cabinet_offset),
            *((n, cabinet_offset) for n in self.config.get("door_ids", ["cold_door"])),
            ("delivery", delivery_offset),
        ):
            original = by_id[name]
            by_id[name] = replace(
                original,
                position=(
                    original.position[0] + offset[0],
                    original.position[1] + offset[1],
                    original.position[2],
                ),
            )
        shell = by_id["cabinet"]
        if "thermal_display" in by_id:
            display = by_id["thermal_display"]
            local = self.config.thermal_display_offset_m
            by_id["thermal_display"] = replace(
                display,
                position=tuple(
                    shell.position[i] + sum(rotation[i][j] * local[j] for j in range(3))
                    for i in range(3)
                ),
                parameters={
                    **display.parameters,
                    "initial_orientation_wxyz": shell.parameters["initial_orientation_wxyz"],
                },
            )
        foods = {}
        slot_ids = {}
        retained_paths = set()
        food_specs = []
        for name in (self.config.target_id, *self.config.retained_ids):
            source = by_id[
                name
                if name == self.config.target_id
                else rng.choice(self.config.retained_asset_ids)
            ]
            parameters = deepcopy(source.parameters)
            asset_id = source.asset_id
            if choices := parameters.pop("asset_choices", None):
                if name != self.config.target_id and self.config.get(
                    "retained_unique_assets", False
                ):
                    choices = [
                        c
                        for c in choices
                        if c["parameters"].get("usd_path", c["asset_id"]) not in retained_paths
                    ]
                    if not choices:
                        raise ValueError("not enough distinct retained food assets")
                choice = rng.choice(choices)
                asset_id, parameters = choice["asset_id"], deepcopy(choice["parameters"])
            if name != self.config.target_id:
                retained_paths.add(parameters.get("usd_path", asset_id))
            q = parameters.get("initial_orientation_wxyz", [1, 0, 0, 0])
            yaw = 2 * atan2(q[3], q[0]) + rng.uniform(
                -self.config.food_yaw_jitter_rad, self.config.food_yaw_jitter_rad
            )
            parameters["initial_orientation_wxyz"] = [cos(yaw / 2), 0, 0, sin(yaw / 2)]
            food_specs.append((name, asset_id, parameters, yaw))

        slots = self._sample_food_slots(shell, food_specs)
        for (name, asset_id, parameters, yaw), (slot_id, local) in zip(
            food_specs, slots, strict=True
        ):
            position = tuple(
                shell.position[i] + sum(rotation[i][j] * local[j] for j in range(3))
                for i in range(3)
            )
            if name == self.config.target_id and "pickup_approach_offset_m" in self.config:
                local_offset = self.config.pickup_approach_offset_m
                offset = [sum(rotation[i][j] * local_offset[j] for j in range(3)) for i in range(3)]
                parameters["grasp_local_offset_m"] = [
                    cos(yaw) * offset[0] + sin(yaw) * offset[1],
                    -sin(yaw) * offset[0] + cos(yaw) * offset[1],
                    offset[2],
                ]
            foods[name] = replace(
                by_id[name], asset_id=asset_id, position=position, parameters=parameters
            )
            slot_ids[name] = slot_id
        self.definitions = tuple(foods.get(e.entity_id, by_id[e.entity_id]) for e in definitions)

        self.definitions, decoys = cold_decoys(
            self.definitions, self.rng, self.config.get("decoy_layout", {})
        )
        self.sampled = {
            "seed": seed,
            "cabinet_offset_xy_m": cabinet_offset,
            "delivery_offset_xy_m": delivery_offset,
            "food_slots": slot_ids,
            "decoys": decoys,
            "food_assets": {n: e.asset_id for n, e in foods.items()},
            "food_usd_paths": {n: e.parameters.get("usd_path") for n, e in foods.items()},
            "food_positions_m": {n: list(e.position) for n, e in foods.items()},
            "food_orientations_wxyz": {
                n: e.parameters["initial_orientation_wxyz"] for n, e in foods.items()
            },
        }
        self.reset_state()

    def _sample_food_slots(self, cabinet, foods):
        bounds = cabinet.parameters["storage_bounds_m"]
        slots = self.config.food_slots_m
        depth_ranges = self.config.get("food_slot_depth_ranges_m")
        target_x_ranges = self.config.get("target_slot_x_ranges_m")
        # The door is on the negative local Y side. Reserve a straight exit
        # from the target through the front row for the open gripper.
        clearance, grasp_half_width = 0.005, 0.047
        footprints = []
        cabinet_q = cabinet.parameters["initial_orientation_wxyz"]
        cabinet_yaw = 2 * atan2(cabinet_q[3], cabinet_q[0])
        for _, _, parameters, yaw in foods:
            hx, hy, hz = parameters["half_size"]
            c, s = abs(cos(yaw - cabinet_yaw)), abs(sin(yaw - cabinet_yaw))
            footprints.append((c * hx + s * hy, s * hx + c * hy, hz))

        for _ in range(128):
            target_slot = self.rng.choice(self.config.target_slot_ids)
            available = [i for i in range(len(slots)) if i != target_slot]
            placed = []
            for index, (hx, hy, hz) in enumerate(footprints):
                candidates = available.copy() if index else [target_slot]
                self.rng.shuffle(candidates)
                for slot_id in candidates:
                    x, y, floor = slots[slot_id]
                    if not index and self.config.target_depth_m is not None:
                        x = self.config.target_depth_m
                    if index == 0 and target_x_ranges is not None:
                        x = self.rng.uniform(*target_x_ranges[slot_id])
                    else:
                        x += self.rng.uniform(
                            -self.config.pickup_jitter_m[0], self.config.pickup_jitter_m[0]
                        )
                    if depth_ranges is not None:
                        y = bounds[0][1] + self.rng.uniform(*depth_ranges[slot_id])
                    else:
                        y += self.rng.uniform(
                            -self.config.pickup_jitter_m[1], self.config.pickup_jitter_m[1]
                        )
                    if (
                        x - hx < bounds[0][0] + clearance
                        or x + hx > bounds[1][0] - clearance
                        or y - hy < bounds[0][1] + clearance
                        or y + hy > bounds[1][1] - clearance
                        or floor + 2 * hz + 0.002 > bounds[1][2]
                    ):
                        continue
                    if not index and (
                        x - grasp_half_width < bounds[0][0] + clearance
                        or x + grasp_half_width > bounds[1][0] - clearance
                    ):
                        continue
                    if placed:
                        _, (tx, ty, _) = placed[0]
                        if (
                            y - hy <= ty + footprints[0][1]
                            and abs(x - tx) < hx + grasp_half_width + clearance
                        ):
                            continue
                    if any(
                        abs(x - px) < hx + footprints[j][0] + clearance
                        and abs(y - py) < hy + footprints[j][1] + clearance
                        for j, (_, (px, py, _)) in enumerate(placed)
                    ):
                        continue
                    placed.append((slot_id, (x, y, floor + hz + 0.002)))
                    if index:
                        available.remove(slot_id)
                    break
                else:
                    break
            if len(placed) == len(foods):
                return placed
        raise ValueError("Unable to sample a cold cabinet layout with a clear bottle exit")

    def reset_state(self):
        self.temperatures = {
            n: self.config.initial_temperature_c
            for n in [self.config.target_id, *self.config.retained_ids]
        }
        self.peak_temperatures = dict(self.temperatures)
        self.open_time_s = 0
        self.retrieved = False
        self.opened = False
        self.reset_scores()
        self.since = None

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

    def doors_open(self, state):
        doors = [state["entities"][n] for n in self.config.get("door_ids", ["cold_door"])]
        return any(
            abs(door["angle_rad"]) > self.config.door_open_angle_rad
            if "angle_rad" in door
            else door["displacement_m"] > 0.025
            for door in doors
        )

    def doors_closed(self, state):
        doors = [state["entities"][n] for n in self.config.get("door_ids", ["cold_door"])]
        return all(
            abs(door["angle_rad"]) < self.config.door_closed_angle_rad
            if "angle_rad" in door
            else abs(door["displacement_m"]) < 0.02
            for door in doors
        )

    def in_cabinet(self, state, n):
        p = state["entities"][n]["position"]
        shell = state["entities"]["cabinet"]["position"]
        offset = [p[i] - shell[i] for i in range(3)]
        rotation = state["entities"]["cabinet"].get("rotation")
        if rotation is not None:
            offset = [sum(rotation[j][i] * offset[j] for j in range(3)) for i in range(3)]
        cabinet = next(e for e in self.definitions if e.entity_id == "cabinet")
        bounds = cabinet.parameters.get(
            "storage_bounds_m", ((-0.13, -0.18, 0.01), (0.13, 0.18, 0.12))
        )
        return all(bounds[0][i] < offset[i] < bounds[1][i] for i in range(3))

    def update(self, state, dt):
        from math import exp

        opened = self.doors_open(state)
        self.opened |= opened
        self.retrieved |= not self.in_cabinet(state, self.config.target_id)
        if opened:
            self.open_time_s += dt
        for n, temp in self.temperatures.items():
            chilled = not opened and self.in_cabinet(state, n)
            equilibrium = (
                self.config.initial_temperature_c if chilled else self.config.ambient_temperature_c
            )
            tau = (
                self.config.cooling_time_constant_s
                if chilled
                else self.config.warming_time_constant_s
            )
            self.temperatures[n] = equilibrium + (temp - equilibrium) * exp(-dt / tau)
            self.peak_temperatures[n] = max(self.peak_temperatures[n], self.temperatures[n])
        return self.thermal_visuals()

    def visual_commands_at_reset(self, state):
        return self.thermal_visuals() if state["sim_time_s"] == 0 else ()

    def thermal_visuals(self):
        if not any(e.entity_id == "thermal_display" for e in self.definitions):
            return ()
        current = max(self.temperatures[n] for n in self.config.retained_ids)
        segments = (
            "abcdef",
            "bc",
            "abdeg",
            "abcdg",
            "bcfg",
            "acdfg",
            "acdefg",
            "abc",
            "abcdefg",
            "abcdfg",
        )
        text = f"{min(999, max(0, round(current * 10))):03d}"
        color = (
            (0.98, 0.15, 0.08) if current > self.config.temperature_limit_c else (0.15, 0.95, 0.65)
        )
        commands = [
            VisualCommand(
                "thermal_display",
                f"digit{i}_{seg}",
                color=color if seg in segments[int(number)] else (0.025, 0.035, 0.035),
            )
            for i, number in enumerate(text)
            for seg in "abcdefg"
        ]
        return tuple(commands)

    def delivered(self, state):
        obj, pad = state["entities"][self.config.target_id], state["entities"]["delivery"]
        bottle_rotation = obj.get("rotation")
        min_up_dot = cos(radians(self.config.get("delivery_upright_tolerance_deg", 10)))

        offset = [obj["position"][i] - pad["position"][i] for i in range(3)]
        pad_rotation = pad.get("rotation")
        if pad_rotation is not None:
            offset = [sum(pad_rotation[j][i] * offset[j] for j in range(3)) for i in range(3)]
        inset = self.config.get("delivery_edge_inset_m", 0.02)
        force = obj.get("contact_force_n") or {}
        return (
            bottle_rotation is not None
            and bottle_rotation[2][2] >= min_up_dot
            and all(abs(offset[i]) <= pad["half_size"][i] - inset + 1e-9 for i in range(2))
            and abs(obj["position"][2] - obj.get("extents", obj["half_size"])[2] - pad["floor_z"])
            < 0.012
            and obj.get("support_contact_n", {}).get("delivery", 0) > 0.05
            and not obj.get("grasped", False)
            and max_hand_contact_n(force) < 0.1
            and sqrt(sum(v * v for v in obj["velocity"])) < 0.03
        )

    def expert_step(self, step, state):
        if step.get("skill") != "grasp" or step.get("object_id") != self.config.target_id:
            return step
        cabinet = state["entities"]["cabinet"]
        bottle = state["entities"][self.config.target_id]
        cabinet_pose = Pose(tuple(cabinet["position"]), tuple(cabinet["orientation_wxyz"]))
        local_x, local_depth, _ = cabinet_pose.inverse().apply(bottle["position"])
        if local_x < 0.07 or local_depth < -0.06:
            return step

        # Turn the wrist towards the open aisle for the rightmost bottle position.
        yaw = -0.35
        turn = Pose((0, 0, 0), (cos(yaw / 2), 0, 0, sin(yaw / 2)))
        step = deepcopy(step)
        nominal = Pose((0, 0, 0), tuple(step["settings"]["grasp_orientation_wxyz"]))
        wrist = turn.compose(nominal)
        step["settings"]["grasp_orientation_wxyz"] = wrist.orientation_wxyz
        # Keep the bottle neck centred between the fingers after the wrist turn.
        anchor = tuple(bottle["grasp_position"][i] - bottle["position"][i] for i in range(3))
        rotated_anchor = turn.apply(anchor)
        correction = tuple(rotated_anchor[i] - anchor[i] for i in range(3))
        step["settings"]["grasp_tool_offset_m"] = wrist.inverse().apply(correction)
        step["settings"]["approach_clearance_m"] = 0.025
        step["settings"]["pre_grasp_width_m"] = 0.06
        return step

    def expert_condition(self, name, state, context, condition):
        if name == "food_delivered":
            return self.delivered(state)
        return super().expert_condition(name, state, context, condition)

    def state_fields(self):
        return {
            "cold_storage": {
                "temperature_c": dict(self.temperatures),
                "peak_temperature_c": dict(self.peak_temperatures),
                "open_time_s": self.open_time_s,
                "display_temperature_c": max(
                    self.temperatures[n] for n in self.config.retained_ids
                ),
            }
        }

    subtask_weights = {"r1": 10, "r2": 25, "r3": 30, "r4": 15, "r5": 10, "native": 10}

    def check_subtasks(self, state):
        peak = max(self.peak_temperatures[n] for n in self.config.retained_ids)
        self.opened = getattr(self, "opened", False) or self.doors_open(state)
        self.retrieved = getattr(self, "retrieved", False) or not self.in_cabinet(
            state, self.config.target_id
        )
        delivered = self.delivered(state)
        closed = self.doors_closed(state)
        retained = all(
            self.in_cabinet(state, n)
            and not state["entities"][n].get("grasped", False)
            and state["entities"][n].get("support_contact_n", {}).get("cabinet", 0) > 0.05
            for n in self.config.retained_ids
        )
        failure = ""
        if peak > self.config.temperature_limit_c:
            failure = "remaining_food_overheated"
        elif any(state["entities"][n]["position"][2] < 0.6 for n in self.temperatures):
            failure = "food_lost"
        if not failure:
            ready = delivered and closed and retained
            now = state["sim_time_s"]
            self.since = (now if self.since is None else self.since) if ready else None
        complete = (
            not failure
            and self.since is not None
            and state["sim_time_s"] - self.since >= self.config.required_dwell_s
        )
        self._score_metrics = {"open_time_s": self.open_time_s, "remaining_peak_c": peak}
        return {
            "r1": self.opened,
            "r2": self.retrieved,
            "r3": delivered,
            "r4": self.retrieved and closed,
            "r5": self.retrieved and retained and peak <= self.config.temperature_limit_c,
            "native": complete,
        }, failure

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["native"]:
            return TaskStatus.SUCCESS, "food_retrieved_and_cabinet_closed"
        return TaskStatus.RUNNING, ""

    def video_labels(self, state):
        return (
            "Cabinet display: maximum retained-food temperature",
            f"Retrieve the bottled drink from the cabinet | Door open {self.open_time_s:.1f}s | Limit {self.config.temperature_limit_c:.1f} C",
            " | ".join(
                f"{n}: {t:.2f} C (peak {self.peak_temperatures[n]:.2f})"
                for n, t in self.temperatures.items()
            ),
        )


_COLD_LAYOUT_DEFAULTS = {
    "central_size_limits_m": [0.22, 0.24],
    "central_x_bounds_m": [-0.1, 0.12],
    "central_y_bounds_m": [-0.2, 0.04],
    "door_clearance_m": 0.015,
    "door_reach_m": 0.408,
    "door_sweep_step_rad": 0.025,
    "item_count": [5, 6],
    "object_clearance_m": 0.02,
    "spawn_clearance_m": 0.0005,
    "table_z_m": 0.8,
    "x_bounds_m": [-0.38, 0.3],
    "y_bounds_m": [-0.53, 0.5],
}


def _pose(entity, rng, sideways=None):
    """Sample standing or side-lying stable poses for suitable source geometries."""
    path = str(entity.parameters.get("usd_path", ""))
    eligible = entity.entity_id.startswith("decoy_bottle") or any(
        name in path for name in ("drink_can/", "drinking_cup/", "juice_carton_tabletop/", "/book/")
    )
    if sideways is None:
        sideways = eligible and rng.random() < 0.5
    yaw = rng.uniform(-pi, pi)
    roll = pi / 2 if sideways else 0.0
    cy, sy, cr, sr = cos(yaw / 2), sin(yaw / 2), cos(roll / 2), sin(roll / 2)
    q = (cy * cr, cy * sr, sy * sr, sy * cr)
    h = entity.parameters["half_size"]
    local_y, z = (h[2], h[1]) if sideways else (h[1], h[2])
    ex = abs(cos(yaw)) * h[0] + abs(sin(yaw)) * local_y
    ey = abs(sin(yaw)) * h[0] + abs(cos(yaw)) * local_y
    parameters = dict(entity.parameters)
    parameters["initial_orientation_wxyz"] = q
    parameters["decoy_pose_kind"] = "sideways" if sideways else "upright"
    return replace(entity, parameters=parameters), (ex, ey, z)


def _door_clear(
    xy, extents, door, top_z=None, *, clearance_m=0.015, sweep_step_rad=0.025, reach_m=0.408
):
    """Conservatively exclude the full permitted hinge sweep, including object height."""
    bottom = min(
        door.position[2] + p["position"][2] - p["half_size"][2]
        for p in door.parameters["moving_parts"]
    )
    if top_z is not None and top_z + clearance_m < bottom:
        return True
    q = door.parameters["initial_orientation_wxyz"]
    yaw = 2 * atan2(q[3], q[0])
    width = door.parameters["moving_parts"][0]["half_size"][1]
    radius = hypot(*extents[:2])
    dx, dy = xy[0] - door.position[0], xy[1] - door.position[1]
    limit = max(abs(v) for v in door.parameters["angle_limits_rad"])
    steps = ceil(limit / sweep_step_rad)
    for step in range(steps + 1):
        theta = yaw - limit * step / steps
        ux, uy = cos(theta), sin(theta)
        along = max(0, min(reach_m, dx * ux + dy * uy))
        if hypot(dx - along * ux, dy - along * uy) <= width + radius + clearance_m:
            return False
    return True


def cold_decoys(definitions, rng, settings=None):
    settings = _layout(_COLD_LAYOUT_DEFAULTS, {} if settings is None else settings)
    bank = [e for e in definitions if e.entity_id.startswith("decoy_")]
    bottles = [e for e in bank if e.entity_id.startswith("decoy_bottle")]
    items = [e for e in bank if e.entity_id.startswith("decoy_item")]
    center_bank = [e for e in bank if e.entity_id == "decoy_center0"]
    assert len(bottles) == 1 and len(items) == 6 and len(center_bank) == 1
    used_items = set()
    selected = [_choose(bottles[0], rng)] + [
        _choose(e, rng, used_items) for e in rng.sample(items, rng.randint(*settings.item_count))
    ]
    base = [e for e in definitions if not e.entity_id.startswith("decoy_")]
    selected = [_pose(e, rng) for e in selected]
    selected.sort(key=lambda e: -max(e[1][:2]))
    cabinet = next(e for e in base if e.entity_id == "cabinet")
    door = next(e for e in base if e.entity_id == "cold_door")
    delivery = next(e for e in base if e.entity_id == "delivery")
    q = cabinet.parameters["initial_orientation_wxyz"]
    yaw = 2 * atan2(q[3], q[0])
    h = cabinet.parameters["half_size"]
    cabinet_half = (
        abs(cos(yaw)) * h[0] + abs(sin(yaw)) * h[1],
        abs(sin(yaw)) * h[0] + abs(cos(yaw)) * h[1],
    )
    reserved = [
        (cabinet.position[:2], cabinet_half),
        (delivery.position[:2], delivery.parameters["half_size"][:2]),
    ]
    # Use the same asset pool as surrounding items, then test the sampled pose spatially.
    center_template = replace(
        center_bank[0],
        parameters={
            **center_bank[0].parameters,
            "asset_choices": items[0].parameters["asset_choices"],
        },
    )
    rejected_center_choices = []
    for _ in range(256):
        center = _choose(center_template, rng)
        center, center_extents = _pose(center, rng)
        hx, hy, hz = center_extents
        if (
            2 * hx < settings.central_size_limits_m[0]
            and 2 * hy < settings.central_size_limits_m[1]
        ):
            for _ in range(96):
                x = rng.uniform(
                    settings.central_x_bounds_m[0] + hx, settings.central_x_bounds_m[1] - hx
                )
                y = rng.uniform(
                    settings.central_y_bounds_m[0] + hy, settings.central_y_bounds_m[1] - hy
                )
                if _overlaps(
                    (x, y), (hx, hy), reserved, settings.object_clearance_m
                ) or not _door_clear(
                    (x, y),
                    center_extents,
                    door,
                    settings.table_z_m + 2 * hz + settings.spawn_clearance_m,
                    clearance_m=settings.door_clearance_m,
                    sweep_step_rad=settings.door_sweep_step_rad,
                    reach_m=settings.door_reach_m,
                ):
                    continue
                center_placed = replace(
                    center, position=(x, y, settings.table_z_m + hz + settings.spawn_clearance_m)
                )
                break
            else:
                rejected_center_choices.append(
                    {
                        "asset_id": center.asset_id,
                        "pose": center.parameters["decoy_pose_kind"],
                        "reason": "no clear position in central region",
                    }
                )
                continue
            break
        rejected_center_choices.append(
            {
                "asset_id": center.asset_id,
                "pose": center.parameters["decoy_pose_kind"],
                "reason": "footprint does not fit central region",
            }
        )
    else:
        raise ValueError("No asset and pose fits the actual central region")
    for attempt in range(40):
        placed = [center_placed]
        boxes = [*reserved, (center_placed.position[:2], center_extents[:2])]
        for e, extents in selected:
            hx, hy, hz = extents
            for _ in range(1000):
                x = rng.uniform(settings.x_bounds_m[0] + hx, settings.x_bounds_m[1] - hx)
                y = rng.uniform(settings.y_bounds_m[0] + hy, settings.y_bounds_m[1] - hy)
                if _overlaps(
                    (x, y), (hx, hy), boxes, settings.object_clearance_m
                ) or not _door_clear(
                    (x, y),
                    extents,
                    door,
                    settings.table_z_m + 2 * hz + settings.spawn_clearance_m,
                    clearance_m=settings.door_clearance_m,
                    sweep_step_rad=settings.door_sweep_step_rad,
                    reach_m=settings.door_reach_m,
                ):
                    continue
                e = replace(
                    e, position=(x, y, settings.table_z_m + hz + settings.spawn_clearance_m)
                )
                placed.append(e)
                boxes.append(((x, y), (hx, hy)))
                break
            else:
                break
        if len(placed) == len(selected) + 1:
            records = _record(placed)
            for record in records:
                record["layout_attempt"] = attempt + 1
                if record["entity_id"] == "decoy_center0":
                    record["rejected_geometry_choices"] = rejected_center_choices
            return tuple(base + placed), records
    raise ValueError("Unable to place cold distractors without overlapping")
