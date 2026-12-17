"""Retrieve a chilled steak, sear it on one side, and serve it with the spatula."""

from copy import deepcopy
from dataclasses import replace
from itertools import combinations, product
from math import ceil, cos, hypot, pi, radians, sin

from ruabench.core.geom import quat_from_yaw
from ruabench.core.language import instruction_template
from ruabench.core.types import Pose
from ruabench.env.scene.scene_types import configured_entities
from ruabench.task.base import TaskStatus
from ruabench.task.family.reactive_control.fetch_iced_drink.task import ColdRetrieveTask
from ruabench.task.family.reactive_control.sear_steak.task import (
    SteakAppearance as _SteakAppearance,
)
from ruabench.task.family.reactive_control.sear_steak.task import (
    food_touches_table as _food_touches_table,
)
from ruabench.task.family.reactive_control.sear_steak.task import (
    plate_fraction as _plate_fraction,
)
from ruabench.task.family.reactive_control.sear_steak.task import (
    seat_utensil as _seat_utensil,
)
from ruabench.task.family.reactive_control.sear_steak.task import (
    steak_on_hotplate,
    step_single_side_cooking,
)
from ruabench.task.shared.background_clutter import entity_bounds
from ruabench.task.shared.scoring import weighted_score
from ruabench.task.shared.scoring.score_window import ScoreWindow


def overlaps(a, b, clearance=0):
    return all(a[0][i] < b[1][i] + clearance and b[0][i] < a[1][i] + clearance for i in range(2))


def shift_box(box, delta):
    return tuple(tuple(p[i] + delta[i] for i in range(2)) for p in box)


def rotated_box(box, angle):
    c, s = cos(angle), sin(angle)
    corners = [(c * x - s * y, s * x + c * y) for x, y in product(*zip(*box))]
    return tuple(tuple(f(axis) for axis in zip(*corners)) for f in (min, max))


def rectangle(xy, half):
    return tuple(tuple(xy[i] + direction * half[i] for i in range(2)) for direction in (-1, 1))


def inside_table(box, support, margin):
    return all(
        support[0][i] + margin <= box[0][i] and box[1][i] <= support[1][i] - margin
        for i in range(2)
    )


def upward_support(entity, support):
    return entity.get("support_contact_force_w", {}).get(support, (0, 0, 0))[2]


def recent_support(now, observed_at):
    # Allow a short flight or temporary loss of a contact sample during a handoff.
    return observed_at is not None and 0 <= now - observed_at <= 1.0


class SteakServiceTask(ColdRetrieveTask):
    task_id = "C-STEAK-SERVICE"
    instruction = instruction_template(task_id)
    subtask_weights = {
        "tray_retrieved": 15,
        "retrieved_and_closed": 10,
        "poured": 20,
        "single_side_cooked": 20,
        "served": 25,
        "native": 10,
    }
    config_fields = ColdRetrieveTask.config_fields | {
        "tabletop",
        "upper_shelf",
        "hotplate_temperature_c",
        "heating_time_constant_s",
        "cooking_scale",
        "cooked_range",
        "burn_limit",
        "table_contact_dwell_s",
        "physical_serving_geometry",
        "steak_tray_jitter_xy_m",
        "steak_tray_yaw_jitter_deg",
        "tray_access_angle_rad",
        "tray_grasp_clearance_m",
    }

    def sample_episode(self, seed):
        self.begin_episode(seed)
        entities = {e.entity_id: e for e in configured_entities(self.task_id, self.config.entities)}
        _seat_utensil(entities)
        for _ in range(8):
            layout, pull_obstacles, staging_xy = self.sample_tabletop(entities)
            food_levels = self.sample_cabinet(layout, pull_obstacles)
            if food_levels is not None:
                entities = layout
                break
        else:
            raise ValueError("No joint tabletop and refrigerator layout with a clear tray exit")
        self.definitions = tuple(entities.values())
        self.sampled = {
            "seed": seed,
            "tray_access_angle_rad": self.config.tray_access_angle_rad,
            "core_assets": {
                name: {
                    "asset_id": entities[name].asset_id,
                    "usd_path": entities[name].parameters["usd_path"],
                }
                for name in (
                    "cabinet",
                    "cold_door",
                    "prep_tray",
                    "steak",
                    "hotplate",
                    "spatula",
                    "tool_pad",
                    "plate",
                )
            },
            "tabletop_positions_m": {
                name: list(entities[name].position) for name in self.config.tabletop.ranges_xy_m
            },
            "prep_tray_position_m": list(entities["prep_tray"].position),
            "steak_position_m": list(entities["steak"].position),
            "steak_orientation_wxyz": entities["steak"].parameters["initial_orientation_wxyz"],
            "prep_tray_staging_xy_m": list(staging_xy),
            "retained_food": {
                name: {
                    "asset_id": entities[name].asset_id,
                    "position_m": list(entities[name].position),
                    "orientation_wxyz": entities[name].parameters["initial_orientation_wxyz"],
                    "shelf": level,
                }
                for name, level in food_levels.items()
            },
        }
        pan = entities["hotplate"].parameters
        surface = next(part for part in pan["parts"] if part["name"] == "plate")
        steak = entities["steak"].parameters
        self.pan_geometry = (
            surface["position"][:2],
            pan["support_radius_m"] ** 2,
            pan["support_height_m"],
            steak["half_size"][2],
        )
        self.steak_weight_n = steak["mass_kg"] * 9.81
        self.tray_radius_m = hypot(*entities["prep_tray"].parameters["half_size"])
        self.steak_source = (steak["usd_path"], steak["half_size"])
        geometry = self.config.physical_serving_geometry
        self.serving_outlines = (
            tuple(tuple(p) for p in geometry.food_outline),
            tuple(tuple(p) for p in geometry.plate_outline),
        )
        self._hot_cabinet_footprint = tuple(
            tuple(float(v) for v in bound)
            for bound in self.config.tabletop.footprints_xy_m.cabinet[0]
        )
        self._hot_upper_ceiling_m = float(self.config.upper_shelf.ceiling_m)
        self._hot_retained_ids = tuple(self.config.retained_ids)
        self._hot_doors = tuple(self.config.get("door_ids", ("cold_door",)))
        self._hot_substep_entities = (
            "steak",
            "prep_tray",
            "spatula",
            "hotplate",
            "plate",
            "cabinet",
            *self._hot_doors,
            *self._hot_retained_ids,
        )
        self._hot_substep_joints = tuple((name, "angle_rad") for name in self._hot_doors)
        self.reset_state()

    def sample_tabletop(self, entities):
        layout = self.config.tabletop
        footprints = dict(layout.footprints_xy_m)
        for name in ("plate", "tool_pad", "spatula"):
            entity = entities[name]
            footprints[name] = [
                tuple(
                    tuple(float(bound[i]) - entity.position[i] for i in range(2))
                    for bound in entity_bounds(entity)
                )
            ]
        groups = {
            "cabinet": ("cabinet", "cold_door", "thermal_display"),
            "hotplate": ("hotplate",),
            "plate": ("plate",),
            "tool_pad": ("tool_pad", "spatula"),
        }
        door = entities["cold_door"]
        direction = door.parameters["axis"][2]
        travel = door.parameters["angle_limits_rad"][1]
        steps = ceil(travel / 0.025)
        door_sweep = [
            rotated_box(box, direction * travel * i / steps)
            for i in range(steps + 1)
            for box in footprints["cold_door"]
        ]
        tray_half = entities["prep_tray"].parameters["half_size"]
        margin, gap = layout.edge_margin_m, layout.clearance_m
        for _ in range(256):
            offsets = {}
            for anchor, members in groups.items():
                p = entities[anchor].position
                offset = tuple(
                    self.rng.uniform(*bounds) - p[i]
                    for i, bounds in enumerate(layout.ranges_xy_m[anchor])
                )
                offsets.update(dict.fromkeys(members, offset))
            positions = {
                name: (
                    *tuple(p + offsets[name][i] for i, p in enumerate(entity.position[:2])),
                    entity.position[2],
                )
                for name, entity in entities.items()
                if name in offsets
            }
            boxes = {
                anchor: [
                    shift_box(box, positions[name])
                    for name in members
                    if name not in ("cold_door", "thermal_display")
                    for box in footprints[name]
                ]
                for anchor, members in groups.items()
            }
            if not all(
                inside_table(box, layout.support_xy_m, margin)
                for group in boxes.values()
                for box in group
            ) or any(
                overlaps(a, b, gap)
                for first, second in combinations(boxes.values(), 2)
                for a in first
                for b in second
            ):
                continue
            opposing = boxes["hotplate"] + boxes["plate"] + boxes["tool_pad"]
            panels = [shift_box(panel, positions["cold_door"]) for panel in door_sweep]
            # The single gripper needs somewhere to set the tray before shutting the door.
            staging = (
                max(panel[1][0] for panel in panels) + tray_half[0] + 2 * gap,
                boxes["plate"][0][1][1] + tray_half[1] + 2 * gap,
            )
            staging_box = rectangle(staging, tray_half)
            if (
                any(overlaps(panel, item, gap) for panel in panels for item in opposing)
                or not inside_table(staging_box, layout.support_xy_m, margin)
                or any(overlaps(staging_box, box, gap) for box in opposing + boxes["cabinet"])
            ):
                continue

            # Reserve low approaches separately from the rigid fixtures. At the pan,
            # the held tray and spatula can overfly the much lower serving plate.
            pan, plate = positions["hotplate"], positions["plate"]
            pour = rectangle((pan[0], pan[1] - tray_half[1]), (tray_half[0] + 0.05, 0.115))
            serving = (
                (min(pan[0], plate[0]) - 0.20, min(pan[1], plate[1]) - 0.044),
                (max(pan[0], plate[0]) + 0.055, max(pan[1], plate[1]) + 0.044),
            )
            if any(
                overlaps(box, keepout, gap)
                for box in (pour, serving)
                for keepout in boxes["cabinet"] + boxes["tool_pad"]
            ):
                continue
            self.workspaces = {
                "door_sweep": [
                    tuple(
                        tuple(f(box[k][i] for box in panels) for i in range(2))
                        for k, f in ((0, min), (1, max))
                    )
                ],
                "tray_staging": [rectangle(staging, (tray_half[0] + 0.05, tray_half[1] + 0.05))],
                "pour": [pour],
                "spatula_transfer": [serving],
                "utensil_pickup": [
                    ((box[0][0] - 0.06, box[0][1] - 0.06), (box[1][0] + 0.06, box[1][1] + 0.13))
                    for box in boxes["tool_pad"]
                ],
            }
            return (
                {
                    name: replace(entity, position=positions[name]) if name in positions else entity
                    for name, entity in entities.items()
                },
                opposing + panels[-len(footprints["cold_door"]) :],
                staging,
            )
        raise ValueError("No collision-free steak workcell layout in the configured ranges")

    def sample_cabinet(self, entities, pull_obstacles):
        cabinet = entities["cabinet"]
        cabinet_pose = Pose(cabinet.position, cabinet.parameters["initial_orientation_wxyz"])
        lower_lo, lower_hi = cabinet.parameters["storage_bounds_m"]
        upper = self.config.upper_shelf
        # Resolve the nested bounds once when sampling this cabinet. The 200 Hz
        # contact and temperature checks only read these coordinates.
        upper_lo, upper_hi = upper.bounds_xy_m
        self.shelf_bounds = (
            (lower_lo[:2], lower_hi[:2], lower_lo[2], upper.height_m - 0.004),
            (tuple(upper_lo), tuple(upper_hi), upper.height_m, upper.ceiling_m),
        )

        tray = entities["prep_tray"]
        floor = next(p for p in tray.parameters["parts"] if p["name"] == "floor")
        tray_bottom = floor["position"][2] - floor["half_size"][2]
        floor_height = cabinet.parameters["support_height_m"]
        tray_height = floor_height - tray_bottom + 0.0005
        half_x, half_y = tray.parameters["half_size"]
        gap = self.config.tabletop.clearance_m
        finger_clearance = 0.020
        door_front = entities["cold_door"].position[1] - cabinet.position[1]
        door = entities["cold_door"]
        opening = self.config.tray_access_angle_rad - 0.03
        if not 0 < opening <= door.parameters["angle_limits_rad"][1]:
            raise ValueError("tray access angle is outside the door travel")
        # Keep the whole tray and the fingers clear at the reference opening,
        # including the handle and a small allowance for hinge completion.
        exit_left = (
            door.position[0]
            - cabinet.position[0]
            + max(
                rotated_box(box, door.parameters["axis"][2] * opening)[1][0]
                for box in self.config.tabletop.footprints_xy_m.cold_door
            )
        )
        tray_ranges = (
            (
                max(lower_lo[0] + half_x, exit_left + half_x) + finger_clearance,
                lower_hi[0] - half_x - finger_clearance,
            ),
            (lower_lo[1] + half_y + gap, lower_hi[1] - half_y - gap),
        )
        ids = self.config.retained_ids
        pool = entities[ids[0]].parameters["asset_choices"]
        choices = self.rng.sample(pool, len(ids))
        for _ in range(128):
            x, y = (self.rng.uniform(*bounds) for bounds in tray_ranges)
            pull = (
                (x - half_x - finger_clearance, door_front - 2 * half_y - gap),
                (x + half_x + finger_clearance, y + half_y),
            )
            if any(overlaps(shift_box(pull, cabinet.position), box, gap) for box in pull_obstacles):
                continue
            food = self.sample_retained_food(entities, choices, cabinet_pose, pull)
            if food is not None:
                break
        else:
            return None

        entities["prep_tray"] = replace(
            tray,
            position=cabinet_pose.apply((x, y, tray_height)),
            parameters={
                **tray.parameters,
                "initial_orientation_wxyz": cabinet_pose.orientation_wxyz,
            },
        )
        steak = entities["steak"]
        yaw_limit = radians(self.config.steak_tray_yaw_jitter_deg)
        yaw = self.rng.uniform(-yaw_limit, yaw_limit)
        hx, hy, hz = steak.parameters["half_size"]
        steak_half = (
            abs(cos(yaw)) * hx + abs(sin(yaw)) * hy,
            abs(sin(yaw)) * hx + abs(cos(yaw)) * hy,
        )
        inside = tray.parameters["interior_half_size"]
        room = tuple(inside[i] - steak_half[i] - 0.005 for i in range(2))
        if min(room) < 0:
            raise ValueError("The rotated steak does not fit on the prep tray")
        limits = tuple(map(min, room, self.config.steak_tray_jitter_xy_m))
        front_limit = max(-limits[1], -half_y + steak_half[1] + self.config.tray_grasp_clearance_m)
        if front_limit > limits[1]:
            raise ValueError("The steak leaves no clearance for the tray rim grasp")
        jitter = [
            self.rng.uniform(-limits[0], limits[0]),
            self.rng.uniform(front_limit, limits[1]),
        ]
        steak_pose = cabinet_pose.compose(
            Pose(
                (
                    x + jitter[0],
                    y + jitter[1],
                    tray_height + tray.parameters["support_height_m"] + hz + 0.001,
                ),
                (cos(yaw / 2), 0, 0, sin(yaw / 2)),
            )
        )
        entities["steak"] = replace(
            steak,
            position=steak_pose.position_m,
            parameters={
                **steak.parameters,
                "initial_orientation_wxyz": steak_pose.orientation_wxyz,
            },
        )
        for entity, level in food:
            entities[entity.entity_id] = entity
        return {entity.entity_id: level for entity, level in food}

    def background_clutter_spec(self):
        declaration = super().background_clutter_spec()
        if not declaration:
            return None
        from omegaconf import OmegaConf

        declaration = OmegaConf.to_container(declaration, resolve=True)
        reserved = deepcopy(self.workspaces)
        entities = {e.entity_id: e for e in self.definitions}
        tray, door = entities["prep_tray"], entities["cold_door"]
        hx, hy = tray.parameters["half_size"]
        reserved["tray_extraction"] = [
            (
                (tray.position[0] - hx - 0.05, door.position[1] - 2 * hy - 0.08),
                (tray.position[0] + hx + 0.05, tray.position[1] + hy),
            )
        ]
        self.sampled["reserved_workspaces_xy_m"] = reserved
        declaration["reserved_xy_m"].extend(box for boxes in reserved.values() for box in boxes)
        return declaration

    def sample_retained_food(self, entities, choices, pose, pull):
        placed = []
        occupied = [[pull], []]
        gap = self.config.tabletop.clearance_m
        for name, choice in zip(self.config.retained_ids, choices, strict=True):
            parameters = choice["parameters"]
            half_x, half_y, half_z = parameters["half_size"]
            for _ in range(64):
                angle = self.rng.uniform(-pi, pi)
                half = (
                    abs(cos(angle)) * half_x + abs(sin(angle)) * half_y,
                    abs(sin(angle)) * half_x + abs(cos(angle)) * half_y,
                )
                spaces = [
                    (
                        level,
                        tuple(lo[i] + half[i] + gap for i in range(2)),
                        tuple(hi[i] - half[i] - gap for i in range(2)),
                        height,
                    )
                    for level, (lo, hi, height, ceiling) in enumerate(self.shelf_bounds)
                    if ceiling - height > 2 * half_z + gap
                    and all(hi[i] - lo[i] > 2 * (half[i] + gap) for i in range(2))
                ]
                if not spaces:
                    continue
                areas = [(hi[0] - lo[0]) * (hi[1] - lo[1]) for _, lo, hi, _ in spaces]
                level, lo, hi, height = self.rng.choices(spaces, weights=areas)[0]
                xy = tuple(self.rng.uniform(lo[i], hi[i]) for i in range(2))
                bounds = rectangle(xy, half)
                if any(overlaps(bounds, other, gap) for other in occupied[level]):
                    continue
                q = quat_from_yaw(angle)
                entity_pose = pose.compose(Pose((*xy, height + half_z + 0.0005), q))
                merged_params = dict(parameters)
                for key in (
                    "support_contacts",
                    "robot_contact",
                    "collider_contacts",
                    "passive_contacts",
                    "allow_sleep",
                    "simplify_convex_collider",
                    "simplify_concave_collider",
                    "replace_sdf_approximation",
                    "solver_position_iteration_count",
                    "solver_velocity_iteration_count",
                    "rigid_properties",
                ):
                    if key in entities[name].parameters:
                        if key == "rigid_properties" and isinstance(merged_params.get(key), dict):
                            merged_params[key] = {
                                **merged_params[key],
                                **entities[name].parameters[key],
                            }
                        else:
                            merged_params[key] = entities[name].parameters[key]
                merged_params["initial_orientation_wxyz"] = entity_pose.orientation_wxyz
                entity = replace(
                    entities[name],
                    asset_id=choice["asset_id"],
                    position=entity_pose.position_m,
                    parameters=merged_params,
                )
                placed.append((entity, level))
                occupied[level].append(bounds)
                break
            else:
                return None
        return placed

    def reset_state(self):
        self._utensil_grasp_state = {}
        super().reset_state()
        self.source_accessible = False
        self.tray_retrieved = False
        self.retrieved_and_closed = False
        self.pour_contact_at = None
        self.premature_pan_contact_s = 0.0
        self.poured = False
        self.cooked = False
        self.pan_support_at = None
        self.spatula_support_at = None
        self.spatula_lifted = False
        self.plate_delivery = False
        self.seared_faces = set()
        self.steak_temperature = self.config.initial_temperature_c
        self.doneness = 0.0
        self.table_contact_since = None
        self.table_contact_failed = False
        self._service_substep = self._service_previous = None
        self.color_tick = -1
        self.outcome = None
        if getattr(self, "steak_appearance", None) is not None:
            self.steak_appearance.reset()

    def reset(self, context, rng):
        super().reset(context, rng)
        tray = next(item for item in self.definitions if item.entity_id == "prep_tray")
        context.set_initial_pose(
            tray.entity_id, tray.position, tray.parameters["initial_orientation_wxyz"]
        )

    def doors_open(self, state):
        # An ajar door exposes the food even below the opening needed for retrieval.
        return not self.doors_closed(state)

    def in_cabinet(self, state, name):
        cabinet = state["entities"]["cabinet"]["position"]
        item = state["entities"][name]
        x, y, z = (p - c for p, c in zip(item["position"], cabinet, strict=True))
        hx, hy, hz = item["extents"]
        return any(
            lo[0] <= x - hx <= x + hx <= hi[0]
            and lo[1] <= y - hy <= y + hy <= hi[1]
            and height < z
            and z + hz <= ceiling
            for lo, hi, height, ceiling in self.shelf_bounds
        )

    def outside_cabinet(self, state, name):
        origin = state["entities"]["cabinet"]["position"]
        entity = state["entities"][name]
        local = tuple(p - c for p, c in zip(entity["position"], origin, strict=True))
        extents = entity["extents"]
        lo, hi = (
            getattr(self, "_hot_cabinet_footprint", None)
            or (self.config.tabletop.footprints_xy_m.cabinet[0])
        )
        ceiling = getattr(self, "_hot_upper_ceiling_m", None)
        if ceiling is None:
            ceiling = self.config.upper_shelf.ceiling_m
        closed_door_front = state["entities"]["cold_door"]["position"][1] - origin[1]
        return (
            local[1] + extents[1] <= min(lo[1], closed_door_front)
            or local[0] + extents[0] <= lo[0]
            or local[0] - extents[0] >= hi[0]
            or local[1] - extents[1] >= hi[1]
            or local[2] - extents[2] >= ceiling
        )

    def cabinet_ready(self, state):
        retained = getattr(self, "_hot_retained_ids", None) or self.config.retained_ids
        return self.doors_closed(state) and all(
            self.in_cabinet(state, name)
            and not state["entities"][name].get("grasped", False)
            and upward_support(state["entities"][name], "cabinet") > 0.05
            for name in retained
        )

    def transfer_objects_clear(self, state):
        return self.outside_cabinet(state, "prep_tray") and self.outside_cabinet(state, "steak")

    def update_transfer(self, state, on_pan, table_contact):
        entities = state["entities"]
        steak, tray, pan = (entities[name] for name in ("steak", "prep_tray", "hotplate"))
        now = state["sim_time_s"]
        on_tray = upward_support(steak, "prep_tray") > 0.02
        both_outside = self.transfer_objects_clear(state)
        if not self.tray_retrieved:
            if not on_tray or not super().doors_open(state):
                self.source_accessible = False
            elif (
                self.in_cabinet(state, "prep_tray")
                and self.in_cabinet(state, "steak")
                and upward_support(tray, "cabinet") > 0.05
            ):
                self.source_accessible = True
            self.tray_retrieved = self.source_accessible and both_outside
        if self.tray_retrieved and on_tray and both_outside and self.cabinet_ready(state):
            self.retrieved_and_closed = True

        contacts = steak.get("support_contact_n", {})
        fingers = steak.get("contact_force_n") or {}
        interrupted = (
            not both_outside
            or self.doors_open(state)
            or table_contact is not False
            or steak.get("grasped", False)
            or max(fingers.get("left_finger_n", 0), fingers.get("right_finger_n", 0)) >= 0.08
            or contacts.get("spatula", 0) >= 0.005
            or contacts.get("plate", 0) >= 0.005
        )
        if interrupted or not self.retrieved_and_closed:
            self.pour_contact_at = None
        elif on_tray:
            pan_distance = hypot(*(tray["position"][i] - pan["position"][i] for i in range(2)))
            pan_radius = self.pan_geometry[1] ** 0.5
            if (
                tray["rotation"][2][2] < cos(radians(15))
                and pan_distance <= pan_radius + self.tray_radius_m
                and tray["position"][2] >= pan["position"][2] + self.pan_geometry[2] - 0.03
            ):
                self.pour_contact_at = now
            else:
                self.pour_contact_at = None
        elif on_pan and recent_support(now, self.pour_contact_at):
            self.poured = True

    def update_serving_transfer(self, state, on_pan, table_contact):
        entities = state["entities"]
        steak, pan, spatula = (entities[name] for name in ("steak", "hotplate", "spatula"))
        now = state["sim_time_s"]
        contacts = steak.get("support_contact_n", {})
        if on_pan:
            self.pan_support_at = now
            self.spatula_support_at = None
        elif table_contact is not False or contacts.get("prep_tray", 0) >= 0.005:
            self.pan_support_at = None
            self.spatula_support_at = None
        elif (
            spatula.get("grasped", False)
            and upward_support(steak, "spatula") > 0.5 * self.steak_weight_n
            and contacts.get("hotplate", 0) < 0.005
            and contacts.get("plate", 0) < 0.005
        ):
            near_pan = sum((steak["position"][i] - pan["position"][i]) ** 2 for i in range(2))
            pan_surface = pan["position"][2] + self.pan_geometry[2]
            lifted_from_pan = (
                recent_support(now, self.pan_support_at)
                and near_pan < self.pan_geometry[1]
                and steak["position"][2] > pan_surface + self.pan_geometry[3] + 0.015
            )
            if lifted_from_pan or recent_support(now, self.spatula_support_at):
                self.spatula_support_at = now
                self.spatula_lifted = True

    def _advance_steak(self, state, dt):
        self._advance_temperature(state, dt)
        entities = state["entities"]
        steak = entities["steak"]
        table_contact = _food_touches_table(state, "steak")
        on_pan = steak_on_hotplate(steak, entities["hotplate"], *self.pan_geometry)
        self._observe_transfer_contacts(state, dt, on_pan, table_contact)
        if not self.seared_faces:
            self.steak_temperature = self.temperatures[self.config.target_id]
        if on_pan:
            self.seared_faces.add(0 if steak["rotation"][2][2] > 0 else 1)
        if self.seared_faces:
            self.steak_temperature, self.doneness = step_single_side_cooking(
                self.config, self.steak_temperature, self.doneness, on_pan, dt
            )
        low, high = self.config.cooked_range
        if self.poured and len(self.seared_faces) == 1 and low <= self.doneness <= high:
            self.cooked = True
            self.update_serving_transfer(state, on_pan, table_contact)
        return on_pan

    def update(self, state, dt):
        if self.outcome is not None:
            return ()
        if getattr(self, "_ruabench_decimated_substeps", 1) > 1:
            self._service_previous = state
            entities = state["entities"]
            on_pan = steak_on_hotplate(entities["steak"], entities["hotplate"], *self.pan_geometry)
        else:
            on_pan = self._advance_steak(state, dt)
        visuals = self.thermal_visuals(only_changed=True)
        appearance = getattr(self, "steak_appearance", None)
        if appearance is None or not (on_pan or self.doneness > 0):
            return visuals
        appearance.step((self.steak_temperature,) * 2, dt)
        tick = int(state["sim_time_s"] * 5)
        if tick == self.color_tick:
            return visuals
        self.color_tick = tick
        return (*visuals, *self.steak_visuals())

    def step_substep_forces(self, scene, dt):
        if self._service_previous is not None and not self._service_has_terminal():
            self._advance_steak(self._service_previous, dt)

    def _observe_transfer_contacts(self, state, dt, on_pan, table_contact):
        if not self.poured:
            self.update_transfer(state, on_pan, table_contact)
            if on_pan and not self.poured:
                self.premature_pan_contact_s += dt
        now = state["sim_time_s"]
        if table_contact is True:
            self.table_contact_since = (
                now if self.table_contact_since is None else self.table_contact_since
            )
            if now - self.table_contact_since + 1e-9 >= self.config.table_contact_dwell_s:
                self.table_contact_failed = True
        else:
            self.table_contact_since = None

    def _service_has_terminal(self):
        if self.outcome is not None:
            return True
        if self._service_substep is None:
            return False
        _, (_, _, _, _, failure, complete, _) = self._service_substep
        return bool(failure or complete)

    def step_substep_events(self, scene, dt, sim_time_s):
        if self._service_has_terminal():
            return
        state = self._read_serving(scene, dt, sim_time_s)
        self._service_observe(state)

    def begin_score_window(self, length):
        if self._service_has_terminal():
            return None
        # The hook here only integrates internal cooking history. It neither
        # applies a body wrench nor changes the next physics input.
        return ScoreWindow(
            self, length, self._read_serving, self._serving_window, process_only=True
        )

    def _serving_window(self, frames, dt):
        import numpy as np

        rows = [s["entities"]["steak"] for s in frames]
        lost = np.asarray([r["position"][2] for r in rows], dtype=np.float64) < 0.78
        for state, dropped in zip(frames, lost, strict=True):
            self.step_substep_forces(None, dt)
            self._service_observe(state, dropped=bool(dropped))
            if self._service_has_terminal():
                break

    def _read_serving(self, scene, dt, sim_time_s):
        names = getattr(self, "_hot_substep_entities", None)
        joints = getattr(self, "_hot_substep_joints", None)
        if names is None or joints is None:
            doors = tuple(self.config.get("door_ids", ("cold_door",)))
            names = (
                "steak",
                "prep_tray",
                "spatula",
                "hotplate",
                "plate",
                "cabinet",
                *doors,
                *self.config.retained_ids,
            )
            joints = tuple((name, "angle_rad") for name in doors)
        return scene.read_substep_state(
            names,
            dt,
            sim_time_s,
            joints=joints,
            contacts=True,
        )

    def _service_observe(self, state, *, dropped=None):
        if self._service_previous is not None:
            self._service_previous = state
        self._service_substep = state, self._observe_serving(state, dropped=dropped)

    def steak_visuals(self):
        return tuple(
            replace(command, entity_id="steak")
            for command in self.steak_appearance.commands(
                (self.doneness,) * 2,
                uniform=True,
                cooked_limit=self.config.cooked_range[1],
                burn_limit=self.config.burn_limit,
            )
        )

    def visual_commands_at_reset(self, state):
        if state["sim_time_s"] != 0:
            return ()
        if getattr(self, "steak_appearance", None) is None:
            self.steak_appearance = _SteakAppearance.from_usd(*self.steak_source)
        return (*super().visual_commands_at_reset(state), *self.steak_visuals())

    def served(self, state):
        steak, plate = (state["entities"][name] for name in ("steak", "plate"))
        support = steak.get("support_contact_n", {})
        fingers = steak.get("contact_force_n") or {}
        supported_on_plate = (
            upward_support(steak, "plate") > 0.5 * self.steak_weight_n
            and _food_touches_table(state, "steak") is False
            and abs(steak["rotation"][2][2]) > 0.85
            and _plate_fraction(steak, plate, *self.serving_outlines) > 0.5
        )
        self.plate_delivery = supported_on_plate and (
            self.plate_delivery or recent_support(state["sim_time_s"], self.spatula_support_at)
        )
        return (
            self.plate_delivery
            and support.get("spatula", 0) < 0.005
            and not steak.get("grasped", False)
            and max(fingers.get("left_finger_n", 0), fingers.get("right_finger_n", 0)) < 0.08
            and hypot(*steak["velocity"]) < 0.025
        )

    def _observe_serving(self, state, *, dropped=None):
        entities = state["entities"]
        steak = entities["steak"]
        now = state["sim_time_s"]
        peak = max(self.peak_temperatures[n] for n in self.config.retained_ids)
        served = self.served(state)
        cabinet_ready = self.cabinet_ready(state)
        single_face = len(self.seared_faces) == 1
        ready = self.cooked and served and cabinet_ready and single_face
        self.since = (now if self.since is None else self.since) if ready else None
        dwell = now - self.since if self.since is not None else 0
        failure = ""
        if peak > self.config.temperature_limit_c:
            failure = "remaining_food_overheated"
        elif any(self.outside_cabinet(state, name) for name in self.config.retained_ids):
            failure = "remaining_food_removed"
        elif self.doneness > self.config.cooked_range[1]:
            failure = "steak_overcooked"
        elif steak.get("grasped", False):
            failure = "direct_steak_grasp"
        elif steak["position"][2] < 0.78 if dropped is None else dropped:
            failure = "steak_dropped"
        elif self.table_contact_failed:
            failure = "steak_touched_table"
        elif len(self.seared_faces) > 1:
            failure = "steak_seared_both_sides"
        elif self.premature_pan_contact_s + 1e-9 >= 0.10:
            failure = "steak_panned_before_tray_transfer"
        complete = (
            not failure
            and ready
            and dwell + 1e-9 >= self.config.required_dwell_s
            and now <= self.config.timeout_s + 1e-9
        )
        if not failure and not complete and now + 1e-9 >= self.config.timeout_s:
            failure = "timeout"
        return served, cabinet_ready, single_face, peak, failure, complete, dwell

    def check_subtasks(self, state):
        if self.outcome is not None:
            return {
                key: bool(self.outcome.metrics[f"subtask_{key}"]) for key in self.subtask_weights
            }, self.outcome.reason if self.outcome.status == TaskStatus.FAILURE else ""
        observation = self._service_substep
        if observation is None or (
            not self._service_has_terminal()
            and state["sim_time_s"] - observation[0]["sim_time_s"] > 1e-9
        ):
            observation = state, self._observe_serving(state)
        state, observed = observation
        served, cabinet_ready, single_face, peak, failure, complete, dwell = observed
        entities = state["entities"]
        steak = entities["steak"]
        checks = {
            "tray_retrieved": self.tray_retrieved,
            "retrieved_and_closed": self.retrieved_and_closed,
            "poured": self.poured,
            "single_side_cooked": self.cooked,
            "served": served,
            "native": complete,
        }
        on_tray = upward_support(steak, "prep_tray") > 0.02
        loaded_tray_clear = on_tray and self.transfer_objects_clear(state)
        low, high = self.config.cooked_range
        current = {
            "tray_retrieved": self.source_accessible
            and loaded_tray_clear
            and super().doors_open(state),
            "retrieved_and_closed": self.tray_retrieved and loaded_tray_clear and cabinet_ready,
            "poured": self.poured
            and not on_tray
            and steak_on_hotplate(steak, entities["hotplate"], *self.pan_geometry),
            "single_side_cooked": self.poured and single_face and low <= self.doneness <= high,
            "served": served,
            "native": complete,
        }
        self._score_metrics = {
            **{key: float(passed) for key, passed in checks.items() if key != "native"},
            **{f"current_subtask_{key}": value for key, value in current.items()},
            "source_accessible": self.source_accessible,
            "spatula_lifted": float(self.spatula_lifted),
            "remaining_peak_c": peak,
            "open_time_s": self.open_time_s,
            "premature_pan_contact_s": self.premature_pan_contact_s,
            "doneness": self.doneness,
            "stable_s": dwell,
        }
        return checks, failure

    def verify(self, state, checked):
        if self.outcome is not None:
            return self.outcome.status, self.outcome.reason
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["native"]:
            return TaskStatus.SUCCESS, "steak_served_and_cabinet_closed"
        if state["sim_time_s"] + 1e-9 >= self.config.timeout_s:
            return TaskStatus.FAILURE, "timeout"
        return TaskStatus.RUNNING, ""

    def calculate_score(self, subtasks, status):
        if self.outcome is not None:
            return self.outcome.score, dict(self.outcome.metrics)
        score, breakdown = weighted_score(status, self.subtask_weights, subtasks)
        return score, {**self._score_metrics, **breakdown, "score": score / 100}

    def evaluate(self, state):
        if self.outcome is not None:
            return self.outcome
        result = super().evaluate(state)
        if result.status != TaskStatus.RUNNING:
            self.outcome = result
        return result

    def state_fields(self):
        return {
            **super().state_fields(),
            "steak_cooking": {"temperature_c": self.steak_temperature, "doneness": self.doneness},
        }
