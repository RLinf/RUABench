from collections import deque
from dataclasses import replace
from functools import lru_cache
from itertools import product
from math import atan2, cos, pi, sin, sqrt
from pathlib import Path

import numpy as np

from rbench.env.scene.assets import AssetResolver
from rbench.env.scene.mechanisms import BistableHinge
from rbench.env.scene.objects import RigidPoint
from rbench.env.scene.scene_types import BodyWrenchCommand, DeviceCommand, configured_entities
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus

__all__ = ["CartonShipTask", "ScoredCartonShipTask"]

# Pack four real mesh objects, close passive flaps and load a moving carrier.


def _turn(vector, axis, angle):
    c, s = cos(angle), sin(angle)
    dot = sum(a * b for a, b in zip(axis, vector))
    return tuple(
        vector[i] * c
        + (axis[(i + 1) % 3] * vector[(i + 2) % 3] - axis[(i + 2) % 3] * vector[(i + 1) % 3]) * s
        + axis[i] * dot * (1 - c)
        for i in range(3)
    )


@lru_cache(maxsize=32)
def _containment_vertices(path, modified):
    with np.load(path, allow_pickle=False) as data:
        points = np.asarray(data["vertices"], dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
        raise ValueError("cargo containment geometry requires finite xyz vertices")
    points.flags.writeable = False
    return points


def _sample_pickup_poses(definitions, cargo_ids, packing, rng):
    """Sample one shared pickup region, checking whole rotated footprints."""
    cargo = [e for e in definitions if e.entity_id in cargo_ids]
    region = packing.get("pickup_region_xy_m")
    robot = next((e for e in definitions if e.role == "robot"), None)
    gap = float(packing.get("pickup_gap_m", 0.005))
    if gap < 0:
        raise ValueError("pickup gap must be nonnegative")
    if region is not None:
        region = np.asarray(region, dtype=float)
        if (
            region.shape != (2, 2)
            or not np.isfinite(region).all()
            or (region[:, 1] <= region[:, 0]).any()
        ):
            raise ValueError("pickup region needs increasing finite x/y bounds")
        rng.shuffle(cargo)
        cargo.sort(key=lambda e: np.prod(e.parameters["half_size"][:2]), reverse=True)
    for _ in range(100 if region is not None else 1):
        result, occupied = {}, []
        for entity in cargo:
            for _ in range(300):
                yaw = rng.uniform(-packing.yaw_jitter_rad, packing.yaw_jitter_rad)
                hx, hy = entity.parameters["half_size"][:2]
                half = np.asarray(
                    (
                        abs(cos(yaw)) * hx + abs(sin(yaw)) * hy,
                        abs(sin(yaw)) * hx + abs(cos(yaw)) * hy,
                    )
                )
                if region is None:
                    jitter = packing.position_jitter_m
                    xy = np.asarray([v + rng.uniform(-jitter, jitter) for v in entity.position[:2]])
                else:
                    lo, hi = region[:, 0] + half, region[:, 1] - half
                    if (hi <= lo).any():
                        continue
                    xy = np.asarray([rng.uniform(lo[i], hi[i]) for i in range(2)])
                if region is not None and robot is not None:
                    height = entity.parameters["grasp_local_offset_m"][2]
                    minimum = (
                        packing.get("low_pickup_min_radius_m", 0)
                        if height < 0.10
                        else packing.get("pickup_min_radius_m", 0)
                    )
                    if np.linalg.norm(xy - np.asarray(robot.position[:2])) < minimum:
                        continue
                low, high = xy - half, xy + half
                if all(((high + gap < lo) | (hi + gap < low)).any() for lo, hi in occupied):
                    occupied.append((low, high))
                    result[entity.entity_id] = ((*map(float, xy), entity.position[2]), yaw)
                    break
            else:
                break
        if len(result) == len(cargo):
            return result
    raise ValueError("could not sample separated cargo inside the pickup region")


class CartonShipTask(BaseTask):
    expert_failure_is_task_failure = False

    task_id = "CARTON-SHIP-01"
    instruction = "Pack all four objects into the carton, close its flaps, and place it on the passing tray before it leaves."
    config_fields = frozenset(
        {
            "entities",
            "packing",
            "panel_ids",
            "belt_speed_m_s",
            "shipping_y_m",
            "tray_jitter_m",
            "carton_jitter_m",
            "closed_angle_tolerance_rad",
            "closed_rate_tolerance_rad_s",
            "fold",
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
        shift = rng.uniform(-self.config.tray_jitter_m, self.config.tray_jitter_m)
        offset = tuple(rng.uniform(-value, value) for value in self.config.carton_jitter_m) + (0,)
        carton = {"nest", "base", *self.config.panel_ids}
        definitions = []
        for entity in configured_entities(self.task_id, self.config.entities):
            if entity.entity_id == "tray":
                delta = (0, shift, 0)
            elif entity.entity_id in carton:
                delta = offset
            else:
                definitions.append(entity)
                continue
            definitions.append(
                replace(entity, position=tuple(entity.position[i] + delta[i] for i in range(3)))
            )
        self.definitions = tuple(definitions)
        self.parts = {e.entity_id: e for e in self.definitions}
        self.hinges = {
            name: BistableHinge(0, 0, tuple(self.parts[name].parameters["hinge_axis_local"]))
            for name in self.config.panel_ids
        }
        self.corners = {}
        for name in ("base", *self.config.panel_ids):
            parts = self.parts[name].parameters["parts"]
            lo = [min(p["position"][i] - p["half_size"][i] for p in parts) for i in range(3)]
            hi = [max(p["position"][i] + p["half_size"][i] for p in parts) for i in range(3)]
            self.corners[name] = tuple(product(*zip(lo, hi)))
        self.packing = self.config.get("packing")
        self.cargo_ids = tuple(self.packing.object_ids) if self.packing else ()
        self.cargo_corners = {}
        if self.packing:
            definitions = []
            pickup = self.sample_pickup_poses(rng)
            for entity in self.definitions:
                if entity.entity_id in self.cargo_ids:
                    position, yaw = pickup[entity.entity_id]
                    parameters = {
                        **entity.parameters,
                        "initial_orientation_wxyz": (cos(yaw / 2), 0, 0, sin(yaw / 2)),
                        "rigid_properties": {
                            **entity.parameters.get("rigid_properties", {}),
                            "enable_ccd": True,
                        },
                    }
                    entity = replace(entity, position=position, parameters=parameters)
                    half = entity.parameters["half_size"]
                    geometry = entity.parameters.get("containment_geometry")
                    if geometry:
                        if Path(geometry).name != geometry:
                            raise ValueError(
                                "containment geometry must be a file in its asset package"
                            )
                        # Resolve binary siblings through the same external-asset mapping
                        # as the USD loader; wheels carry recipes, not NPZ assets.
                        path = AssetResolver().resolve(entity).usd_path.parent / geometry
                        self.cargo_corners[entity.entity_id] = _containment_vertices(
                            str(path), path.stat().st_mtime_ns
                        )
                    else:
                        self.cargo_corners[entity.entity_id] = np.asarray(
                            tuple(
                                product((-half[0], half[0]), (-half[1], half[1]), (0, 2 * half[2]))
                            ),
                            dtype=float,
                        )
                definitions.append(entity)
            self.definitions = tuple(definitions)
            self.parts = {e.entity_id: e for e in self.definitions}
        self.cargo_bounds = {
            name: np.asarray(tuple(product(*zip(points.min(0), points.max(0)))))
            for name, points in self.cargo_corners.items()
        }
        self.mass_kg = sum(self.parts[name].parameters["mass_kg"] for name in self.corners)
        self.mass_kg += sum(self.parts[n].parameters["mass_kg"] for n in self.cargo_ids)
        self.tray = self.parts["tray"]
        self.sampled = {
            "seed": seed,
            "tray_start_y_m": self.tray.position[1],
            "carton_offset_m": offset,
            "carton_start_m": self.parts["base"].position,
            "carton_usd_path": self.parts["base"].parameters["usd_path"],
            "tray_usd_path": self.tray.parameters["usd_path"],
            "pickup_region_xy_m": tuple(
                tuple(float(v) for v in row) for row in self.packing.pickup_region_xy_m
            )
            if self.packing and self.packing.get("pickup_region_xy_m")
            else None,
        }
        self.sampled["cargo_assets"] = {
            n: self.parts[n].parameters["usd_path"] for n in self.cargo_ids
        }
        self.sampled["cargo_initial_poses"] = {
            n: {
                "position_m": self.parts[n].position,
                "orientation_wxyz": self.parts[n].parameters.get(
                    "initial_orientation_wxyz", (1, 0, 0, 0)
                ),
            }
            for n in self.cargo_ids
        }
        self.since = None

    def sample_pickup_poses(self, rng):
        """Standalone pickup layout; compositions may already own the cargo poses."""
        return _sample_pickup_poses(self.definitions, self.cargo_ids, self.packing, rng)

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)

    def reset(self, context, rng):
        self.since = None
        for entity in self.definitions:
            if entity.role not in {"movable", "movable_container"}:
                continue
            p = entity.parameters
            angle = p.get("initial_angle_rad", 0)
            axis = p.get("hinge_axis_local", (0, 0, 1))
            orientation = (cos(angle / 2), *(v * sin(angle / 2) for v in axis))
            if self.packing and entity.entity_id in self.corners:
                from rbench.experts.geometry import multiply

                yaw = self.packing.carton_yaw_rad
                orientation = multiply((cos(yaw / 2), 0, 0, sin(yaw / 2)), orientation)
            elif entity.entity_id in self.cargo_ids:
                orientation = tuple(p.get("initial_orientation_wxyz", (1, 0, 0, 0)))
            context.set_initial_pose(entity.entity_id, entity.position, orientation)

    def angles(self, state):
        base = state["entities"]["base"]
        return {
            name: hinge.measure(base, state["entities"][name])
            for name, hinge in self.hinges.items()
        }

    def closed(self, state):
        return all(
            abs(angle) <= self.config.closed_angle_tolerance_rad
            and abs(rate) <= self.config.closed_rate_tolerance_rad_s
            for angle, rate, _ in self.angles(state).values()
        )

    def update(self, state, dt):
        commands = [DeviceCommand("conveyor", self.config.belt_speed_m_s)]
        reaction = [0.0, 0.0, 0.0]
        for name, (_, rate, axis) in self.angles(state).items():
            item = state["entities"][name]
            p = self.parts[name].parameters
            center = p["parts"][0]["position"]
            lever = [sum(item["rotation"][i][j] * center[j] for j in range(3)) for i in range(3)]
            gravity = p["mass_kg"] * 9.81 * (lever[0] * axis[1] - lever[1] * axis[0])
            limit = p["hinge_friction_nm"]
            # A bounded static-friction reaction has no preferred flap angle.
            magnitude = max(-limit, min(limit, -gravity - p["hinge_inertia_kg_m2"] * rate / dt))
            magnitude -= p["hinge_damping_nm_s"] * rate
            torque = tuple(magnitude * v for v in axis)
            reaction = [reaction[i] - torque[i] for i in range(3)]
            commands.append(BodyWrenchCommand(name, torque_nm=torque))
        commands.append(BodyWrenchCommand("base", torque_nm=tuple(reaction)))
        return tuple(commands)

    def loaded(self, state):
        if not self.closed(state) or not self.packed(state):
            return False
        entities = state["entities"]
        tray, base = entities["tray"], entities["base"]
        if min(base["rotation"][2][2], tray["rotation"][2][2]) < 0.98:
            return False
        inside = self.tray.parameters["interior_half_size"]
        floor = self.tray.parameters["support_height_m"]
        for name, corners in self.corners.items():
            item = entities[name]
            if (
                item.get("grasped", False)
                or (item.get("contact_force_n") or {}).get("robot_n", 0) > 0.05
            ):
                return False
            if max(abs(v) for v in self.relative_velocity(item, tray)) > 0.03:
                return False
        bottom_z = min(p[2] for p in self.corners["base"])
        bottom = [p for p in self.corners["base"] if abs(p[2] - bottom_z) < 1e-9]
        for point in bottom:
            world = RigidPoint(point).position(base)
            delta = [world[i] - tray["position"][i] for i in range(3)]
            local = [sum(tray["rotation"][j][i] * delta[j] for j in range(3)) for i in range(3)]
            if (
                any(abs(local[i]) > inside[i] + 0.002 for i in (0, 1))
                or local[2] < floor - 0.002
                or local[2] > floor + 0.006
            ):
                return False
        support = base.get("support_contact_force_w", {}).get("tray", (0, 0, 0))
        upward = sum(support[i] * tray["rotation"][i][2] for i in range(3))
        required_support = self.mass_kg * 9.81 * 0.4
        return (
            base.get("support_contact_n", {}).get("tray", 0) > required_support
            and upward > required_support
            and abs(base["position"][2] - tray["floor_z"]) < 0.006
        )

    def cargo_inside(self, name, state, *, released=True, check_velocity=True):
        base, item = state["entities"]["base"], state["entities"][name]
        half = self.parts["base"].parameters["interior_half_size"]
        floor = self.parts["base"].parameters["support_height_m"]
        if released and (
            item.get("grasped", False)
            or (item.get("contact_force_n") or {}).get("robot_n", 0) > 0.05
        ):
            return False
        padding = self.parts[name].parameters.get("containment_padding_m", 0)
        bounds = getattr(self, "cargo_bounds", {}).get(name)
        if bounds is not None:
            # Conservative broad phase; boundary cases keep the complete mesh test.
            points = (
                np.einsum(
                    "ij,kj->ik",
                    bounds,
                    np.asarray(item["rotation"]),
                    optimize=False,
                )
                + item["position"]
            )
            local_bounds = np.einsum(
                "ij,jk->ik",
                points - base["position"],
                np.asarray(base["rotation"]),
                optimize=False,
            )
            lower = np.asarray(
                [-half[0] - 0.002 + padding, -half[1] - 0.002 + padding, floor - 0.002 + padding]
            )
            upper = np.asarray(
                [
                    half[0] + 0.002 - padding,
                    half[1] + 0.002 - padding,
                    floor + half[2] + 0.002 - padding,
                ]
            )
            lo, hi = local_bounds.min(0), local_bounds.max(0)
            # This margin only selects the fast path; scoring limits stay unchanged.
            margin = 1e-10
            if (hi < lower - margin).any() or (lo > upper + margin).any():
                return False
            if (lo > lower + margin).all() and (hi < upper - margin).all():
                return not check_velocity or all(
                    abs(v) < 0.03 for v in self.relative_velocity(item, base)
                )
        # Keep geometry checks off BLAS workers while the recorder forks ffmpeg.
        points = (
            np.einsum(
                "ij,kj->ik",
                self.cargo_corners[name],
                np.asarray(item["rotation"]),
                optimize=False,
            )
            + item["position"]
        )
        local = np.einsum(
            "ij,jk->ik",
            points - base["position"],
            np.asarray(base["rotation"]),
            optimize=False,
        )
        if (
            (np.abs(local[:, :2]) > np.asarray(half[:2]) + 0.002 - padding).any()
            or local[:, 2].min() < floor - 0.002 + padding
            or local[:, 2].max() > floor + half[2] + 0.002 - padding
        ):
            return False
        return not check_velocity or all(abs(v) < 0.03 for v in self.relative_velocity(item, base))

    @staticmethod
    def relative_velocity(item, frame):
        return (item["velocity"][i] - frame["velocity"][i] for i in range(3))

    def packed(self, state):
        return all(self.cargo_inside(n, state) for n in self.cargo_ids)

    def _over_tray(self, state):
        entities = state["entities"]
        if "tray" not in entities or "half_size" not in entities["tray"]:
            return False
        base, tray = entities["base"], entities["tray"]
        local = np.asarray(tray["rotation"]).T @ (np.asarray(base["position"]) - tray["position"])
        return all(abs(local[i]) < tray["half_size"][i] for i in range(2))

    def _far_flap_orientation(self, state):
        from rbench.experts.geometry import multiply

        rotation = state["entities"]["base"]["rotation"]
        yaw = atan2(-rotation[1][1], -rotation[0][1])
        return multiply(
            (cos(yaw / 2), 0, 0, sin(yaw / 2)),
            (sin(pi / 18), 0, cos(pi / 18), 0),
        )

    def expert_targets(self, selector, state, completed, context):
        if self.task_id != "CARTON-SHIP-01":
            return super().expert_targets(selector, state, completed, context)
        if selector == "carton_alignment":
            # Decide before approaching. Once a push starts, finish releasing
            # and retreating even after it reaches the centering threshold.
            if (
                "carton" in completed
                or self.loaded(state)
                or self.expert_condition("carton_centered", state, context, {})
            ):
                return [], True
            return [{"key": "carton"}], True
        if selector == "cargo_pickup_order":
            remaining = [name for name in self.cargo_ids if name not in completed]
            # Pick taller cargo first so descending onto a low item cannot
            # clip a tall neighbour on the pickup table.
            remaining.sort(
                key=lambda name: (
                    -float(self.parts[name].parameters["half_size"][2]),
                    name,
                )
            )
            return [{"key": name, "object_id": name} for name in remaining], True
        return super().expert_targets(selector, state, completed, context)

    def expert_step(self, step, state):
        standalone = self.task_id == "CARTON-SHIP-01"
        target = step.get("target_query")
        if (
            step.get("skill") == "move"
            and (target == "flap_above" or (standalone and target == "flap_outside"))
            and (self.packing or {}).get("expert_stage_empty_carton", False)
            and self._over_tray(state)
        ):
            # Positioning above or outside an open flap is a noncontact
            # transfer. Allowing contact with every flap lets the palm catch an
            # open lid and tip the carton during descent.
            step = {**step, "contacts": []}
            if step.get("target_query") == "flap_outside" and step.get("target_id") != "south":
                step = {**step, "linear_axis": "z"}
        if (
            step.get("skill") == "move"
            and step.get("target_id") == "south"
            and step.get("target_query") == "flap_above"
            and (self.packing or {}).get("expert_stage_empty_carton", False)
            and self._over_tray(state)
        ):
            from rbench.experts.geometry import multiply
            from rbench.motion.types import Pose

            base = state["entities"]["base"]
            yaw = atan2(-base["rotation"][1][1], -base["rotation"][0][1])
            orientation = self._far_flap_orientation(state)
            current = state["robot"]["hand_quaternion"]
            rotation = multiply(orientation, (current[0], -current[1], -current[2], -current[3]))
            offset = Pose((0, 0, 0), rotation).apply(
                tuple(
                    state["robot"]["hand_position"][i] - state["robot"]["finger_mid_position"][i]
                    for i in range(3)
                )
            )
            point = list(self.expert_target("flap_contact", state, {}, step))
            point[2] += 0.075 if standalone else 0.06
            point[0] -= 0.05 * cos(yaw)
            point[1] -= 0.05 * sin(yaw)
            return {
                **step,
                "contacts": [],
                "goal": {
                    "position_m": tuple(point[i] + offset[i] for i in range(3)),
                    "orientation_wxyz": orientation,
                },
            }
        if (
            step.get("skill") == "move"
            and step.get("target_id") == "south"
            and step.get("target_query")
            in {"flap_outside", "flap_contact", "flap_push", "flap_retreat"}
            and (self.packing or {}).get("expert_stage_empty_carton", False)
            and self._over_tray(state)
        ):
            return {**step, "keep_orientation": True}
        if step.get("skill") == "move" and step.get("target_query") == "carton_align_stage":
            from rbench.experts.geometry import multiply
            from rbench.motion.types import Pose

            tray = state["entities"]["tray"]
            yaw = atan2(tray["rotation"][1][0], tray["rotation"][0][0])
            orientation = multiply((cos(yaw / 2), 0, 0, sin(yaw / 2)), (0, 1, 0, 0))
            current = state["robot"]["hand_quaternion"]
            rotation = multiply(orientation, (current[0], -current[1], -current[2], -current[3]))
            offset = Pose((0, 0, 0), rotation).apply(
                tuple(
                    state["robot"]["hand_position"][i] - state["robot"]["finger_mid_position"][i]
                    for i in range(3)
                )
            )
            point = self.expert_target("carton_align_stage", state, {}, step)
            goal = {
                "position_m": tuple(point[i] + offset[i] for i in range(3)),
                "orientation_wxyz": orientation,
            }
            return {**step, "goal": goal}
        if step.get("skill") == "grasp" and step.get("object_id") in self.cargo_ids:
            from rbench.experts.geometry import multiply

            item = state["entities"][step["object_id"]]
            yaw = atan2(item["rotation"][1][0], item["rotation"][0][0])
            current = state["robot"]["hand_quaternion"]
            grasp_adjustment = {}
            if abs(item["rotation"][2][2]) < 0.7:
                # A tilted asset rotates its authored hand anchor too. Rebuild
                # the finger midpoint above the rotated bounds for a top-down grasp.
                entity = next(e for e in self.definitions if e.entity_id == step["object_id"])
                bounds = next(
                    (
                        p
                        for p in entity.parameters.get("parts", ())
                        if p.get("name") == "source_bounds"
                    ),
                    None,
                )
                if bounds is not None:
                    local = bounds["position"]
                    centre = [
                        item["position"][i]
                        + sum(item["rotation"][i][j] * local[j] for j in range(3))
                        for i in range(3)
                    ]
                    anchor = entity.parameters["grasp_local_offset_m"]
                    top_clearance = anchor[2] - local[2] - bounds["half_size"][2]
                    world_half_height = sum(
                        abs(item["rotation"][2][j]) * bounds["half_size"][j] for j in range(3)
                    )
                    desired = [centre[0], centre[1], centre[2] + world_half_height + top_clearance]
                    grasp_adjustment["world_grasp_offset_m"] = tuple(
                        desired[i] - item["grasp_position"][i] for i in range(3)
                    )
                    yaw = atan2(item["rotation"][1][2], item["rotation"][0][2])
                    grasp_adjustment["grasp_stability_requires_upright"] = False
            max_grasp_width = state["robot"].get("gripper_max_width_m", 0.08)
            grasp_fit_margin = 0.004
            pre_grasp_margin = (
                float(self.packing.get("expert_grasp_width_margin_m", 0.016))
                if standalone
                else grasp_fit_margin
            )
            angles = [yaw, yaw + pi]
            if standalone and not grasp_adjustment and "half_size" in item:
                hx, hy = item["half_size"][:2]
                if hx < hy:
                    # Prefer pinching across the narrower horizontal axis.
                    angles = [yaw + pi / 2, yaw + 3 * pi / 2]
                    alt_angles = [yaw, yaw + pi]
                    narrow_cx = abs(cos(yaw))
                else:
                    alt_angles = [yaw + pi / 2, yaw + 3 * pi / 2]
                    narrow_cx = abs(sin(yaw))
                narrow, wide = min(hx, hy), max(hx, hy)
                narrow_overhangs_belt = (
                    "position" in item
                    and item["position"][0] + 0.11 * narrow_cx + 0.03 * (1.0 - narrow_cx) > -0.160
                )
                if 2 * wide < max_grasp_width - grasp_fit_margin and (
                    wide <= 1.25 * max(narrow, 1e-6) or narrow_overhangs_belt
                ):
                    # Both horizontal axes fit the open gripper, and either the
                    # item is nearly square or the narrow-axis palm would crowd
                    # the conveyor/tray rim; allow belt-parallel alignment.
                    angles.extend(alt_angles)
            elif (
                not grasp_adjustment
                and "half_size" in item
                and 2 * max(item["half_size"][:2]) < max_grasp_width - grasp_fit_margin
            ):
                angles.extend((yaw + pi / 2, yaw + 3 * pi / 2))
            candidates = [multiply((cos(a / 2), 0, 0, sin(a / 2)), (0, 1, 0, 0)) for a in angles]
            orientation = (
                candidates[0]
                if step["object_id"] in self.packing.get("expert_object_yaw_grasp_ids", ())
                else max(candidates, key=lambda q: abs(sum(a * b for a, b in zip(q, current))))
            )
            if len(candidates) == 4 and step["object_id"] not in self.packing.get(
                "expert_object_yaw_grasp_ids", ()
            ):
                from rbench.motion.types import Pose

                # The packing station has a belt along world Y. For
                # small cargo fitting either finger axis, keep the wide palm
                # parallel to that belt instead of overhanging its side rail.
                orientation = min(
                    candidates,
                    key=lambda q: (
                        round(abs(Pose((0, 0, 0), q).apply((0, 1, 0))[0]), 6),
                        -abs(sum(a * b for a, b in zip(q, current))),
                    ),
                )
            wrist_clearance = (
                not grasp_adjustment
                and step["object_id"] not in self.packing.get("expert_object_yaw_grasp_ids", ())
                if standalone
                else len(candidates) == 4
            )
            if wrist_clearance and "position" in item:
                # Near-base wrist clearance depends on the robot/cargo geometry,
                # not on whether the carton is staged before packing.
                from rbench.motion.types import Pose

                robot = self.parts["panda"].position
                radial = tuple(item["position"][i] - robot[i] for i in (0, 1))
                near_base = sum(v * v for v in radial) < 0.34**2
                staged_carton = standalone and self.packing.get("expert_stage_empty_carton", False)
                if near_base:
                    axis = Pose((0, 0, 0), orientation).apply((1, 0, 0))
                    if sum(axis[i] * radial[i] for i in (0, 1)) > 0:
                        orientation = multiply(orientation, (0, 0, 0, 1))
                if near_base or staged_carton:
                    # Complete wrist/elbow reconfiguration above the object, then
                    # descend vertically over a short span. A long strict linear
                    # descent can fail near joint limits or sweep a finger.
                    grasp_adjustment["approach_clearance_m"] = 0.06 if near_base else 0.08
                    grasp_adjustment["descent_linear_axis"] = "z"
                    if "grasp_position" in item:
                        point = item["grasp_position"]
                        waypoint_z = point[2] + (0.14 if standalone else 0.12)
                        if staged_carton:
                            # Stay above the staged carton's open flaps (~1.14 m)
                            # while returning horizontally to low cargo on the table.
                            waypoint_z = max(waypoint_z, 1.22)
                        grasp_adjustment["pre_grasp_waypoints_m"] = (
                            (point[0], point[1], waypoint_z),
                        )
            if (
                self.packing.get("expert_stage_empty_carton", False)
                and abs(item["rotation"][2][2]) > 0.7
                and item["half_size"][0] > 2 * max(item["half_size"][1:])
            ):
                # A side-lying long can uses the opposite symmetric wrist
                # branch to clear the staged carton's open flap with link 7.
                orientation = candidates[1]
            if "half_size" in item and abs(item["rotation"][2][2]) > 0.7:
                from rbench.motion.types import Pose

                closing_axis = Pose((0, 0, 0), orientation).apply((0, 1, 0))
                object_width = 2 * sum(
                    abs(sum(closing_axis[i] * item["rotation"][i][j] for i in range(3)))
                    * item["half_size"][j]
                    for j in range(3)
                )
                grasp_adjustment["pre_grasp_width_m"] = min(
                    max_grasp_width, object_width + pre_grasp_margin
                )
            return {
                **step,
                "settings": {
                    **step.get("settings", {}),
                    "grasp_orientation_wxyz": orientation,
                    # Avoid folding the shoulder at an unnecessarily high pregrasp.
                    "approach_clearance_m": 0.12,
                    **grasp_adjustment,
                    "follow_object_yaw": False,
                },
            }
        if step.get("skill") == "grasp" and step.get("object_id") == "base":
            from rbench.experts.geometry import multiply

            settings = {**step.get("settings", {})}
            settings["grasp_orientation_wxyz"] = multiply(
                tuple(state["entities"]["north"]["orientation_wxyz"]),
                (0, 0, 2**-0.5, 2**-0.5),
            )
            if (self.packing or {}).get("expert_stage_empty_carton", False):
                # The empty wide carton starts close to the robot base. The
                # original high approach/lift folds the shoulder into itself.
                settings["approach_clearance_m"] = 0.10
                settings["transport_height_m"] = 1.28
                # Parallel jaws admit a half-turn about their approach axis.
                # Use the other wrist branch when staging the wide empty box.
                settings["grasp_orientation_wxyz"] = multiply(
                    settings["grasp_orientation_wxyz"], (0, 0, 0, 1)
                )
            return {**step, "settings": settings}
        if step.get("skill") == "place" and step.get("object_id") == "base":
            settings = {**step.get("settings", {})}
            settings["placement_root_height_m"] = 0.0
            settings["use_measured_bottom_offset"] = True
            if (self.packing or {}).get("expert_stage_empty_carton", False):
                settings["transport_height_m"] = 1.28
                return {
                    **step,
                    "settings": settings,
                    "timeout_s": 110,
                    "until": {"name": "carton_packing_ready"},
                }
            return {**step, "settings": settings}
        if step.get("skill") == "place" and step.get("object_id") in self.cargo_ids:
            settings = {**step.get("settings", {})}
            base_parameters = self.parts["base"].parameters
            box_height = base_parameters["half_size"][2]
            floor_height = base_parameters["support_height_m"]
            settings["placement_root_height_m"] = (
                box_height - floor_height + self.packing.get("expert_release_clearance_m", 0.08)
            )
            settings["release_on_support"] = False
            settings["stop_on_support"] = False
            settings["placement_entry_clearance_m"] = 0.04
            if (self.packing or {}).get("expert_stage_empty_carton", False):
                # The staged carton is farther from the shoulder. Retreat
                # above its rim without reaching unnecessarily high or turning
                # the wrist while the fingers are still beside the opening.
                settings["transport_height_m"] = (
                    self.packing.get("expert_place_transport_height_m", 1.28)
                    if standalone
                    else 1.28
                )
                settings["retreat_height_m"] = (
                    self.packing.get("expert_place_retreat_height_m", 1.28) if standalone else 1.28
                )
                settings["retreat_with_release_orientation"] = True
            return {**step, "settings": settings}
        return step

    def expert_target(self, name, state, context, step):
        if (
            name == "flap_outside"
            and step.get("target_id") == "south"
            and (self.packing or {}).get("expert_stage_empty_carton", False)
            and self._over_tray(state)
        ):
            point = list(self.expert_target("flap_contact", state, context, step))
            if self.task_id != "CARTON-SHIP-01":
                point[2] += 0.045
                return point
            base = state["entities"]["base"]
            yaw = atan2(-base["rotation"][1][1], -base["rotation"][0][1])
            # Clear an outward-open south flap (110 deg) from above and well
            # outside before approaching its outer surface.
            point[0] += 0.05 * cos(yaw)
            point[1] += 0.05 * sin(yaw)
            point[2] += 0.03
            return point
        if name.startswith("carton_align_"):
            base, tray = state["entities"]["base"], state["entities"]["tray"]
            cache = context if context is not None else {}
            if (
                name in {"carton_align_release", "carton_align_retreat"}
                and "carton_centering" not in cache
            ):
                return tuple(state["robot"]["finger_mid_position"])
            points = np.asarray([RigidPoint(p).position(base) for p in self.corners["base"]])
            local = (points - tray["position"]) @ np.asarray(tray["rotation"])
            low, high = local.min(axis=0), local.max(axis=0)
            cx, cy = (low[:2] + high[:2]) / 2
            half = (high[1] - low[1]) / 2
            side = cache.setdefault("carton_centering", {"side": 1 if cy >= 0 else -1})["side"]
            world_low, world_high = points.min(axis=0), points.max(axis=0)
            outer_y = world_high[1] if side > 0 else world_low[1]
            finger = state["robot"]["finger_mid_position"]
            # Keep the palm above the closed flaps; the fingertips push the side.
            if name == "carton_align_stage":
                return [
                    float(world_low[0] - 0.150),
                    # A 15 cm side clearance put the contact traverse beyond
                    # Panda reach at negative-y tray positions. 7 cm still
                    # clears the open fingers before moving across the carton.
                    float(outer_y + side * 0.070),
                    tray["floor_z"] + self.parts["base"].parameters["half_size"][2] + 0.020,
                ]
            if name == "carton_align_contact":
                hand_offset_x = finger[0] - state["robot"]["hand_position"][0]
                return [
                    float((world_low[0] + world_high[0]) / 2 + hand_offset_x),
                    finger[1],
                    finger[2],
                ]
            if name == "carton_align_push":
                desired = RigidPoint((float(cx), float(side * (half - 0.020)), 0)).position(tray)[1]
                alignment = cache["carton_centering"]
                x = alignment.setdefault(
                    "push_x",
                    float(
                        (world_low[0] + world_high[0]) / 2
                        + finger[0]
                        - state["robot"]["hand_position"][0]
                    ),
                )
                z = alignment.setdefault("push_z", float(finger[2]))
                return [x, float(desired), z]
            if name == "carton_align_release":
                return [finger[0], float(outer_y + side * 0.090), finger[2]]
            if name == "carton_align_retreat":
                return [float(world_low[0] - 0.150), finger[1], finger[2]]
            raise ValueError(f"unknown carton alignment target: {name}")
        if name == "packing_slot":
            base = state["entities"]["base"]
            slot = self.packing.slots_local_m[step["object_id"]]
            point = RigidPoint(tuple(slot)).position(base)
            yaw = self.packing.carton_yaw_rad + self.packing.get("slot_yaw_rad", {}).get(
                step["object_id"], 0
            )
            if self.packing.get("symmetric_placement_yaw", False):
                item = state["entities"][step["object_id"]]
                current = atan2(item["rotation"][1][0], item["rotation"][0][0])
                if cos(current - yaw) < 0:
                    yaw += pi
            retreat = {}
            if step["object_id"] in self.packing.get("expert_release_retreat_ids", ()):
                item = state["entities"][step["object_id"]]
                anchor = item["grasp_position"]
                finger = state["robot"]["finger_mid_position"]
                placement_offset = base.get("placement_offset_m", (0, 0))
                retreat["retreat_offset_xy_m"] = tuple(
                    finger[i] - point[i] - anchor[i] + item["position"][i] - placement_offset[i]
                    for i in range(2)
                )
            return {
                **base,
                **retreat,
                "position": point,
                "floor_z": base["floor_z"],
                "placement_orientation_wxyz": (cos(yaw / 2), 0, 0, sin(yaw / 2)),
            }

        if name == "carton_grasp_above":
            point = list(state["entities"][step["target_id"]]["grasp_position"])
            point = [point[i] + step["offset_m"][i] for i in range(3)]
            return point
        if self.task_id == "CARTON-SHIP-01" and name in {
            "north_open_above",
            "north_open_inside",
            "north_open_push",
            "north_open_retreat",
        }:
            base = state["entities"]["base"]
            R = base["rotation"]
            hinge = state["entities"]["north"]["position"]
            finger = state["robot"]["finger_mid_position"]
            # Local -y points from north hinge into the carton interior (+world X for carton_yaw=+pi/2).
            inward = (-R[0][1], -R[1][1])
            if name == "north_open_above":
                return [
                    hinge[0] + 0.125 * inward[0],
                    hinge[1] + 0.125 * inward[1],
                    hinge[2] + 0.21,
                ]
            if name == "north_open_inside":
                return [
                    hinge[0] + 0.125 * inward[0],
                    hinge[1] + 0.125 * inward[1],
                    hinge[2] + 0.108,
                ]
            if name == "north_open_push":
                return [
                    hinge[0] - 0.05 * inward[0],
                    finger[1],
                    finger[2],
                ]
            return [finger[0], finger[1], hinge[2] + 0.21]
        if name in {"flap_above", "flap_outside", "flap_contact", "flap_push", "flap_retreat"}:
            target = step["target_id"]
            p = self.parts[target].parameters
            angle, _, _ = self.angles(state)[target]
            if name == "flap_push":
                angle = max(0, angle - self.config.fold.step_rad)
            center = p["parts"][0]["position"]
            length = sqrt(sum(v * v for v in center))
            inward = [v / length for v in center]
            axis = p["hinge_axis_local"]
            radial, normal = _turn(inward, axis, angle), _turn((0, 0, 1), axis, angle)
            radius = self.config.fold.radius_m
            if (
                target == "south"
                and (self.packing or {}).get("expert_stage_empty_carton", False)
                and self._over_tray(state)
            ):
                radius = self.packing.get("expert_far_flap_radius_m", radius)
            if name in {"flap_above", "flap_outside"}:
                # Approach outside the lid at its height; descending onto an open lid pushes it outward.
                offset = [
                    radius * radial[i] - (self.config.fold.approach_m * inward[i] if i < 2 else 0)
                    for i in range(3)
                ]
            else:
                offset = [
                    radius * radial[i] + self.config.fold.surface_clearance_m * normal[i]
                    for i in range(3)
                ]
            R = state["entities"]["base"]["rotation"]
            hinge = state["entities"][target]["position"]
            point = [hinge[i] + sum(R[i][j] * offset[j] for j in range(3)) for i in range(3)]
            point[2] += self.config.fold.finger_offset_m
            if name in {"flap_above", "flap_retreat"}:
                clearance = self.config.fold.retreat_m
                if (self.packing or {}).get("expert_stage_empty_carton", False) and self._over_tray(
                    state
                ):
                    # The raised carrier moves the far flap near Panda's reach
                    # limit. Keep the approach above the flap without the
                    # extra height used for the carton on the table.
                    clearance = self.packing.get("expert_fold_retreat_m", clearance)
                point[2] += clearance
            if (
                target == "south"
                and (self.packing or {}).get("expert_stage_empty_carton", False)
                and self._over_tray(state)
            ):
                from rbench.motion.types import Pose

                length = self.config.fold.finger_offset_m
                tip = Pose((0, 0, 0), self._far_flap_orientation(state)).apply((0, 0, length))
                point = [point[i] - tip[i] - (length if i == 2 else 0) for i in range(3)]
            return point
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        if name == "flap_contact_or_closed":
            angle, _, _ = self.angles(state)[condition["target_id"]]
            if abs(angle) < condition.get("max_angle_rad", 0.12):
                return True
            point = self.expert_target("flap_contact", state, context, condition)
            finger = state["robot"]["finger_mid_position"]
            distance_sq = sum((finger[i] - point[i]) ** 2 for i in range(3))
            force = state["entities"][condition["target_id"]].get("contact_force_n") or {}
            return distance_sq < condition.get("tolerance_m", 0.005) ** 2 or (
                distance_sq < 0.025**2 and force.get("robot_n", 0) > 0.1
            )
        if name == "flap_closed":
            angle, _, _ = self.angles(state)[condition["target_id"]]
            # Stop pressing when the angle is reached; check settling after withdrawing.
            return abs(angle) < condition.get(
                "max_angle_rad", self.config.closed_angle_tolerance_rad
            )
        if self.task_id == "CARTON-SHIP-01" and name == "flap_open":
            angle, _, _ = self.angles(state)[condition["target_id"]]
            return angle >= condition.get("min_angle_rad", 1.90)
        if name == "carton_carry_settled":
            base = state["entities"]["base"]
            # Judge held settling from actual motion over a window: contact
            # solver velocity spikes at 200 Hz can persist despite sub-mm motion.
            # Full mesh containment/contact checks remain mandatory here; final
            # task scoring still uses cargo_inside's original velocity checks.
            history = context.setdefault("carton_carry_window", deque())
            if not base.get("grasped", False) or not all(
                self.cargo_inside(n, state, check_velocity=False) for n in self.cargo_ids
            ):
                history.clear()
                return False
            now = state["sim_time_s"]
            positions = np.asarray(
                [state["entities"][n]["position"] for n in ("base", *self.cargo_ids)]
            )
            history.append((now, positions, np.asarray(base["rotation"])))
            while len(history) > 1 and history[1][0] <= now - 0.5:
                history.popleft()
            if now - history[0][0] < 0.5 - 1e-9:
                return False
            span = np.ptp(np.asarray([sample[1] for sample in history]), axis=0)
            angular_cos = [(np.trace(history[0][2].T @ sample[2]) - 1) / 2 for sample in history]
            return bool(np.linalg.norm(span, axis=1).max() < 0.005 and min(angular_cos) > cos(0.03))
        if name == "carton_centered":
            base, tray = state["entities"]["base"], state["entities"]["tray"]
            points = np.asarray([RigidPoint(p).position(base) for p in self.corners["base"]])
            local = (points - tray["position"]) @ np.asarray(tray["rotation"])
            center_y = (local[:, 1].min() + local[:, 1].max()) / 2
            return abs(center_y) < 0.004
        if name == "carton_packing_ready":
            # Let the belt bring every packing slot inside the high-placement
            # workspace before reaching over the open flaps. This is an expert
            # readiness condition, not a relaxation of task success.
            if not self.expert_condition("carton_stage_on_tray", state, context, condition):
                return False
            base = state["entities"]["base"]
            robot = self.parts["panda"].position
            slots = (
                RigidPoint(tuple(self.packing.slots_local_m[n])).position(base)
                for n in self.cargo_ids
            )
            return all(sum((p[i] - robot[i]) ** 2 for i in (0, 1)) <= 0.70**2 for p in slots)
        if name == "carton_stage_on_tray":
            base, tray = state["entities"]["base"], state["entities"]["tray"]
            return (
                min(base["rotation"][2][2], tray["rotation"][2][2]) > 0.98
                and base.get("support_contact_n", {}).get("tray", 0)
                > self.parts["base"].parameters["mass_kg"] * 9.81 * 0.4
                and abs(base["position"][2] - tray["floor_z"]) < 0.006
                and not base.get("grasped", False)
                and (base.get("contact_force_n") or {}).get("robot_n", 0) < 0.05
            )
        if name == "carton_on_tray":
            base, tray = state["entities"]["base"], state["entities"]["tray"]
            return (
                self.packed(state)
                and min(base["rotation"][2][2], tray["rotation"][2][2]) > 0.98
                and base.get("support_contact_n", {}).get("tray", 0) > self.mass_kg * 9.81 * 0.4
                and abs(base["position"][2] - tray["floor_z"]) < 0.006
                and not base.get("grasped", False)
                and (base.get("contact_force_n") or {}).get("robot_n", 0) < 0.05
            )
        if name == "cargo_packed":
            return self.cargo_inside(condition["object_id"], state)
        if name == "all_cargo_packed":
            return self.packed(state)
        if name == "carton_closed":
            return self.closed(state)
        if name == "carton_loaded":
            return self.loaded(state)
        return super().expert_condition(name, state, context, condition)

    def _update_bottom_clearance(self, state):
        if self.packing:
            base = state["entities"]["base"]
            base["bottom_vertices_local_m"] = self.corners["base"]
            base["bottom_clearance_m"] = max(
                0.0,
                -min(
                    sum(base["rotation"][2][i] * point[i] for i in range(3))
                    for point in self.corners["base"]
                ),
            )

    def evaluate(self, state):
        self._update_bottom_clearance(state)
        entities = state["entities"]
        if any(entities[name]["position"][2] < 0.6 for name in self.cargo_ids):
            return TaskResult(TaskStatus.FAILURE, "cargo_dropped")
        if any(entities[name]["position"][2] < 0.6 for name in (*self.corners, "tray")):
            return TaskResult(TaskStatus.FAILURE, "carton_or_tray_dropped")
        now = state["sim_time_s"]
        ready = self.loaded(state)
        self.since = (now if self.since is None else self.since) if ready else None
        metrics = {
            "packed_count": sum(self.cargo_inside(n, state) for n in self.cargo_ids),
            "required_objects": len(self.cargo_ids),
            "closed": float(self.closed(state)),
            "loaded": float(ready),
            "stable_s": 0.0 if self.since is None else now - self.since,
            "tray_y_m": entities["tray"]["position"][1],
            "tray_support_n": entities["base"].get("support_contact_n", {}).get("tray", 0),
        }
        if entities["tray"]["position"][1] > self.config.shipping_y_m:
            return TaskResult(TaskStatus.FAILURE, "missed_carton_shipment", metrics)
        if self.since is not None and now - self.since >= self.config.required_dwell_s:
            return TaskResult(TaskStatus.SUCCESS, "closed_carton_shipped", metrics)
        return TaskResult(TaskStatus.RUNNING, metrics=metrics)

    def packed_count_for_video(self, state):
        return sum(self.cargo_inside(n, state) for n in self.cargo_ids)

    def video_labels(self, state):
        angles = " | ".join(
            f"{name}: {a * 180 / 3.141592653589793:.1f} deg"
            for name, (a, _, _) in self.angles(state).items()
        )
        tray_y = state["entities"]["tray"]["position"][1]
        stable = 0 if self.since is None else state["sim_time_s"] - self.since
        support = state["entities"]["base"].get("support_contact_n", {}).get("tray", 0)
        return (
            f"Pack four objects, close flaps and ship | t={state['sim_time_s']:.1f}s | Tray y={tray_y:.3f}m / deadline={self.config.shipping_y_m:.2f}m",
            angles,
            f"Packed: {self.packed_count_for_video(state)}/{len(self.cargo_ids)} | Closed: {self.closed(state)} | Loaded: {self.loaded(state)} | Stable: {stable:.2f}/{self.config.required_dwell_s:.1f}s | Tray support: {support:.3f}N",
        )


class ScoredCartonShipTask(CartonShipTask):
    """Standalone carton shipment with its own scoring and settling rules."""

    config_fields = CartonShipTask.config_fields | {"packing_dwell_s"}
    evaluate = BaseTask.evaluate

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self._reset_packing_score()

    def reset(self, context, rng):
        super().reset(context, rng)
        self._reset_packing_score()

    def _reset_packing_score(self):
        self.packed_cargo = set()
        self.credited_cargo = set()
        self.packing_since = {}
        self._packing_progress_started = False
        self.closed_achieved = False
        self.loaded_achieved = False
        self.success_achieved = False

    def update(self, state, dt):
        # Seed the clock from the settled snapshot before the first physics step.
        if not self._packing_progress_started:
            self.update_packing_progress(state)
        return super().update(state, dt)

    def packed_count_for_video(self, state):
        return len(self.packed_cargo)

    @staticmethod
    def relative_velocity(item, frame):
        # Positions refer to body origins, so use their link velocities rather
        # than COM velocities when the authored centre of mass is offset.
        offset = [item["position"][i] - frame["position"][i] for i in range(3)]
        omega = frame.get("angular_velocity", (0, 0, 0))
        spin = np.cross(omega, offset)
        item_velocity = item.get("link_velocity", item["velocity"])
        frame_velocity = frame.get("link_velocity", frame["velocity"])
        return [item_velocity[i] - frame_velocity[i] - spin[i] for i in range(3)]

    def update_packing_progress(self, state):
        self._packing_progress_started = True
        now = state["sim_time_s"]
        dwell = self.config.get("packing_dwell_s", 0.2)
        for name in self.cargo_ids:
            if name in self.packed_cargo:
                if not self.cargo_inside(name, state, check_velocity=False):
                    self.packed_cargo.remove(name)
                    self.packing_since.pop(name, None)
                continue
            if self.cargo_inside(name, state):
                since = self.packing_since.setdefault(name, now)
                if now - since >= dwell - 1e-9:
                    self.packed_cargo.add(name)
                    self.credited_cargo.add(name)
            else:
                self.packing_since.pop(name, None)

    @staticmethod
    def _packing_points(cargo_count, closed, loaded, shipped):
        return {
            "r1": 10 * cargo_count,
            "r2": 20 if closed else 0,
            "r3": 30 if loaded else 0,
            "native": 10 if shipped else 0,
        }

    @property
    def subtask_weights(self):
        return self._packing_points(len(self.cargo_ids), True, True, True)

    def subtask_scores(self):
        """Return cumulative milestone credit, separate from live acceptance."""
        return self._packing_points(
            len(self.credited_cargo),
            self.closed_achieved,
            self.loaded_achieved,
            self.success_achieved,
        )

    def state_fields(self):
        return {
            "packing_progress": {
                "confirmed_ids": sorted(self.packed_cargo),
                "settling_since_s": dict(self.packing_since),
            },
            "shipping_progress": {
                "closed_achieved": self.closed_achieved,
                "loaded_achieved": self.loaded_achieved,
                "success_achieved": self.success_achieved,
            },
        }

    def check_subtasks(self, state):
        self._update_bottom_clearance(state)
        self.update_packing_progress(state)
        entities = state["entities"]
        failure = ""
        if any(entities[name]["position"][2] < 0.6 for name in self.cargo_ids):
            failure = "cargo_dropped"
        elif any(entities[name]["position"][2] < 0.6 for name in (*self.corners, "tray")):
            failure = "carton_or_tray_dropped"
        now = state["sim_time_s"]
        ready = not failure and self.loaded(state)
        # Completed subtasks keep their credit. Only the live predicates may
        # start or reset the uninterrupted final success dwell below.
        self.closed_achieved = self.closed_achieved or (
            not failure and self.packed(state) and self.closed(state)
        )
        self.loaded_achieved = self.loaded_achieved or (
            ready and entities["tray"]["position"][1] <= self.config.shipping_y_m
        )
        self.since = (now if self.since is None else self.since) if ready else None
        self._score_metrics = {
            "packed_count": len(self.packed_cargo),
            "packed_ready_count": sum(self.cargo_inside(n, state) for n in self.cargo_ids),
            "required_objects": len(self.cargo_ids),
            "closed": float(self.closed(state)),
            "loaded": float(ready),
            "closed_achieved": float(self.closed_achieved),
            "loaded_achieved": float(self.loaded_achieved),
            "success_achieved": float(self.success_achieved),
            "stable_s": 0.0 if self.since is None else now - self.since,
            "tray_y_m": entities["tray"]["position"][1],
            "tray_support_n": entities["base"].get("support_contact_n", {}).get("tray", 0),
        }
        if not failure and entities["tray"]["position"][1] > self.config.shipping_y_m:
            failure = "missed_carton_shipment"
        complete = (
            not failure
            and self.since is not None
            and now - self.since >= self.config.required_dwell_s
        )
        if complete:
            self.success_achieved = True
            self._score_metrics["success_achieved"] = 1.0
        checks = {name: name in self.credited_cargo for name in self.cargo_ids}
        checks.update(closed=self.closed_achieved, loaded=self.loaded_achieved, native=complete)
        if "packing_progress" in state:
            state.update(self.state_fields())
        return checks, failure

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["native"]:
            return TaskStatus.SUCCESS, "closed_carton_shipped"
        return TaskStatus.RUNNING, ""

    def calculate_score(self, subtasks, status):
        points = self._packing_points(
            sum(subtasks[name] for name in self.cargo_ids),
            subtasks["closed"],
            subtasks["loaded"],
            status == TaskStatus.SUCCESS,
        )
        metrics = dict(self._score_metrics)
        metrics.update({f"subtask_{key}": bool(value) for key, value in subtasks.items()})
        metrics.update({f"score_{key}": value for key, value in points.items()})
        subtotal = sum(points.values())
        score = 100 if status == TaskStatus.SUCCESS else subtotal
        metrics["score_completion_adjustment"] = score - subtotal
        return score, metrics
