from dataclasses import replace
from functools import lru_cache
from math import asin, atan2, ceil, cos, dist, floor, hypot, isfinite, pi, sin, sqrt
from pathlib import Path

import numpy as np

from rbench.env.scene.scene_types import BodyWrenchCommand
from rbench.task.base import BaseTask
from rbench.task.base import ContinuousTask as ContinuousTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.predicates import max_hand_contact_n
from rbench.task.shared.predicates import speed as speed
from rbench.task.shared.predicates import supported as supported
from rbench.task.shared.progress_score import weighted_score

__all__ = ["Task", "TrackClearTask", "sample_track_arcs"]

# A force-driven miniature train remains subject to rails and real obstacles.


@lru_cache(maxsize=32)
def _recovery_hull(path, modified):
    with np.load(path, allow_pickle=False) as data:
        points = np.asarray(data["vertices"], dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
        raise ValueError("obstacle recovery geometry requires finite xyz vertices")
    points.flags.writeable = False
    return points


def sample_track_arcs(rng, ranges, gap, circumference):
    """Sample ordered arc positions with forward and wrap-around clearance."""
    bounds = [list(pair) for pair in ranges]
    if not bounds or not isfinite(gap) or gap <= 0:
        raise ValueError("track placement requires ranges and a positive minimum gap")
    if any(
        len(pair) != 2
        or not all(isfinite(v) for v in pair)
        or not 0 < pair[0] <= pair[1] < circumference
        for pair in bounds
    ):
        raise ValueError("obstacle arc ranges must lie inside one track lap")
    if len(bounds) > 1 and len(bounds) * gap > circumference + 1e-12:
        raise ValueError("obstacles do not fit around one track lap")
    for i in range(1, len(bounds)):
        bounds[i][0] = max(bounds[i][0], bounds[i - 1][0] + gap)
    if len(bounds) > 1:
        bounds[0][0] = max(bounds[0][0], bounds[-1][0] - circumference + gap)
    for i in range(len(bounds) - 2, -1, -1):
        bounds[i][1] = min(bounds[i][1], bounds[i + 1][1] - gap)
    if any(lo > hi + 1e-12 for lo, hi in bounds):
        raise ValueError("obstacles do not fit the arc ranges and minimum gap")
    arcs = [rng.uniform(bounds[0][0], bounds[0][1])]
    if len(bounds) > 1:
        bounds[-1][1] = min(bounds[-1][1], arcs[0] + circumference - gap)
        for i in range(len(bounds) - 2, 0, -1):
            bounds[i][1] = min(bounds[i][1], bounds[i + 1][1] - gap)
        for lo, hi in bounds[1:]:
            arcs.append(rng.uniform(max(lo, arcs[-1] + gap), hi))
    return arcs


class TrackClearTask(ContinuousTask):
    sample_asset_choices = True
    _lap_requires_clearance = False

    task_id = "TRACK-CLEAR-01"
    instruction = (
        "Move only the obstacles the train cannot pass over into the recovery box. "
        "Leave the others in place as the train completes one collision-free lap on its own."
    )
    config_fields = ContinuousTask.config_fields | {
        "center_xy_m",
        "track_radius_m",
        "drive_speed_m_s",
        "drive_force_limit_n",
        "required_laps",
        "obstacle_placement",
        "recovery_gap_m",
        "recovery_row_gap_m",
        "recovery_reserved_offsets_m",
        "recovery_grid_center_xy_m",
        "pass_under_height_m",
        "support_contact_grace_s",
    }

    def asset_choice_compatible(self, entity_id, choice, selected):
        placement = self.config.obstacle_placement
        if not placement.get("distinct_low_families", False) or entity_id not in (
            "obstacle5",
            "obstacle6",
            "obstacle7",
        ):
            return True
        family = Path(choice["parameters"]["usd_path"]).parents[3].name
        return all(
            family != Path(asset["usd_path"]).parents[3].name
            for name, asset in selected.items()
            if name in ("obstacle5", "obstacle6", "obstacle7")
        )

    def sample_episode(self, seed):
        super().sample_episode(seed)
        placement = self.config.obstacle_placement
        minimum_y = placement.get("recovery_minimum_y_m")
        if minimum_y is not None:
            self.definitions = tuple(
                replace(
                    e,
                    position=(
                        e.position[0],
                        max(e.position[1], minimum_y + e.parameters["half_size"][1]),
                        e.position[2],
                    ),
                )
                if e.entity_id == "recovery"
                else e
                for e in self.definitions
            )
        slots = placement.get("slot_arc_ranges_m")
        candidate_ids = (
            tuple(placement.obstacle_ids) if slots is not None else tuple(placement.arc_ranges_m)
        )
        if not candidate_ids:
            raise ValueError("track placement requires at least one obstacle")
        if slots is not None and len(slots) < len(candidate_ids):
            raise ValueError("track placement needs enough arc ranges for the candidate pool")
        specs = {e.entity_id: e for e in self.definitions}
        clearance = self.config.get("pass_under_height_m", 0.0)
        poses, extents = {}, {}
        for name in candidate_ids:
            half = np.asarray(specs[name].parameters["half_size"])
            roll = 0.0
            variant = Path(specs[name].parameters.get("usd_path", "")).parent.parent.name
            if name in placement.get("side_place_ids", ()) and variant in placement.get(
                "side_place_variants", ()
            ):
                # Only admit broad-side resting poses with a visibly tall silhouette.
                rolls = [
                    angle
                    for angle in (0.0, pi / 2, -pi / 2)
                    if 2 * (half[2] if angle == 0 else half[1])
                    >= placement.get("minimum_high_height_m", 0.028)
                ]
                roll = self.rng.choice(rolls)
            yaw = self.rng.uniform(-pi, pi) if placement.get("random_yaw", False) else 0.0
            rotation = np.array(
                [
                    [cos(yaw), -sin(yaw) * cos(roll), sin(yaw) * sin(roll)],
                    [sin(yaw), cos(yaw) * cos(roll), -cos(yaw) * sin(roll)],
                    [0, sin(roll), cos(roll)],
                ]
            )
            orientation = (
                cos(yaw / 2) * cos(roll / 2),
                cos(yaw / 2) * sin(roll / 2),
                sin(yaw / 2) * sin(roll / 2),
                sin(yaw / 2) * cos(roll / 2),
            )
            world_half = np.abs(rotation) @ half
            # Circumscribed footprint before yaw avoids orientation-dependent rail clipping.
            radial = hypot(half[0], half[1] if roll == 0 else half[2])
            extents[name] = tuple(float(v) for v in world_half)
            poses[name] = dict(
                orientation_wxyz=orientation,
                roll_rad=roll,
                yaw_rad=yaw,
                height_m=float(2 * world_half[2]),
                footprint_radius_m=radial,
            )
        low = tuple(n for n in candidate_ids if poses[n]["height_m"] <= clearance)
        high = tuple(n for n in candidate_ids if n not in low)
        count_range = placement.get("high_count_range")
        chosen_high = high
        if count_range is not None:
            lo, hi = count_range
            if not 1 <= lo <= hi <= len(high):
                raise ValueError("high count range exceeds the available tall obstacles")
            chosen_high = tuple(self.rng.sample(high, self.rng.randint(lo, hi)))
        active = set(chosen_high) | set(low)
        self.obstacle_ids = tuple(n for n in candidate_ids if n in active)
        self.remove_ids = tuple(n for n in self.obstacle_ids if n not in low)
        self.low_ids = low
        if not self.remove_ids:
            raise ValueError("track requires at least one tall obstacle to remove")
        self.recovery_vertices = {}
        for name in self.obstacle_ids:
            source = Path(specs[name].parameters["usd_path"]).parent
            path = (
                source.parent.parent / (source.parent.name + "_packing") / "v1" / "containment.npz"
            )
            if not path.is_file():
                raise FileNotFoundError(f"Missing measured track recovery geometry: {path}")
            self.recovery_vertices[name] = _recovery_hull(path, path.stat().st_mtime_ns)
        self.obstacle_poses = {n: poses[n] for n in self.obstacle_ids}
        self.obstacle_extents = {n: extents[n] for n in self.obstacle_ids}
        obstacles = [specs[n] for n in self.obstacle_ids]
        inactive = set(candidate_ids) - active
        self.definitions = tuple(e for e in self.definitions if e.entity_id not in inactive)
        selected = self.sampled.get("selected_assets", {})
        self.sampled["selected_assets"] = {n: v for n, v in selected.items() if n not in inactive}
        track, cart = specs["track"], specs["cart"]
        radius = self.config.track_radius_m
        center = self.config.center_xy_m
        rails = [p for p in track.parameters["parts"] if p["name"].startswith("rail_")]
        inner = max(
            hypot(*p["position"][:2]) + hypot(*p["half_size"][:2])
            for p in rails
            if hypot(*p["position"][:2]) < radius
        )
        outer = min(
            hypot(*p["position"][:2]) - hypot(*p["half_size"][:2])
            for p in rails
            if hypot(*p["position"][:2]) > radius
        )
        footprint = max(poses[e.entity_id]["footprint_radius_m"] for e in obstacles)
        if not inner + footprint < radius < outer - footprint:
            raise ValueError("obstacle footprint does not fit between the track rails")
        gap = placement.min_arc_gap_m
        if len(obstacles) > 1 and (
            gap > pi * radius or 2 * radius * sin(gap / (2 * radius)) <= 2 * footprint
        ):
            raise ValueError("minimum arc gap must prevent obstacle overlap")
        start = atan2(cart.position[1] - center[1], cart.position[0] - center[0])
        train_radius = hypot(*cart.parameters["half_size"][:2])
        placement_order = list(obstacles)
        if placement.get("shuffle", False):
            if slots is None:
                raise ValueError("shuffled obstacles require explicit slot_arc_ranges_m")
            self.rng.shuffle(placement_order)
        active_slots = (
            sorted(self.rng.sample(range(len(slots)), len(obstacles)))
            if slots is not None
            else None
        )
        ranges = []
        for index, entity in enumerate(placement_order):
            clearance = train_radius + poses[entity.entity_id]["footprint_radius_m"] + 0.005
            if clearance >= 2 * radius:
                raise ValueError("train and obstacle do not fit on the circular track")
            arc = 2 * radius * asin(clearance / (2 * radius))
            lo, hi = (
                slots[active_slots[index]]
                if slots is not None
                else placement.arc_ranges_m[entity.entity_id]
            )
            ranges.append((max(lo, arc), min(hi, 2 * pi * radius - arc)))
        arcs = sample_track_arcs(self.rng, ranges, gap, 2 * pi * radius)
        floor_z = track.position[2] + track.parameters["support_height_m"]
        positions = {
            entity.entity_id: (
                center[0] + radius * cos(start + arc / radius),
                center[1] + radius * sin(start + arc / radius),
                floor_z + extents[entity.entity_id][2] + 0.0002,
            )
            for entity, arc in zip(placement_order, arcs)
        }
        definitions = []
        for entity in self.definitions:
            if entity.entity_id in positions:
                parameters = dict(entity.parameters)
                pose = poses[entity.entity_id]
                parameters["initial_orientation_wxyz"] = pose["orientation_wxyz"]
                # A low part can rest on another recovered obstacle. Keep the
                # measured support path, including its direction, observable.
                parameters["support_contacts"] = list(
                    dict.fromkeys(
                        [
                            *parameters.get("support_contacts", ()),
                            "recovery",
                            "table_support",
                            *(n for n in self.obstacle_ids if n != entity.entity_id),
                        ]
                    )
                )
                parameters.pop("grasp_local_offset_m", None)
                # The existing world-up grasp anchor follows the actual resting height.
                if abs(pose["roll_rad"]) > 0.1:
                    parameters["grasp_offset_m"] = max(0.050, extents[entity.entity_id][2] + 0.020)
                else:
                    parameters["grasp_offset_m"] = max(
                        parameters.get("grasp_offset_m", 0.035),
                        extents[entity.entity_id][2] + 0.016,
                    )
                entity = replace(
                    entity, position=positions[entity.entity_id], parameters=parameters
                )
            if entity.entity_id == "cart" or entity.entity_id.startswith("wheel"):
                parameters = dict(entity.parameters)
                parameters["support_contacts"] = list(
                    dict.fromkeys(
                        [
                            *(
                                n
                                for n in parameters.get("support_contacts", [])
                                if n not in inactive
                            ),
                            *self.obstacle_ids,
                        ]
                    )
                )
                entity = replace(entity, parameters=parameters)
            definitions.append(entity)
        self.definitions = tuple(definitions)
        self.origins = {e.entity_id: e.position for e in self.definitions}
        self.sampled["obstacle_poses"] = self.obstacle_poses
        self.sampled["active_slot_indices"] = active_slots
        self.sampled["obstacle_slot_order"] = [e.entity_id for e in placement_order]
        self.sampled["obstacle_arcs_m"] = {
            e.entity_id: arc for e, arc in zip(placement_order, arcs)
        }
        self.removal_order = tuple(sorted(self.remove_ids, key=self.sampled["obstacle_arcs_m"].get))
        self.sampled["removal_order"] = list(self.removal_order)
        self.sampled["obstacle_positions_m"] = positions
        self.sampled["remove_obstacles"] = list(self.remove_ids)
        self.sampled["leave_obstacles"] = list(self.low_ids)
        self.recovery_interior = specs["recovery"].parameters["interior_half_size"]
        reserved = dict(self.config.get("recovery_reserved_offsets_m", {}))
        if set(reserved) - set(high):
            raise ValueError("reserved recovery positions must reference tall obstacles")
        if any(len(xy) != 2 or not all(isfinite(v) for v in xy) for xy in reserved.values()):
            raise ValueError("reserved recovery positions require finite XY offsets")
        reserved = {n: xy for n, xy in reserved.items() if n in active}
        grid_order = [n for n in self.removal_order if n not in reserved]
        self.recovery_offsets = {n: tuple(xy) for n, xy in reserved.items()}
        if any(
            abs(xy[i]) + extents[name][i] > self.recovery_interior[i]
            for name, xy in self.recovery_offsets.items()
            for i in (0, 1)
        ):
            raise ValueError("reserved recovery positions extend beyond the box interior")
        if not grid_order:
            self.sampled["recovery_offsets_m"] = dict(self.recovery_offsets)
            return
        obstacles = [specs[n] for n in grid_order]
        grid_center = self.config.get("recovery_grid_center_xy_m", (0.0, 0.0))
        if placement.get("center_unreserved_grid", False) and not reserved:
            grid_center = (0.0, 0.0)
        if len(grid_center) != 2 or not all(isfinite(v) for v in grid_center):
            raise ValueError("recovery grid center requires finite XY")
        spacing = self.config.recovery_gap_m
        row_spacing = self.config.get("recovery_row_gap_m", spacing)
        allocation = {
            e.entity_id: (
                (poses[e.entity_id]["footprint_radius_m"],) * 2
                if self.align_recovery_yaw(e.entity_id)
                else extents[e.entity_id][:2]
            )
            for e in obstacles
        }
        width = max(allocation[e.entity_id][0] for e in obstacles)
        depth = max(allocation[e.entity_id][1] for e in obstacles)
        columns = min(
            ceil(sqrt(len(obstacles))),
            floor((2 * self.recovery_interior[0] + spacing) / (2 * width + spacing)),
        )
        if not columns:
            raise ValueError("obstacles do not fit inside the recovery box")
        rows = ceil(len(obstacles) / columns)
        if rows * 2 * depth + (rows - 1) * row_spacing > 2 * self.recovery_interior[1]:
            raise ValueError("recovery box has insufficient space for the obstacles")
        # Keep the requested arrangement inside the selected container without
        # changing object spacing or the reserved bottle site.
        grid_half = (
            columns * width + (columns - 1) * spacing / 2,
            rows * depth + (rows - 1) * row_spacing / 2,
        )
        grid_center = tuple(
            max(
                -self.recovery_interior[i] + grid_half[i] + 1e-6,
                min(self.recovery_interior[i] - grid_half[i] - 1e-6, grid_center[i]),
            )
            for i in (0, 1)
        )
        self.recovery_offsets.update(
            {
                name: (
                    grid_center[0] + (i % columns - (columns - 1) / 2) * (2 * width + spacing),
                    grid_center[1] + (i // columns - (rows - 1) / 2) * (2 * depth + row_spacing),
                )
                for i, name in enumerate(grid_order)
            }
        )
        if any(
            abs(xy[i]) + extents[name][i] > self.recovery_interior[i]
            for name, xy in self.recovery_offsets.items()
            for i in (0, 1)
        ):
            raise ValueError("recovery positions extend beyond the box interior")
        self.sampled["recovery_offsets_m"] = dict(self.recovery_offsets)

    def reset_state(self):
        self._track_center = tuple(self.config.center_xy_m)
        self._track_radius = self.config.track_radius_m
        self._drive_speed = self.config.drive_speed_m_s
        self._drive_force_limit = self.config.drive_force_limit_n
        self._support_contact_grace = self.config.get("support_contact_grace_s", 0)
        self._lap_angle_required = self.config.required_laps * 2 * pi
        self.recovery_placement_yaws = {}
        self.last_angle = None
        self.travel = 0.0
        self.stall_s = 0.0
        self.collisions = 0
        self.last_supported_time = None
        self.process = {"laps": 0.0, "stall_s": 0.0, "collisions": 0}

    def recovered(self, state, name):
        # Contact reports are diagnostic, not a requirement for recovered cargo.
        # The final verifier still requires the complete 0.5 s stable interval.
        entities = state["entities"]
        eligible = {
            n
            for n in self.obstacle_ids
            if self._low_body_ready(entities[n], require_release=True)
            and self._low_inside_recovery(state, n)
        }
        if name not in eligible:
            return False
        bounds = {n: self._recovery_local_bounds(state, n) for n in eligible}
        box = entities["recovery"]
        floor = box.get("support_height_m", box["floor_z"] - box["position"][2])
        rim = floor + self.recovery_interior[2]
        # Enter the cavity, or be part of a spatially continuous stack above it.
        # Do not impose an entire-object-below-rim or direct-box-contact rule.
        inside = {n for n, (lo, _) in bounds.items() if lo[2] <= rim + 0.002}
        while name not in inside:
            added = {
                n
                for n in eligible - inside
                if any(
                    bounds[n][0][2] > bounds[parent][0][2]
                    and bounds[n][0][2] <= bounds[parent][1][2] + 0.003
                    and (
                        np.minimum(bounds[n][1][:2], bounds[parent][1][:2])
                        > np.maximum(bounds[n][0][:2], bounds[parent][0][:2])
                    ).all()
                    for parent in inside
                )
            }
            if not added:
                return False
            inside.update(added)
        return True

    def cleared(self, state):
        return all(self.recovered(state, name) for name in self.remove_ids)

    @staticmethod
    def _low_body_ready(obj, *, require_release=False):
        forces = obj.get("contact_force_n") or {}
        values = (*obj["position"], *obj["velocity"])
        contacts = [
            forces.get(key, 0)
            for key in ("left_finger_n", "right_finger_n", "hand_max_n", "robot_n")
        ]
        if require_release and (obj.get("grasped") is not False or "robot_n" not in forces):
            return False
        return (
            all(isfinite(v) for v in values)
            and all(isfinite(v) and v >= 0 for v in contacts)
            and np.isfinite(np.asarray(obj.get("rotation", np.eye(3)))).all()
            and not obj.get("grasped", False)
            and max_hand_contact_n(forces) < 0.08
            and forces.get("robot_n", 0) < 0.05
            and speed(obj) < 0.025
        )

    def _low_on_track_geometry(self, state, name):
        obj, track = state["entities"][name], state["entities"]["track"]
        return (
            dist(obj["position"][:2], track["position"][:2]) < self._track_radius + 0.05
            and abs(obj["position"][2] - track.get("floor_z", track["position"][2])) < 0.04
        )

    def _recovery_local_bounds(self, state, name):
        entities = state["entities"]
        if "recovery" not in entities:
            return None  # The legacy composite replaces this bin with a carton.
        obj, box = entities[name], entities["recovery"]
        points = getattr(self, "recovery_vertices", {}).get(name)
        rotation = np.asarray(obj.get("rotation", ()), dtype=float)
        frame = np.asarray(box.get("rotation", np.eye(3)), dtype=float)
        if (
            points is None
            or rotation.shape != (3, 3)
            or frame.shape != (3, 3)
            or not np.isfinite(rotation).all()
            or not np.isfinite(frame).all()
        ):
            return None
        local = (points @ rotation.T + obj["position"] - np.asarray(box["position"])) @ frame
        if not np.isfinite(local).all():
            return None
        return local.min(0), local.max(0)

    def _low_inside_recovery(self, state, name):
        bounds = self._recovery_local_bounds(state, name)
        if bounds is None:
            return False
        box = state["entities"]["recovery"]
        floor = box.get("support_height_m", box["floor_z"] - box["position"][2])
        lo, hi = bounds
        # The small bin is open: a supported stack may extend above its rim.
        # Exact measured hulls avoid invented cuboid corners near the opening.
        return bool(
            isfinite(floor)
            and (lo[:2] >= -np.asarray(self.recovery_interior[:2]) - 0.002).all()
            and (hi[:2] <= np.asarray(self.recovery_interior[:2]) + 0.002).all()
            and lo[2] >= floor - 0.002
        )

    def low_obstacle_recovered(self, state, name):
        entities = state["entities"]
        if not self._low_inside_recovery(state, name):
            return False
        box = entities["recovery"]
        eligible = {
            n
            for n in self.obstacle_ids
            if self._low_body_ready(entities[n], require_release=True)
            and self._low_inside_recovery(state, n)
        }
        bounds = {n: self._recovery_local_bounds(state, n) for n in eligible}
        floor = box.get("support_height_m", box["floor_z"] - box["position"][2])
        rooted = {"recovery"}
        while True:
            attached = set()
            for n in eligible - rooted:
                obj = entities[n]
                for target in rooted:
                    force = obj.get("support_contact_n", {}).get(target, 0)
                    vector = obj.get("support_contact_force_w", {}).get(target, (0, 0, 0))
                    top = floor if target == "recovery" else bounds[target][1][2]
                    if (
                        isfinite(force)
                        and force > 0.001
                        and len(vector) == 3
                        and all(isfinite(v) for v in vector)
                        and vector[2] > 0.001
                        and bounds[n][0][2] <= top + 0.003
                    ):
                        attached.add(n)
                        break
            if not attached:
                return name in rooted
            rooted.update(attached)

    def _low_at_table_height(self, state, name):
        obj = state["entities"][name]
        table = state["entities"].get("table_support", {})
        floor = table.get("floor_z", float("nan"))
        points = getattr(self, "recovery_vertices", {}).get(name)
        rotation = np.asarray(obj.get("rotation", ()), dtype=float)
        if (
            points is None
            or rotation.shape != (3, 3)
            or not np.isfinite(rotation).all()
            or not isfinite(floor)
        ):
            return False
        world = points @ rotation.T + obj["position"]
        return bool(
            np.isfinite(world).all() and floor - 0.002 <= world[:, 2].min() <= floor + 0.003
        )

    def low_obstacle_on_table(self, state, name):
        obj = state["entities"][name]
        magnitude = obj.get("support_contact_n", {}).get("table_support", 0)
        force = np.asarray(
            obj.get("support_contact_force_w", {}).get("table_support", ()), dtype=float
        )
        return (
            self._low_body_ready(obj, require_release=True)
            and self._low_at_table_height(state, name)
            and isfinite(magnitude)
            and magnitude > 0.001
            and force.shape == (3,)
            and np.isfinite(force).all()
            and force[2] > 0.001
        )

    def low_obstacles_in_place(self, state):
        # Retain the result key, but allow either supported rail placement or
        # recovery in the bin or released placement on the workcell table.
        return all(
            self._low_body_ready(state["entities"][n])
            and (
                supported(state, n, "track", radius=self._track_radius + 0.05, height=0.04)
                and isfinite(state["entities"][n].get("support_contact_n", {}).get("track", 0))
                or self.low_obstacle_recovered(state, n)
                or self.low_obstacle_on_table(state, n)
            )
            for n in self.low_ids
        )

    def placement_intact(self, state):
        for name in self.obstacle_ids:
            obj = state["entities"][name]
            forces = obj.get("contact_force_n") or {}
            if (
                obj.get("grasped", False)
                or max(forces.get("left_finger_n", 0), forces.get("right_finger_n", 0)) >= 0.08
                or speed(obj) >= 0.025
            ):
                return False
            if name in self.low_ids:
                if not self._low_body_ready(obj) or not (
                    self._low_on_track_geometry(state, name)
                    or self._low_inside_recovery(state, name)
                    or self._low_at_table_height(state, name)
                ):
                    return False
            elif not self.recovered(state, name):
                return False
        return True

    def update(self, state, dt):
        cart = state["entities"]["cart"]
        delta = [cart["position"][i] - self._track_center[i] for i in (0, 1)]
        radius = max(dist(cart["position"][:2], self._track_center), 0.01)
        theta = atan2(delta[1], delta[0])
        tangent = [-sin(theta), cos(theta)]
        forward = sum(cart["velocity"][i] * tangent[i] for i in (0, 1))
        force = [
            1.8 * (self._drive_speed - forward) * tangent[i]
            - 2.5 * (radius - self._track_radius) * delta[i] / radius
            for i in (0, 1)
        ]
        maximum = sqrt(sum(v * v for v in force))
        scale = min(1.0, self._drive_force_limit / max(maximum, 1e-6))
        heading = atan2(cart["rotation"][1][0], cart["rotation"][0][0])
        error = (theta + pi / 2 - heading + pi) % (2 * pi) - pi
        torque = max(-0.08, min(0.08, 0.12 * error - 0.015 * cart["angular_velocity"][2]))
        low_in_place = self.low_obstacles_in_place(state)
        clear = self.cleared(state) and low_in_place
        if clear:
            self.last_supported_time = state["sim_time_s"]
        contact_gap = (
            not clear
            and self.last_supported_time is not None
            and state["sim_time_s"] - self.last_supported_time <= self._support_contact_grace
            and self.placement_intact(state)
        )
        # Keep lap progress through a brief contact-report gap, but actual
        # support is still required by evaluate() throughout the success dwell.
        clear = clear or contact_gap
        arm_clear = cart.get("contact_force_n", {}).get("robot_n", 0) < 0.05
        # Task 27 also counts travel during obstacle removal. Clearance remains
        # mandatory for success; it no longer starts or resets the lap counter.
        count_lap = (not self._lap_requires_clearance or clear) and arm_clear
        step = 0.0 if self.last_angle is None else (theta - self.last_angle + pi) % (2 * pi) - pi
        self._update_travel(state, step, count_lap and abs(step) < 0.1)
        self.last_angle = theta
        if forward < 0.003:
            self.stall_s += dt
        self.collisions = int(bool(self.collisions) or self.obstacle_contact(state))
        self.process = {
            "laps": self.travel / (2 * pi),
            "stall_s": self.stall_s,
            "collisions": self.collisions,
            "low_obstacles_in_place": low_in_place,
            "required_removals": len(self.remove_ids),
            "support_contact_gap": contact_gap,
        }
        return (BodyWrenchCommand("cart", (force[0] * scale, force[1] * scale, 0), (0, 0, torque)),)

    def _update_travel(self, state, step, valid):
        self.travel = max(0.0, self.travel + step) if valid else 0.0

    @property
    def _patrol_travel(self):
        """Angular travel credited toward this task's patrol."""
        return self.travel

    def _laps_complete(self):
        return self._patrol_travel >= self._lap_angle_required

    @staticmethod
    def _wheels_supported(state):
        return all(
            any(
                state["entities"][f"wheel{i}"].get("support_contact_n", {}).get("track", 0) > 0.005
                for i in side
            )
            for side in ((0, 2), (1, 3))
        )

    def obstacle_contact(self, state):
        entities = state["entities"]
        for part in ("cart", "wheel0", "wheel1", "wheel2", "wheel3"):
            forces = entities[part].get("support_contact_n", {})
            if any(forces.get(obstacle, 0) > 0.02 for obstacle in self.obstacle_ids):
                return True
        return False

    def align_recovery_yaw(self, name):
        spec = next(e for e in self.definitions if e.entity_id == name)
        placement = self.config.obstacle_placement
        families = placement.get("recovery_reach_yaw_families", ())
        if not families:
            return False
        source_path = Path(spec.parameters.get("usd_path", ""))
        if len(source_path.parents) < 4:
            return False
        family = source_path.parents[3].name
        return family in families

    def expert_manipulation_settings(self, step):
        name = step.get("object_id")
        if name not in self.obstacle_poses:
            return {}
        pose = self.obstacle_poses[name]
        spec = next(e for e in self.definitions if e.entity_id == name)
        half = spec.parameters["half_size"]
        # Approach across the track tangent so open fingers remain between the rails.
        yaw = atan2(
            spec.position[1] - self.config.center_xy_m[1],
            spec.position[0] - self.config.center_xy_m[0],
        )
        r, y = pose["roll_rad"], pose["yaw_rad"]
        rotation = np.array(
            [
                [cos(y), -sin(y) * cos(r), sin(y) * sin(r)],
                [sin(y), cos(y) * cos(r), -cos(y) * sin(r)],
                [0, sin(r), cos(r)],
            ]
        )
        tangent_yaw = yaw
        placement = self.config.obstacle_placement
        clearance = placement.get("grasp_opening_clearance_m", 0.010)
        candidates = []
        for offset in (0, pi / 12, -pi / 12, pi / 6, -pi / 6, pi / 4, -pi / 4):
            candidate_yaw = tangent_yaw + offset
            closing_axis = np.array([-sin(candidate_yaw), cos(candidate_yaw), 0])
            width = float(2 * (np.abs(closing_axis @ rotation) @ np.asarray(half)))
            if width + min(clearance, 0.010) <= 0.08:
                candidates.append((candidate_yaw, width))
        if not candidates:
            raise ValueError("resting obstacle does not fit the grasp aperture near the tangent")
        reach_from = placement.get("reach_grasp_yaw_from_m")
        robot = next((e for e in self.definitions if e.role == "robot"), None)
        if (
            reach_from is not None
            and robot is not None
            and dist(spec.position[:2], robot.position[:2]) >= reach_from
        ):
            preferred = (
                atan2(spec.position[1] - robot.position[1], spec.position[0] - robot.position[0])
                + pi / 2
            )
            yaw, width = min(
                candidates,
                key=lambda pair: abs(
                    atan2(sin(2 * (pair[0] - preferred)), cos(2 * (pair[0] - preferred)))
                ),
            )
        else:
            yaw, width = (
                min(candidates, key=lambda pair: pair[1])
                if placement.get("minimize_grasp_width", False)
                else candidates[0]
            )
        settings = dict(
            gripper_yaw_rad=yaw % (2 * pi),
            symmetric_grasp_yaw=True,
            keep_object_upright=abs(r) < 0.1,
            hold_grasp_orientation=abs(r) > 0.1,
            pre_grasp_width_m=min(width + clearance, 0.08),
            release_width_m=min(width + clearance, 0.08),
        )
        profiles = self.config.obstacle_placement.get("manipulation_settings", {})
        settings.update(dict(profiles.get(step["skill"], {}).get(name, {})))
        if step["skill"] == "place":
            settings["placement_root_height_m"] = self.obstacle_extents[name][2] + 0.002
            if self.align_recovery_yaw(name):
                settings["placement_yaw_rad"] = 0.0
        return settings

    def expert_targets(self, selector, state, completed, context):
        if selector == "track_obstacles":
            return [dict(key=name, object_id=name) for name in self.removal_order], True
        return super().expert_targets(selector, state, completed, context)

    def expert_condition(self, name, state, context, condition):
        if name == "recovered":
            return self.recovered(state, condition["object_id"])
        if name == "laps_complete":
            return self._laps_complete()
        return super().expert_condition(name, state, context, condition)

    def expert_target(self, name, state, context, step):
        if name == "recovery_site":
            box = state["entities"]["recovery"]
            offset = self.recovery_offsets[step["object_id"]]
            target = dict(
                position=[
                    box["position"][0] + offset[0],
                    box["position"][1] + offset[1],
                    box["floor_z"],
                ],
                floor_z=box["floor_z"],
                velocity=[0, 0, 0],
            )
            item = step["object_id"]
            if self.align_recovery_yaw(item):
                if item not in self.recovery_placement_yaws:
                    robot = next(e for e in self.definitions if e.role == "robot")
                    desired_hand = (
                        atan2(
                            target["position"][1] - robot.position[1],
                            target["position"][0] - robot.position[0],
                        )
                        + pi / 2
                    )
                    w, x, y, z = state["robot"]["hand_quaternion"]
                    hand_yaw = atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                    obj = state["entities"][item]
                    object_yaw = atan2(obj["rotation"][1][0], obj["rotation"][0][0])
                    delta = atan2(sin(desired_hand - hand_yaw), cos(desired_hand - hand_yaw))
                    # Either parallel-jaw heading has the same placement footprint and
                    # support face, including upright bottles/cups. Do not request a
                    # near half turn just to choose the other equivalent heading.
                    delta = atan2(sin(2 * delta), cos(2 * delta)) / 2
                    self.recovery_placement_yaws[item] = object_yaw + delta
                yaw = self.recovery_placement_yaws[item]
                roll = self.obstacle_poses[item]["roll_rad"]
                target["placement_orientation_wxyz"] = [
                    cos(yaw / 2) * cos(roll / 2),
                    cos(yaw / 2) * sin(roll / 2),
                    sin(yaw / 2) * sin(roll / 2),
                    sin(yaw / 2) * cos(roll / 2),
                ]
            return target
        return super().expert_target(name, state, context, step)

    def evaluate(self, state):
        return self._patrol_result(state)

    def _patrol_result(self, state, checks=None):
        self.collisions = int(bool(self.collisions) or self.obstacle_contact(state))
        self.process["collisions"] = self.collisions
        if self.collisions:
            return TaskResult(TaskStatus.FAILURE, "train_hit_obstacle", dict(self.process))
        low_in_place = (
            self.low_obstacles_in_place(state) if checks is None else checks["low_in_place"]
        )
        self.process["low_obstacles_in_place"] = low_in_place
        cart = state["entities"]["cart"]
        if cart.get("grasped", False):
            return TaskResult(TaskStatus.FAILURE, "cart_manually_carried")
        if (
            cart["position"][2] < 0.8
            or abs(dist(cart["position"][:2], self._track_center) - self._track_radius) > 0.075
        ):
            return TaskResult(TaskStatus.FAILURE, "cart_derailed")
        if any(state["entities"][n]["position"][2] < 0.77 for n in self.obstacle_ids):
            return TaskResult(TaskStatus.FAILURE, "obstacle_dropped")
        arm_clear = cart.get("contact_force_n", {}).get("robot_n", 0) < 0.05
        clear = self.cleared(state) if checks is None else checks["all_recovered"]
        return self.held_success(
            state,
            clear
            and low_in_place
            and self._laps_complete()
            and arm_clear
            and self._wheels_supported(state),
            "track_cleared_and_patrolled",
            dict(self.process),
        )

    def video_labels(self, state):
        lap_origin = "after clearance" if self._lap_requires_clearance else "from start"
        return (
            f"Remove {len(self.remove_ids)} tall obstacles; leave {len(self.low_ids)} low obstacles | t={state['sim_time_s']:.1f}s",
            f"Laps {lap_origin}: {self._patrol_travel / (2 * pi):.2f}/{self.config.required_laps} | Stall: {self.stall_s:.1f}s | Obstacle hit: {bool(self.collisions)}",
        )


class Task(TrackClearTask):
    """Score only the standalone episode; the embedded carton patrol uses the native verifier."""

    run_to_task_terminal = True
    subtask_weights = {"high_recovered": 60, "low_in_place": 10, "legal_lap": 20, "finish": 10}

    def reset_state(self):
        super().reset_state()
        self._recovery_started = False
        self._supported_travel = 0.0
        self._previous_wheel_support = False

    @property
    def _patrol_travel(self):
        return self._supported_travel

    def _update_travel(self, state, step, valid):
        super()._update_travel(state, step, valid)
        supported = self._wheels_supported(state)
        # Both endpoints of a measured displacement must be supported. Landing
        # cannot earn credit for movement that occurred while the cart was airborne.
        if not valid:
            self._supported_travel = 0.0
        elif supported and self._previous_wheel_support:
            self._supported_travel = max(0.0, self._supported_travel + step)
        self._previous_wheel_support = supported

    def evaluate(self, state):
        return BaseTask.evaluate(self, state)

    def check_subtasks(self, state):
        recovered = {name: self.recovered(state, name) for name in self.remove_ids}
        if any(recovered.values()):
            self._recovery_started = True
        return {
            **recovered,
            "all_recovered": all(recovered.values()),
            "low_in_place": self.low_obstacles_in_place(state),
            "recovery_started": self._recovery_started,
            "arm_clear": state["entities"]["cart"].get("contact_force_n", {}).get("robot_n", 0)
            < 0.05,
        }, ""

    def verify(self, state, checked):
        checks, _ = checked
        result = self._patrol_result(state, checks)
        self._patrol_failure = result.reason
        return result.status, result.reason

    def calculate_score(self, subtasks, status):
        recovered = sum(subtasks[name] for name in self.remove_ids)
        started = subtasks["recovery_started"]
        legal_travel = (
            started
            and subtasks["arm_clear"]
            and self._patrol_failure
            not in ("train_hit_obstacle", "cart_manually_carried", "cart_derailed")
        )
        sectors = (
            min(10, floor(10 * self._patrol_travel / self._lap_angle_required))
            if legal_travel
            else 0
        )
        weights = self.subtask_weights
        score, points = weighted_score(
            status,
            weights,
            {
                "high_recovered": subtasks["all_recovered"],
                "low_in_place": started and subtasks["low_in_place"],
                "legal_lap": sectors == 10,
                "finish": status == TaskStatus.SUCCESS,
            },
            {
                "high_recovered": weights["high_recovered"] * recovered // len(self.remove_ids),
                "legal_lap": weights["legal_lap"] * sectors // 10,
            },
        )
        metrics = {
            **self.process,
            **points,
            "recovered_count": recovered,
            "required_removals": len(self.remove_ids),
            "recovery_started": started,
            "laps": self.travel / (2 * pi),
            "supported_laps": self._patrol_travel / (2 * pi),
            "legal_lap_sectors": sectors,
            **{f"recovered_{name}": subtasks[name] for name in self.remove_ids},
        }
        return score, metrics
