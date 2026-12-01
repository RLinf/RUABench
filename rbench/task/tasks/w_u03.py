import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from itertools import permutations
from math import atan2, cos, pi, sin, sqrt

import numpy as np
from omegaconf import OmegaConf

from rbench.env.scene.objects import _rotation_matrix
from rbench.env.scene.scene_types import EntitySpec, VisualCommand, configured_entities
from rbench.experts.geometry import multiply
from rbench.experts.tasks.w_u03_expert import OccludedMatchingExpert, PoolToolsExpert
from rbench.task.base import TaskStatus
from rbench.task.language import instruction_template
from rbench.task.registry import public_task_id as public_task_id
from rbench.task.shared.assembly import AssemblyTask as AssemblyTask
from rbench.task.shared.assembly import touching as touching
from rbench.task.shared.progress_score import weighted_score
from rbench.utils.config import resource_root_path

__all__ = [
    "OccludedMatchingTask",
    "PoolToolsTask",
    "RecessGeometry",
    "Task",
    "_mesh",
    "_opening",
    "carrier_footprints_clear",
    "inside",
    "recess_geometry",
    "rotate",
]

# Seeded intact-tray/tool/fixture selections for W-U03; baseline stays available.


def rotate(xy, yaw):
    x, y = xy
    return [cos(yaw) * x - sin(yaw) * y, sin(yaw) * x + cos(yaw) * y]


def inside(points, polygon, tolerance_m=0.0):
    """Vectorized even/odd test, used for the actual transformed mesh silhouette."""
    result = np.zeros(len(points), dtype=bool)
    x, y = points[:, 0], points[:, 1]
    for a, b in zip(polygon, (*polygon[1:], polygon[0])):
        if a[1] == b[1]:
            continue
        result ^= ((a[1] > y) != (b[1] > y)) & (
            x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]
        )
    if tolerance_m > 0 and not result.all():
        boundary = np.asarray(polygon, dtype=float)
        edge = np.roll(boundary, -1, axis=0) - boundary
        outside = points[~result, :2]
        delta = outside[:, None, :] - boundary[None, :, :]
        fraction = np.clip((delta * edge).sum(2) / np.maximum((edge * edge).sum(1), 1e-20), 0, 1)
        distance = np.linalg.norm(delta - fraction[:, :, None] * edge, axis=2).min(1)
        result[~result] = distance <= tolerance_m
    return result


class PoolToolsTask(PoolToolsExpert, AssemblyTask):
    config_fields = AssemblyTask.config_fields | {
        "tool_pool",
        "pool_wrench_id",
        "pool_driver_id",
        "pool_tray_id",
    }

    def sample_episode(self, seed):
        super().sample_episode(seed)
        if not self.config.get("tool_pool", False):
            return
        self.root = resource_root_path()
        self.pool = json.loads(
            (self.root / "assets/models/mechanisms/tool_transfer/pool.json").read_text()
        )
        support_path = self.root / "assets/models/mechanisms/tool_transfer/support_profiles.json"
        self._support_profiles = json.loads(support_path.read_text())["tools"]
        safe_poses = json.loads(
            (
                self.root / "assets/models/timed_toolbox_trays/pickup_gripper_pose_regions.json"
            ).read_text()
        )
        rng = self.rng
        wrench = self.config.get("pool_wrench_id") or rng.choice(["W01", "W02", "W03"])
        driver = self.config.get("pool_driver_id") or rng.choice(["D01", "D02", "D03"])
        tray = self.config.get("pool_tray_id") or rng.choice(list(self.pool["trays"]))
        if (
            wrench not in {"W01", "W02", "W03"}
            or driver not in {"D01", "D02", "D03"}
            or tray not in self.pool["trays"]
        ):
            raise ValueError(f"Unknown matched {public_task_id('W-U03')} pool selection")
        self.selected_tools = [wrench, driver]
        self.selected_trays = [tray, "02"]
        self.goals, self.items = [(0, 2), (1, 3)], ["wrench", "screwdriver"]
        self.slots, definitions, poses = [], [], []
        # Preserve the old RNG sequence so tool and receiver poses replay across this change.
        rng.uniform(-0.08, 0.01)
        goal_center_y = rng.uniform(-0.05, 0.04)
        for i, (key, tray_id) in enumerate(zip(self.selected_tools, self.selected_trays)):
            info = self.pool["tools"][key]
            tray_info = self.pool["trays"][tray_id]
            # Consume previous tray-layout draws to retain paired tool/receiver samples.
            rng.uniform(0.15, 0.18)
            rng.choice((-1, 0, 1))
            source_xy = [0.165, 0.185 if i == 0 else -0.255]
            tray_yaw = 0.0
            recipe = tray_info.get("yaw_recipes", {}).get("zero", tray_info["recipe"])
            half = np.array(tray_info["dimensions_m"][:2]) / 2 - 0.015
            poly = np.asarray(info["outline_xy_m"])
            # Allow broad yaw where the real tray and opened fingers fit.
            for attempt in range(2000):
                relative_yaw = (pi if key in {"D02", "D03"} else 0) + rng.uniform(-pi / 4, pi / 4)
                relative_xy = [rng.uniform(-0.025, 0.025), rng.uniform(-0.025, 0.025)]
                p = np.array([rotate(v, relative_yaw) for v in poly]) + relative_xy
                gx, gy = info["grasp_local_offset_m"][:2]
                # The fingers need a 30mm opening plus their original ~10mm thickness.
                fingers = (
                    np.array(
                        [
                            rotate([gx + dx, gy + dy], relative_yaw)
                            for dx in [-0.012, 0.012]
                            for dy in ([-0.026, 0.026] if key.startswith("W") else [-0.038, 0.038])
                        ]
                    )
                    + relative_xy
                )
                if np.all(np.abs(p) < half) and np.all(np.abs(fingers) < half):
                    break
            else:
                raise ValueError("No unsupported-free pickup pose inside selected tray")
            if key.startswith("W"):
                region = safe_poses["trays"][tray_id][key]
                for _ in range(2000):
                    cx, cy, angle = rng.choice(region["cells"])
                    relative_xy = [
                        cx + rng.uniform(-h, h)
                        for cx, h in zip((cx, cy), safe_poses["half_cell_xy_m"])
                    ]
                    relative_yaw = angle + rng.uniform(
                        -safe_poses["half_cell_yaw_rad"], safe_poses["half_cell_yaw_rad"]
                    )
                    swept = np.array([rotate(v, relative_yaw) for v in poly]) + relative_xy
                    if np.all(np.abs(swept) < half):
                        break
                else:
                    raise ValueError("No compatible conservative pickup cell")
            tool_xy = np.array(source_xy) + rotate(relative_xy, tray_yaw)
            tool_yaw = tray_yaw + relative_yaw
            spawn = tray_info["spawn_root_height_m"].get(key)
            if key.startswith("W"):
                spawn = region["spawn_root_height_m"]
            if spawn is None:
                spawn = 0.012 - info["min_z_m"] + 0.0015
            self.slots.append(
                dict(
                    entity_id=f"carrier{i}",
                    floor_part="body_floor",
                    yaw_rad=tray_yaw,
                    moving=True,
                    source=True,
                )
            )
            definitions.append(
                self.pool_entity(
                    f"carrier{i}", "mechanism", recipe, [*source_xy, 0.84], kind="slider"
                )
            )
            grasp = list(info["grasp_local_offset_m"])
            definitions.append(
                self.pool_entity(
                    f"part{i}",
                    "movable",
                    info["recipe"],
                    [*tool_xy, 0.84 + spawn],
                    initial_orientation_wxyz=[cos(tool_yaw / 2), 0, 0, sin(tool_yaw / 2)],
                    grasp_local_offset_m=grasp,
                    **({"mesh_attachment_radius_m": 0.008} if i == 1 else {}),
                    support_contacts=[f"carrier{k}" for k in range(4)],
                )
            )
            fixture = self.pool["fixtures"][key]
            goal_xy = [
                rng.uniform(-0.26, -0.20) if i == 0 else rng.uniform(-0.24, -0.23),
                goal_center_y + (0.22 if i == 0 else -0.22),
            ]
            goal_yaw = (
                rng.uniform(-pi / 12, pi / 12)
                if i == 0
                else pi / 2 + rng.uniform(-pi / 45, pi / 45)
            )
            definitions.append(
                self.pool_entity(
                    f"carrier{i + 2}",
                    "static",
                    fixture["recipe"],
                    [*goal_xy, 0.80],
                    initial_orientation_wxyz=[cos(goal_yaw / 2), 0, 0, sin(goal_yaw / 2)],
                )
            )
            poses.append(
                dict(
                    tool_id=key,
                    tray_id=tray_id,
                    source_xy_m=source_xy,
                    tray_yaw_rad=tray_yaw,
                    tool_xy_in_tray_m=relative_xy,
                    tool_yaw_in_tray_rad=relative_yaw,
                    tool_yaw_world_rad=tool_yaw,
                    goal_xy_m=goal_xy,
                    goal_yaw_rad=goal_yaw,
                    pose_attempts=attempt + 1,
                )
            )
        self.slots += [
            dict(
                entity_id=f"carrier{i + 2}",
                floor_part="body_floor",
                yaw_rad=poses[i]["goal_yaw_rad"],
                moving=False,
                source=False,
            )
            for i in range(2)
        ]
        self.definitions = (*configured_entities(self.task_id, self.config.entities), *definitions)
        self.paths = {
            e.entity_id: (e.prim_path or "/World/Objects/" + e.entity_id)
            + ("/moving" if e.role == "mechanism" else "")
            for e in self.definitions
            if e.role != "robot"
        }
        self.robot_path = next(
            (e.prim_path or "/World/Robot" for e in self.definitions if e.role == "robot"),
            "/World/Robot",
        )
        self.sampled = dict(
            seed=seed,
            assembly_kind="tools",
            tool_pool=True,
            version=1,
            poses=poses,
            support_blocks=False,
        )
        self.since, self.completed, self.current, self.accepted = {}, {}, {}, {}
        self.outcome, self.last_speed = None, None
        self._fit_cache = {}
        self._resting_orientations = {}
        self._resting_root_heights = {}

    def pool_entity(self, name, role, recipe, position, *, kind="usd", **updates):
        path = self.root / recipe
        data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        params = data["parameters"]
        params["usd_path"] = str((path.parent / params["usd_path"]).resolve())
        params.update(updates)
        return EntitySpec(
            name,
            role,
            data["asset_id"],
            tuple(float(x) for x in position),
            params,
            "/World/Assembly/" + name,
            kind=kind,
        )

    def reset(self, context, rng):
        super().reset(context, rng)
        if self.config.get("tool_pool", False):
            self._resting_orientations = {}
            self._resting_root_heights = {}
            for e in self.definitions:
                if e.entity_id in {
                    "part0",
                    "part1",
                    "carrier0",
                    "carrier1",
                    "carrier2",
                    "carrier3",
                }:
                    context.set_initial_pose(
                        e.entity_id,
                        e.position,
                        e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                    )

    def update(self, state, dt):
        if self.config.get("tool_pool", False) and state["sim_time_s"] >= 0.75:
            i = 1
            item = state["entities"][f"part{i}"]
            if i not in self._resting_orientations and (
                touching(state, self.paths[f"part{i}"], self.paths[f"carrier{i}"] + "/body_floor")
                and not touching(state, self.paths[f"part{i}"], self.robot_path)
                and item["rotation"][2][2] > 0.97
            ):
                yaw = atan2(item["rotation"][1][0], item["rotation"][0][0])
                tilt = multiply((cos(yaw / 2), 0, 0, -sin(yaw / 2)), item["orientation_wxyz"])
                norm = sqrt(sum(v * v for v in tilt))
                self._resting_orientations[i] = [v / norm for v in tilt]
                key = self.selected_tools[i]
                vertices = np.asarray(self._support_profiles[key]["support_vertices_m"])
                lowest = float((vertices @ np.asarray(_rotation_matrix(tilt))[2]).min())
                self._resting_root_heights[i] = (
                    self.pool["fixtures"][key]["root_height_m"]
                    + self.pool["tools"][key]["min_z_m"]
                    - lowest
                )
        return super().update(state, dt)

    def state_fields(self):
        fields = super().state_fields()
        if self.config.get("tool_pool", False):
            fields["tool_pool_control"] = dict(
                resting_tilt_wxyz=deepcopy(self._resting_orientations),
                resting_root_height_m=deepcopy(self._resting_root_heights),
                driver_grasp_settings=self.expert_manipulation_settings(
                    dict(skill="grasp", object_id="part1")
                ),
            )
        return fields

    def placement_good(self, state, i, j, *, outline_tolerance_m=0.0):
        if not self.config.get("tool_pool", False):
            return super().placement_good(state, i, j)
        tool = self.pool["tools"][self.selected_tools[i]]
        fixture = self.pool["fixtures"][self.selected_tools[i]]
        item, slot = state["entities"][f"part{i}"], state["entities"][f"carrier{j}"]
        r = np.asarray(item["rotation"])
        sr = np.asarray(slot["rotation"])
        yaw = atan2((sr.T @ r)[1, 0], (sr.T @ r)[0, 0])
        dz = item["position"][2] - slot["position"][2]
        speed = sqrt(sum((item["link_velocity"][k] - slot["velocity"][k]) ** 2 for k in range(3)))
        # Reject moving/unsupported poses before the more expensive silhouette test.
        if not (
            abs(yaw) < 0.10
            and r[2, 2] > 0.97
            and abs(dz - fixture["root_height_m"]) < 0.004
            and speed < 0.05
            and touching(state, self.paths[f"part{i}"], self.paths[f"carrier{j}"] + "/body_floor")
            and not touching(state, self.paths[f"part{i}"], self.robot_path)
        ):
            return False
        key = (
            tuple(item["position"]),
            tuple(r.flat),
            tuple(slot["position"]),
            tuple(sr.flat),
            outline_tolerance_m,
        )
        cached = self._fit_cache.get(i)
        if cached is None or cached[0] != key:
            points = np.c_[np.asarray(tool["outline_xy_m"]), np.zeros(len(tool["outline_xy_m"]))]
            local = (points @ r.T + np.asarray(item["position"]) - slot["position"]) @ sr
            self._fit_cache[i] = (
                key,
                bool(inside(local[:, :2], fixture["cavity_xy_m"], outline_tolerance_m).all()),
            )
        return self._fit_cache[i][1]

    def video_labels(self, state):
        if not self.config.get("tool_pool", False):
            return super().video_labels(state)
        return (
            f"W-U03 | {'/'.join(self.selected_tools)} | trays {'/'.join(self.selected_trays)} | seed={self.sampled['seed']} | t={state['sim_time_s']:.2f}s",
            f"无垫高块 | 匹配凹槽 {sum(self.current.values())}/2 | 离手稳定0.5秒",
        )


# Uncover three tabletop workpieces and match all three moving recesses.


def carrier_footprints_clear(carriers, conveyor):
    """Reject overhang and overlapping conservative carrier footprints before reset."""
    polygons = []
    for entity in carriers:
        q = entity.parameters["initial_orientation_wxyz"]
        yaw = 2 * atan2(q[3], q[0])
        rotation = np.asarray([[cos(yaw), -sin(yaw)], [sin(yaw), cos(yaw)]])
        hx, hy = (v + 0.001 for v in entity.parameters["half_size"])
        polygon = np.asarray([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]) @ rotation.T
        polygon += entity.position[:2]
        if any(
            abs(polygon[:, i] - conveyor.position[i]).max() > conveyor.parameters["half_size"][i]
            for i in (0, 1)
        ):
            return False
        for other in polygons:
            separated = False
            for shape in (polygon, other):
                for a, b in zip(shape, np.roll(shape, -1, axis=0), strict=True):
                    edge = b - a
                    axis = np.asarray([-edge[1], edge[0]])
                    p, o = polygon @ axis, other @ axis
                    separated |= p.max() < o.min() or o.max() < p.min()
            if not separated:
                return False
        polygons.append(polygon)
    return True


L_SEATING_MAX_TILT_RAD = pi / 60
L_SEATING_RIM_TOLERANCE_M = 0.001
RECESS_MIN_PROJECTED_OVERLAP = 0.95
INNER_LEDGE_MIN_LOAD_FRACTION = 0.10


def _receiver_contact_points(part, receiver_id):
    sensor = part.contact
    magnitudes, points, normals, _, counts, starts = sensor.contact_physx_view.get_contact_data(
        dt=sensor._sim_physics_dt
    )
    body_index = part.contact_index * sensor.num_bodies
    contacts = []
    for index in part.support_filter_indices[receiver_id]:
        start = int(starts[body_index, index])
        end = start + int(counts[body_index, index])
        if start < end:
            forces = magnitudes[start:end].reshape(-1, 1) * normals[start:end]
            contacts.extend(zip(points[start:end].tolist(), forces.tolist(), strict=True))
    return contacts


def _inner_ledge_load_fraction(item, slot, slot_id, floor, rim):
    contacts = item.get("support_contact_points_w", {}).get(slot_id, ())
    if not contacts:
        return 0.0
    points, forces = map(np.asarray, zip(*contacts, strict=True))
    up = np.asarray(slot["rotation"])[:, 2]
    heights = (points - slot["position"]) @ up
    upward = np.maximum(forces @ up, 0.0)
    total = upward.sum()
    # Count upward normal load carried closer to the lip than to the floor.
    # A lateral contact carries no upward load, even at the lip's height.
    return float(upward[heights > (floor + rim) / 2].sum() / total) if total > 0 else 0.0


def _touches_box_rim(state, part_path, slot_path, rim_colliders):
    part_prefix, slot_prefix = part_path + "/", slot_path + "/"
    for a, b in state.get("contact_pairs", ()):
        if a == part_path or a.startswith(part_prefix):
            contact = b
        elif b == part_path or b.startswith(part_prefix):
            contact = a
        else:
            continue
        if contact.startswith(slot_prefix) and contact[len(slot_prefix) :] in rim_colliders:
            return True
    return False


class OccludedMatchingTask(OccludedMatchingExpert, PoolToolsTask):
    config_fields = PoolToolsTask.config_fields | {
        "keyed_assets",
        "keyed_grasp_local_offset_m",
        "tool_receiver_assets",
        "tool_manipulation_overrides",
        "keyed_settings",
        "pickup_slots_xy_m",
        "carrier_start_y_m",
        "carrier_yaw_range_rad",
        "clutter_assets",
        "clutter_count",
        "occluded_target_count",
        "equal_arm_asset",
        "l_piece_colors",
        "clutter_parking_xy_m",
    }

    def __init__(self, config):
        self._base_config = OmegaConf.to_container(config, resolve=True)
        super().__init__(OmegaConf.create(self._base_config))

    def sample_episode(self, seed):
        self.config = OmegaConf.create(self._base_config)
        super().sample_episode(seed)
        rng = self.rng
        self._resting_orientations, self._resting_root_heights = {}, {}
        pickup = list(self.config.pickup_slots_xy_m)
        arrival = list(self.config.carrier_start_y_m)
        rng.shuffle(pickup)
        rng.shuffle(arrival)
        old_parts = {e.entity_id: e for e in self.definitions if e.role == "movable"}
        offsets = self.config.get("tool_manipulation_overrides", {})
        for index, tool in enumerate(self.selected_tools):
            if tool in offsets and "offset_m" in offsets[tool]:
                name = f"part{index}"
                old_parts[name] = replace(
                    old_parts[name],
                    parameters={
                        **old_parts[name].parameters,
                        "grasp_local_offset_m": list(offsets[tool]["offset_m"]),
                    },
                )
        definitions = list(configured_entities(self.task_id, self.config.entities))
        self.slots = []
        self.goals = [(0, 0), (1, 1), (2, 2)]
        self.items = ["wrench", "screwdriver", "unequal-arm L-shaped part"]
        tops = {}
        rng = self.rng
        yaw_range = self.config.get("carrier_yaw_range_rad", [-pi / 12, pi / 12])
        if len(yaw_range) != 2 or not -pi / 12 <= yaw_range[0] <= yaw_range[1] <= pi / 12:
            raise ValueError("carrier yaw must remain within the conveyor-safe +/-15 degrees")
        for i in range(3):
            yaw = rng.uniform(-pi / 6, pi / 6)
            xy = (
                pickup[i][0] + rng.uniform(-0.015, 0.015),
                pickup[i][1] + rng.uniform(-0.02, 0.02),
            )
            if i < 2:
                tool_id = self.selected_tools[i]
                info = self.pool["tools"][tool_id]
                part = old_parts[f"part{i}"]
                part = replace(
                    part,
                    position=(*xy, 0.801 - info["min_z_m"]),
                    parameters={**part.parameters, "max_contact_data_count_per_prim": 256},
                )
                recipe = self.config.tool_receiver_assets[tool_id]
                top = 0.801 + info["dimensions_m"][2]
            else:
                part = self.pool_entity(
                    "part2",
                    "movable",
                    self.config.keyed_assets.part0,
                    (*xy, 0.819),
                    grasp_local_offset_m=list(self.config.keyed_grasp_local_offset_m),
                )
                self._l_piece_id = part.entity_id
                recipe = self.config.keyed_assets.carrier0
                top = 0.837
            part = replace(
                part,
                parameters={
                    **part.parameters,
                    "initial_orientation_wxyz": [cos(yaw / 2), 0, 0, sin(yaw / 2)],
                    "support_contacts": ["carrier0", "carrier1", "carrier2"],
                },
            )
            definitions.append(part)
            carrier_yaw = rng.uniform(*yaw_range)
            definitions.append(
                self.pool_entity(
                    f"carrier{i}",
                    "mechanism",
                    recipe,
                    (0.15, arrival[i], 0.845),
                    kind="slider",
                    initial_orientation_wxyz=[cos(carrier_yaw / 2), 0, 0, sin(carrier_yaw / 2)],
                    world_axis=[0, 1, 0],
                )
            )
            self.slots.append(
                dict(
                    entity_id=f"carrier{i}",
                    floor_part="body_floor",
                    yaw_rad=pi / 2 if tool_id is None else 0,
                    moving=True,
                    source=False,
                )
            )
            tops[part.entity_id] = top
        # A separate RNG preserves the accepted tabletop and clutter layouts.
        carrier_ids = [i for i, e in enumerate(definitions) if e.entity_id.startswith("carrier")]
        conveyor = next(e for e in definitions if e.entity_id == "conveyor")
        for _ in range(256):
            carriers = [definitions[i] for i in carrier_ids]
            if carrier_footprints_clear(carriers, conveyor):
                break
            for i in carrier_ids:
                yaw = rng.uniform(*yaw_range)
                e = definitions[i]
                definitions[i] = replace(
                    e,
                    parameters={
                        **e.parameters,
                        "initial_orientation_wxyz": [cos(yaw / 2), 0, 0, sin(yaw / 2)],
                    },
                )
        else:
            raise ValueError("cannot fit randomized carriers on the conveyor without overlap")
        rng = self.rng
        equal_xy = (-0.25 + rng.uniform(-0.02, 0.02), rng.choice([-0.36, 0.36]))
        equal_yaw = rng.uniform(-pi / 6, pi / 6)
        equal = self.pool_entity(
            "distractor_l_equal",
            "movable",
            self.config.equal_arm_asset,
            (*equal_xy, 0.819),
            robot_contact=True,
            collider_contacts=True,
            initial_orientation_wxyz=[cos(equal_yaw / 2), 0, 0, sin(equal_yaw / 2)],
            support_contacts=[],
        )
        definitions.append(equal)
        selected = rng.sample(
            [f"part{i}" for i in range(3)],
            rng.randint(*self.config.occluded_target_count),
        )
        self.occluded_targets = tuple(selected)
        rng = self.rng
        self.l_piece_colors = {
            name: tuple(rng.choice(self.config.l_piece_colors))
            for name in ("part2", "distractor_l_equal")
        }
        self.clutter = []
        count = rng.randint(*self.config.clutter_count)
        assets = list(self.config.clutter_assets)
        occluders = [a for a in assets if a.get("can_occlude", True)]
        chosen = rng.sample(occluders, len(selected))
        # Background props vary in category; they are not automatically removal targets.
        remaining = [a for a in assets if a.kind not in {x.kind for x in chosen}]
        rng.shuffle(remaining)
        categories = {a.get("category", a.kind) for a in chosen}
        diverse = []
        for item in remaining:
            category = item.get("category", item.kind)
            if category not in categories:
                diverse.append(item)
                categories.add(category)
        chosen += (diverse + [a for a in remaining if a not in diverse])[: count - len(chosen)]
        all_contacts = [f"part{i}" for i in range(3)] + ["distractor_l_equal"]
        all_contacts += [f"clutter{i}" for i in range(count)]
        occupied = []
        for entity in [e for e in definitions if e.role == "movable"]:
            angle = entity.parameters.get("initial_orientation_wxyz", [1, 0, 0, 0])
            matrix = np.asarray(_rotation_matrix(angle))
            half = np.asarray(entity.parameters["half_size"])
            extent = np.abs(matrix) @ half
            occupied.append((np.array(entity.position[:2]), extent[:2]))
        base_definitions, base_occupied = tuple(definitions), tuple(occupied)
        for _layout_attempt in range(32):
            definitions, occupied = list(base_definitions), list(base_occupied)
            self.clutter = []
            for i, item in enumerate(chosen):
                geometry = json.loads(
                    (self.root / item.asset).with_name("metadata.json").read_text()
                )["geometry"]
                yaw = rng.uniform(-pi / 6, pi / 6)
                orientation = multiply(
                    (cos(yaw / 2), 0, 0, sin(yaw / 2)), geometry["broad_face_down_wxyz"]
                )
                matrix = np.asarray(_rotation_matrix(orientation))
                offset = matrix @ np.asarray(geometry["grasp_center_local_m"])
                axes = np.asarray(geometry["obb_half_axes_local_m"]) @ matrix.T
                extent = np.abs(axes).sum(axis=0)
                support_id = selected[i] if i < len(selected) else "fixture:table_slab"
                occludes_id = selected[i] if i < len(selected) else None
                if occludes_id:
                    parent = next(e for e in definitions if e.entity_id == occludes_id)
                    parent_matrix = np.asarray(
                        _rotation_matrix(parent.parameters["initial_orientation_wxyz"])
                    )
                    index = int(occludes_id[4:])
                    if index < 2:
                        outline = np.asarray(
                            self.pool["tools"][self.selected_tools[index]]["outline_xy_m"]
                        )
                        low, high = outline.min(axis=0), outline.max(axis=0)
                    else:
                        pieces = parent.parameters["parts"]
                        low = np.min(
                            [np.array(p["position"][:2]) - p["half_size"][:2] for p in pieces],
                            axis=0,
                        )
                        high = np.max(
                            [np.array(p["position"][:2]) + p["half_size"][:2] for p in pieces],
                            axis=0,
                        )
                    half = (high - low) / 2
                    long_axis = int(np.argmax(half))
                    local = np.array([*((low + high) / 2), 0.0])
                    local[long_axis] += rng.choice([-1, 1]) * half[long_axis] * 0.65
                    center_xy = np.array(parent.position[:2]) + (parent_matrix @ local)[:2]
                    center_xy[0] = np.clip(center_xy[0], -0.395 + extent[0], -0.09 - extent[0])
                    center_z = tops[support_id] + extent[2] + 0.001
                else:
                    if i == len(selected):
                        needs_clear = self.clutter[:]
                        extents = [
                            occupied[-len(needs_clear) + j][1] for j in range(len(needs_clear))
                        ]
                        obstacles = occupied[: -len(needs_clear)]
                        candidates = [
                            points
                            for points in permutations(
                                self.config.clutter_parking_xy_m, len(needs_clear)
                            )
                            if all(
                                not any(
                                    np.all(
                                        np.abs(np.asarray(point) - xy) < extents[j] + size + 0.018
                                    )
                                    for xy, size in obstacles
                                )
                                for j, point in enumerate(points)
                            )
                        ]
                        if not candidates:
                            break
                        parking = min(
                            candidates,
                            key=lambda points: sum(
                                sum((point[k] - item["center_xy"][k]) ** 2 for k in (0, 1))
                                for point, item in zip(points, needs_clear)
                            ),
                        )
                        for clear_item, park_point, size in zip(needs_clear, parking, extents):
                            clear_item["parking_xy"] = list(park_point)
                            occupied.append((np.asarray(park_point), size))
                    for _ in range(2000):
                        center_xy = np.array(
                            [
                                rng.uniform(
                                    max(-0.32, -0.395 + extent[0]), min(-0.16, -0.09 - extent[0])
                                ),
                                rng.uniform(-0.78, 0.78),
                            ]
                        )
                        if all(
                            np.any(np.abs(center_xy - xy) > extent[:2] + size + 0.018)
                            for xy, size in occupied
                        ):
                            break
                    else:
                        break
                    center_z = 0.801 + extent[2]
                root = np.array([*center_xy, center_z]) - offset
                name = f"clutter{i}"
                entity = self.pool_entity(
                    name,
                    "movable",
                    item.asset,
                    tuple(float(v) for v in root),
                    grasp_local_offset_m=geometry["grasp_center_local_m"],
                    robot_contact=True,
                    collider_contacts=True,
                    initial_orientation_wxyz=orientation,
                    support_contacts=[n for n in all_contacts if n != name],
                )
                definitions.append(entity)
                occupied.append((center_xy, extent[:2]))
                self.clutter.append(
                    dict(
                        entity=entity,
                        kind=item.kind,
                        support_id=support_id,
                        occludes_id=occludes_id,
                        yaw_rad=yaw,
                        center_xy=center_xy.tolist(),
                        half_size_m=list(item.half_size_m),
                        root_height_m=max(0.0, -float(item.bottom_z_m)),
                        grasp_axes=geometry["obb_half_axes_local_m"],
                    )
                )
            else:
                break
        else:
            raise ValueError(
                "No non-overlapping tabletop clutter layout within the configured bounds"
            )
        needs_clear = [c for c in self.clutter if c["occludes_id"]]
        unused = [
            list(p)
            for p in self.config.clutter_parking_xy_m
            if list(p) not in [list(q) for q in parking]
        ]
        for item, point in zip([c for c in self.clutter if not c["occludes_id"]], unused):
            item["parking_xy"] = point
        self.definitions = tuple(definitions)
        self.paths = {
            e.entity_id: (e.prim_path or "/World/Objects/" + e.entity_id)
            + ("/moving" if e.role == "mechanism" else "")
            for e in self.definitions
            if e.role != "robot"
        }
        self.instruction = self.instructions[0]
        self.sampled = dict(
            seed=seed,
            required_objects=list(self.items),
            distractor_objects=["equal-arm L-shaped part"],
            l_piece_colors=self.l_piece_colors,
            occluded_targets=list(self.occluded_targets),
            clutter=[
                dict(
                    entity_id=c["entity"].entity_id,
                    kind=c["kind"],
                    support_id=c["support_id"],
                    occludes_id=c["occludes_id"],
                )
                for c in self.clutter
            ],
            instances=[
                dict(
                    entity_id=e.entity_id,
                    position_m=list(e.position),
                    orientation_wxyz=list(
                        e.parameters.get("initial_orientation_wxyz", [1, 0, 0, 0])
                    ),
                    asset=e.parameters.get("usd_path"),
                )
                for e in self.definitions
            ],
        )

    def validate_config(self):
        super().validate_config()
        if len(self.config.pickup_slots_xy_m) != 3 or len(self.config.carrier_start_y_m) != 3:
            raise ValueError("three workpiece positions and three moving recesses are required")
        low, high = self.config.clutter_count
        if (
            not 4 <= low <= high <= len(self.config.clutter_parking_xy_m)
            or not self.config.clutter_assets
        ):
            raise ValueError(
                "four to six clutter objects and enough parking positions are required"
            )
        if (
            not 1
            <= self.config.occluded_target_count[0]
            <= self.config.occluded_target_count[1]
            <= 2
        ):
            raise ValueError("only one or two of the three targets may be occluded")
        if len({a.kind for a in self.config.clutter_assets}) < high:
            raise ValueError("not enough distinct clutter categories for the sampled count")

    def reset(self, context, rng):
        AssemblyTask.reset(self, context, rng)
        context.set_state_reader(self.read_physical_state)
        self._seating_status = {}
        for i, j in self.goals:
            self._recess_geometry(i, j)
        self._resting_orientations.clear()
        self._resting_root_heights.clear()
        for entity in self.definitions:
            if entity.role == "movable":
                context.set_initial_pose(
                    entity.entity_id,
                    entity.position,
                    entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )

        for name, color in self.l_piece_colors.items():
            context.get(name).apply_visual(VisualCommand(name, color=color))

    def read_physical_state(self, scene, entities, robot_state):
        for i, j in self.goals:
            part_id, slot_id = f"part{i}", f"carrier{j}"
            if part_id != self._l_piece_id:
                entities[part_id]["support_contact_points_w"] = {
                    slot_id: _receiver_contact_points(scene.get(part_id), slot_id)
                }

    def update(self, state, dt):
        return AssemblyTask.update(self, state, dt)

    def state_fields(self):
        fields = AssemblyTask.state_fields(self)
        fields["matching"] = dict(
            required_objects=list(self.items),
            seating=deepcopy(getattr(self, "_seating_status", {})),
        )
        return fields

    def _recess_geometry(self, i, j):

        entities = {e.entity_id: e for e in self.definitions}
        return recess_geometry(
            entities[f"part{i}"].parameters["usd_path"],
            entities[f"carrier{j}"].parameters["usd_path"],
        )

    def placement_good(self, state, i, j):
        part_id = f"part{i}"
        slot_id = f"carrier{j}"
        item, slot = state["entities"][part_id], state["entities"][slot_id]
        if (i, j) not in self.goals:
            return False
        if not hasattr(self, "_seating_status"):
            self._seating_status = {}

        def verdict(reason):
            self._seating_status[part_id] = reason
            return reason == "seated"

        part_path, slot_path = self.paths[part_id], self.paths[slot_id]
        if item.get("grasped", False) or touching(state, part_path, self.robot_path):
            return verdict("held")
        geometry = self._recess_geometry(i, j)
        if _touches_box_rim(state, part_path, slot_path, geometry.rim_colliders):
            return verdict("box rim contact")
        if not touching(state, part_path, slot_path + "/body_floor"):
            return verdict("no floor support")
        speed = np.linalg.norm(np.asarray(item["link_velocity"]) - slot["velocity"])
        if speed >= 0.05:
            return verdict("moving")
        floor = slot["floor_z"] - slot["position"][2]
        if part_id != self._l_piece_id and (
            _inner_ledge_load_fraction(item, slot, slot_id, floor, geometry.rim)
            >= INNER_LEDGE_MIN_LOAD_FRACTION
        ):
            return verdict("inner ledge support")
        overlap, bottom = geometry.projected_overlap(item, slot)
        if overlap < RECESS_MIN_PROJECTED_OVERLAP - 1e-12:
            return verdict("insufficient projected overlap")
        if bottom < floor - geometry.contact_skin - 1e-6:
            return verdict("through floor")
        if part_id == self._l_piece_id:
            slot_up = np.asarray(slot["rotation"])[:, 2]
            tray_up_in_part = np.asarray(item["rotation"]).T @ slot_up
            if tray_up_in_part[2] < cos(L_SEATING_MAX_TILT_RAD):
                return verdict("L-piece tilted")
            relative_height = (np.asarray(item["position"]) - slot["position"]) @ slot_up
            top = (geometry.support @ tray_up_in_part).max() + relative_height
            # The existing silhouette check covers both arms in XY. All mesh
            # vertices must also fit below the lip, with a small contact tolerance.
            if top > geometry.rim + L_SEATING_RIM_TOLERANCE_M:
                return verdict("L-piece above rim")
        return verdict("seated" if bottom < geometry.rim else "above recess")

    def video_labels(self, state):
        return (
            f"W-U03 | wrench + screwdriver + unequal-arm L | t={state['sim_time_s']:.2f}s",
            f"Released on slot floor, clear of outer rim | seated {sum(self.current.values())}/3 | dwell 0.5s",
            " | ".join(
                f"{self.items[i]}: {getattr(self, '_seating_status', {}).get(f'part{i}', 'pending')}"
                for i in range(3)
            ),
        )


# Read the receiving opening and workpiece surface from their actual USD meshes.


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _mesh(prim, transform):
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    points = np.asarray([list(transform.Transform(p)) for p in mesh.GetPointsAttr().Get()])
    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
    triangles, at = [], 0
    for count in mesh.GetFaceVertexCountsAttr().Get():
        face = indices[at : at + count]
        triangles.extend((face[0], face[k], face[k + 1]) for k in range(1, count - 1))
        at += count
    return points, np.asarray(triangles, dtype=int)


def _opening(points, triangles):
    top = float(points[:, 2].max())
    cap = triangles[np.all(np.abs(points[triangles, 2] - top) < 1e-7, axis=1)]
    counts = Counter()
    for face in cap:
        for i, j in zip(face, np.roll(face, -1)):
            a, b = tuple(np.round(points[i, :2], 8)), tuple(np.round(points[j, :2], 8))
            counts[tuple(sorted((a, b)))] += 1
    adjacent = {}
    for (a, b), count in counts.items():
        if count == 1 and a != b:
            adjacent.setdefault(a, []).append(b)
            adjacent.setdefault(b, []).append(a)
    if not adjacent or any(len(v) != 2 for v in adjacent.values()):
        raise ValueError("Recess top must have closed mesh boundary loops")
    remaining, loops = set(adjacent), []
    while remaining:
        start = min(remaining)
        loop, previous, current = [], None, start
        while current in remaining:
            loop.append(current)
            remaining.remove(current)
            following = next(p for p in adjacent[current] if p != previous)
            previous, current = current, following
        polygon = np.asarray(loop)
        area = abs(_cross(polygon, np.roll(polygon, -1, axis=0)).sum()) / 2
        loops.append((area, polygon))
    if len(loops) != 2:
        raise ValueError("Expected one real opening in the matched insert")
    return min(loops, key=lambda pair: pair[0])[1], top


@lru_cache(maxsize=12)
def recess_geometry(workpiece_usd, receiver_usd):
    from pxr import Usd, UsdGeom, UsdPhysics

    def meshes(stage):
        cache = UsdGeom.XformCache()
        inverse = cache.GetLocalToWorldTransform(stage.GetDefaultPrim()).GetInverse()
        for prim in stage.Traverse():
            if (
                prim.IsA(UsdGeom.Mesh)
                and UsdGeom.Imageable(prim).ComputeVisibility() != "invisible"
            ):
                yield prim, cache.GetLocalToWorldTransform(prim) * inverse

    def contact_skin(stage):
        values = [
            p.GetAttribute("physxCollision:contactOffset").Get()
            for p in stage.Traverse()
            if p.GetAttribute("physxCollision:contactOffset").HasAuthoredValueOpinion()
        ]
        return max(values, default=0.02)

    workpiece = Usd.Stage.Open(workpiece_usd)
    receiver = Usd.Stage.Open(receiver_usd)
    rim_colliders = []
    moving = receiver.GetDefaultPrim().GetChild("moving")
    if moving:
        body_floor = moving.GetChild("body_floor")
        lining = body_floor.GetChild("Lining") if body_floor else None
        if lining:
            # Tool trays nest their original shell under body_floor. Its walls
            # rise above the lining, while any original floor is below it.
            bounds = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(), [UsdGeom.Tokens.default_], False, True
            )
            lining_top = (
                bounds.ComputeRelativeBound(lining, moving).ComputeAlignedRange().GetMax()[2]
            )
            for prim in Usd.PrimRange(body_floor):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                    continue
                top = bounds.ComputeRelativeBound(prim, moving).ComputeAlignedRange().GetMax()[2]
                if top > lining_top:
                    rim_colliders.append(str(prim.GetPath().MakeRelativePath(moving.GetPath())))
        else:
            # The L-piece tray exposes its outer basket walls separately from
            # the bottom tiles and the shaped insert.
            for prim in Usd.PrimRange(moving):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                path = str(prim.GetPath().MakeRelativePath(moving.GetPath()))
                if (
                    path.startswith("basket_")
                    and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                ):
                    rim_colliders.append(path)

    vertices, faces = [], []
    offset = 0
    for prim, transform in meshes(workpiece):
        points, triangles = _mesh(prim, transform)
        vertices.append(points)
        faces.append(triangles + offset)
        offset += len(points)
    points, triangles = np.concatenate(vertices), np.concatenate(faces)
    for prim, transform in meshes(receiver):
        if prim.GetName() in ("MatchedInsert", "insert_visual"):
            opening, rim = _opening(*_mesh(prim, transform))
            return RecessGeometry(
                points,
                triangles,
                opening,
                rim,
                contact_skin(workpiece) + contact_skin(receiver),
                rim_colliders=rim_colliders,
            )
    raise ValueError(f"No visible matched insert in {receiver_usd}")


class RecessGeometry:
    def __init__(self, points, triangles, opening, rim, contact_skin=0, *, rim_colliders=()):
        self.points, self.opening, self.rim = points, opening, rim
        self.contact_skin = contact_skin
        self.rim_colliders = frozenset(rim_colliders)
        faces = points[triangles]
        self.normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        directed_edges = np.stack((triangles, np.roll(triangles, -1, axis=1)), axis=-1).reshape(
            -1, 2
        )
        edges = np.sort(directed_edges, axis=1)
        # Join coincident USD vertices before finding the projected silhouette.
        _, vertex_ids, indices = np.unique(
            np.round(points, 9), axis=0, return_index=True, return_inverse=True
        )
        keys = indices[edges]
        keys.sort(axis=1)
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        self.edges, self.edge_faces = edges[order], np.repeat(np.arange(len(triangles)), 3)[order]
        sorted_keys = keys[order]
        self.starts = np.r_[0, np.flatnonzero(np.any(np.diff(sorted_keys, axis=0), axis=1)) + 1]
        self.counts = np.diff(np.r_[self.starts, len(edges)])
        forward = indices[directed_edges[:, 0]] < indices[directed_edges[:, 1]]
        self._edge_directions = np.where(forward[order], 1, -1).astype(np.int8)
        self._area_edges = vertex_ids[sorted_keys[self.starts]]
        self._opening_edges = np.stack((opening, np.roll(opening, -1, axis=0)), axis=1)
        self._overlap_cache = None
        self._projection_cache = {}
        from scipy.spatial import ConvexHull, QhullError

        try:
            self.support = points[ConvexHull(points).vertices]
        except QhullError:
            self.support = points
        self.radius = float(np.linalg.norm(points, axis=1).max())

    @staticmethod
    def _scan_crossings(edges, winding, pitch):
        """Return signed intersections with the horizontal scanline at each cell center."""
        a, b = edges.transpose(1, 0, 2)
        dy = b[:, 1] - a[:, 1]
        first, stop = np.ceil(
            np.stack((np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1]))) / pitch - 0.5
        ).astype(int)
        counts = stop - first
        selected = np.repeat(np.arange(len(edges)), counts)
        offsets = np.cumsum(counts) - counts
        rows = first[selected] + np.arange(len(selected)) - offsets[selected]
        weights = np.where(dy < 0, winding, -winding)
        x = a[selected, 0] + (((rows + 0.5) * pitch - a[selected, 1]) / dy[selected]) * (
            b[selected, 0] - a[selected, 0]
        )
        return rows, x, weights[selected]

    @lru_cache(maxsize=24)
    def _opening_crossings(self, pitch):
        return self._scan_crossings(
            self._opening_edges, np.ones(len(self.opening), dtype=int), pitch
        )

    def _scan_overlap(self, edges, winding, pitch):
        rows, x, weights = self._scan_crossings(edges, winding, pitch)
        slot_rows, slot_x, slot_weights = self._opening_crossings(pitch)
        rows, x = np.r_[rows, slot_rows], np.r_[x, slot_x]
        order = np.lexsort((x, rows))
        part = np.cumsum(np.r_[weights, np.zeros_like(slot_weights)][order])[:-1]
        slot = np.cumsum(np.r_[np.zeros_like(weights), slot_weights][order])[:-1]
        widths = np.diff(x[order])
        covered = (part > 0) & (np.diff(rows[order]) == 0)
        total = widths[covered].sum()
        return float(widths[covered & (slot != 0)].sum() / total) if total > 0 else 0.0

    def projected_overlap(self, item, receiver):
        """Return the fraction of the tool silhouette inside the slot, and its lowest Z."""
        slot_rotation = np.asarray(receiver["rotation"])
        rotation = np.asarray(item["rotation"]).T @ slot_rotation
        position = (np.asarray(item["position"]) - receiver["position"]) @ slot_rotation
        bottom = float((self.support @ rotation[:, 2]).min() + position[2])
        pose = (*rotation[:, :2].ravel(), *position[:2])
        if self._overlap_cache is not None and self._overlap_cache[0] == pose:
            return self._overlap_cache[1], bottom
        # Reuse the containment check's certified clearance for fully seated tools.
        if self.project(item, receiver)[0]:
            self._overlap_cache = pose, 1.0
            return 1.0, bottom

        # Each projected triangle contributes positive winding to its interior.
        # Welded interior edges cancel, and any positive winding counts once,
        # including where visible surfaces overlap in the projection.
        faces = np.sign(np.einsum("ij,j->i", self.normals, rotation[:, 2])).astype(np.int8)
        winding = np.add.reduceat(
            faces[self.edge_faces] * self._edge_directions, self.starts, dtype=np.int32
        )
        active = winding != 0
        edges = self.points[self._area_edges[active]] @ rotation[:, :2] + position[:2]
        overlap = self._scan_overlap(edges, winding[active], 0.0001)
        if abs(overlap - RECESS_MIN_PROJECTED_OVERLAP) <= 0.002:
            overlap = self._scan_overlap(edges, winding[active], 0.000025)
        self._overlap_cache = pose, overlap
        return overlap, bottom

    def _opening_edge_distances(self, points):
        a = self.opening
        d = np.roll(a, -1, axis=0) - a
        delta = points[:, None, :] - a[None, :, :]
        u = np.clip((delta * d).sum(2) / (d * d).sum(1), 0, 1)
        return np.linalg.norm(delta - u[:, :, None] * d, axis=2)

    def _distance_to_opening(self, points):
        return self._opening_edge_distances(points).min(axis=1)

    def _signed_opening_distance(self, points):
        distance = self._distance_to_opening(points)
        return np.where(inside(points, self.opening), -distance, distance)

    def _fits_with_outline_tolerance(self, boundary, edge_indices, tolerance_m):
        distances = self._signed_opening_distance(boundary)
        if distances.max() > tolerance_m:
            return False, float(distances.max() - tolerance_m)
        a, b = boundary[edge_indices[:, 0]], boundary[edge_indices[:, 1]]
        da, db = distances[edge_indices[:, 0]], distances[edge_indices[:, 1]]
        margin = float("inf")
        while True:
            length = np.linalg.norm(b - a, axis=1)
            # Signed distance is 1-Lipschitz. The two endpoint bounds
            # certify whole edges, including edges crossing a concave corner.
            upper = (da + db + length) * 0.5
            uncertain = upper > tolerance_m
            if uncertain.any():
                # Distance to any one wall segment is convex along the tool edge.
                # This also certifies long edges parallel to a wall at the limit.
                wall_bound = np.maximum(
                    self._opening_edge_distances(a[uncertain]),
                    self._opening_edge_distances(b[uncertain]),
                ).min(axis=1)
                upper[uncertain] = np.minimum(upper[uncertain], wall_bound)
                uncertain = upper > tolerance_m
            margin = min(
                margin, float(np.min(tolerance_m - upper, where=~uncertain, initial=np.inf))
            )
            if not uncertain.any():
                return True, margin
            a, b, da, db = a[uncertain], b[uncertain], da[uncertain], db[uncertain]
            middle = (a + b) * 0.5
            dm = self._signed_opening_distance(middle)
            if dm.max() > tolerance_m:
                return False, float(dm.max() - tolerance_m)
            # Reject unresolved tangencies at nanometre precision.
            if length[uncertain].min() <= 1e-9:
                return False, 0.0
            a, b = np.concatenate((a, middle)), np.concatenate((middle, b))
            da, db = np.r_[da, dm], np.r_[dm, db]

    def project(self, item, receiver, *, outline_tolerance_m=0.0):
        rotation = np.asarray(item["rotation"]).T @ np.asarray(receiver["rotation"])
        position = (np.asarray(item["position"]) - receiver["position"]) @ np.asarray(
            receiver["rotation"]
        )
        key = (outline_tolerance_m, *rotation.ravel(), *position)
        # The overlap fast path and overhang check use different tolerances.
        tolerance_bucket = outline_tolerance_m > 0
        cached = self._projection_cache.get(tolerance_bucket)
        bottom = float((self.support @ rotation[:, 2]).min() + position[2])
        if cached is not None and cached[0][0] == outline_tolerance_m:
            old_key, old_result, old_rotation, old_position, old_margin = cached
            if key == old_key:
                return old_result
            displacement = np.linalg.norm(position[:2] - old_position[:2])
            displacement += self.radius * np.linalg.norm(rotation[:, :2] - old_rotation[:, :2])
            # Every mesh point moves by at most this bound; no boundary can be crossed.
            if displacement < old_margin:
                return old_result[0], bottom
        points = self.points @ rotation + position
        signs = (self.normals @ rotation[:, 2])[self.edge_faces]
        low, high = np.minimum.reduceat(signs, self.starts), np.maximum.reduceat(signs, self.starts)
        silhouette = ((low <= 0) & (high > 0)) | ((low < 0) & (high >= 0)) | (self.counts == 1)
        edges = self.edges[self.starts[silhouette]]
        xy = points[:, :2]
        # One micrometre only resolves floating-point boundary equality.
        vertex_ids = np.unique(edges)
        boundary = xy[vertex_ids]
        contained = inside(boundary, self.opening, 1e-6)
        fits = bool(len(edges) and contained.all())
        margin = 0.0
        if len(edges) and not contained.all():
            # An outside mesh vertex remains an outside witness within this distance.
            margin = max(0.0, float(self._distance_to_opening(boundary[~contained]).max()) - 1e-6)
        if fits:
            a, b = xy[edges[:, 0]], xy[edges[:, 1]]
            separation = float("inf")
            for c, d in zip(self.opening, np.roll(self.opening, -1, axis=0)):
                cd = d - c
                for endpoint in (a, b):
                    u = np.clip(((endpoint - c) * cd).sum(1) / (cd @ cd), 0, 1)
                    separation = min(
                        separation,
                        float(np.linalg.norm(endpoint - c - u[:, None] * cd, axis=1).min()),
                    )
                ab = b - a
                u = np.clip(((c - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-30), 0, 1)
                separation = min(
                    separation, float(np.linalg.norm(c - a - u[:, None] * ab, axis=1).min())
                )
                candidates = np.all(np.minimum(a, b) < np.maximum(c, d), axis=1) & np.all(
                    np.maximum(a, b) > np.minimum(c, d), axis=1
                )
                aa, bb = a[candidates], b[candidates]
                ab, cd = bb - aa, d - c
                crossed = (_cross(ab, c - aa) * _cross(ab, d - aa) < -1e-18) & (
                    _cross(cd, aa - c) * _cross(cd, bb - c) < -1e-18
                )
                if crossed.any():
                    fits = False
                    break
            if fits:
                margin = max(0.0, separation - 1e-6)
        if not fits and len(edges) and outline_tolerance_m > 0.0:
            fits, margin = self._fits_with_outline_tolerance(
                boundary, np.searchsorted(vertex_ids, edges), outline_tolerance_m
            )
        answer = fits, bottom
        self._projection_cache[tolerance_bucket] = key, answer, rotation, position, margin
        return answer


class Task(OccludedMatchingTask):
    task_id = "W-U03"
    instruction = instruction_template("W-U03")
    object_loss_z_m = None
    subtask_weights = {
        "part_0_placed": 30,
        "part_1_placed": 30,
        "part_2_placed": 30,
        "completion": 10,
    }

    def evaluate(self, state, *, placement_checks=None):
        if self.outcome:
            return self.outcome
        result = super().evaluate(state, placement_checks=placement_checks)
        succeeded = result.status == TaskStatus.SUCCESS
        checks = dict.fromkeys(self.subtask_weights, succeeded)
        if result.status == TaskStatus.RUNNING:
            now = state["sim_time_s"]
            for i, j in self.active_goals(state):
                checks[f"part_{i}_placed"] = self._placement_stable(f"part_{i}_slot_{j}", now)
        score, metrics = weighted_score(result.status, self.subtask_weights, checks)
        reported = replace(result, score=score, metrics={**result.metrics, **metrics})
        if result.status != TaskStatus.RUNNING:
            self.outcome = reported
        return reported
