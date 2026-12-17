import json
from copy import deepcopy
from dataclasses import replace
from itertools import permutations
from math import atan2, cos, pi, sin, sqrt

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.geom import quat_mul
from ruabench.core.language import instruction_template
from ruabench.env.scene.assets import asset_root
from ruabench.env.scene.objects import rotation_matrix
from ruabench.env.scene.scene_types import EntitySpec, VisualCommand, configured_entities
from ruabench.task.base import TaskStatus
from ruabench.task.registry import public_task_id as public_task_id
from ruabench.task.shared.assembly import AssemblyTask as AssemblyTask
from ruabench.task.shared.assembly import touching as touching
from ruabench.task.shared.domain.recess_geometry import (
    RECESS_MIN_PROJECTED_OVERLAP as RECESS_MIN_PROJECTED_OVERLAP,
)
from ruabench.task.shared.domain.recess_geometry import RecessGeometry as RecessGeometry
from ruabench.task.shared.domain.recess_geometry import inside as inside
from ruabench.task.shared.domain.recess_geometry import recess_geometry as recess_geometry
from ruabench.task.shared.domain.recess_geometry import recess_mesh as _mesh
from ruabench.task.shared.domain.recess_geometry import recess_opening as _opening
from ruabench.task.shared.domain.recess_geometry import rotate as rotate
from ruabench.task.shared.quat_math import multiply
from ruabench.task.shared.scoring import weighted_score
from ruabench.task.shared.scoring.score_window import ScoreWindow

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


class PoolToolsTask(AssemblyTask):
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
        self.assets = asset_root().resolve()
        self.pool = json.loads(
            (self.assets / "objects/mechanisms/tool_transfer/pool.json").read_text()
        )
        support_path = self.assets / "objects/mechanisms/tool_transfer/support_profiles.json"
        self._support_profiles = json.loads(support_path.read_text())["tools"]
        safe_poses = json.loads(
            (
                self.assets / "tasks/W-U03/timed_toolbox_trays/pickup_gripper_pose_regions.json"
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

    def _asset_file(self, relative):
        return self.assets / str(relative).removeprefix("assets/")

    def pool_entity(self, name, role, recipe, position, *, kind="usd", **updates):
        path = self._asset_file(recipe)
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
                lowest = float((vertices @ np.asarray(rotation_matrix(tilt))[2]).min())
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
        if contact.startswith(slot_prefix):
            rel = contact[len(slot_prefix) :]
            if rel in rim_colliders or (
                rim_colliders and rel.startswith("SimplifiedColliders/rim_")
            ):
                return True
    return False


class OccludedMatchingTask(PoolToolsTask):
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
                    parameters={
                        **part.parameters,
                        "max_contact_data_count_per_prim": 256,
                        "simplify_convex_parts": "long_axis_3",
                    },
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
                    "solver_position_iteration_count": 6,
                    "solver_velocity_iteration_count": 1,
                    "rigid_properties": {
                        **(part.parameters.get("rigid_properties") or {}),
                        "enable_ccd": False,
                    },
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
                    simplify_concave_collider="recessed_tray",
                    preserve_collider_names=["MatchedInsert", "insert_visual", "Lining"],
                    solver_position_iteration_count=4,
                    solver_velocity_iteration_count=1,
                    rigid_properties={"enable_ccd": False},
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
            collider_contacts=False,
            passive_contacts=True,
            allow_sleep=True,
            simplify_convex_collider=True,
            replace_sdf_approximation="convexHull",
            solver_position_iteration_count=1,
            solver_velocity_iteration_count=1,
            rigid_properties={"enable_ccd": False},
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
        occluder_contacts = ["part0", "part2", *(f"clutter{j}" for j in range(len(selected)))]
        occupied = []
        for entity in [e for e in definitions if e.role == "movable"]:
            angle = entity.parameters.get("initial_orientation_wxyz", [1, 0, 0, 0])
            matrix = np.asarray(rotation_matrix(angle))
            half = np.asarray(entity.parameters["half_size"])
            extent = np.abs(matrix) @ half
            occupied.append((np.array(entity.position[:2]), extent[:2]))
        base_definitions, base_occupied = tuple(definitions), tuple(occupied)
        for _layout_attempt in range(32):
            definitions, occupied = list(base_definitions), list(base_occupied)
            self.clutter = []
            for i, item in enumerate(chosen):
                geometry = json.loads(
                    self._asset_file(item.asset).with_name("metadata.json").read_text()
                )["geometry"]
                yaw = rng.uniform(-pi / 6, pi / 6)
                orientation = quat_mul(
                    (cos(yaw / 2), 0, 0, sin(yaw / 2)), geometry["broad_face_down_wxyz"]
                )
                matrix = np.asarray(rotation_matrix(orientation))
                offset = matrix @ np.asarray(geometry["grasp_center_local_m"])
                axes = np.asarray(geometry["obb_half_axes_local_m"]) @ matrix.T
                extent = np.abs(axes).sum(axis=0)
                support_id = selected[i] if i < len(selected) else "fixture:table_slab"
                occludes_id = selected[i] if i < len(selected) else None
                if occludes_id:
                    parent = next(e for e in definitions if e.entity_id == occludes_id)
                    parent_matrix = np.asarray(
                        rotation_matrix(parent.parameters["initial_orientation_wxyz"])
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
                is_occluder = bool(occludes_id)
                clutter_perf = (
                    {
                        "collider_contacts": False,
                        "passive_contacts": True,
                        "simplify_convex_collider": True,
                        "replace_sdf_approximation": "convexHull",
                        "allow_sleep": True,
                        "solver_position_iteration_count": 1,
                        "solver_velocity_iteration_count": 1,
                        "rigid_properties": {"enable_ccd": False},
                    }
                    if not is_occluder
                    else {
                        "collider_contacts": True,
                        "simplify_convex_collider": True,
                        "solver_position_iteration_count": 4,
                        "solver_velocity_iteration_count": 1,
                        "rigid_properties": {"enable_ccd": False},
                    }
                )
                entity = self.pool_entity(
                    name,
                    "movable",
                    item.asset,
                    tuple(float(v) for v in root),
                    grasp_local_offset_m=geometry["grasp_center_local_m"],
                    robot_contact=True,
                    initial_orientation_wxyz=orientation,
                    support_contacts=[n for n in occluder_contacts if n != name]
                    if is_occluder
                    else [],
                    **clutter_perf,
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

    def _read_receiver_load(self, scene, item, part_id, slot_id, *, local=False):
        if part_id == self._l_piece_id:
            return
        contacts = []
        if (item.get("support_contact_n") or {}).get(slot_id, 0.0) > 0.0:
            contacts = _receiver_contact_points(scene.get(part_id), slot_id)
            # Full snapshots are localized later. Substep poses are already slot-local.
            if local:
                ox, oy, oz = scene.loader.offset
                contacts = [((x - ox, y - oy, z - oz), force) for (x, y, z), force in contacts]
        item["support_contact_points_w"] = {slot_id: contacts}

    def read_physical_state(self, scene, entities, robot_state):
        for i, j in self.goals:
            part_id = f"part{i}"
            self._read_receiver_load(scene, entities[part_id], part_id, f"carrier{j}")

    def begin_score_window(self, length):
        if self.outcome:
            return None
        return ScoreWindow(self, length, self._read_matching_step, self._matching_window)

    def _read_matching_step(self, scene, dt, now):
        names = [name for i, j in self.goals for name in (f"part{i}", f"carrier{j}")]
        state = scene.read_substep_state(names, dt, now, contacts=True)
        for i, j in self.goals:
            part_id, slot_id = f"part{i}", f"carrier{j}"
            item, slot = state["entities"][part_id], state["entities"][slot_id]
            if "link_velocity" not in item:
                item["link_velocity"] = scene.get(part_id).substep_link_velocity(item)
            if "floor_z" not in slot:
                # Slider snapshots use the moving origin for a zero-height floor.
                slot["floor_z"] = slot["position"][2]
            self._read_receiver_load(scene, item, part_id, slot_id, local=True)
        return state

    def _matching_window(self, frames, dt):
        for state in frames:
            if self.outcome:
                break
            now = state["sim_time_s"]
            for i, j in self.goals:
                key = f"part_{i}_slot_{j}"
                if self.placement_good(state, i, j):
                    self.since.setdefault(key, now)
                else:
                    self.current[key] = False
                    self.since.pop(key, None)
            if all(
                key in self.since and now - self.since[key] >= self.config.required_dwell_s - 1e-8
                for key in (f"part_{i}_slot_{j}" for i, j in self.goals)
            ):
                # Keep the first successful physics sample for the next scoring tick.
                self.evaluate(state)

    def step_substep_events(self, scene, dt, sim_time_s):
        """Recheck and start holds between snapshots without awarding progress early."""
        if self.outcome is not None:
            return
        names = [name for i, j in self.goals for name in (f"part{i}", f"carrier{j}")]
        state = scene.read_substep_state(names, dt, sim_time_s, contacts=True)
        for i, j in self.goals:
            part_id, slot_id = f"part{i}", f"carrier{j}"
            item, slot = state["entities"][part_id], state["entities"][slot_id]
            if "link_velocity" not in item:
                item["link_velocity"] = scene.get(part_id).substep_link_velocity(item)
            if "floor_z" not in slot:
                # Slider snapshots use the moving origin for a zero-height floor.
                slot["floor_z"] = slot["position"][2]
            self._read_receiver_load(scene, item, part_id, slot_id, local=True)
            key = f"part_{i}_slot_{j}"
            if self.placement_good(state, i, j):
                self.since.setdefault(key, sim_time_s)
            else:
                self.current[key] = False
                self.since.pop(key, None)
        if all(
            key in self.since
            and sim_time_s - self.since[key] >= self.config.required_dwell_s - 1e-8
            for key in (f"part_{i}_slot_{j}" for i, j in self.goals)
        ):
            # Keep the first successful physics sample for the next scoring tick.
            self.evaluate(state)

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


# Read the receiving opening and workpiece surface from their actual USD meshes.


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
