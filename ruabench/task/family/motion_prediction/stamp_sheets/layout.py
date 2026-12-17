"""Single- and dual-stamp scene setup and seeded document and clutter layouts."""

import json
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from math import pi
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.geom import quat_from_yaw, quat_mul
from ruabench.core.layout import Region2D
from ruabench.env.scene.assets import asset_root
from ruabench.env.scene.objects import rotation_matrix
from ruabench.env.scene.scene_types import EntitySpec, configured_entities
from ruabench.task.base import TaskResult
from ruabench.task.registry import public_task_id
from ruabench.task.shared.assembly import AssemblyTask

from .print_mark import (
    DOCUMENTS,
    EDGE_M,
    PICKUP_REGION_M,
    TARGET_EXTENT_M,
    TARGET_SIZE_M,
    ink_pattern,
)


@dataclass
class PaperState:
    target: dict
    document: dict
    prestamped: bool
    imprint: bool = False
    pending_failure: dict | None = None
    maximum_imprint_slip_m: float = 0.0
    ink: dict | None = None
    ink_sent: bool = False
    mark_count: int = 0
    press_armed: bool = True
    stamp_evidence: dict = field(default_factory=dict)
    since: dict = field(default_factory=dict)
    completed: dict = field(default_factory=dict)
    current: dict = field(default_factory=dict)
    outcome: TaskResult | None = None
    active_stamp_id: str | None = None


def resolve_w_u08_asset(raw_path: str | Path) -> Path:
    """Resolve W-U08 asset declarations against the configured asset root."""
    path = Path(raw_path)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "assets":
        path = Path(*path.parts[1:])
    return asset_root() / path


def sample_document(rng, pickup_region=PICKUP_REGION_M, target_extent=TARGET_EXTENT_M):
    xy = [rng.uniform(-e, e) for e in target_extent]
    return dict(
        pickup=[*Region2D(*pickup_region).sample_xy(rng), 0.811],
        target=dict(
            xy_m=xy, yaw_rad=0.0, size_xy_m=list(TARGET_SIZE_M), containment="print_rectangle"
        ),
        document=dict(
            kind=rng.choice(DOCUMENTS),
            content_side="left" if xy[0] >= 0 else "right",
            target_extent_xy_m=list(target_extent),
            paper_edge_margin_m=EDGE_M,
        ),
    )


def distractor_pose(geometry, rng):
    axes = np.asarray(geometry["obb_half_axes_local_m"])
    orientations = (
        quat_mul(quat_from_yaw(yaw), geometry["broad_face_down_wxyz"]) for yaw in (0, pi / 2)
    )
    orientation = min(
        orientations,
        key=lambda q: np.abs(axes @ np.array(rotation_matrix(q)).T).sum(0)[0],
    )
    orientation = quat_mul(quat_from_yaw(rng.uniform(-pi / 24, pi / 24)), orientation)
    rotation = np.array(rotation_matrix(orientation))
    extent = np.abs(axes @ rotation.T).sum(0)
    offset = rotation @ np.array(geometry["grasp_center_local_m"])
    return orientation, extent, offset


def stamp_bundle(code):
    return asset_root() / "objects/items/embodiedgen_stamp" / code.lower()


@lru_cache(maxsize=5)
def stamp_metadata(code):
    return json.loads((stamp_bundle(code) / "metadata.json").read_text())


def sample_episode(task, seed):
    task.begin_episode(seed)
    declared = configured_entities(task.task_id, task.config.entities)
    paper = next(e for e in declared if e.entity_id == "carrier0")
    papers = tuple(
        replace(
            paper,
            entity_id=f"carrier{i}",
            prim_path=f"/World/Assembly/carrier{i}",
            position=(
                0.13,
                task.config.first_paper_y_m - i * task.config.paper_spacing_m,
                0.845,
            ),
        )
        for i in range(task.config.paper_count)
    )
    task._set_entities(
        (*[e for e in declared if e.entity_id != "carrier0"], *papers),
        [
            dict(
                entity_id=e.entity_id,
                floor_part="body_floor",
                yaw_rad=0,
                moving=True,
                source=False,
            )
            for e in papers
        ],
        [(0, 0)],
        ["stamp"],
        seed,
    )
    task.ink_pattern = ink_pattern(str(task.paper_asset_bundle()))
    pickup = tuple(
        sample_document(task.rng, task.config.pickup_region_xy_m, task.config.target_xy_extent_m)[
            "pickup"
        ]
    )
    task.definitions = tuple(
        replace(e, position=pickup) if e.entity_id == "part0" else e for e in task.definitions
    )
    prestamped = set(task.rng.sample(range(task.config.paper_count), task.config.prestamped_count))
    task.papers = {}
    for i in range(task.config.paper_count):
        sample = sample_document(
            task.rng, task.config.pickup_region_xy_m, task.config.target_xy_extent_m
        )
        task.papers[f"carrier{i}"] = PaperState(
            target=sample["target"],
            document=sample["document"],
            prestamped=i in prestamped,
            mark_count=int(i in prestamped),
        )
    task._static_paper_state = None
    task.preset_ink_sent = set()
    task.sampled.update(
        stamp_variant=task.config.stamp_variant,
        stamp_initial_position_m=list(pickup),
        paper_size_xy_m=[0.21, 0.148],
        paper_model="rigid paper mounted to moving carrier",
        papers=[
            dict(
                entity_id=e.entity_id,
                position_m=list(e.position),
                prestamped=task.papers[e.entity_id].prestamped,
                target=deepcopy(task.papers[e.entity_id].target),
                document=deepcopy(task.papers[e.entity_id].document),
            )
            for e in task.definitions
            if e.entity_id in task.papers
        ],
    )
    task._sample_clutter(seed)
    bundle = task.paper_asset_bundle()
    task.definitions += (
        EntitySpec(
            "stamp_exit_line",
            "static",
            "template/compound",
            (0.15, float(task.config.departure_y_m), 0.842),
            dict(
                usd_path=str(bundle / "parts/exit_line.usd"),
                half_size=[0.14, 0.003, 0.0001],
            ),
            "/World/Assembly/stamp_exit_line",
        ),
    )


def scene_spec(task):
    spec = AssemblyTask.scene_spec(task)
    expected = {
        "part0": stamp_bundle(task.config.stamp_variant),
        "carrier0": task.paper_asset_bundle(),
    }
    for entity in spec.entities:
        if (
            entity.entity_id in expected
            and (expected[entity.entity_id] / "asset.usd").resolve()
            != Path(entity.parameters.get("usd_path", "")).resolve()
        ):
            raise ValueError(f"{public_task_id('W-U08')} geometry and selected frames disagree")
    entities = []
    for entity in spec.entities:
        if entity.entity_id in task.papers:
            paper = task.papers[entity.entity_id]
            params = deepcopy(entity.parameters)
            params["initial_subtree_poses"] = [
                dict(
                    paths=["moving/target_" + str(i) for i in range(7)],
                    translation_m=[*paper.target["xy_m"], 0],
                    yaw_rad=paper.target["yaw_rad"],
                )
            ]
            for kind in DOCUMENTS:
                params["initial_subtree_poses"].append(
                    dict(
                        paths=["moving/doc_" + kind],
                        translation_m=[
                            -0.065 if paper.document["content_side"] == "left" else 0.065,
                            0,
                            0 if kind == paper.document["kind"] else -1,
                        ],
                        yaw_rad=0.0,
                    )
                )
            entity = replace(entity, parameters=params)
        elif entity.entity_id == "part0":
            entity = replace(
                entity,
                parameters={
                    **entity.parameters,
                    "support_contacts": list(task.papers),
                    "simplify_convex_collider": True,
                    "preserve_collider_names": list(task.stamp_info["print_colliders"]),
                },
            )
        entities.append(entity)
    return replace(spec, entities=tuple(entities))


def sample_clutter(task, seed):
    rng = task.rng
    task.clutter = []
    pool = list(task.config.get("clutter_assets", ()))
    if not pool:
        return
    categories = sorted({item.category for item in pool})
    selected_categories = rng.sample(categories, rng.randint(3, 4))
    candidates = [item for item in pool if item.category in selected_categories]
    chosen = [
        rng.choice([item for item in candidates if item.category == category])
        for category in selected_categories
    ]
    remaining = [item for item in candidates if item not in chosen]
    chosen += rng.sample(
        remaining, min(len(remaining), rng.randint(*task.config.clutter_count) - len(chosen))
    )
    occupied = []
    stamp = next(e for e in task.definitions if e.entity_id == "part0")
    grasp_clearance = np.array([0.035, 0.055])
    occupied.append((np.array(stamp.position[:2]), grasp_clearance))
    near_count = rng.randint(1, 2)
    task.sampled["stamp_pickup_region_xy_m"] = list(task.config.pickup_region_xy_m)
    task.sampled["stamp_grasp_clearance_xy_m"] = grasp_clearance.tolist()
    entities = []
    for i, item in enumerate(chosen):
        path = resolve_w_u08_asset(item.asset)
        geometry = json.loads(path.with_name("metadata.json").read_text())["geometry"]
        orientation, extent, offset = distractor_pose(geometry, rng)
        for _ in range(2000):
            y_bounds = (-0.82 + extent[1], 0.82 - extent[1])
            if i < near_count:
                y_bounds = (
                    max(y_bounds[0], stamp.position[1] - 0.22),
                    min(y_bounds[1], stamp.position[1] + 0.22),
                )
            xy = np.array(
                [rng.uniform(-0.39 + extent[0], -0.105 - extent[0]), rng.uniform(*y_bounds)]
            )
            if i < near_count and np.linalg.norm(xy - stamp.position[:2]) > 0.23:
                continue
            if all(
                np.any(np.abs(xy - center) > extent[:2] + half + 0.012) for center, half in occupied
            ):
                break
        else:
            raise ValueError("No clear tabletop position for stamp-task clutter")
        position = np.array([*xy, 0.802 + extent[2]]) - offset
        data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        params = data["parameters"]
        rigid_props = dict(params.get("rigid_properties", {}))
        rigid_props.setdefault("enable_ccd", False)
        params.update(
            usd_path=str((path.parent / params["usd_path"]).resolve()),
            initial_orientation_wxyz=orientation,
            passive_contacts=True,
            collider_contacts=False,
            simplify_convex_collider=True,
            allow_sleep=True,
            solver_position_iteration_count=2,
            solver_velocity_iteration_count=1,
            rigid_properties=rigid_props,
        )
        name = f"clutter{i}"
        entities.append(
            EntitySpec(
                name,
                "movable",
                data["asset_id"],
                tuple(map(float, position)),
                params,
                "/World/Assembly/" + name,
            )
        )
        task.clutter.append(
            dict(
                entity_id=name,
                kind=item.kind,
                category=item.category,
                asset=item.asset,
                center_xy_m=xy.tolist(),
                half_extent_m=extent.tolist(),
                position_m=position.tolist(),
                orientation_wxyz=list(orientation),
            )
        )
        occupied.append((xy, extent[:2]))
    task.definitions += tuple(entities)
    task.sampled["clutter"] = deepcopy(task.clutter)


def dual_sample_episode(task, seed):
    task.begin_episode(seed)
    declared = configured_entities(task.task_id, task.config.entities)
    paper = next(e for e in declared if e.entity_id == "carrier0")
    pickup = tuple(
        sample_document(task.rng, task.config.pickup_region_xy_m, task.config.target_xy_extent_m)[
            "pickup"
        ]
    )
    prestamped = set(task.rng.sample(range(task.config.paper_count), task.config.prestamped_count))
    papers = tuple(
        replace(
            paper,
            entity_id=f"carrier{i}",
            prim_path=f"/World/Assembly/carrier{i}",
            position=(
                0.13,
                task.config.first_paper_y_m - i * task.config.paper_spacing_m,
                0.845,
            ),
        )
        for i in range(task.config.paper_count)
    )
    task._set_entities(
        (*[e for e in declared if e.entity_id != "carrier0"], *papers),
        [
            dict(
                entity_id=e.entity_id,
                floor_part="body_floor",
                yaw_rad=0,
                moving=True,
                source=False,
            )
            for e in papers
        ],
        [(0, 0)],
        ["stamp"],
        seed,
    )
    task.ink_pattern = ink_pattern(str(task.paper_asset_bundle()))
    task.definitions = tuple(
        replace(e, position=pickup) if e.entity_id == "part0" and not task.dual_stamps else e
        for e in task.definitions
    )
    task.papers = {}
    for i in range(task.config.paper_count):
        sample = sample_document(
            task.rng, task.config.pickup_region_xy_m, task.config.target_xy_extent_m
        )
        task.papers[f"carrier{i}"] = PaperState(
            target=sample["target"],
            document=sample["document"],
            prestamped=i in prestamped,
            mark_count=int(i in prestamped),
        )
    task._static_paper_state = None
    task.preset_ink_sent = set()
    task.stamp_assignments = (
        dict(
            zip(
                (name for name, paper in task.papers.items() if not paper.prestamped),
                task.stamp_ids,
                strict=True,
            )
        )
        if task.dual_stamps
        else {}
    )
    task.sampled.update(
        stamp_variant=task.config.stamp_variant,
        stamp_initial_position_m=list(
            next(e.position for e in task.definitions if e.entity_id == "part0")
        ),
        paper_size_xy_m=[0.21, 0.148],
        paper_model="rigid paper mounted to moving carrier",
        papers=[
            dict(
                entity_id=e.entity_id,
                position_m=list(e.position),
                prestamped=task.papers[e.entity_id].prestamped,
                target=deepcopy(task.papers[e.entity_id].target),
                document=deepcopy(task.papers[e.entity_id].document),
            )
            for e in task.definitions
            if e.entity_id in task.papers
        ],
    )
    if task.dual_stamps:
        task.sampled["stamp_assignments"] = dict(task.stamp_assignments)
        task.sampled["stamp_initial_positions_m"] = {
            e.entity_id: list(e.position) for e in task.definitions if e.entity_id in task.stamp_ids
        }
    task._sample_clutter(seed)
    bundle = task.paper_asset_bundle()
    task.definitions += (
        EntitySpec(
            "stamp_exit_line",
            "static",
            "template/compound",
            (0.15, float(task.config.departure_y_m), 0.842),
            dict(
                usd_path=str(bundle / "parts/exit_line.usd"),
                half_size=[0.14, 0.003, 0.0001],
            ),
            "/World/Assembly/stamp_exit_line",
        ),
    )


def dual_scene_spec(task):
    spec = AssemblyTask.scene_spec(task)
    expected = {
        **{name: stamp_bundle(task.config.stamp_variant) for name in task.stamp_ids},
        "carrier0": task.paper_asset_bundle(),
    }
    for entity in spec.entities:
        if (
            entity.entity_id in expected
            and (expected[entity.entity_id] / "asset.usd").resolve()
            != Path(entity.parameters.get("usd_path", "")).resolve()
        ):
            raise ValueError(f"{public_task_id('W-U08')} geometry and selected frames disagree")
    entities = []
    for entity in spec.entities:
        if entity.entity_id in task.papers:
            paper = task.papers[entity.entity_id]
            params = deepcopy(entity.parameters)
            params["initial_subtree_poses"] = [
                dict(
                    paths=["moving/target_" + str(i) for i in range(7)],
                    translation_m=[*paper.target["xy_m"], 0],
                    yaw_rad=paper.target["yaw_rad"],
                )
            ]
            for kind in DOCUMENTS:
                params["initial_subtree_poses"].append(
                    dict(
                        paths=["moving/doc_" + kind],
                        translation_m=[
                            -0.065 if paper.document["content_side"] == "left" else 0.065,
                            0,
                            0 if kind == paper.document["kind"] else -1,
                        ],
                        yaw_rad=0.0,
                    )
                )
            if task.dual_stamps:
                base_excl = list(params.get("excluded_entity_collisions", ()))
                other_carriers = [p for p in task.papers if p != entity.entity_id]
                params["excluded_entity_collisions"] = list(
                    dict.fromkeys([*base_excl, *other_carriers])
                )
            entity = replace(entity, parameters=params)
        elif entity.entity_id in task.stamp_ids:
            entity = replace(
                entity,
                parameters={**entity.parameters, "support_contacts": list(task.papers)},
            )
        entities.append(entity)
    return replace(spec, entities=tuple(entities))


def dual_sample_clutter(task, seed):
    rng = task.rng
    task.clutter = []
    pool = list(task.config.get("clutter_assets", ()))
    if not pool:
        return
    categories = sorted({item.category for item in pool})
    selected_categories = rng.sample(categories, rng.randint(3, 4))
    candidates = [item for item in pool if item.category in selected_categories]
    chosen = [
        rng.choice([item for item in candidates if item.category == category])
        for category in selected_categories
    ]
    remaining = [item for item in candidates if item not in chosen]
    chosen += rng.sample(
        remaining, min(len(remaining), rng.randint(*task.config.clutter_count) - len(chosen))
    )
    occupied = []
    stamp = next(e for e in task.definitions if e.entity_id == "part0")
    grasp_clearance = np.array([0.035, 0.055])
    occupied.extend(
        (np.array(e.position[:2]), grasp_clearance)
        for e in task.definitions
        if e.entity_id in task.stamp_ids
    )
    if task.dual_stamps:
        # Reserve twin tabletop ARX5 pedestals/bases so clutter never clips either base.
        base_half = np.array([0.145, 0.145])
        occupied.extend(
            [
                (np.array([-0.30, -0.24]), base_half),
                (np.array([-0.30, 0.24]), base_half),
            ]
        )
    near_count = rng.randint(1, 2)
    near_y_span = 0.40 if task.dual_stamps else 0.22
    near_radius = 0.42 if task.dual_stamps else 0.23
    task.sampled["stamp_pickup_region_xy_m"] = list(task.config.pickup_region_xy_m)
    task.sampled["stamp_grasp_clearance_xy_m"] = grasp_clearance.tolist()
    entities = []
    for i, item in enumerate(chosen):
        path = resolve_w_u08_asset(item.asset)
        geometry = json.loads(path.with_name("metadata.json").read_text())["geometry"]
        orientation, extent, offset = distractor_pose(geometry, rng)
        for attempt in range(2000):
            near = i < near_count and (not task.dual_stamps or attempt < 1500)
            y_bounds = (-0.82 + extent[1], 0.82 - extent[1])
            if near:
                y_bounds = (
                    max(y_bounds[0], stamp.position[1] - near_y_span),
                    min(y_bounds[1], stamp.position[1] + near_y_span),
                )
            xy = np.array(
                [rng.uniform(-0.39 + extent[0], -0.105 - extent[0]), rng.uniform(*y_bounds)]
            )
            if near and np.linalg.norm(xy - stamp.position[:2]) > near_radius:
                continue
            if all(
                np.any(np.abs(xy - center) > extent[:2] + half + 0.012) for center, half in occupied
            ):
                break
        else:
            raise ValueError("No clear tabletop position for stamp-task clutter")
        position = np.array([*xy, 0.802 + extent[2]]) - offset
        data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        params = data["parameters"]
        if task.dual_stamps:
            params.update(
                usd_path=str((path.parent / params["usd_path"]).resolve()),
                initial_orientation_wxyz=orientation,
                allow_sleep=True,
                passive_contacts=True,
                robot_contact=False,
                collider_contacts=False,
                simplify_convex_collider=True,
                solver_position_iteration_count=1,
                solver_velocity_iteration_count=1,
                rigid_properties={"enable_ccd": False},
            )
        else:
            rigid_props = dict(params.get("rigid_properties", {}))
            rigid_props.setdefault("enable_ccd", False)
            params.update(
                usd_path=str((path.parent / params["usd_path"]).resolve()),
                initial_orientation_wxyz=orientation,
                passive_contacts=True,
                collider_contacts=False,
                simplify_convex_collider=True,
                allow_sleep=True,
                solver_position_iteration_count=2,
                solver_velocity_iteration_count=1,
                rigid_properties=rigid_props,
            )
        name = f"clutter{i}"
        entities.append(
            EntitySpec(
                name,
                "movable",
                data["asset_id"],
                tuple(map(float, position)),
                params,
                "/World/Assembly/" + name,
            )
        )
        task.clutter.append(
            dict(
                entity_id=name,
                kind=item.kind,
                category=item.category,
                asset=item.asset,
                center_xy_m=xy.tolist(),
                half_extent_m=extent.tolist(),
                position_m=position.tolist(),
                orientation_wxyz=list(orientation),
            )
        )
        occupied.append((xy, extent[:2]))
    task.definitions += tuple(entities)
    task.sampled["clutter"] = deepcopy(task.clutter)
