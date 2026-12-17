"""Shared physical background clutter, independent of task goals and policy steps.

Regions and swept-workspace exclusions are task-owned; recipes belong to the
shared pool. Sampling happens after the task has built its actual episode scene.
"""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from itertools import product
from math import cos, isfinite, pi, sin, tan
from pathlib import Path
from random import Random

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.config import keys, read_document
from ruabench.env.scene.assets import AssetResolver
from ruabench.env.scene.scene_types import EntitySpec
from ruabench.task.shared.clutter import bounds_after, overlap, prepare_clutter, rotation


def reset_background_clutter(task, context):
    """Restore sampled prop poses after legacy task resets that assume identity rotation."""
    record = getattr(task, "sampled", {}).get("background_clutter", {})
    for item in record.get("objects", ()):
        context.set_initial_pose(item["entity_id"], item["position_m"], item["orientation_wxyz"])


def rectangle(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (2, 2) or not np.isfinite(a).all() or np.any(a[1] <= a[0]):
        raise ValueError("background clutter requires finite ordered XY rectangles")
    return a


def prepare_background_clutter(spec, owner, sources=None, *, task_id=None):
    keys(
        spec,
        {"enabled", "profile", "pool", "count", "regions", "reserved_xy_m"},
        {
            "enabled",
            "profile",
            "pool",
            "count",
            "regions",
            "reserved_xy_m",
            "minimum_categories",
            "near_count",
            "main_view",
            "exclude_assets",
        },
        "background clutter",
    )
    pools = [spec["pool"]] if isinstance(spec["pool"], (str, Mapping)) else spec["pool"]
    if (
        not isinstance(pools, Sequence)
        or not pools
        or not all(isinstance(pool, (str, Mapping)) for pool in pools)
    ):
        raise ValueError("background clutter requires one or more pool paths or inline mappings")
    declarations = [
        prepare_clutter(
            {
                "enabled": spec["enabled"],
                "pool": pool,
                "count": spec["count"],
                "profile": "interaction_clutter",
            },
            owner,
            sources,
            allow_color_variants=True,
            task_id=task_id,
        )
        for pool in pools
    ]
    prepared = declarations[0]
    if len(declarations) > 1:
        assets = {}
        for declaration in declarations:
            for item in declaration["assets"]:
                assets.setdefault(item["entity"]["parameters"]["usd_path"], item)
        prepared = {**prepared, "assets": list(assets.values())}
    excluded = spec.get("exclude_assets", [])
    if not isinstance(excluded, list) or not all(isinstance(name, str) for name in excluded):
        raise ValueError("background clutter exclude_assets requires a list of asset names")
    if excluded:
        excluded = set(excluded)
        unknown = excluded - {item["name"] for item in prepared["assets"]}
        if unknown:
            raise ValueError(f"unknown background clutter assets to exclude: {sorted(unknown)}")
        prepared = {
            **prepared,
            "assets": [item for item in prepared["assets"] if item["name"] not in excluded],
        }
    minimum_categories = spec.get("minimum_categories", 0)
    if (
        not isinstance(minimum_categories, (int, np.integer))
        or isinstance(minimum_categories, (bool, np.bool_))
    ) or not 0 <= minimum_categories <= spec["count"][0]:
        raise ValueError("minimum_categories must fit the minimum clutter count")
    near_count = spec.get("near_count")
    if near_count is not None and (
        not isinstance(near_count, list)
        or len(near_count) != 2
        or any(
            (not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_)))
            for n in near_count
        )
        or not 0 < near_count[0] <= near_count[1] < spec["count"][0]
        or {r.get("near", False) for r in spec["regions"]} != {True, False}
    ):
        raise ValueError("near_count requires near and far regions and leaves room for both")
    if not spec["regions"]:
        raise ValueError("background clutter requires placement regions")
    for region in spec["regions"]:
        keys(
            region,
            {"support", "bounds_xy_m", "surface_z_m"},
            {"support", "bounds_xy_m", "surface_z_m", "near"},
            "background clutter region",
        )
        rectangle(region["bounds_xy_m"])
        if not isinstance(region["support"], str) or not isfinite(region["surface_z_m"]):
            raise ValueError("background clutter region requires a support and finite height")
    for reserved_bounds in spec["reserved_xy_m"]:
        rectangle(reserved_bounds)
    view = spec.get("main_view")
    camera = None
    if view is not None:
        fields = {"minimum_depth_span_m", "max_device_distance_m"}
        keys(view, fields, fields | {"max_footprint_m"}, "background clutter main_view")
        if any(
            (
                not isinstance(bound, (int, float, np.integer, np.floating))
                or isinstance(bound, (bool, np.bool_))
            )
            or not isfinite(bound)
            or bound <= 0
            for bound in view.values()
        ):
            raise ValueError("background clutter main_view distances must be positive and finite")
        camera = read_document(
            Path(__file__).parents[2] / "configs" / "cameras" / "standard.yaml", sources
        )
    return {
        **prepared,
        "profile": "background_clutter",
        "regions": deepcopy(spec["regions"]),
        "reserved_xy_m": deepcopy(spec["reserved_xy_m"]),
        **({"minimum_categories": minimum_categories} if minimum_categories else {}),
        **({"near_count": near_count} if near_count is not None else {}),
        **({"main_view": {**view, "camera": camera}} if camera else {}),
    }


def lab_background_clutter(spec, occupied_xy_m):
    """Use physical instrument shapes as the diversity categories."""
    if spec is None or not occupied_xy_m:
        return spec
    spec = OmegaConf.to_container(spec, resolve=True) if OmegaConf.is_config(spec) else spec
    assets = [
        {**item, "category": item["instrument_family"]}
        for item in spec["assets"]
        if item.get("instrument_family")
    ]
    return {
        **spec,
        "assets": assets,
        "reserved_xy_m": [*spec["reserved_xy_m"], *occupied_xy_m],
    }


def entity_bounds(entity):
    """Recipe envelope; swept workspaces additionally need explicit reservations.

    Do not import USD here: configuration resolution also runs before Kit startup.
    Pool props use their measured bounds; task obstacles use recipe part envelopes.
    """
    params = AssetResolver().resolve(entity).parameters
    # Reused fixtures load the existing prim, not the recipe's template parts.
    # Their explicit task-owned half_size describes the actual support surface.
    parts = (
        []
        if params.get("reuse_prim")
        else [p for p in params.get("parts", ()) if "half_size" in p and "position" in p]
    )
    if parts:
        bounds = (
            np.min([np.subtract(p["position"], p["half_size"]) for p in parts], axis=0),
            np.max([np.add(p["position"], p["half_size"]) for p in parts], axis=0),
        )
    else:
        half = np.asarray(params["half_size"], dtype=float)
        if len(half) == 2:
            half = np.r_[half, params.get("support_height_m", 0.3)]
        elif entity.role not in {"conveyor", "static"}:
            half = half.copy()
            half[2] *= 2  # Include both centre-origin and bottom-origin movable recipes.
        bounds = (-half, half)
    lo, hi = bounds_after(bounds, entity.parameters.get("initial_orientation_wxyz", [1, 0, 0, 0]))
    return lo + entity.position, hi + entity.position


def main_view_projection(camera):
    from ruabench.env.camera import CameraUtils

    eye = np.asarray(camera["position_m"])
    orientation = CameraUtils.resolve_orientation(
        eye, camera["target_m"], camera["up_vector"], camera.get("orientation_wxyz")
    )
    frame = rotation(orientation)
    height = tan(camera["vertical_fov_degrees"] * pi / 360)
    size = np.array([height * camera["width"] / camera["height"], height])

    def project(low, high, *, contained=True):
        points = (np.asarray(list(product(*zip(low, high)))) - eye) @ frame
        depth = -points[:, 2]
        if np.any(depth <= 0):
            return None
        screen = points[:, :2] / depth[:, None] / size
        # Leave a little space at the edges and below the props for video captions.
        if contained and (np.any(np.abs(screen) > 0.96) or np.any(screen[:, 1] < -0.85)):
            return None
        return screen.min(0), screen.max(0), float(depth.min()), float(depth.max())

    return project


def sample_background_clutter(
    entities,
    declaration,
    seed,
    task_id,
    *,
    required_items=(),
    center_x_m=None,
    accept=None,
    _attempt=0,
    dual_arm=False,
):
    spec = (
        OmegaConf.to_container(declaration, resolve=True)
        if OmegaConf.is_config(declaration)
        else declaration
    )
    dual_arm = dual_arm or spec.get("dual_arm", False)
    rng = Random(f"{seed}:background_clutter/{task_id}/{_attempt}")
    grouped = spec.get("minimum_categories", 0)
    near_count = spec.get("near_count")
    view = spec.get("main_view")
    project = main_view_projection(view["camera"]) if view else None
    constrained = grouped or near_count or required_items or accept is not None or project
    size_rng = Random(f"{seed}:background_clutter/{task_id}/0") if constrained else rng
    count = size_rng.randint(*spec["count"])

    def retry(reason):
        if _attempt >= (63 if constrained else 7):
            raise ValueError(f"{task_id}: {reason}")
        return sample_background_clutter(
            entities,
            spec,
            seed,
            task_id,
            required_items=required_items,
            center_x_m=center_x_m,
            accept=accept,
            _attempt=_attempt + 1,
            dual_arm=dual_arm,
        )

    by_id = {e.entity_id: e for e in entities}
    regions = spec["regions"]
    for region in regions:
        support = by_id.get(region["support"])
        if support is None or support.role not in {"static", "conveyor"}:
            raise ValueError("background clutter requires a static or conveyor support entity")
        lo, hi = entity_bounds(support)
        rect = rectangle(region["bounds_xy_m"])
        if np.any(rect[0] < lo[:2] - 0.002) or np.any(rect[1] > hi[:2] + 0.002):
            raise ValueError(f"{task_id}: clutter region lies outside {support.entity_id}")
        if abs(region["surface_z_m"] - hi[2]) > 0.006:
            raise ValueError(f"{task_id}: clutter surface does not match {support.entity_id}")
    supports = {r["support"] for r in regions}
    obstacles = [
        entity_bounds(e) for e in entities if e.entity_id not in supports and e.role != "robot"
    ]
    reserved = [rectangle(r) for r in spec["reserved_xy_m"]]
    # Compact props fit a range of task workcells; preserve the shared recipes.
    occluders = (
        [box for a, b in obstacles if (box := project(a, b, contained=False)) is not None]
        if project
        else []
    )
    max_footprint = view.get("max_footprint_m", 0.15) if view else 0.15
    pool = [
        a
        for a in spec["assets"]
        if max(np.subtract(a["bounds_m"][1], a["bounds_m"][0])[:2]) <= max_footprint
        and a["bounds_m"][1][2] - a["bounds_m"][0][2] <= 0.18
    ]
    if len(pool) < count:
        raise ValueError("background clutter pool is smaller than requested count")
    if grouped:
        categories = {}
        for item in pool:
            categories.setdefault(item["category"], []).append(item)
        if len(categories) < grouped:
            raise ValueError("background clutter pool has too few eligible categories")
        selected = [
            rng.choice(categories[category]) for category in rng.sample(list(categories), grouped)
        ]
        selected += rng.sample([item for item in pool if item not in selected], count - grouped)
    else:
        selected = rng.sample(pool, count)
    selected.extend(required_items)

    def area(item):
        lo, hi = bounds_after(item["bounds_m"], item["orientation_wxyz"])
        return float(np.prod((hi - lo)[:2]))

    if near_count:
        near_size = size_rng.randint(*near_count)
        rng.shuffle(selected)
        selected = sorted(selected[:near_size], key=area, reverse=True) + sorted(
            selected[near_size:], key=area, reverse=True
        )
        near_regions = [region for region in regions if region.get("near", False)]
        far_regions = [region for region in regions if not region.get("near", False)]
    else:
        selected.sort(key=area, reverse=True)
    rng = Random(f"{seed}:background_clutter_layout/{task_id}/{_attempt}")
    gap = float(spec["placement"]["minimum_gap_m"])
    extra, records, placed, projected = [], [], [], []
    for index, item in enumerate(selected):
        identity = item.get("entity_id", f"background_clutter_{index}")
        if identity in by_id:
            raise ValueError("background clutter entity identity conflicts with task")
        choices = regions
        if near_count:
            choices = near_regions if index < near_size else far_regions
        for attempt in range(256 if constrained else 2000):
            region = choices[(index + attempt) % len(choices)]
            rect = rectangle(region["bounds_xy_m"])
            yaw = rng.uniform(-pi, pi)
            # Compose yaw with the pool's stable resting orientation.
            w, x, y, z = item["orientation_wxyz"]
            c, s = cos(yaw / 2), sin(yaw / 2)
            q = [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]
            lo, hi = bounds_after(item["bounds_m"], q)
            half = (hi[:2] - lo[:2]) / 2
            lower, upper = rect[0] + half + gap, rect[1] - half - gap
            if np.any(lower > upper):
                continue
            center = np.array([rng.uniform(a, b) for a, b in zip(lower, upper)])
            if center_x_m is not None:
                if not lower[0] <= center_x_m <= upper[0]:
                    continue
                center[0] = center_x_m
            xy = center - (lo[:2] + hi[:2]) / 2
            z_root = region["surface_z_m"] - lo[2] + 0.001
            box = (center, half)
            if any(overlap(box, ((r[0] + r[1]) / 2, (r[1] - r[0]) / 2), gap) for r in reserved):
                continue
            if any(overlap(box, other, gap) for other in placed):
                continue
            bottom, top = z_root + lo[2], z_root + hi[2]
            if any(
                bottom < b[2] + gap
                and top > a[2] - gap
                and overlap(box, ((a[:2] + b[:2]) / 2, (b[:2] - a[:2]) / 2), gap)
                for a, b in obstacles
            ):
                continue
            if project:
                if reserved and not any(
                    np.linalg.norm(center - np.clip(center, a, b)) <= view["max_device_distance_m"]
                    for a, b in reserved
                ):
                    continue
                screen = project((*(center - half), bottom), (*(center + half), top))
                if screen is None:
                    continue
                low, high, _, far = screen
                if any(
                    np.all(low < b + 0.02) and np.all(high > a - 0.02) for a, b, _, _ in projected
                ):
                    continue
                area = np.prod(high - low)
                if any(
                    near < far
                    and np.prod(np.maximum(0, np.minimum(high, b) - np.maximum(low, a)))
                    > 0.25 * area
                    for a, b, near, _ in occluders
                ):
                    continue
                projected.append(screen)
            params = deepcopy(item["entity"]["parameters"])
            rigid_props = dict(params.get("rigid_properties", {}))
            rigid_props.setdefault("enable_ccd", False)
            support_entity = by_id.get(region["support"])
            support_role = (
                support_entity["role"]
                if isinstance(support_entity, dict)
                else getattr(support_entity, "role", None)
            )
            on_conveyor = region["support"] == "conveyor" or (
                dual_arm and support_role == "conveyor"
            )
            if dual_arm:
                params["simplify_convex_collider"] = True
            if on_conveyor:
                # A surface velocity change does not reliably wake settled cargo.
                rigid_props["sleep_threshold"] = 0.0
            params.update(
                initial_orientation_wxyz=q,
                robot_contact=True,
                collider_contacts=False,
                support_contacts=[],
                clutter_bounds_m=item["bounds_m"],
                allow_sleep=not on_conveyor if dual_arm else True,
                passive_contacts=True,
                solver_position_iteration_count=1,
                solver_velocity_iteration_count=1,
                rigid_properties=rigid_props,
            )
            position = (float(xy[0]), float(xy[1]), float(z_root))
            extra.append(
                EntitySpec(identity, "movable", item["entity"]["asset_id"], position, params)
            )
            placed.append(box)
            records.append(
                dict(
                    entity_id=identity,
                    asset=item["name"],
                    category=item["category"],
                    near=region.get("near", False),
                    support=region["support"],
                    position_m=list(position),
                    orientation_wxyz=q,
                    bounds_xy_m=[(center - half).tolist(), (center + half).tolist()],
                )
            )
            break
        else:
            return retry(
                f"cannot place {item['name']} ({index + 1}/{len(selected)}) background props without overlap"
            )
    if view and np.ptp([center[0] for center, _ in placed]) < view["minimum_depth_span_m"]:
        return retry("background props could not cover enough tabletop depth")
    if accept is not None and not accept(records):
        return retry("background props could not satisfy the required queue order")
    # Color is sampled only after complete placement from its own seeded stream.
    # Palette changes do not consume task, selection, or placement randomness;
    # packing retries likewise do not advance the color stream.
    color_rng = Random(f"{seed}:background_clutter_color/{task_id}")
    for index, item in enumerate(selected):
        if item.get("color_variants"):
            choice = color_rng.choice(item["color_variants"])
            variant = choice["entity"]
            extra[index] = replace(
                extra[index],
                asset_id=variant["asset_id"],
                parameters={
                    **extra[index].parameters,
                    "usd_path": variant["parameters"]["usd_path"],
                },
            )
            records[index]["color_variant"] = {
                "name": choice["name"],
                "asset_id": variant["asset_id"],
                "asset": choice["asset"],
            }
    return tuple(entities) + tuple(extra), dict(
        seed=seed, profile="background_clutter", objects=records
    )


# Compatibility names for existing callers.
_rectangle = rectangle
_main_view_projection = main_view_projection
