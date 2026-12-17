"""Tabletop distractor geometry, clearance checks and sampling."""

import json
from copy import deepcopy
from functools import lru_cache
from itertools import product
from math import cos, pi, sin, sqrt, tan
from pathlib import Path

from ruabench.core.config import as_float, as_int, as_range, as_vec, keys, read_document
from ruabench.env.scene.assets import expand_entity
from ruabench.env.scene.scene_types import EntitySpec

TABLETOP_OUTLINES: dict = {}


def bounded_number(value, lower, upper, error):
    try:
        value = as_float(value, error.split()[0], max_value=upper)
        if value > lower:
            return value
    except ValueError:
        pass
    raise ValueError(error)


def tabletop_box(value):
    try:
        lo, hi = (as_vec(row, 3, "local_bounds_m") for row in value)
        if all(a < b for a, b in zip(lo, hi, strict=True)):
            return value
    except (TypeError, ValueError):
        pass
    raise ValueError("local_bounds_m requires finite ordered whole-model bounds")


def tabletop_quaternion(value):
    try:
        value = as_vec(value, 4, "orientation_wxyz")
    except ValueError:
        raise ValueError("orientation_wxyz requires a finite quaternion") from None
    length = sqrt(sum(x * x for x in value))
    if length < 1e-8:
        raise ValueError("orientation_wxyz cannot be zero")
    return [x / length for x in value]


def tabletop_rotation(q):
    w, x, y, z = tabletop_quaternion(q)
    return (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )


def tabletop_rotate(points, q):
    matrix = tabletop_rotation(q)
    return [[sum(matrix[i][j] * p[j] for j in range(3)) for i in range(3)] for p in points]


def tabletop_rotated_bounds(bounds, q):
    axes = tuple(zip(*tabletop_rotate(product(*zip(*bounds)), q)))
    return [[min(axis) for axis in axes], [max(axis) for axis in axes]]


def tabletop_visible(bounds, position, view):
    def unit(v):
        norm = sqrt(sum(x * x for x in v))
        if norm < 1e-8:
            raise ValueError("camera view has a degenerate direction")
        return [x / norm for x in v]

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

    origin = view["position_m"]
    forward = unit([view["target_m"][i] - origin[i] for i in range(3)])
    right = unit(cross(forward, view["up_vector"]))
    up = cross(right, forward)
    limit = tan(view["vertical_fov_degrees"] * pi / 360) * 0.96
    for corner in product(*zip(*bounds)):
        delta = [corner[i] + position[i] - origin[i] for i in range(3)]
        depth = sum(delta[i] * forward[i] for i in range(3))
        if (
            depth <= 0
            or abs(sum(delta[i] * right[i] for i in range(3)))
            > depth * limit * view["aspect_ratio"]
            or abs(sum(delta[i] * up[i] for i in range(3))) > depth * limit
        ):
            return False
    return True


def prepare_tabletop_distractors(declaration, owner, sources=None):
    d = deepcopy(declaration)
    allowed = {
        "enabled",
        "profile",
        "count",
        "pool",
        "table_bounds_m",
        "sample_xy_m",
        "edge_margin_m",
        "minimum_gap_m",
        "task_clearance_m",
        "robot_keepout_xy_m",
        "camera_view",
        "clearance",
        "near_distance_m",
    }
    keys(d, allowed, allowed, "tabletop distractors")
    if d["enabled"] is not True or d["profile"] != "steak_tabletop":
        raise ValueError("unknown tabletop distractor profile")
    tabletop_box(d["table_bounds_m"])
    view = d["camera_view"]
    keys(
        view,
        {"position_m", "target_m", "up_vector", "aspect_ratio", "vertical_fov_degrees"},
        {"position_m", "target_m", "up_vector", "aspect_ratio", "vertical_fov_degrees"},
        "camera view",
    )
    for name in ("position_m", "target_m", "up_vector"):
        try:
            as_vec(view[name], 3, name)
        except ValueError:
            raise ValueError("invalid camera vector") from None
    try:
        as_float(view["aspect_ratio"], "aspect_ratio", positive=True)
        if not 0 < as_float(view["vertical_fov_degrees"], "vertical_fov_degrees") < 180:
            raise ValueError
    except ValueError:
        raise ValueError("invalid camera frustum") from None
    tabletop_visible([[0, 0, 0], [1, 1, 1]], [0, 0, 0], view)
    for name in ("sample_xy_m", "robot_keepout_xy_m"):
        try:
            x, y = d[name]
            for limits in (x, y):
                as_range(limits, name, allow_equal=False)
        except (TypeError, ValueError):
            raise ValueError(name + " requires ordered X/Y intervals") from None
    for name in ("edge_margin_m", "minimum_gap_m", "task_clearance_m"):
        try:
            as_float(d[name], name, non_negative=True)
        except ValueError:
            raise ValueError(name + " must be finite and nonnegative") from None
    count = d["count"]
    try:
        lo, hi = (as_int(v, "count", positive=True) for v in count)
        if lo > hi:
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError("count requires positive ordered integer limits") from None
    if not isinstance(d["pool"], dict) or len(d["pool"]) < count[1]:
        raise ValueError("distractor pool is too small")
    prepared = {}
    for name, entry in d["pool"].items():
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("distractor name must be an identifier")
        keys(
            entry,
            {"asset", "local_bounds_m", "orientation_wxyz"},
            {"asset", "local_bounds_m", "orientation_wxyz"},
            "distractor asset",
        )
        tabletop_box(entry["local_bounds_m"])
        q = tabletop_quaternion(entry["orientation_wxyz"])
        entity = expand_entity(
            dict(
                entity_id="distractor_" + name,
                role="movable",
                asset=entry["asset"],
                position=[0, 0, 0],
                parameters=dict(
                    support_contacts=[],
                    robot_contact=True,
                    collider_contacts=False,
                    passive_contacts=True,
                    allow_sleep=True,
                    simplify_convex_collider=True,
                    replace_sdf_approximation="convexHull",
                    solver_position_iteration_count=1,
                    solver_velocity_iteration_count=1,
                ),
            ),
            owner,
            read_document,
            sources,
        )
        rigid_props = dict(entity["parameters"].get("rigid_properties") or {})
        rigid_props["enable_ccd"] = False
        entity["parameters"]["rigid_properties"] = rigid_props
        if entity["parameters"].get("excluded_entity_collisions"):
            raise ValueError("distractor recipe contains scene-specific collision exclusions")
        prepared[name] = dict(
            entity=entity, local_bounds_m=entry["local_bounds_m"], orientation_wxyz=q
        )
    clearance = d["clearance"]
    if clearance.get("schema") not in (
        "tabletop_clearance.v2",
        "ruabench.tabletop_clearance.v2",
        "rbench.tabletop_clearance.v2",
    ):
        raise ValueError("unsupported tabletop clearance schema")
    try:
        lo, hi = as_range(d["near_distance_m"], "near_distance_m", allow_equal=False)
        if lo < 0 or hi > 0.25:
            raise ValueError
    except ValueError:
        raise ValueError("near_distance_m requires ordered distances within .25 m") from None
    d["pool"] = prepared
    return d


def tabletop_separated(a, b, gap=0):
    return any(a[1][i] + gap <= b[0][i] or b[1][i] + gap <= a[0][i] for i in (0, 1))


def tabletop_hull(points):
    pts = sorted(set(tuple(p[:2]) for p in points))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    sides = []
    for seq in (pts, pts[::-1]):
        out = []
        for p in seq:
            while len(out) >= 2 and cross(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
        sides.append(out[:-1])
    return sides[0] + sides[1]


def tabletop_conservative_outline(points):
    # Circumscribed support polygon: never cuts into the measured model outline.
    if len(points) <= 32:
        return points
    axes = [(cos(i * 2 * pi / 32), sin(i * 2 * pi / 32)) for i in range(32)]
    supports = [max(p[0] * x + p[1] * y for p in points) for x, y in axes]
    out = []
    for i, (x, y) in enumerate(axes):
        u, v = axes[(i + 1) % 32]
        a, b = supports[i], supports[(i + 1) % 32]
        det = x * v - y * u
        out.append(((a * v - y * b) / det, (x * b - a * u) / det))
    return out


def tabletop_rectangle(bounds):
    return [(bounds[i][0], bounds[j][1]) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))]


def tabletop_polygon_distance(a, b):
    # Convex separating axes, followed by exact segment distances when disjoint.
    disjoint = False
    for poly in (a, b):
        for p, q in zip(poly, poly[1:] + poly[:1]):
            axis = (q[1] - p[1], p[0] - q[0])
            aa = [x * axis[0] + y * axis[1] for x, y in a]
            bb = [x * axis[0] + y * axis[1] for x, y in b]
            if max(aa) < min(bb) or max(bb) < min(aa):
                disjoint = True
                break
        if disjoint:
            break
    if not disjoint:
        return 0.0

    def point_segment(p, q, r):
        v = [r[i] - q[i] for i in (0, 1)]
        n = sum(x * x for x in v)
        t = max(0, min(1, sum((p[i] - q[i]) * v[i] for i in (0, 1)) / n)) if n else 0
        return sqrt(sum((p[i] - q[i] - t * v[i]) ** 2 for i in (0, 1)))

    return min(
        point_segment(p, q, r)
        for one, two in ((a, b), (b, a))
        for p in one
        for q, r in zip(two, two[1:] + two[:1])
    )


@lru_cache(maxsize=32)
def tabletop_clearance_data(path):
    return json.loads(Path(path).read_text())


def tabletop_geometry(entities, config):
    data = config["clearance"]
    by_id = {e.entity_id: e for e in entities}
    targets = {}
    for name in ("hotplate", "pancake", "spatula", "tool_pad", "plate"):
        e = by_id[name]
        key = str(e.parameters["usd_path"])
        # Geometry annotations belong to the asset; the task owns only work zones.
        root = Path(e.parameters["usd_path"]).parent
        manifest = tabletop_clearance_data(str(root / "asset.json"))
        metadata_file = manifest.get("metadata")
        if not metadata_file:
            raise ValueError("Missing asset clutter metadata for " + name)
        metadata = tabletop_clearance_data(str(root / metadata_file))
        item = metadata.get("geometry", {}).get("clutter_outline")
        if item is None:
            raise ValueError("Missing asset clutter footprint for " + name)
        cache_key = (key, tuple(e.parameters.get("initial_orientation_wxyz", [1, 0, 0, 0])))
        if cache_key not in TABLETOP_OUTLINES:
            TABLETOP_OUTLINES[cache_key] = tabletop_conservative_outline(
                tabletop_hull(tabletop_rotate(item["vertices_m"], cache_key[1]))
            )
        targets[name] = [
            [p[i] + e.position[i] for i in (0, 1)] for p in TABLETOP_OUTLINES[cache_key]
        ]
    zones = []
    for zone in data["work_zones"]:
        e = by_id[zone["anchor"]]
        zones.append(
            dict(
                anchor=zone["anchor"],
                z_m=[z + e.position[2] for z in zone["z_m"]],
                outline_m=[[p[i] + e.position[i] for i in (0, 1)] for p in zone["outline_m"]],
            )
        )
    return targets, zones


def tabletop_close_enough(bounds, polygon, gap):
    return all(
        bounds[1][i] + gap > min(p[i] for p in polygon)
        and max(p[i] for p in polygon) + gap > bounds[0][i]
        for i in (0, 1)
    )


def tabletop_placement_clear(bounds, z_range, targets, zones, config):
    polygon = tabletop_rectangle(bounds)
    if any(
        tabletop_close_enough(bounds, p, config["task_clearance_m"])
        and tabletop_polygon_distance(polygon, p) < config["task_clearance_m"]
        for p in targets.values()
    ):
        return False
    robot = config["robot_keepout_xy_m"]
    if not tabletop_separated(bounds, [[p[0] for p in robot], [p[1] for p in robot]]):
        return False
    for zone in zones:
        if z_range[1] < zone["z_m"][0] or z_range[0] > zone["z_m"][1]:
            continue
        if (
            tabletop_close_enough(bounds, zone["outline_m"], 0.01)
            and tabletop_polygon_distance(polygon, zone["outline_m"]) < 0.01
        ):
            return False
    return True


def tabletop_protected_regions(entities, config):
    # Audit output retains the actual outlines and their vertical intervals.
    targets, zones = tabletop_geometry(entities, config)
    return dict(targets=targets, work_zones=zones)


def tabletop_sample(entities, config, rng):
    count = rng.randint(*config["count"])
    names = rng.sample(sorted(config["pool"]), count)
    targets, zones = tabletop_geometry(entities, config)
    protected = dict(targets=targets, work_zones=zones)
    near_required = 2 if count == 4 else 3
    table = config["table_bounds_m"]
    margin = config["edge_margin_m"]
    gap = config["minimum_gap_m"]
    # Retry only initial placements; keep the chosen models and task layout unchanged.
    for attempt in range(24):
        placed, records, bounds = [], [], []
        choices = []
        for name in names:
            item = config["pool"][name]
            angle = rng.uniform(-pi, pi)
            c, s = cos(angle / 2), sin(angle / 2)
            w, x, y, z = item["orientation_wxyz"]
            q = [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]
            local = tabletop_rotated_bounds(item["local_bounds_m"], q)
            choices.append(
                (-(local[1][0] - local[0][0]) * (local[1][1] - local[0][1]), name, q, local)
            )
        ordered = sorted(choices, reverse=True)
        for index, (_, name, q, local) in enumerate(ordered):
            anchor = ("hotplate", "plate", "tool_pad")[index] if index < near_required else None
            intervals = [
                [
                    max(table[0][i] + margin, config["sample_xy_m"][i][0]) - local[0][i],
                    min(table[1][i] - margin, config["sample_xy_m"][i][1]) - local[1][i],
                ]
                for i in (0, 1)
            ]
            if any(a > b for a, b in intervals):
                break
            for _ in range(600):
                xy = [rng.uniform(a, b) for a, b in intervals]
                candidate = [
                    [xy[i] + local[0][i] for i in (0, 1)],
                    [xy[i] + local[1][i] for i in (0, 1)],
                ]
                z_range = [table[1][2] + 0.001, table[1][2] + 0.001 + local[1][2] - local[0][2]]
                if not tabletop_placement_clear(candidate, z_range, targets, zones, config):
                    continue
                distances = {
                    key: tabletop_polygon_distance(tabletop_rectangle(candidate), targets[key])
                    for key in ("hotplate", "plate", "tool_pad")
                }
                if (
                    anchor
                    and not config["near_distance_m"][0]
                    <= distances[anchor]
                    <= config["near_distance_m"][1]
                ):
                    continue
                if any(not tabletop_separated(candidate, region, gap) for region in bounds):
                    continue
                position = [*xy, table[1][2] - local[0][2] + 0.001]
                if not tabletop_visible(local, position, config["camera_view"]):
                    continue
                entry = deepcopy(config["pool"][name]["entity"])
                entry["position"] = position
                entry["parameters"]["initial_orientation_wxyz"] = q
                if entry["entity_id"] in {e.entity_id for e in entities}:
                    raise ValueError("distractor entity identity conflicts with task entity")
                placed.append(EntitySpec(**entry))
                bounds.append(candidate)
                records.append(
                    dict(
                        name=name,
                        entity_id=entry["entity_id"],
                        asset_id=entry["asset_id"],
                        position=entry["position"],
                        orientation_wxyz=q,
                        bounds_xy_m=candidate,
                        local_bounds_m=config["pool"][name]["local_bounds_m"],
                        near_anchor=anchor,
                        target_distances_m=distances,
                        z_range_m=z_range,
                    )
                )
                break
            else:
                break
        else:
            return tuple(placed), dict(
                count=count,
                objects=records,
                edge_margin_m=margin,
                protected_regions=protected,
                near_required=near_required,
                placement_attempt=attempt + 1,
            )
    raise ValueError(
        "No legal tabletop distractor placement for this task layout and selected pool"
    )


def attach_tabletop_distractors(task, seed):
    from omegaconf import OmegaConf

    config = task.config.get("tabletop_distractors")
    if not config:
        return
    if OmegaConf.is_config(config):
        cached = getattr(task, "_tabletop_config_cache", None)
        if cached is None or cached[0] is not config:
            cached = (config, OmegaConf.to_container(config, resolve=True))
            task._tabletop_config_cache = cached
        config = cached[1]
    old = {row["entity_id"] for row in task.sampled.get("distractors", {}).get("objects", [])}
    entities = tuple(e for e in task.definitions if e.entity_id not in old)
    extra, record = tabletop_sample(entities, config, task.rng)
    task.definitions = (*entities, *extra)
    for name in old:
        task.origins.pop(name, None)
    task.origins.update({e.entity_id: e.position for e in extra})
    task.sampled["distractors"] = record
