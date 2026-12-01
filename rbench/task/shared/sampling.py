from math import isfinite
from random import Random
from typing import TypeVar

__all__ = [
    "T",
    "choose",
    "sample_positions",
    "uniform",
    "validate_position_ranges",
]


T = TypeVar("T")


def episode_random(seed, checkpoint=None):
    """Initialize an episode, or resume its generator after config-time sampling."""
    if checkpoint is None or checkpoint["seed"] != seed:
        return Random(seed)
    # Restore the standard generator without calling its seed initializer again.
    rng = Random.__new__(Random)
    state = checkpoint["state"]
    rng.setstate((state[0], tuple(state[1]), state[2]))
    return rng


def uniform(rng: "Random", minimum: "float", maximum: "float") -> "float":
    if maximum < minimum:
        raise ValueError("maximum must be at least minimum")
    return rng.uniform(minimum, maximum)


def choose(rng: "Random", candidates: "tuple[T, ...]") -> "T":
    if not candidates:
        raise ValueError("candidates must be nonempty")
    return candidates[rng.randrange(len(candidates))]


def validate_position_ranges(entities, ranges):
    """Validate absolute world-coordinate ranges; omitted axes keep their defaults.

    Bounds constrain entity origins, not complete meshes. Task authors must keep
    the resulting footprints on their supports and clear of other objects.
    """
    if not isinstance(ranges, dict):
        raise ValueError("position_ranges_m must be a mapping")
    by_id = {entity.entity_id: entity for entity in entities}
    for name, axes in ranges.items():
        if name not in by_id:
            raise ValueError(f"position_ranges_m references unknown entity: {name}")
        entity = by_id[name]
        if entity.role in {"robot", "conveyor"} or entity.parameters.get("reuse_prim"):
            raise ValueError(f"position_ranges_m cannot relocate fixed workcell entity: {name}")
        if not isinstance(axes, dict) or not axes or set(axes) - {"x", "y", "z"}:
            raise ValueError(f"position_ranges_m.{name} requires x/y/z ranges")
        for axis, bounds in axes.items():
            if (
                not isinstance(bounds, (tuple, list))
                or len(bounds) != 2
                or any(type(v) not in (int, float) or not isfinite(v) for v in bounds)
                or bounds[0] > bounds[1]
            ):
                raise ValueError(f"position_ranges_m.{name}.{axis} requires finite [min, max]")


def sample_positions(entities, ranges, rng):
    """Sample positions in declaration order using the environment's generator."""
    validate_position_ranges(entities, ranges)
    return {
        entity.entity_id: tuple(
            uniform(rng, *axes[axis]) if axis in axes else entity.position[i]
            for i, axis in enumerate(("x", "y", "z"))
        )
        for entity in entities
        for axes in [ranges.get(entity.entity_id, {})]
    }


def entity_pose(entity):
    from rbench.motion.types import Pose

    return Pose(
        tuple(entity.position),
        tuple(entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
    )


def place_group(entities, names, x, y, yaw_deg):
    """Move an anchor and its attached poses as one group."""
    from dataclasses import replace
    from math import cos, radians, sin

    from rbench.motion.types import Pose

    anchor = entities[names[0]]
    half_yaw = radians(yaw_deg) / 2
    turn = (cos(half_yaw), 0, 0, sin(half_yaw))
    frame = Pose((x, y, anchor.position[2]), turn).compose(Pose(tuple(-v for v in anchor.position)))
    result = {}
    for name in names:
        entity = entities[name]
        pose = frame.compose(entity_pose(entity))
        result[name] = replace(
            entity,
            position=pose.position_m,
            parameters={
                **entity.parameters,
                "initial_orientation_wxyz": pose.orientation_wxyz,
            },
        )
    return result


def support_layout_fits(support, groups, *, clearance=0.02, obstacles=(), edge_margin=0.0):
    """Check rotated recipe envelopes against an XY support footprint. Group members may intentionally touch."""
    from rbench.task.shared.background_clutter import entity_bounds

    if not isfinite(edge_margin) or edge_margin < 0:
        raise ValueError("support edge margin must be finite and nonnegative")
    support_lo, support_hi = entity_bounds(support)
    occupied = list(obstacles)
    for group in groups:
        bounds = [entity_bounds(entity) for entity in group.values()]
        lo = tuple(min(box[0][i] for box in bounds) for i in range(2))
        hi = tuple(max(box[1][i] for box in bounds) for i in range(2))
        if any(
            lo[i] < support_lo[i] + edge_margin or hi[i] > support_hi[i] - edge_margin
            for i in range(2)
        ):
            return False
        if any(
            all(lo[i] < high[i] + clearance and hi[i] > low[i] - clearance for i in range(2))
            for low, high in occupied
        ):
            return False
        occupied.append((lo, hi))
    return True


def sample_tabletop_layout(entities, groups, rng, *, edge_margin_m=0.02):
    """Place measured, pre-oriented assemblies and reserve their entire travel."""
    from dataclasses import replace

    from rbench.task.shared.background_clutter import _rectangle, entity_bounds

    if not isfinite(edge_margin_m) or edge_margin_m < 0:
        raise ValueError("support edge margin must be finite and nonnegative")
    by_id = {e.entity_id: e for e in entities}
    support_lo, support_hi = entity_bounds(by_id["table_support"])
    names = [name for group in groups for name in group["entities"]]
    if len(set(names)) != len(names) or any(
        name not in by_id or by_id[name].parameters.get("reuse_prim") or by_id[name].role == "robot"
        for name in names
    ):
        raise ValueError("tabletop groups require distinct declared apparatus")

    candidates = []
    for group in groups:
        members = group["entities"]
        if not members:
            raise ValueError("tabletop group cannot be empty")
        box = _rectangle(group["bounds_xy_m"])
        parts = [_rectangle(part) for part in group.get("parts_xy_m", (box,))]
        if not parts:
            raise ValueError("tabletop group must have at least one footprint")
        travel = tuple(group.get("sweep_xy_m", (0, 0)))
        if len(travel) != 2 or not all(isfinite(value) for value in travel):
            raise ValueError("tabletop group sweep requires finite XY travel")
        swept_parts = [
            (
                tuple(float(part[0][i]) + min(0, travel[i]) for i in range(2)),
                tuple(float(part[1][i]) + max(0, travel[i]) for i in range(2)),
            )
            for part in parts
        ]
        anchor_id = group.get("anchor")
        if anchor_id is not None and anchor_id not in members:
            raise ValueError("tabletop anchor must be a member of the group")
        anchor = by_id[anchor_id].position[:2] if anchor_id else (box[0] + box[1]) / 2
        allowed = []
        for i, axis in enumerate(("x_m", "y_m")):
            start, stop = group[axis]
            if not all(isfinite(v) for v in (start, stop)) or start > stop:
                raise ValueError("tabletop placement ranges require finite ordered bounds")
            lo = min(box[0][i] + min(0, travel[i]), *(p[0][i] for p in swept_parts))
            hi = max(box[1][i] + max(0, travel[i]), *(p[1][i] for p in swept_parts))
            low = max(start - anchor[i], support_lo[i] + edge_margin_m - lo)
            high = min(stop - anchor[i], support_hi[i] - edge_margin_m - hi)
            if low > high:
                raise ValueError(
                    f"{members[0]}: tabletop range has no placement inside its support"
                )
            allowed.append((float(low), float(high)))
        candidates.append((members, allowed, swept_parts))

    for _ in range(64):
        offsets, occupied = {}, []
        for members, allowed, parts in candidates:
            delta = tuple(rng.uniform(*bounds) for bounds in allowed)
            boxes = [
                _rectangle([[v + d for v, d in zip(p, delta)] for p in part]) for part in parts
            ]
            if any(
                all(
                    b[0][i] < o[1][i] + edge_margin_m and b[1][i] > o[0][i] - edge_margin_m
                    for i in range(2)
                )
                for b in boxes
                for o in occupied
            ):
                break
            occupied.extend(boxes)
            offsets.update(dict.fromkeys(members, delta))
        else:
            placed = tuple(
                replace(
                    e,
                    position=(
                        e.position[0] + offsets[e.entity_id][0],
                        e.position[1] + offsets[e.entity_id][1],
                        e.position[2],
                    ),
                )
                if e.entity_id in offsets
                else e
                for e in entities
            )
            return placed, offsets, [box.tolist() for box in occupied]
    raise ValueError("tabletop groups cannot be placed without overlap")


def sample_group_offsets(entities, groups, rng):
    """Translate and yaw rigid assemblies around their first member's origin."""
    if any(group.get("placement") == "tabletop" for group in groups):
        return sample_tabletop_assemblies(entities, groups, rng)
    by_id = {e.entity_id: e for e in entities}
    placed, offsets = {}, {}
    for group in groups:
        required = {"entities", "x_m", "y_m"}
        if (
            not required <= set(group)
            or set(group) - required - {"yaw_deg"}
            or not group["entities"]
        ):
            raise ValueError("assembly offsets require entities, x_m, y_m and optional yaw_deg")
        names = list(group["entities"])
        if len(set(names)) != len(names) or any(name in offsets for name in names):
            raise ValueError("assembly offset groups must not overlap")
        ranges = {name: {"x": list(group["x_m"]), "y": list(group["y_m"])} for name in names}
        validate_position_ranges(entities, ranges)
        yaw_range = group.get("yaw_deg", (0, 0))
        if (
            len(yaw_range) != 2
            or any(type(v) not in (int, float) or not isfinite(v) for v in yaw_range)
            or yaw_range[0] > yaw_range[1]
        ):
            raise ValueError("assembly yaw_deg requires finite ordered bounds")
        delta = (rng.uniform(*group["x_m"]), rng.uniform(*group["y_m"]))
        yaw = rng.uniform(*yaw_range) if "yaw_deg" in group else 0
        anchor = by_id[names[0]]
        placed.update(
            place_group(
                by_id, names, anchor.position[0] + delta[0], anchor.position[1] + delta[1], yaw
            )
        )
        offsets.update({name: delta for name in names})
    return tuple(placed.get(entity.entity_id, entity) for entity in entities), offsets


def rotate_assembly_expert_step(step, original, placed):
    """Rotate world-calibrated handle settings with an assembly's initial yaw."""
    from rbench.motion.types import Pose

    rotation = Pose((0, 0, 0), entity_pose(placed).orientation_wxyz).compose(
        Pose((0, 0, 0), entity_pose(original).orientation_wxyz).inverse()
    )
    settings = dict(step.get("settings") or {})
    if "grasp_offset_xy_m" in settings:
        settings["grasp_offset_xy_m"] = rotation.apply((*settings["grasp_offset_xy_m"], 0))[:2]
    if "grasp_orientation_wxyz" in settings and settings.get("grasp_frame") != "hinge":
        settings["grasp_orientation_wxyz"] = rotation.compose(
            Pose((0, 0, 0), tuple(settings["grasp_orientation_wxyz"]))
        ).orientation_wxyz
    return {**step, "settings": settings}


def sample_tabletop_assemblies(entities, groups, rng):
    """Sample absolute assembly anchors over supports, rejecting geometric overlap.

    This guarantees recipe footprint clearance, not robot reachability or IK.
    Background clutter is placed later and must avoid these sampled entities.
    """
    from rbench.task.shared.background_clutter import entity_bounds

    by_id = {e.entity_id: e for e in entities}
    members = [n for g in groups for n in g["entities"]]
    if len(members) != len(set(members)):
        raise ValueError("tabletop assembly groups must not overlap")
    supports = {g.get("support", "table_support") for g in groups}
    for group in groups:
        if group.get("placement") != "tabletop":
            raise ValueError("all assembly groups must use tabletop placement together")
        if set(group) - {
            "placement",
            "support",
            "clearance_m",
            "footprint_xy_m",
            "reserved_xy_m",
            "entities",
            "x_m",
            "y_m",
            "yaw_deg",
        }:
            raise ValueError("unknown tabletop assembly field")
        names = group["entities"]
        if not names or any(n in supports for n in names):
            raise ValueError("tabletop assembly requires movable fixture members")
        validate_position_ranges(
            entities, {n: {"x": list(group["x_m"]), "y": list(group["y_m"])} for n in names}
        )
        yaw = group.get("yaw_deg", (0, 0))
        if len(yaw) != 2 or not all(isfinite(v) for v in yaw) or yaw[0] > yaw[1]:
            raise ValueError("invalid tabletop yaw range")
        gap = group.get("clearance_m", 0.02)
        if not isfinite(gap) or gap < 0:
            raise ValueError("invalid tabletop clearance")
        if group.get("support", "table_support") not in by_id:
            raise ValueError("unknown tabletop support")
        for bounds in group.get("reserved_xy_m", ()):
            if (
                len(bounds) != 2
                or any(len(row) != 2 for row in bounds)
                or any(not isfinite(v) for row in bounds for v in row)
                or any(bounds[0][i] >= bounds[1][i] for i in range(2))
            ):
                raise ValueError("invalid tabletop reserved XY bounds")
    obstacles = [
        entity_bounds(e)
        for e in entities
        if e.entity_id not in members and e.entity_id not in supports and e.role != "robot"
    ]
    for _ in range(512):
        placed, offsets, occupied = {}, {}, list(obstacles)
        for group in groups:
            names = group["entities"]
            anchor = by_id[names[0]]
            x, y = rng.uniform(*group["x_m"]), rng.uniform(*group["y_m"])
            yaw = rng.uniform(*group.get("yaw_deg", (0, 0)))
            candidate = place_group(by_id, names, x, y, yaw)
            gap = group.get("clearance_m", 0.02)
            support = by_id[group.get("support", "table_support")]
            boxes = [entity_bounds(e) for e in candidate.values()]
            low = [min(b[0][i] for b in boxes) for i in range(3)]
            high = [max(b[1][i] for b in boxes) for i in range(3)]
            if "footprint_xy_m" in group:
                from math import cos, radians, sin

                bounds = group["footprint_xy_m"]
                if (
                    len(bounds) != 2
                    or any(len(v) != 2 for v in bounds)
                    or any(not isfinite(v) for row in bounds for v in row)
                    or any(bounds[0][i] > bounds[1][i] for i in range(2))
                ):
                    raise ValueError("invalid tabletop footprint bounds")
                c, s = cos(radians(yaw)), sin(radians(yaw))
                points = [
                    (x + c * a - s * b, y + s * a + c * b)
                    for a in (bounds[0][0], bounds[1][0])
                    for b in (bounds[0][1], bounds[1][1])
                ]
                for i in range(2):
                    low[i] = min(low[i], *(p[i] for p in points))
                    high[i] = max(high[i], *(p[i] for p in points))
            support_low, support_high = entity_bounds(support)
            if any(
                low[i] < support_low[i] + gap or high[i] > support_high[i] - gap for i in range(2)
            ):
                break
            if any(
                all(low[i] < b[i] and high[i] > a[i] for i in range(2))
                for a, b in group.get("reserved_xy_m", ())
            ):
                break
            if any(
                all(low[i] < b[i] + gap and high[i] > a[i] - gap for i in range(2))
                for a, b in occupied
            ):
                break
            occupied.append((tuple(low), tuple(high)))
            placed.update(candidate)
            offsets.update({n: (x - anchor.position[0], y - anchor.position[1]) for n in names})
        else:
            return tuple(placed.get(e.entity_id, e) for e in entities), offsets
    raise ValueError("cannot place tabletop assemblies with required footprint clearance")
