from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from itertools import product
from math import cos, dist, pi, sin
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.config import keys, read_document, resolve_path
from ruabench.env.scene.objects import rotation_matrix
from ruabench.env.scene.scene_types import EntitySpec
from ruabench.task.shared.configuration import INTERACTION_CLUTTER_TASKS as TASKS
from ruabench.task.shared.predicates import speed as speed

__all__ = [
    "BOUNDS",
    "InteractionClutter",
    "PACKING_MARGIN_M",
    "PLACEMENT_PARAMETER",
    "TABLE_SURFACE_WITH_CLEARANCE_M",
    "TASKS",
    "add_clutter",
    "bounds_after",
    "coverage_cell",
    "distributed_position",
    "footprint",
    "overlap",
    "overlaps",
    "pose_geometry",
    "prepare_clutter",
    "rotation",
    "sample_clutter",
    "stable_on_table",
]

# Seeded task-local clutter poses and packing; source assets remain unchanged.


# These settings belong to the two task layouts, not the shared asset files.
TABLE_SURFACE_WITH_CLEARANCE_M = 0.8005
PACKING_MARGIN_M = 0.015
PLACEMENT_PARAMETER = "desk_clutter_placement"


def pose_geometry(bounds, kind, yaw):
    roll = {"upright": 0.0, "side": pi / 2, "inverted": pi}[kind]
    cr, sr, cy, sy = cos(roll), sin(roll), cos(yaw), sin(yaw)
    points = []
    for x, y, z in product(*zip(*bounds)):
        y, z = cr * y - sr * z, sr * y + cr * z
        points.append((cy * x - sy * y, sy * x + cy * y, z))
    lo = tuple(min(p[i] for p in points) for i in range(3))
    hi = tuple(max(p[i] for p in points) for i in range(3))
    q = (
        cos(yaw / 2) * cos(roll / 2),
        cos(yaw / 2) * sin(roll / 2),
        sin(yaw / 2) * sin(roll / 2),
        sin(yaw / 2) * cos(roll / 2),
    )
    return lo, hi, q


def sample_clutter(entities, rng, task_id, *, position_sampler, required_ids=(), reserved=()):
    source = [e for e in entities if e.entity_id.startswith("clutter_")]
    if not source:
        return tuple(entities), []
    cups = [e for e in source if e.entity_id in required_ids]
    others = [e for e in source if e not in cups]
    count = rng.randint(5, 8)
    chosen = (
        cups + rng.sample(others, count - len(cups)) if required_ids else rng.sample(source, count)
    )
    rng.shuffle(chosen)
    posed = []
    for entity in chosen:
        placement = entity.parameters[PLACEMENT_PARAMETER]
        kind = rng.choice(placement["poses"])
        yaw = rng.uniform(-pi, pi)
        lo, hi, q = pose_geometry(placement["bounds_m"], kind, yaw)
        posed.append((entity, kind, yaw, lo, hi, q))
    # Place larger footprints first. Retry the full packing with the same selected
    # assets and orientations, rather than dropping a candidate that did not fit.
    posed.sort(key=lambda item: (item[4][0] - item[3][0]) * (item[4][1] - item[3][1]), reverse=True)
    for _layout_attempt in range(100):
        reservations = list(reserved)
        added, records = [], []
        for e, kind, yaw, lo, hi, q in posed:
            hx, hy = (hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2
            ox, oy = (hi[0] + lo[0]) / 2, (hi[1] + lo[1]) / 2
            for _attempt in range(1000):
                candidate = position_sampler(rng, (hx, hy), records, count)
                if candidate is None:
                    continue
                x, y = candidate
                if any(
                    abs(x - rx) < hx + rhx + PACKING_MARGIN_M
                    and abs(y - ry) < hy + rhy + PACKING_MARGIN_M
                    for rx, ry, rhx, rhy in reservations
                ):
                    continue
                position = (x - ox, y - oy, TABLE_SURFACE_WITH_CLEARANCE_M - lo[2])
                params = {k: v for k, v in e.parameters.items() if k != PLACEMENT_PARAMETER}
                params["initial_orientation_wxyz"] = q
                added.append(replace(e, position=position, parameters=params))
                reservations.append((x, y, hx, hy))
                records.append(
                    {
                        "entity_id": e.entity_id,
                        "usd_path": str(params.get("usd_path", "")),
                        "position": list(position),
                        "orientation_wxyz": list(q),
                        "pose_kind": kind,
                        "yaw_rad": yaw,
                        "bbox_center_xy_m": [x, y],
                        "bbox_half_xy_m": [hx, hy],
                        "local_bounds_m": [list(lo), list(hi)],
                    }
                )
                break
            else:
                break
        else:
            return tuple(e for e in entities if not e.entity_id.startswith("clutter_")) + tuple(
                added
            ), records
    raise ValueError(f"Cannot place all {count} {task_id} distractors without overlap")


# Seeded, movable desk clutter using the existing resolved asset recipes.


_PREPARED_POOL_CACHE: dict[tuple[str, int, bool], tuple[dict, list[dict]]] = {}


def prepare_clutter(spec, owner, sources=None, *, allow_color_variants=False, task_id=None):
    from ruabench.env.scene.assets import expand_entity

    keys(spec, {"enabled"}, {"enabled", "reason", "profile", "pool", "count"}, "distractors")
    if not isinstance(spec["enabled"], (bool, np.bool_)):
        raise ValueError("distractors.enabled must be boolean")
    if not spec["enabled"]:
        return spec
    if spec.get("profile") != "interaction_clutter":
        raise ValueError("unknown distractor profile")
    count = spec.get("count")
    limit = 12 if task_id == "C-BOWL-SETS" else 10
    if (
        not isinstance(count, list)
        or len(count) != 2
        or any(
            (not isinstance(n, (int, np.integer)) or isinstance(n, (bool, np.bool_))) for n in count
        )
        or not 1 <= count[0] <= count[1] <= limit
    ):
        raise ValueError(f"clutter count requires integer [min, max] within 1..{limit}")
    pool_cache_key = None
    local_sources: list[dict] | None = [] if sources is not None else None
    if isinstance(spec["pool"], Mapping):
        # Inline recipe paths belong to the task file that declares the pool.
        pool = Path(owner)
        declaration = deepcopy(spec["pool"])
    else:
        pool = resolve_path(spec["pool"], Path(owner).parent, "clutter pool")
        pool_resolved = str(Path(pool).resolve())
        pool_cache_key = (
            pool_resolved,
            Path(pool_resolved).stat().st_mtime_ns,
            bool(allow_color_variants),
        )
        hit = _PREPARED_POOL_CACHE.get(pool_cache_key)
        if hit is not None:
            cached_base, cached_src = hit
            if sources is not None:
                sources.extend(deepcopy(cached_src))
            return {
                **deepcopy(cached_base),
                "profile": spec["profile"],
                "count": list(count),
            }
        declaration = read_document(pool, local_sources)
    keys(
        declaration,
        {"assets", "placement"},
        {"assets", "placement", "table_colliders"},
        context="clutter pool",
    )
    placement = declaration["placement"]
    keys(
        placement,
        {"table_bounds_xy_m", "edge_clearance_m", "minimum_gap_m"},
        context="clutter placement",
    )
    table = np.asarray(placement["table_bounds_xy_m"], dtype=float)
    margin, gap = placement["edge_clearance_m"], placement["minimum_gap_m"]
    if (
        table.shape != (2, 2)
        or not np.isfinite(table).all()
        or not np.isfinite([margin, gap]).all()
        or margin < 0
        or gap < 0
        or np.any(table[1] - table[0] <= 2 * margin)
    ):
        raise ValueError("clutter placement requires finite table bounds, inset and gap")
    assets = []
    for entry in declaration["assets"]:
        keys(
            entry,
            {"name", "category", "asset", "bounds_m", "functional", "orientation_wxyz"},
            {"color_variants", "instrument_family"} if allow_color_variants else (),
            context="clutter asset",
        )
        bounds = np.asarray(entry["bounds_m"], dtype=float)
        quat = np.asarray(entry["orientation_wxyz"], dtype=float)
        if (
            bounds.shape != (2, 3)
            or not np.isfinite(bounds).all()
            or np.any(bounds[1] <= bounds[0])
            or quat.shape != (4,)
            or not np.isfinite(quat).all()
            or abs(np.linalg.norm(quat) - 1) > 1e-6
        ):
            raise ValueError("clutter asset requires finite bounds and a unit orientation")
        entity = expand_entity(
            dict(
                entity_id="clutter_candidate",
                role="movable",
                position=[0, 0, 0],
                asset=entry["asset"],
            ),
            Path(pool),
            read_document,
            local_sources if pool_cache_key is not None else sources,
        )
        prepared = {**entry, "entity": entity}
        if "color_variants" in entry:
            variants = entry["color_variants"]
            if not isinstance(variants, list) or len(variants) < 2:
                raise ValueError("clutter color variants require at least two choices")
            choices = []
            physical = {k: v for k, v in entity["parameters"].items() if k != "usd_path"}
            for variant in variants:
                keys(variant, {"name", "asset"}, context="clutter color variant")
                if not isinstance(variant["name"], str) or not variant["name"].strip():
                    raise ValueError("clutter color variant requires a nonempty name")
                colored = expand_entity(
                    dict(
                        entity_id="clutter_candidate",
                        role="movable",
                        position=[0, 0, 0],
                        asset=variant["asset"],
                    ),
                    Path(pool),
                    read_document,
                    local_sources if pool_cache_key is not None else sources,
                )
                params = colored["parameters"]
                if colored["asset_id"] != entity["asset_id"]:
                    raise ValueError("clutter color variants must preserve the source asset kind")
                if (
                    not params.get("usd_path")
                    or {k: v for k, v in params.items() if k != "usd_path"} != physical
                ):
                    raise ValueError("clutter color variants must preserve all non-USD parameters")
                choices.append({**variant, "entity": colored})
            if len({choice["name"] for choice in choices}) != len(choices):
                raise ValueError("duplicate clutter color variant name")
            prepared["color_variants"] = choices
        assets.append(prepared)
    if len({a["name"] for a in assets}) != len(assets):
        raise ValueError("duplicate clutter asset name")
    result = {
        "enabled": True,
        "profile": spec["profile"],
        "count": count,
        "assets": assets,
        "table_colliders": declaration.get("table_colliders", []),
        "placement": placement,
    }
    if pool_cache_key is not None:
        if sources is not None and local_sources is not None:
            sources.extend(local_sources)
        _PREPARED_POOL_CACHE[pool_cache_key] = (
            {
                "enabled": True,
                "assets": deepcopy(assets),
                "table_colliders": deepcopy(declaration.get("table_colliders", [])),
                "placement": deepcopy(placement),
            },
            deepcopy(local_sources or []),
        )
    return result


def rotation(q):
    from ruabench.core.types import Pose

    pose = Pose((0, 0, 0), tuple(q))
    return np.column_stack([pose.apply(axis) for axis in np.eye(3)])


def bounds_after(bounds, q):
    lo, hi = bounds
    vertices = np.asarray(list(product(*zip(lo, hi)))) @ rotation(q).T
    return vertices.min(0), vertices.max(0)


def footprint(entity):
    half = np.asarray(entity.parameters["half_size"], dtype=float)
    if len(half) == 2:
        # Mechanism recipes declare an XY envelope rather than a box.
        half = np.r_[half, entity.parameters.get("support_height_m", 0.1)]
    bounds = entity.parameters.get("clutter_bounds_m", [-half, half])
    q = entity.parameters.get("initial_orientation_wxyz", [1, 0, 0, 0])
    lo, hi = bounds_after(bounds, q)
    return np.asarray(entity.position[:2]) + (lo[:2] + hi[:2]) / 2, (hi[:2] - lo[:2]) / 2


def overlap(a, b, gap=0.004):
    return bool(np.all(np.abs(a[0] - b[0]) < a[1] + b[1] + gap))


def coverage_cell(center, interior):
    fraction = (np.asarray(center) - interior[0]) / (interior[1] - interior[0])
    return tuple(int(v) for v in np.clip(np.floor(fraction * [2, 3]), [0, 0], [1, 2]))


def distributed_position(
    rng, half, interior, obstacles, placed, minimum_gap, *, check_panda_reach=True
):
    """Balance visible left/centre/right bands and depth without placing on a grid."""
    low, high = interior[0] + half + 0.003, interior[1] - half - 0.003
    if np.any(low >= high):
        return None
    counts = np.zeros((2, 3), dtype=int)
    for center, _ in placed:
        counts[coverage_cell(center, interior)] += 1
    for batch in range(4):
        candidates = np.asarray(
            [[rng.uniform(low[0], high[0]), rng.uniform(low[1], high[1])] for _ in range(512)]
        )
        if check_panda_reach:
            valid = np.linalg.norm(candidates - [-0.56, 0], axis=1) + max(half) <= 0.82
        else:
            valid = np.ones(len(candidates), dtype=bool)
        for center, size in obstacles:
            valid &= ~np.all(np.abs(candidates - center) < half + size + 0.004, axis=1)
        separation = np.full(len(candidates), np.inf)
        for center, size in placed:
            delta = np.abs(candidates - center) - half - size
            valid &= ~np.all(delta < minimum_gap, axis=1)
            separation = np.minimum(separation, np.maximum(delta, 0).max(axis=1))
        indices = np.flatnonzero(valid)
        if not len(indices):
            continue
        cells = [coverage_cell(candidates[i], interior) for i in indices]
        priorities = [(int(counts[:, cell[1]].sum()), int(counts[cell])) for cell in cells]
        best = min(priorities)
        indices = [i for i, priority in zip(indices, priorities) if priority == best]
        # Prefer some air between objects; capping the reward avoids a corner-seeking sampler.
        space = np.minimum(separation[indices], 0.06)
        indices = [i for i, distance in zip(indices, space) if distance >= max(space) - 1e-9]
        return candidates[rng.choice(indices)], (batch + 1) * 512
    return None


def stable_on_table(obj, table_force_lower_bound=0.0):
    contact = obj.get("contact_force_n") or {}
    return (
        not obj.get("grasped", False)
        and contact.get("robot_n", 0) < 0.05
        and (
            obj.get("support_contact_n", {}).get("table_support", 0) > 0.02
            or table_force_lower_bound > 0.02
        )
        and speed(obj) < 0.025
    )


class InteractionClutter:
    """Optional task adapter; disabled configurations keep the previous scene."""

    clutter_excluded_categories = frozenset()
    clutter_over_support = False

    def primary_clutter_position(self, specs, anchor, half, rng):
        return anchor + np.asarray([rng.uniform(-0.006, 0.006), rng.uniform(-0.006, 0.006)])

    def clutter_table_bounds(self, placement):
        return np.asarray(placement.table_bounds_xy_m, dtype=float)

    def clutter_uses_panda_reach(self) -> bool:
        return True

    def sample_clutter(self, seed):
        self.clutter_entries = {}
        self.clearing_ids = []
        self.clear_targets = {}
        self.clutter_audit = {}
        self._clutter_audit_time = -1.0
        spec = self.config.get("clutter")
        if not spec:
            return
        rng = self.rng
        pool = OmegaConf.to_container(spec.assets, resolve=True)
        pool = [a for a in pool if a["category"] not in self.clutter_excluded_categories]
        count = rng.randint(*spec["count"])
        functional = rng.choice([a for a in pool if a["functional"]])
        chosen = [functional]
        candidates = [a for a in pool if a["name"] != functional["name"]]
        # Mix families before filling the remaining slots; do not use fixed combinations.
        rng.shuffle(candidates)
        for a in candidates:
            if len(chosen) >= min(4, count):
                break
            if a["category"] not in {b["category"] for b in chosen}:
                chosen.append(a)
        remaining = [a for a in candidates if a["name"] not in {b["name"] for b in chosen}]
        chosen.extend(rng.sample(remaining, count - len(chosen)))
        specs = {e.entity_id: e for e in self.definitions}
        reservations = [
            footprint(e)
            for e in self.definitions
            if e.role != "robot"
            and e.entity_id not in {"panda", "table_support", "ball", "ball0", "gate0"}
        ]
        support, anchor, z, extra_reserved = self.clutter_layout(specs, rng)
        reservations += extra_reserved

        placement = spec.placement
        table = self.clutter_table_bounds(placement)
        interior = np.asarray(
            [table[0] + placement.edge_clearance_m, table[1] - placement.edge_clearance_m]
        )
        sampled = []
        self.clutter_support = support
        self.clutter_anchor = anchor
        oriented = []
        from ruabench.task.shared.quat_math import multiply

        for index, entry in enumerate(chosen):
            yaw_rng = rng if index == 0 else self.rng
            yaw = yaw_rng.uniform(-pi, pi)
            q = multiply((cos(yaw / 2), 0, 0, sin(yaw / 2)), entry["orientation_wxyz"])
            lo, hi = bounds_after(entry["bounds_m"], q)
            oriented.append((index, entry, q, lo, hi))
        # Place large footprints first so later small props can use the remaining interior gaps.
        oriented[1:] = sorted(
            oriented[1:], key=lambda a: float(np.prod(a[4][:2] - a[3][:2])), reverse=True
        )
        # Retry earlier placements, retaining the chosen assets and orientations.
        # A failed greedy placement does not establish that the layout is infeasible.
        for _layout_attempt in range(16):
            self.clutter_entries = {}
            self.clear_targets = {}
            self.clutter_anchor = anchor
            sampled, reason = self._place_clutter_layout(
                oriented,
                rng,
                specs,
                support,
                anchor,
                z,
                interior,
                placement,
                reservations.copy(),
                extra_reserved=extra_reserved,
            )
            if sampled is not None:
                break
        else:
            raise ValueError(reason)
        sampled.sort(key=lambda e: int(e.entity_id.split("_")[-1]))
        item = sampled[0]
        self.clearing_ids = [item.entity_id]
        self.definitions += tuple(sampled)
        self.sampled["interaction_clutter"] = {
            "profile": "interaction_clutter",
            "count": count,
            "table_interior_xy_m": interior.tolist(),
            "edge_clearance_m": float(placement.edge_clearance_m),
            "coverage_cells": [list(coverage_cell(footprint(e)[0], interior)) for e in sampled],
            "functional_id": item.entity_id,
            "support": support,
            "clear_targets_m": self.clear_targets,
            "objects": [
                {
                    "entity_id": e.entity_id,
                    "asset": self.clutter_entries[e.entity_id]["name"],
                    "position_m": list(e.position),
                    "orientation_wxyz": list(e.parameters["initial_orientation_wxyz"]),
                }
                for e in sampled
            ],
        }

    def _place_clutter_layout(
        self,
        oriented,
        rng,
        specs,
        support,
        anchor,
        z,
        interior,
        placement,
        reservations,
        *,
        extra_reserved=(),
    ):
        sampled = []
        uses_panda_reach = self.clutter_uses_panda_reach()
        for index, entry, q, lo, hi in oriented:
            identity = "clutter_" + str(index)
            half = (hi[:2] - lo[:2]) / 2
            center_offset = (hi[:2] + lo[:2]) / 2
            accepted = None
            ignore = {support} if index == 0 and self.clutter_over_support else set()
            core = [
                footprint(e)
                for e in self.definitions
                if e.role != "robot"
                and e.entity_id not in {"panda", "table_support", "ball", "ball0", "gate0"} | ignore
            ]
            placed = [footprint(e) for e in sampled]
            if index > 0:
                accepted = distributed_position(
                    rng,
                    half,
                    interior,
                    reservations,
                    placed,
                    placement.minimum_gap_m,
                    check_panda_reach=uses_panda_reach,
                )
                if accepted is not None:
                    xy, attempts = accepted
                    accepted = (xy - center_offset, attempts)
            else:
                for attempt in range(2000):
                    xy = self.primary_clutter_position(specs, anchor, half, rng)
                    xy = np.clip(xy, interior[0] + half + 0.003, interior[1] - half - 0.003)
                    if self.clutter_over_support and not overlap(
                        (xy, half), footprint(specs[support]), 0.0
                    ):
                        continue
                    root_xy = xy - center_offset
                    if (
                        np.any(xy - half < interior[0])
                        or np.any(xy + half > interior[1])
                        or (uses_panda_reach and dist(root_xy, [-0.56, 0]) + max(half) > 0.82)
                    ):
                        continue
                    if any(overlap((xy, half), other) for other in core + placed):
                        continue
                    accepted = (root_xy, attempt + 1)
                    break
            if accepted is None:
                return None, "cannot pack declared interaction clutter without overlap"
            root_xy, attempts = accepted
            p = deepcopy(entry["entity"]["parameters"])
            rigid_props = dict(p.get("rigid_properties", {}))
            rigid_props.setdefault("enable_ccd", False)
            is_functional = index == 0
            p.update(
                initial_orientation_wxyz=list(q),
                robot_contact=True,
                collider_contacts=is_functional,
                support_contacts=(
                    ["table_support"] + ([support] if support != "table_support" else [])
                    if is_functional
                    else []
                ),
                clutter_bounds_m=entry["bounds_m"],
                allow_sleep=not is_functional,
                passive_contacts=not is_functional,
                solver_position_iteration_count=2 if is_functional else 1,
                solver_velocity_iteration_count=1,
                rigid_properties=rigid_props,
            )
            sampled.append(
                EntitySpec(
                    identity,
                    "movable",
                    entry["entity"]["asset_id"],
                    (
                        float(root_xy[0]),
                        float(root_xy[1]),
                        float((z if index == 0 else 0.8) - lo[2] + 0.0005),
                    ),
                    p,
                )
            )
            if index == 0:
                self.clutter_anchor = xy.copy()
            self.clutter_entries[identity] = {**entry, "attempts": attempts}
            if index == 0:
                # Reserve a supported landing patch before distributing the ordinary clutter.
                obstacles = reservations.copy()
                clear_x_hi = (
                    min(-0.15, interior[1][0] - half[0])
                    if uses_panda_reach
                    else interior[1][0] - half[0]
                )
                for _ in range(4000):
                    xy = np.asarray(
                        [
                            rng.uniform(interior[0][0] + half[0], clear_x_hi),
                            rng.uniform(interior[0][1] + half[1], interior[1][1] - half[1]),
                        ]
                    )
                    if uses_panda_reach and dist(xy, [-0.56, 0]) + max(half) > 0.70:
                        continue
                    if dist(xy, anchor) < 0.18 or any(
                        overlap((xy, half), o, 0.025) for o in obstacles
                    ):
                        continue
                    self.clear_targets[identity] = [
                        float(xy[0] - center_offset[0]),
                        float(xy[1] - center_offset[1]),
                        0.8,
                    ]
                    reservations.append((xy.copy(), half + 0.025))
                    break
                else:
                    return None, "no supported clearance destination for functional clutter"
        return sampled, None

    def clutter_cleared(self, state, name):
        obj = state["entities"][name]
        # Both coplanar table colliders exist in the original room. PhysX can
        # assign most load to the legacy collider, outside the named slab filter.
        colliders = self.config.get("clutter", {}).get("table_colliders", [])
        pairs = [
            pair
            for pair in state.get("contact_pairs", ())
            if any("/Objects/" + name + "/" in path for path in pair)
        ]

        def table_pair(pair):
            return any(path.endswith(table) for path in pair for table in colliders)

        table_only = any(table_pair(pair) for pair in pairs) and all(
            table_pair(pair) or any("/Robot/" in path for path in pair) for pair in pairs
        )
        force = obj.get("contact_force_n") or {}
        # With no third-body contacts, the triangle inequality gives a lower bound on the table
        # resultant: |net contact| - |robot contact|. Keep the same 0.02 N gate.
        lower_bound = (
            max(0, force.get("net_contact_n", 0) - force.get("robot_n", 0)) if table_only else 0
        )
        return (
            stable_on_table(obj, lower_bound)
            and dist(obj["position"][:2], self.clutter_anchor) > 0.14
        )

    def update_clutter(self, state):
        if not getattr(self, "clearing_ids", ()):
            return
        if state["sim_time_s"] - self._clutter_audit_time < 0.099:
            return
        self._clutter_audit_time = state["sim_time_s"]
        self.clutter_audit = {
            "functional_cleared": {n: self.clutter_cleared(state, n) for n in self.clearing_ids},
            "observation_scope": "privileged physics audit; no pixel visibility claim",
        }

    def state_fields(self):
        return {**super().state_fields(), "interaction_clutter": self.clutter_audit}


# Task-local tabletop distractors outside manipulation and wind corridors.


BOUNDS = {
    "clutter_mouse": (
        (-0.05575298623934139, -0.03074240638393649, -7.662514155662437e-05),
        (0.05581412779989434, 0.030743876948890855, 0.03687937750841187),
    ),
    "clutter_stapler": (
        (-0.08682507276535034, -0.02474270761013031, 0.0),
        (0.08682507276535034, 0.02474270761013031, 0.10475807264447212),
    ),
    "clutter_tape_measure": (
        (-0.03100873422796249, -0.030812502750471784, -0.000697707998141169),
        (0.031160597128374525, 0.030661205507785585, 0.032155193447712546),
    ),
    "clutter_game": (
        (-0.030040552839636803, -0.0323500003866362, -3.484720014783793e-18),
        (0.030040552839636803, 0.03235000038663619, 0.022939727993583583),
    ),
    "clutter_car": (
        (-0.03759479668230895, -0.022982432655244238, 0.0),
        (0.03759492592347791, 0.022972980607759746, 0.04267200082540512),
    ),
    "clutter_corrector": (
        (-0.028800000250339512, -0.012081511691212654, -0.004845079034566879),
        (0.02880000025033951, 0.012081511691212654, 0.004845079034566879),
    ),
    "clutter_marker": (
        (-0.03565612503202496, -0.005101546540106761, -0.004247608495217453),
        (0.03565612503202496, 0.005101546540106761, 0.004247608495217453),
    ),
    "clutter_tape": (
        (-0.030031658709049225, -0.029970401898026466, -0.012997466139495373),
        (0.029968341812491417, 0.030029579997062683, 0.012933834455907345),
    ),
    "clutter_teddy": (
        (-0.049679625779390335, -0.0392422154545784, -0.06299999356269836),
        (0.049679625779390335, 0.0392422154545784, 0.06299999356269836),
    ),
    "clutter_figure": (
        (-0.03377874940633774, -0.028958208858966827, -0.06000000052154064),
        (0.03377874940633774, 0.028958208858966827, 0.06000000052154064),
    ),
    "clutter_camera": (
        (-0.03255461775179383, -0.017707708987549784, -8.211636537178157e-06),
        (0.032537357215133234, 0.017712950307520677, 0.046335430221086785),
    ),
    "clutter_can": (
        (-0.029000001028180122, -0.029000001028180122, -0.0729999989271164),
        (0.029000001028180122, 0.029000001028180122, 0.0729999989271164),
    ),
    "clutter_bottle": (
        (-0.017600000192970033, -0.017600000192970033, -0.05610000221580269),
        (0.017600000192970033, 0.017600000192970033, 0.05610000221580269),
    ),
    "clutter_cup_yellow": (
        (-0.03599999658763409, -0.03599999658763409, -0.035999998450279236),
        (0.03599999658763409, 0.03599999658763409, 0.035999998450279236),
    ),
    "clutter_cup_orange": (
        (-0.022628000006079667, -0.023119195946252377, -0.02460879429737958),
        (0.023030400089919575, 0.02286640738626717, 0.02459600584087043),
    ),
}


def lid_wind_clutter_footprint(entity):
    rotation = rotation_matrix(entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
    half = entity.parameters["half_size"]
    return (
        *entity.position[:2],
        *(sum(abs(rotation[i][j]) * half[j] for j in range(3)) for i in range(2)),
    )


def overlaps(a, b, margin=0.015):
    return all(abs(a[i] - b[i]) < a[i + 2] + b[i + 2] + margin for i in range(2))


def add_clutter(entities, rng, task_id, *, reserved=(), allowed=None):
    candidates = [e for e in entities if e.entity_id.startswith("clutter_")]
    if not candidates:
        return tuple(entities), []
    chosen = rng.sample(candidates, rng.randint(5, 8))
    chosen.sort(
        key=lambda e: (
            (BOUNDS[e.entity_id][1][0] - BOUNDS[e.entity_id][0][0])
            * (BOUNDS[e.entity_id][1][1] - BOUNDS[e.entity_id][0][1])
        ),
        reverse=True,
    )
    for packing_attempt in range(32):
        objects = [e for e in entities if not e.entity_id.startswith("clutter_")]
        excluded = {"table_support", "legacy_table_support", "tool", "insert", "lid"}
        reservations = [
            lid_wind_clutter_footprint(e)
            for e in objects
            if e.entity_id not in excluded and "half_size" in e.parameters
        ]
        reservations += list(reserved)
        records = []
        for entity in chosen:
            lo, hi = BOUNDS[entity.entity_id]
            yaw = rng.uniform(-pi, pi)
            c, s = cos(yaw), sin(yaw)
            points = [
                (c * x - s * y, s * x + c * y) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
            ]
            low = [min(p[i] for p in points) for i in range(2)]
            high = [max(p[i] for p in points) for i in range(2)]
            hx, hy = [(high[i] - low[i]) / 2 for i in range(2)]
            ox, oy = [(high[i] + low[i]) / 2 for i in range(2)]
            for _ in range(2000):
                x, y = rng.uniform(-0.38 + hx, 0.38 - hx), rng.uniform(-0.58 + hy, 0.58 - hy)
                rect = (x, y, hx, hy)
                if any(overlaps(rect, other) for other in reservations):
                    continue
                if allowed is not None and not allowed(rect):
                    continue
                position = (x - ox, y - oy, 0.8005 - lo[2])
                q = (cos(yaw / 2), 0, 0, sin(yaw / 2))
                params = {**entity.parameters, "initial_orientation_wxyz": q}
                objects.append(replace(entity, position=position, parameters=params))
                reservations.append(rect)
                records.append(
                    {
                        "entity_id": entity.entity_id,
                        "position_m": list(position),
                        "orientation_wxyz": list(q),
                        "footprint_xy_m": list(rect),
                        "usd_path": params.get("usd_path"),
                    }
                )
                break
            else:
                break
        else:
            return tuple(objects), records
    raise ValueError(f"Cannot place all {len(chosen)} {task_id} distractors without overlap")


# Seeded task-local tabletop distractors; no shared assets are changed.


# Preserve replay of accepted frozen configurations predating decoy_layout.


def layout_clutter(defaults, overrides):
    if unknown := set(overrides) - set(defaults):
        raise ValueError(f"Unknown decoy layout fields: {sorted(unknown)}")
    if OmegaConf.is_config(overrides):
        overrides = OmegaConf.to_container(overrides, resolve=True)
    return SimpleNamespace(**{**defaults, **overrides})


def choose_clutter(entity, rng, used=None):
    choices = entity.parameters.get("asset_choices", ())
    if not choices:
        return entity
    if used is not None:
        choices = [c for c in choices if c["parameters"].get("usd_path") not in used]
        if not choices:
            raise ValueError(f"{entity.entity_id}: not enough distinct distractor assets")
    choice = rng.choice(choices)
    if used is not None:
        used.add(choice["parameters"].get("usd_path"))
    return replace(entity, asset_id=choice["asset_id"], parameters=dict(choice["parameters"]))


def clutter_overlaps(xy, half, boxes, margin=0.012):
    return any(
        all(abs(xy[i] - center[i]) < half[i] + ext[i] + margin for i in (0, 1))
        for center, ext in boxes
    )


def record_clutter(entities):
    return [
        {
            "entity_id": e.entity_id,
            "asset_id": e.asset_id,
            "usd_path": e.parameters.get("usd_path"),
            "position_m": list(e.position),
            "orientation_wxyz": list(e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
            "pose_kind": e.parameters.get("decoy_pose_kind", "upright"),
        }
        for e in entities
    ]


# Compatibility names for existing callers.
_choose = choose_clutter
_layout = layout_clutter
_overlaps = clutter_overlaps
_record = record_clutter
_lid_wind_clutter_footprint = lid_wind_clutter_footprint
