# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).

"""Author independent rust-pickling variants; default invocation only prints a plan.

--check uses memory only. Production requires an explicit --build and --library;
--register separately verifies and registers completed bundles. Neither operation
rewrites baseline bundles or launches Isaac. Geometric and native acceptance are
separate from successful USD authoring.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

from rbench.env.scene.assets import AssetLibrary
from rbench.env.scene.scene_types import EntitySpec
from scripts.build_assets import rust_pickling_assets as baseline
from scripts.build_assets.geometry import author, physx
from scripts.build_assets.package import refresh_dependencies, write_json

ROOT = baseline.ROOT
DESIGNS = {
    "plate": (
        "straight_grip",
        "chamfered_lower_grip",
        "round_corner_lower_grip",
        "waisted_lower_grip",
        "wide_lower_shoulder",
    ),
    "bath": (
        "plain_base",
        "rounded_outer_base",
        "reinforced_rim",
        "external_end_grips",
        "corner_guard_frame",
    ),
    "tray": (
        "plain_shallow",
        "rounded_outer",
        "rolled_rim",
        "external_ears",
        "tapered_stackable",
    ),
    "stand": (
        "continuous_channel",
        "twin_saddles",
        "ribbed_channel",
        "flared_entry",
        "four_foot_channel",
    ),
}
TEXTURES = (
    "fine_grain",
    "coarse_grain",
    "linear_microgrooves",
    "cross_microgrooves",
    "rounded_pebbles",
)
COLORS = ("graphite", "blue", "green", "ivory", "orange")
TEXTURE_SOURCES = {
    "fine_grain": "models/containers/receptacle/surfaces/molded_polymer",
    "coarse_grain": "models/furniture/support_mat/surfaces/grain_rubber",
    "linear_microgrooves": "models/containers/receptacle/surfaces/brushed_metal",
    "cross_microgrooves": "models/furniture/support_mat/surfaces/woven_fabric",
}
TORSIONAL_ATTRIBUTES = {
    "torsional_patch_radius_m": "physxCollision:torsionalPatchRadius",
    "min_torsional_patch_radius_m": "physxCollision:minTorsionalPatchRadius",
}
TRAY_INNER_HALF_M = 0.200
TRAY_WALL_THICKNESS_M = 0.008


def prism(ring, limits, axes=(0, 1, 2)):
    """Closed convex extrusion; ring is CCW in its two-dimensional plane."""
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(ring, ring[1:] + ring[:1]))
    if area < 0:
        ring = list(reversed(ring))
    n = len(ring)
    points = []
    for depth in limits:
        for u, v in ring:
            point = [0.0] * 3
            for axis, value in zip(axes, (u, v, depth)):
                point[axis] = value
            points.append(point)
    faces = [list(reversed(range(n))), list(range(n, 2 * n))]
    faces += [[i, (i + 1) % n, (i + 1) % n + n, i + n] for i in range(n)]
    inversions = sum(axes[i] > axes[j] for i in range(3) for j in range(i + 1, 3))
    if inversions % 2:
        faces = [list(reversed(face)) for face in faces]
    return {"points": points, "faces": faces, "collision_approximation": "convexHull"}


def box_mesh(item):
    p, h = item["position"], item["half_size"]
    assert item.get("shape", "box") == "box"
    assert item.get("orientation_wxyz", [1, 0, 0, 0]) == [1, 0, 0, 0]
    return prism(
        [
            (p[0] - h[0], p[1] - h[1]),
            (p[0] + h[0], p[1] - h[1]),
            (p[0] + h[0], p[1] + h[1]),
            (p[0] - h[0], p[1] + h[1]),
        ],
        (p[2] - h[2], p[2] + h[2]),
    )


def integrate(mesh, density):
    """Signed tetrahedron integrals: mass, first moment, second raw moment."""
    points = np.asarray(mesh["points"], dtype=float)
    mass, first, second = 0.0, np.zeros(3), np.zeros((3, 3))
    for face in mesh["faces"]:
        for i in range(1, len(face) - 1):
            vertices = points[[face[0], face[i], face[i + 1]]]
            a, b, c = vertices
            m = density * np.dot(a, np.cross(b, c)) / 6
            total = vertices.sum(axis=0)
            mass += m
            first += m * total / 4
            second += m * (np.outer(total, total) + vertices.T @ vertices) / 20
    assert mass > 0
    return mass, first, second


@dataclass
class Definition:
    """Mesh overrides use Model-local vertices, not the part's translated frame.

    A future USD writer must subtract the corresponding part position before
    placing these points beneath that part Xform. Box bounds in parameters are
    not replacement colliders for a shaped piece.
    """

    family: str
    design: str
    role: str
    parameters: dict
    geometry: dict
    functions: list
    meshes: dict = field(default_factory=dict)
    finish_parts: list = field(default_factory=list)

    @property
    def parts(self):
        return self.parameters["parts"]

    def remove(self, *names):
        self.parts[:] = [part for part in self.parts if part["name"] not in names]

    def box(self, name, half, center):
        self.parts.append(baseline.p(name, half, center))
        self.finish_parts.append(name)

    def solid(self, name, mesh):
        points = np.asarray(mesh["points"])
        lo, hi = points.min(axis=0), points.max(axis=0)
        self.box(name, ((hi - lo) / 2).tolist(), ((hi + lo) / 2).tolist())
        self.meshes[name] = mesh

    def mesh(self, part):
        return self.meshes.get(part["name"]) or box_mesh(part)

    def physical(self):
        return [part for part in self.parts if part.get("collision", True)]


def plate_design(result):
    design = result.design
    if design == "straight_grip":
        result.finish_parts = ["handle"]
        return
    original_handle = copy.deepcopy(next(part for part in result.parts if part["name"] == "handle"))
    result.remove("handle")
    upper_handle = copy.deepcopy(original_handle)
    upper_handle.update(half_size=[0.0175, 0.012, 0.0275], position=[0, 0, 0.2025])
    result.parts.append(upper_handle)
    result.finish_parts.append("handle")
    rings = []
    if design == "chamfered_lower_grip":
        rings = [
            [
                (-0.0105, 0.110),
                (0.0105, 0.110),
                (0.0175, 0.117),
                (0.0175, 0.168),
                (0.0105, 0.175),
                (-0.0105, 0.175),
                (-0.0175, 0.168),
                (-0.0175, 0.117),
            ]
        ]
    elif design == "round_corner_lower_grip":
        ring = [(-0.0175, 0.175)]
        for cx, start in ((-0.0075, math.pi), (0.0075, 1.5 * math.pi)):
            ring += [
                (cx + 0.010 * math.cos(t), 0.120 + 0.010 * math.sin(t))
                for t in np.linspace(start, start + math.pi / 2, 7)
            ]
        ring += [(0.0175, 0.175)]
        rings = [ring]
    elif design == "waisted_lower_grip":
        profile = ((0.110, 0.0175), (0.135, 0.012), (0.150, 0.012), (0.175, 0.0175))
        rings = [
            [(-a, z0), (a, z0), (b, z1), (-b, z1)] for (z0, a), (z1, b) in zip(profile, profile[1:])
        ]
    elif design == "wide_lower_shoulder":
        rings = [
            [
                (-0.022, 0.110),
                (0.022, 0.110),
                (0.022, 0.130),
                (0.0175, 0.175),
                (-0.0175, 0.175),
                (-0.022, 0.130),
            ]
        ]
    for i, ring in enumerate(rings):
        result.solid(f"handle_lower_{i}", prism(ring, (-0.012, 0.012), (0, 2, 1)))
        result.parts[-1].update(
            physics_material=copy.deepcopy(original_handle["physics_material"]),
            color=original_handle["color"].copy(),
            **{key: original_handle[key] for key in TORSIONAL_ATTRIBUTES if key in original_handle},
        )


def outer_ring(result, prefix, inner, width, low, high, rounded=False):
    """Four wall strips plus convex corner sectors, all outside the inner rectangle."""
    x, y = inner
    for sign in (-1, 1):
        result.box(
            f"{prefix}_x_{sign:+}",
            (width / 2, y, (high - low) / 2),
            (sign * (x + width / 2), 0, (low + high) / 2),
        )
        result.box(
            f"{prefix}_y_{sign:+}",
            (x, width / 2, (high - low) / 2),
            (0, sign * (y + width / 2), (low + high) / 2),
        )
    for ix, iy in product((-1, 1), repeat=2):
        if rounded:
            ring = [(ix * x, iy * y)] + [
                (ix * (x + width * math.cos(t)), iy * (y + width * math.sin(t)))
                for t in np.linspace(0, math.pi / 2, 9)
            ]
            result.solid(f"{prefix}_corner_{ix:+}_{iy:+}", prism(ring, (low, high)))
        else:
            result.box(
                f"{prefix}_corner_{ix:+}_{iy:+}",
                (width / 2, width / 2, (high - low) / 2),
                (ix * (x + width / 2), iy * (y + width / 2), (low + high) / 2),
            )


def bath_design(result):
    design = result.design
    if design in {"plain_base", "rounded_outer_base"}:
        outer_ring(
            result,
            "base_trim",
            (0.198, 0.118),
            0.012,
            0,
            0.014,
            rounded=design == "rounded_outer_base",
        )
    elif design == "reinforced_rim":
        outer_ring(result, "rim_trim", (0.198, 0.118), 0.010, 0.244, 0.256)
    elif design == "external_end_grips":
        for sign in (-1, 1):
            for y in (-0.035, 0.035):
                result.box(
                    f"grip_mount_{sign:+}_{y:+}", (0.010, 0.006, 0.006), (sign * 0.208, y, 0.193)
                )
            result.box(f"grip_bridge_{sign:+}", (0.004, 0.041, 0.006), (sign * 0.214, 0, 0.193))
    else:
        outer_ring(result, "guard_base", (0.198, 0.118), 0.008, 0, 0.012)
        for ix, iy in product((-1, 1), repeat=2):
            result.box(
                f"guard_{ix:+}_{iy:+}", (0.004, 0.004, 0.122), (ix * 0.202, iy * 0.122, 0.134)
            )


def tray_design(result):
    design = result.design
    inner = TRAY_INNER_HALF_M
    outer = inner + TRAY_WALL_THICKNESS_M
    # Shared receiving space is square; only exterior trim differs by design.
    assert math.isclose(result.geometry["inner_width_m"], 2 * inner)
    assert math.isclose(result.geometry["inner_depth_m"], 2 * inner)
    result.finish_parts = [p["name"] for p in result.parts if p["name"] != "floor"]
    if design == "rounded_outer":
        result.remove("wall_left", "wall_right", "wall_front", "wall_back")
        result.finish_parts.clear()
        outer_ring(
            result, "wall", (inner, inner), TRAY_WALL_THICKNESS_M, 0.008, 0.043, rounded=True
        )
    elif design == "rolled_rim":
        outer_ring(result, "rim", (outer, outer), 0.010, 0.038, 0.043, rounded=True)
    elif design == "external_ears":
        for sign in (-1, 1):
            result.box(f"ear_{sign:+}", (0.009, 0.025, 0.004), (sign * (outer + 0.009), 0, 0.035))
    elif design == "tapered_stackable":
        result.remove("wall_left", "wall_right", "wall_front", "wall_back")
        result.finish_parts.clear()
        for sign in (-1, 1):
            ring = [
                (sign * x, z)
                for x, z in (
                    (inner, 0.008),
                    (outer, 0.008),
                    (outer + 0.006, 0.043),
                    (inner + 0.006, 0.043),
                )
            ]
            result.solid(
                f"wall_x_{sign:+}", prism(ring, (-outer - 0.006, outer + 0.006), (0, 2, 1))
            )
            ring = [
                (sign * y, z)
                for y, z in (
                    (inner, 0.008),
                    (outer, 0.008),
                    (outer + 0.006, 0.043),
                    (inner + 0.006, 0.043),
                )
            ]
            result.solid(
                f"wall_y_{sign:+}", prism(ring, (-inner - 0.006, inner + 0.006), (1, 2, 0))
            )
        outer_ring(result, "stack_stop", (outer, outer), 0.004, 0.012, 0.016)


def stand_design(result):
    design = result.design
    result.finish_parts = [p["name"] for p in result.parts]
    if design == "twin_saddles":
        result.remove("front_rail", "back_rail")
        result.finish_parts = ["base"]
        for ix, iy in product((-1, 1), repeat=2):
            result.box(
                f"saddle_{ix:+}_{iy:+}", (0.020, 0.008, 0.020), (ix * 0.075, iy * 0.016, 0.032)
            )
    elif design == "ribbed_channel":
        for ix, sign in product((-1, 0, 1), (-1, 1)):
            ring = [(sign * 0.024, 0.012), (sign * 0.055, 0.012), (sign * 0.024, 0.045)]
            result.solid(
                f"rib_{ix:+}_{sign:+}",
                prism(ring, (ix * 0.09 - 0.004, ix * 0.09 + 0.004), (1, 2, 0)),
            )
    elif design == "flared_entry":
        result.remove("front_rail", "back_rail")
        result.finish_parts = ["base"]
        for sign in (-1, 1):
            result.box(f"rail_{sign:+}", (0.132, 0.008, 0.015), (0, sign * 0.016, 0.027))
            ring = [
                (sign * y, z)
                for y, z in ((0.008, 0.042), (0.024, 0.042), (0.028, 0.052), (0.012, 0.052))
            ]
            result.solid(f"entry_{sign:+}", prism(ring, (-0.132, 0.132), (1, 2, 0)))
    elif design == "four_foot_channel":
        result.remove("base")
        result.finish_parts.remove("base")
        result.box("base", (0.145, 0.065, 0.003), (0, 0, 0.009))
        for ix, iy in product((-1, 1), repeat=2):
            result.box(
                f"foot_{ix:+}_{iy:+}", (0.015, 0.015, 0.003), (ix * 0.120, iy * 0.045, 0.003)
            )


def mass_properties(result):
    totals = [
        integrate(
            result.mesh(part),
            baseline.HANDLE_DENSITY
            if part["name"].startswith("handle") and part["name"] != "handle_neck"
            else baseline.STEEL_DENSITY,
        )
        for part in result.physical()
    ]
    mass = math.fsum(value[0] for value in totals)
    center = sum((value[1] for value in totals), np.zeros(3)) / mass
    raw = sum((value[2] for value in totals), np.zeros((3, 3)))
    central = raw - mass * np.outer(center, center)
    tensor = np.trace(central) * np.eye(3) - central
    assert np.max(np.abs(tensor - np.diag(np.diag(tensor)))) < 1e-12
    center[np.abs(center) < 1e-14] = 0
    return {
        "mass_kg": mass,
        "center_of_mass_m": center.tolist(),
        "inertia_diagonal_kg_m2": np.diag(tensor).tolist(),
        "principal_axes_wxyz": [1, 0, 0, 0],
        "method": "Closed-polyhedron uniform-density volume integrals; steel 7850, plastic handle 1000 kg/m3",
    }


def design_definition(family, design):
    if design not in DESIGNS[family]:
        raise ValueError((family, design))
    role, parameters, geometry, functions = copy.deepcopy(getattr(baseline, family)())
    result = Definition(family, design, role, parameters, geometry, functions)
    globals()[family + "_design"](result)
    # USD identifiers cannot contain punctuation; sanitize only new part names.
    for part in result.parts:
        old = part["name"]
        new = old.replace("+", "p").replace("-", "m").replace(".", "d")
        part["name"] = new
        if old in result.meshes:
            result.meshes[new] = result.meshes.pop(old)
        result.finish_parts = [new if name == old else name for name in result.finish_parts]
    points = np.concatenate([np.asarray(result.mesh(part)["points"]) for part in result.physical()])
    lo, hi = points.min(axis=0), points.max(axis=0)
    result.geometry.update(
        bounds_min_m=lo.tolist(),
        bounds_max_m=hi.tolist(),
        bounds_center_m=((hi + lo) / 2).tolist(),
        bounds_half_size_m=((hi - lo) / 2).tolist(),
    )
    result.parameters["half_size"] = (
        ((hi - lo) / 2).tolist() if family != "plate" else [0.124, 0.012, 0.23]
    )
    if family == "plate":
        result.geometry["mass_properties"] = mass_properties(result)
        result.geometry["mass_integration"] = {
            "method": result.geometry["mass_properties"]["method"],
            "steel_density_kg_m3": baseline.STEEL_DENSITY,
            "handle_density_kg_m3": baseline.HANDLE_DENSITY,
            "counted_collision_solids": len(result.physical()),
            "excluded": "Noncolliding metal duplicates, enhanced rust relief and bubbles",
        }
        result.geometry["protected_grip_band_m"] = {
            "x": [-0.0175, 0.0175],
            "y": [-0.012, 0.012],
            "z": [0.175, 0.230],
        }
        result.parameters.update(
            {
                key: value
                for key, value in result.geometry["mass_properties"].items()
                if key != "method"
            }
        )
    result.geometry["finish_scope"] = {
        "plate": "Handle only; no reactive metal, rust, frame or bubbles",
        "bath": "Added exterior trim only; unchanged glass, liquid and 12 glass edge lines",
        "tray": "Exterior wall faces and added rim/ears only; neutral inner walls and floor",
        "stand": "Exterior support surfaces; unchanged physical friction",
    }[family]
    return result


def combinations():
    for family, designs in DESIGNS.items():
        for design, texture, color in product(
            designs, ("clear",) if family == "bath" else TEXTURES, COLORS
        ):
            variant = f"{design}_{texture}_{color}"
            name = "rust_pickling_" + family
            category = "objects" if family == "plate" else "containers"
            yield {
                "family": name,
                "design": design,
                "texture": texture,
                "color": color,
                "variant": variant,
                "asset": f"{name}_{variant}@1",
                "bundle": f"models/{category}/{name}/variants/{variant}/v1",
            }


def catalogue_plan(*, library=None, bath_version=None):
    """Plan logical selectors separately from retained physical asset versions.

    A target library with all 26 bath-v2 bundles selects v2 while retaining v1
    identities. Partial/test libraries continue to select their v1 definitions.
    """
    library = ROOT / "assets" if library is None else Path(library).resolve()
    original_entries = list(combinations())
    bath_bundles = [
        row["bundle"] for row in original_entries if row["family"] == "rust_pickling_bath"
    ]
    bath_bundles.append("models/containers/rust_pickling_bath/variants/baseline/v1")
    if bath_version is None:
        bath_version = (
            2
            if all(
                (library / Path(bundle).parent / "v2/asset.json").is_file()
                for bundle in bath_bundles
            )
            else 1
        )
    if bath_version not in (1, 2):
        raise ValueError("Supported bath catalogue versions are 1 and 2")
    entries = copy.deepcopy(original_entries)
    if bath_version == 2:
        for row in entries:
            if row["family"] == "rust_pickling_bath":
                row["asset"] = row["asset"].rsplit("@", 1)[0] + "@2"
                row["bundle"] = str(Path(row["bundle"]).parent / "v2")
    families = {}
    for short, designs in DESIGNS.items():
        name = "rust_pickling_" + short
        selected = [entry for entry in entries if entry["family"] == name]
        families[name] = {
            "root": selected[0]["bundle"].split("/variants/")[0],
            "designs": list(designs),
            "textures": ["clear"] if short == "bath" else list(TEXTURES),
            "colors": list(COLORS),
            "assets": {entry["variant"]: {"asset": entry["asset"]} for entry in selected},
        }
    baseline_entries = {}
    for short in DESIGNS:
        category = "objects" if short == "plate" else "containers"
        version = bath_version if short == "bath" else 1
        bundle = f"models/{category}/rust_pickling_{short}/variants/baseline/v{version}"
        manifest = json.loads((ROOT / "assets" / bundle / "asset.json").read_text())
        key = f"{manifest['asset_id']}@{manifest['version']}"
        baseline_entries[key] = {"asset": key, "bundle": bundle}
    asset_entries = {
        entry["asset"]: {key: entry[key] for key in ("asset", "bundle")} for entry in entries
    }
    asset_entries.update(baseline_entries)
    historical_entries = {}
    if bath_version == 2:
        historical_entries = {
            row["asset"]: {key: row[key] for key in ("asset", "bundle")}
            for row in original_entries
            if row["family"] == "rust_pickling_bath"
        }
        historical_entries["rust_pickling_bath_baseline@1"] = {
            "asset": "rust_pickling_bath_baseline@1",
            "bundle": "models/containers/rust_pickling_bath/variants/baseline/v1",
        }
        asset_entries.update(historical_entries)
    registry_entries = {
        key: {
            "bundle": entry["bundle"],
            "category": "object" if "/objects/" in entry["bundle"] else "container",
            "version": int(key.rsplit("@", 1)[1]),
        }
        for key, entry in asset_entries.items()
    }
    assert len(asset_entries) == len(registry_entries) == 404 + len(historical_entries)
    return {
        "planned_new_combinations": len(entries),
        "retained_baseline_bundles": 4,
        "planned_total_bundles": len(asset_entries),
        "historical_version_bundles": len(historical_entries),
        "bath_selected_version": bath_version,
        "historical_version_assets": historical_entries,
        "families": families,
        "retained_baseline_assets": baseline_entries,
        "manufactured_assets_additions": asset_entries,
        "registry_additions": registry_entries,
        "registration_order": [
            "verify each produced bundle",
            "register 400 logical combinations and four baseline selectors; retain historical version identities",
            "synchronize manufactured_assets and manufactured_designs",
            "build_asset_index; then --check",
        ],
        "production_status": "not_generated; in-memory preparation only",
    }


def pebble_normals(size=128):
    """Deterministic rounded-grain microrelief; no image or asset file is written."""
    y, x = np.mgrid[:size, :size] / size
    height = np.zeros((size, size))
    rng = np.random.default_rng(80)
    for cy, cx in product(np.arange(0.06, 1, 0.125), repeat=2):
        cy, cx = np.asarray((cy, cx)) + rng.uniform(-0.024, 0.024, 2)
        radius = rng.uniform(0.025, 0.042)
        r2 = ((x - cx) ** 2 + (y - cy) ** 2) / radius**2
        height = np.maximum(height, np.sqrt(np.maximum(0, 1 - r2)))
    dy, dx = np.gradient(height)
    normal = np.stack((-dx, -dy, np.full_like(dx, 0.65)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    return np.uint8(np.clip((normal + 1) * 127.5, 0, 255))


def check_design(result):
    names = [part["name"] for part in result.parts]
    assert len(names) == len(set(names))
    assert set(result.finish_parts).issubset(names)
    for part in result.physical():
        mesh = result.mesh(part)
        points = np.asarray(mesh["points"])
        assert integrate(mesh, 1)[0] > 0
        # All authored pieces must be convex, so future convexHull collision is faithful.
        for face in mesh["faces"]:
            a, b, c = points[face[:3]]
            normal = np.cross(b - a, c - a)
            assert np.max((points - a) @ normal) < 1e-12, part["name"]
    if result.family == "plate":
        original = baseline.plate()[1]
        assert result.geometry["target_width_m"] == 0.24
        assert result.geometry["target_height_m"] == 0.16
        assert result.geometry["thickness_m"] == 0.002
        current = {part["name"]: part for part in result.parts}
        for part in original["parts"]:
            if part["name"] != "handle":
                assert current[part["name"]] == part
        assert result.parameters["grasp_local_offset_m"] == [0, 0, 0.25]
        grip = current["handle"]
        baseline_grip = next(part for part in original["parts"] if part["name"] == "handle")
        for key in ("physics_material", "contact_offset_m"):
            assert grip[key] == baseline_grip[key]
        for key in TORSIONAL_ATTRIBUTES:
            assert grip.get(key) == baseline_grip.get(key)
        assert grip["half_size"][:2] == [0.0175, 0.012]
        assert math.isclose(grip["position"][2] + grip["half_size"][2], 0.230)
        assert grip["position"][2] - grip["half_size"][2] <= 0.175 + 1e-12
    else:
        # AABB clearance is conservative for our convex exterior pieces.
        if result.family == "bath":
            low, high = [-0.190, -0.110, 0.006], [0.190, 0.110, 0.256]
        elif result.family == "tray":
            low = [-TRAY_INNER_HALF_M, -TRAY_INNER_HALF_M, 0.008]
            high = [TRAY_INNER_HALF_M, TRAY_INNER_HALF_M, 0.043]
        else:
            low, high = [-0.124, -0.008, 0.012], [0.124, 0.008, 0.052]
        for part in result.physical():
            points = np.asarray(result.mesh(part)["points"])
            overlap = np.minimum(points.max(axis=0), high) - np.maximum(points.min(axis=0), low)
            assert not np.all(overlap > 1e-12), part["name"]
    signature = hashlib.sha256(
        json.dumps([result.mesh(part) for part in result.physical()], sort_keys=True).encode()
    ).hexdigest()
    return {
        "design": result.design,
        "collision_solids": len(result.physical()),
        "convex_mesh_pieces": len(result.meshes),
        "geometry_signature": signature,
        "protected_functional_space": "passed",
        "bounds_min_m": result.geometry["bounds_min_m"],
        "bounds_max_m": result.geometry["bounds_max_m"],
        **(
            {"mass_properties": result.geometry["mass_properties"]}
            if result.family == "plate"
            else {}
        ),
    }


def check_all():
    report = {}
    for family, designs in DESIGNS.items():
        report[family] = [check_design(design_definition(family, design)) for design in designs]
        assert len({entry["geometry_signature"] for entry in report[family]}) == 5
    actual = report["plate"][0]["mass_properties"]
    expected = baseline.box_mass_properties(baseline.plate()[1]["parts"])[0]
    for key in ("mass_kg", "center_of_mass_m", "inertia_diagonal_kg_m2"):
        assert np.allclose(actual[key], expected[key], rtol=1e-10, atol=1e-12), key
    textures = {}
    for texture, prefix in TEXTURE_SOURCES.items():
        path = ROOT / "assets" / (prefix + "_normal.png")
        normals = np.asarray(Image.open(path).convert("RGB"))
        assert normals[:, :, :2].std() > 0
        assert (ROOT / "assets" / (prefix + "_roughness.png")).is_file()
        textures[texture] = hashlib.sha256(normals.tobytes()).hexdigest()
    textures["rounded_pebbles"] = hashlib.sha256(pebble_normals().tobytes()).hexdigest()
    assert len(set(textures.values())) == 5
    assert len(list(combinations())) == 400
    return {
        "passed": True,
        "designs": report,
        "texture_pattern_signatures": textures,
        "planned_new_combinations": 400,
        "retained_baselines": 4,
        "asset_files_written": 0,
        "catalogue_files_written": 0,
        "not_checked": [
            "USD production and bindings",
            "rendered design/texture visibility",
            "native contact and complete path for each design",
            "human review",
        ],
    }


def variant_record(family, design, texture, color):
    for record in combinations():
        if (record["family"], record["design"], record["texture"], record["color"]) == (
            "rust_pickling_" + family,
            design,
            texture,
            color,
        ):
            return record
    raise ValueError(f"Unsupported combination: {family}/{design}/{texture}/{color}")


def copy_resource(source, library):
    """Reuse package-relative dependencies, copying only into a distinct library."""
    source, library = Path(source).resolve(), Path(library).resolve()
    destination = library / source.relative_to(ROOT / "assets")
    if destination == source:
        return source
    if destination.exists() and destination.read_bytes() != source.read_bytes():
        raise ValueError(f"Refusing to replace a different shared resource: {destination}")
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    return destination


def texture_resources(texture, library):
    if texture == "clear":
        return {}
    if texture in TEXTURE_SOURCES:
        return {
            channel: copy_resource(
                ROOT / "assets" / (TEXTURE_SOURCES[texture] + f"_{channel}.png"), library
            )
            for channel in ("normal", "roughness")
        }
    if texture != "rounded_pebbles":
        raise ValueError(texture)
    folder = Path(library) / "shared/textures/rust_pickling"
    folder.mkdir(parents=True, exist_ok=True)
    images = {"normal": pebble_normals(256), "roughness": np.full((256, 256), 158, dtype=np.uint8)}
    result = {}
    for channel, pixels in images.items():
        target = folder / f"rounded_pebbles_{channel}.png"
        if target.exists():
            if not np.array_equal(np.asarray(Image.open(target)), pixels):
                raise ValueError(f"Refusing to replace different procedural texture: {target}")
        else:
            Image.fromarray(pixels).save(target)
        result[channel] = target
    return result


def face_normals(points, faces):
    """Outward hard-edge normals for every corner of a planar polygon."""
    points = np.asarray(points, float)
    normals = []
    for face in faces:
        vertices = points[face]
        normal = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
        length = np.linalg.norm(normal)
        if not np.isfinite(length) or length <= 1e-12:
            raise ValueError("Cannot author a normal for a degenerate face")
        normal /= length
        if np.max(np.abs((vertices - vertices[0]) @ normal)) > 1e-8:
            raise ValueError("Replacement mesh face is not planar")
        normals.extend(Gf.Vec3f(*normal) for _ in face)
    return normals


def author_face_normals(mesh, data):
    mesh.CreateNormalsAttr(face_normals(data["points"], data["faces"]))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)


def repeat_texture(texture):
    # Physical-scale UVs intentionally extend beyond 0..1. PNGs have no wrap
    # metadata, so UsdUVTexture's default useMetadata would fall back to black.
    for axis in ("wrapS", "wrapT"):
        texture.CreateInput(axis, Sdf.ValueTypeNames.Token).Set("repeat")


def replace_mesh(stage, definition, part):
    """Write exact convex geometry and restore contact/material bindings."""
    name = part["name"]
    base = "/Model/" + name
    path = base + "/geometry"
    data = definition.mesh(part)
    points = np.asarray(data["points"], float) - np.asarray(part["position"], float)
    stage.RemovePrim(path)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*point) for point in points])
    mesh.CreateFaceVertexCountsAttr([len(face) for face in data["faces"]])
    mesh.CreateFaceVertexIndicesAttr([index for face in data["faces"] for index in face])
    mesh.CreateSubdivisionSchemeAttr("none")
    author_face_normals(mesh, data)
    # Face-varying planar UVs have a fixed physical scale, independent of design.
    uv = []
    model_points = np.asarray(data["points"])
    for face in data["faces"]:
        a, b, c = model_points[face[:3]]
        axis = int(np.argmax(np.abs(np.cross(b - a, c - a))))
        axes = [i for i in range(3) if i != axis]
        uv.extend(Gf.Vec2f(*(point[axes] / 0.06)) for point in model_points[face])
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    ).Set(uv)
    material = UsdShade.Material(stage.GetPrimAtPath(base + "/Material"))
    binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
    binding.Bind(material)
    if part.get("collision", True):
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        binding.Bind(material, materialPurpose="physics")
        physx(
            mesh.GetPrim(),
            "PhysxCollisionAPI",
            {
                "physxCollision:contactOffset": (
                    Sdf.ValueTypeNames.Float,
                    part.get("contact_offset_m", 0.0005),
                ),
                "physxCollision:restOffset": (Sdf.ValueTypeNames.Float, 0.0),
                **{
                    attribute: (Sdf.ValueTypeNames.Float, part[key])
                    for key, attribute in TORSIONAL_ATTRIBUTES.items()
                    if key in part
                },
            },
        )
    return mesh


def finish_material(stage, folder, texture, color, resources):
    palette = yaml.safe_load(
        (ROOT / "assets/catalog/warehouse/manufactured_designs.yaml").read_text()
    )["colors"]
    material = UsdShade.Material.Define(stage, "/Model/VariantFinish")
    shader = UsdShade.Shader.Define(stage, "/Model/VariantFinish/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*palette[color]))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
    if texture != "clear":
        reader = UsdShade.Shader.Define(stage, "/Model/VariantFinish/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        for channel, source in resources.items():
            tex = UsdShade.Shader.Define(stage, "/Model/VariantFinish/" + channel)
            tex.CreateIdAttr("UsdUVTexture")
            repeat_texture(tex)
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(os.path.relpath(source, folder))
            )
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                reader.ConnectableAPI(), "result"
            )
            output = "rgb" if channel == "normal" else "r"
            value_type = (
                Sdf.ValueTypeNames.Float3 if channel == "normal" else Sdf.ValueTypeNames.Float
            )
            if channel == "normal":
                # Decode original normalized source tangent vectors; visual texture does not alter friction.
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
                tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
            tex.CreateOutput(output, value_type)
            shader.CreateInput(
                channel, Sdf.ValueTypeNames.Normal3f if channel == "normal" else value_type
            ).ConnectToSource(tex.ConnectableAPI(), output)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def exterior_faces(data):
    """Select outer tray walls and top rims, leaving inward-facing walls neutral."""
    points = np.asarray(data["points"])
    selected = []
    for index, face in enumerate(data["faces"]):
        vertices = points[face]
        normal = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
        normal /= np.linalg.norm(normal)
        center = vertices.mean(axis=0)
        if normal[2] > 0.5 or np.dot(normal[:2], center[:2]) > 1e-9:
            selected.append(index)
    return selected


def verify_variant(folder, definition):
    stage = baseline.check_usd(folder / "asset.usd")
    cache = UsdGeom.XformCache()
    colliders = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(colliders) == len(definition.physical())
    for part in definition.physical():
        prim = stage.GetPrimAtPath("/Model/" + part["name"] + "/geometry")
        assert prim.HasAPI(UsdPhysics.CollisionAPI)
        if part["name"] in definition.meshes or part["name"] in definition.finish_parts:
            mesh = UsdGeom.Mesh(prim)
            transform = cache.GetLocalToWorldTransform(prim)
            points = [transform.Transform(Gf.Vec3d(*p)) for p in mesh.GetPointsAttr().Get()]
            assert np.allclose(points, definition.mesh(part)["points"], atol=2e-8, rtol=0)
            expected_faces = definition.mesh(part)["faces"]
            assert list(mesh.GetFaceVertexCountsAttr().Get()) == [
                len(face) for face in expected_faces
            ]
            assert list(mesh.GetFaceVertexIndicesAttr().Get()) == [
                index for face in expected_faces for index in face
            ]
            assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "convexHull"
            uv = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
            assert len(uv.Get()) == len(mesh.GetFaceVertexIndicesAttr().Get())
            assert mesh.GetNormalsInterpolation() == UsdGeom.Tokens.faceVarying
            assert np.allclose(
                mesh.GetNormalsAttr().Get(),
                face_normals(definition.mesh(part)["points"], expected_faces),
                atol=1e-6,
                rtol=0,
            )
        physics_mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
        expected = part.get("physics_material", {"static_friction": 1, "dynamic_friction": 1})
        physics = UsdPhysics.MaterialAPI(physics_mat.GetPrim())
        assert math.isclose(
            physics.GetStaticFrictionAttr().Get(), expected["static_friction"], rel_tol=1e-6
        )
        assert math.isclose(
            physics.GetDynamicFrictionAttr().Get(), expected["dynamic_friction"], rel_tol=1e-6
        )
        assert math.isclose(
            physics.GetRestitutionAttr().Get(),
            expected.get("restitution", 0),
            rel_tol=1e-6,
            abs_tol=1e-8,
        )
        assert math.isclose(
            prim.GetAttribute("physxCollision:contactOffset").Get(),
            part["contact_offset_m"],
            rel_tol=1e-6,
        )
        for key, attribute in TORSIONAL_ATTRIBUTES.items():
            if key in part:
                assert math.isclose(prim.GetAttribute(attribute).Get(), part[key], rel_tol=1e-6)
    if definition.family == "plate":
        api = UsdPhysics.MassAPI(stage.GetDefaultPrim())
        assert math.isclose(api.GetMassAttr().Get(), definition.parameters["mass_kg"], rel_tol=1e-6)
        assert np.allclose(
            api.GetCenterOfMassAttr().Get(), definition.parameters["center_of_mass_m"], atol=1e-8
        )
        assert np.allclose(
            api.GetDiagonalInertiaAttr().Get(),
            definition.parameters["inertia_diagonal_kg_m2"],
            rtol=1e-6,
        )
        baseline.verify_rust_geometry(stage)
    if definition.family == "tray":
        for part in definition.parts:
            if part["name"] not in definition.finish_parts:
                continue
            subset = UsdGeom.Subset(
                stage.GetPrimAtPath("/Model/" + part["name"] + "/geometry/exterior_finish")
            )
            assert list(subset.GetIndicesAttr().Get()) == exterior_faces(definition.mesh(part))
        floor = stage.GetPrimAtPath("/Model/floor/geometry")
        material, _ = UsdShade.MaterialBindingAPI(floor).ComputeBoundMaterial()
        assert str(material.GetPath()) == "/Model/floor/Material"
    for channel in ("normal", "roughness"):
        texture = UsdShade.Shader(stage.GetPrimAtPath("/Model/VariantFinish/" + channel))
        if texture:
            assert all(texture.GetInput(axis).Get() == "repeat" for axis in ("wrapS", "wrapT"))
            if channel == "normal":
                assert texture.GetInput("sourceColorSpace").Get() == "raw"
                assert tuple(texture.GetInput("scale").Get()) == (2, 2, 2, 1)
                assert tuple(texture.GetInput("bias").Get()) == (-1, -1, -1, 0)
    return {
        "usd_open": True,
        "dependencies_resolved": True,
        "collision_shapes": len(colliders),
        "exact_mesh_coordinates": True,
        "physics_materials_preserved": True,
        "explicit_hard_edge_normals": True,
        "texture_wrap": "repeat when textured",
        "torsional_patch_parts": [
            part["name"]
            for part in definition.physical()
            if any(key in part for key in TORSIONAL_ATTRIBUTES)
        ],
        "texture_uv_and_bindings": "authored; native appearance not reviewed",
        "gpu_contact_test": "not_run",
        "human_review": "not_checked",
    }


def build_variant(family, design, texture, color, *, library, version=1):
    """Create one new bundle; refuse existing destinations including every baseline."""
    library = Path(library).resolve()
    record = variant_record(family, design, texture, color)
    folder = library / record["bundle"]
    if version == 2:
        if family != "bath":
            raise ValueError("Optical-clearance v2 applies only to bath variants")
        return baseline.build_bath_clearance(folder)
    if version != 1:
        raise ValueError("Supported variant versions are 1 and bath-only 2")
    if folder.exists():
        raise FileExistsError(f"Create a new asset version instead of overwriting: {folder}")
    definition = design_definition(family, design)
    check_design(definition)
    resources = texture_resources(texture, library)
    folder.mkdir(parents=True)
    stage = author(
        folder / "asset.usd",
        EntitySpec(
            record["family"], definition.role, "template/compound", (0, 0, 0), definition.parameters
        ),
        "compound",
    )
    # Reuse process visuals exactly; external bath trim is opaque, not a second liquid.
    decorate_parameters = definition.parameters
    if family == "bath":
        decorate_parameters = {
            "parts": [
                part for part in definition.parts if part["name"] not in definition.finish_parts
            ]
        }
    baseline.decorate(stage, record["family"], folder, decorate_parameters)
    material = finish_material(stage, folder, texture, color, resources)
    for part in definition.parts:
        if part["name"] not in definition.meshes and part["name"] not in definition.finish_parts:
            continue
        mesh = replace_mesh(stage, definition, part)
        if part["name"] in definition.finish_parts:
            if family == "tray":
                subset = UsdGeom.Subset.CreateGeomSubset(
                    mesh,
                    "exterior_finish",
                    "face",
                    exterior_faces(definition.mesh(part)),
                    "materialBind",
                )
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
            else:
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    # Remap inherited MDL references into the selected library for portable exports.
    for prim in stage.Traverse():
        for attribute in prim.GetAttributes():
            value = attribute.Get()
            if isinstance(value, Sdf.AssetPath) and value.path:
                source = Path(value.resolvedPath or folder / value.path).resolve()
                if source.is_relative_to(ROOT / "assets"):
                    target = copy_resource(source, library)
                    attribute.Set(Sdf.AssetPath(os.path.relpath(target, folder)))
    stage.GetRootLayer().Save()
    baseline_folder = (
        ROOT / "assets" / record["bundle"].split("/variants/")[0] / "variants/baseline/v1"
    )
    metadata = json.loads((baseline_folder / "metadata.json").read_text())
    metadata["geometry"] = {"units": "m", **definition.geometry}
    metadata["visual"] = {
        "attributes": {key: record[key] for key in ("design", "texture", "color")},
        "finish_parts": definition.finish_parts,
        "finish_scope": definition.geometry["finish_scope"],
        "texture_scale_m": 0.06,
        "texture_normal_strength": 1.0 if texture != "clear" else 0.25,
        "replacement_mesh_normals": "faceVarying outward unit normals",
        "texture_wrap": "repeat" if texture != "clear" else "no texture",
    }
    metadata["passive"]["functions"] = [
        value.replace("five solid cavity walls", "solid walls around an open cavity")
        for value in definition.functions
    ]
    metadata["limitations"] = [
        value for value in metadata["limitations"] if not value.startswith("Baseline package only")
    ]
    metadata["limitations"] += [
        "Procedural engineering adaptation; no manufacturer CAD reused.",
        "New design: robot contact, native appearance and human acceptance are not yet checked.",
        "Texture/color changes preserve geometry, mass, inertia and friction within each design.",
    ]
    if family == "plate":
        metadata["physics"].update(definition.geometry["mass_properties"])
        metadata["physics"]["mass_model"] = definition.geometry["mass_integration"]
    parameters = {**definition.parameters, "usd_path": "asset.usd"}
    (folder / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/compound", "parameters": parameters}, sort_keys=False)
    )
    write_json(folder / "metadata.json", metadata)
    validation = verify_variant(folder, definition)
    write_json(folder / "validation.json", validation)
    manifest = {
        "schema": "rbench.asset.v2",
        "asset_id": record["asset"].rsplit("@", 1)[0],
        "version": 1,
        "category": "object" if family == "plate" else "container",
        "family": record["family"],
        "variant": record["variant"],
        "usd": "asset.usd",
        "parameters": "parameters.yaml",
        "metadata": "metadata.json",
        "files": ["asset.usd", "parameters.yaml", "metadata.json", "validation.json"],
        "source_asset_id": "template/compound",
        "license": "Apache-2.0",
        "units": "m_kg_s",
        "author_script": "scripts/build_assets/rust_pickling_variants.py",
        "provenance": {
            "source": "RBench canonical compound recipes, deterministic geometry and existing procedural surface patterns",
            "license": "Apache-2.0",
        },
        "acceptance": dict.fromkeys(
            ("collision_overlay", "functions", "robot_video"), "not_checked"
        ),
    }
    write_json(folder / "asset.json", manifest)
    refresh_dependencies(folder / "asset.json")
    checked = AssetLibrary.verify_bundle(folder)
    for relative in checked["dependencies"]:
        if not (folder / relative).resolve().is_relative_to(library):
            raise ValueError(f"Dependency leaves selected asset library: {relative}")
    return {**record, "folder": str(folder), "validation": validation}


def register_catalogue(library, records=None, *, require_complete=True, rebuild_index=False):
    """Validate all inputs before merging only this family's three catalogue maps.

    Explicit partial records are useful for isolated temporary-library tests;
    normal production registration requires all 400 variants plus four baselines.
    """
    library = Path(library).resolve()
    plan = catalogue_plan(library=library)
    requested = (
        plan["manufactured_assets_additions"]
        if records is None
        else {row["asset"]: {key: row[key] for key in ("asset", "bundle")} for row in records}
    )
    if require_complete and set(requested) != set(plan["manufactured_assets_additions"]):
        raise ValueError(
            "Complete registration requires 400 variants, four baselines and retained historical versions"
        )
    manifests = {}
    for key, entry in requested.items():
        if entry != plan["manufactured_assets_additions"].get(key):
            raise ValueError(f"Unrecognized variant or baseline mapping: {key}")
        manifests[key] = AssetLibrary.verify_bundle(library / entry["bundle"])
        if key != f"{manifests[key]['asset_id']}@{manifests[key]['version']}":
            raise ValueError(f"Manifest identity mismatch: {key}")
    directory = library / "catalog/warehouse"
    directory.mkdir(parents=True, exist_ok=True)
    paths = {
        name: directory / name
        for name in ("registry.json", "manufactured_assets.yaml", "manufactured_designs.yaml")
    }
    old = {name: path.read_bytes() if path.exists() else None for name, path in paths.items()}
    registry = json.loads(old["registry.json"]) if old["registry.json"] else {"assets": {}}
    assets = (
        yaml.safe_load(old["manufactured_assets.yaml"])
        if old["manufactured_assets.yaml"]
        else {"assets": {}}
    )
    designs = (
        yaml.safe_load(old["manufactured_designs.yaml"])
        if old["manufactured_designs.yaml"]
        else {
            "schema": "rbench.manufactured_designs.v1",
            "axes": ["design", "texture", "color"],
            "colors": {},
            "styles": {},
            "families": {},
        }
    )
    from scripts.build_assets.package import CATALOGUES, catalogue_keys

    other_catalogues = [
        name
        for name in CATALOGUES
        if not name.endswith("manufactured_assets.yaml") and (library / name).exists()
    ]
    previous_selected = {entry["asset"] for entry in assets["assets"].values()}
    if other_catalogues:
        previous_selected |= catalogue_keys(library, other_catalogues)
    previous_registry = set(registry["assets"])
    if previous_selected - previous_registry:
        raise ValueError("Existing catalogue selects assets missing from its registry")
    # Retained historical versions must still have explicit catalogue records;
    # family selectors may select newer versions without creating more designs.
    if previous_registry - previous_selected:
        raise ValueError("Existing registry has versions without explicit catalogue records")
    source_colors = yaml.safe_load(
        (ROOT / "assets/catalog/warehouse/manufactured_designs.yaml").read_text()
    )["colors"]
    for color in COLORS:
        if color in designs["colors"] and designs["colors"][color] != source_colors[color]:
            raise ValueError(f"Conflicting existing palette value: {color}")
        designs["colors"][color] = source_colors[color]
    for key, entry in requested.items():
        record = {
            "bundle": entry["bundle"],
            "category": manifests[key]["category"],
            "version": manifests[key]["version"],
        }
        for existing, expected in (
            (registry["assets"].get(key), record),
            (assets["assets"].get(key), entry),
        ):
            if existing is not None and existing != expected:
                raise ValueError(f"Refusing conflicting registered identity: {key}")
        registry["assets"][key] = record
        assets["assets"][key] = entry
    for family, spec in plan["families"].items():
        chosen = {
            name: entry for name, entry in spec["assets"].items() if entry["asset"] in requested
        }
        if not chosen:
            continue
        existing = designs["families"].get(family, {**spec, "assets": {}})
        if existing["root"] != spec["root"]:
            raise ValueError(f"Existing family root conflicts: {family}")
        existing["assets"].update(chosen)
        retained = [
            row
            for row in combinations()
            if row["family"] == family and row["variant"] in existing["assets"]
        ]
        for axis in ("design", "texture", "color"):
            existing[axis + "s"] = list(dict.fromkeys(row[axis] for row in retained))
        designs["families"][family] = existing
    selected = {entry["asset"] for entry in assets["assets"].values()}
    if other_catalogues:
        selected |= catalogue_keys(library, other_catalogues)
    if selected != set(registry["assets"]):
        raise ValueError("Merged registry and selected catalogue asset sets differ")
    documents = {
        "registry.json": json.dumps(registry, indent=2) + "\n",
        "manufactured_assets.yaml": yaml.safe_dump(assets, sort_keys=False),
        "manufactured_designs.yaml": yaml.safe_dump(designs, sort_keys=False),
    }

    def replace_file(path, content):
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        temporary.replace(path)

    index_before = {}
    try:
        for name, content in documents.items():
            replace_file(paths[name], content.encode())
        if rebuild_index:
            from scripts.build_assets.build_asset_index import build

            categories, manifest = build(library.parent)
            for name, document in {**categories, "index": manifest}.items():
                path = library / "catalog" / (name + ".yaml")
                index_before[path] = path.read_bytes() if path.exists() else None
                replace_file(
                    path, yaml.safe_dump(document, sort_keys=False, allow_unicode=False).encode()
                )
    except Exception:
        rollback = {paths[name]: previous for name, previous in old.items()}
        rollback.update(index_before)
        for path, previous in rollback.items():
            if previous is None:
                path.unlink(missing_ok=True)
            else:
                replace_file(path, previous)
        raise
    return {
        "registered": len(requested),
        "complete_series": require_complete,
        "index_rebuilt": rebuild_index,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="Validate all designs in memory; no asset writes"
    )
    parser.add_argument(
        "--build", action="store_true", help="Explicitly author all variant bundles"
    )
    parser.add_argument(
        "--register", action="store_true", help="Register a completed series and rebuild its index"
    )
    parser.add_argument(
        "--library", type=Path, help="Destination asset-library root; required for writes"
    )
    parser.add_argument(
        "--finish-baths",
        action="store_true",
        help="Create optical-clearance bath versions from the installed source series",
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.finish_baths:
        if args.library is None or args.report is None:
            parser.error("--finish-baths requires --library and --report")
        result = baseline.finish_baths(args.library)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n")
        return
    if args.build or args.register:
        if args.library is None or args.check:
            parser.error("Writes require --library and cannot be combined with --check")
        if args.build:
            for row in combinations():
                print(
                    json.dumps(
                        build_variant(
                            row["family"].removeprefix("rust_pickling_"),
                            row["design"],
                            row["texture"],
                            row["color"],
                            library=args.library,
                        )
                    ),
                    flush=True,
                )
        if args.register:
            print(json.dumps(register_catalogue(args.library, rebuild_index=True)))
        return
    print(json.dumps(check_all() if args.check else catalogue_plan(), indent=2))


if __name__ == "__main__":
    main()
