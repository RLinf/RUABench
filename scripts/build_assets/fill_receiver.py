"""Derive the task31 shallow oval receiver, preserving all original v1 assets.

Only wall/rim component Z transforms change.  The original floor, XY outline, separate
convex colliders and authored surface bindings remain composed from v1.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from scripts.build_assets.package import refresh_dependencies

ROOT = Path(__file__).resolve().parents[2]
FAMILY = ROOT / "assets/models/containers/receptacle"
TEXTURES = ("molded_polymer", "pebbled_polymer", "powder_coat", "satin_enamel", "brushed_metal")
COLORS = ("ivory", "kraft", "blue", "olive", "red")
SUPPORT = 0.0064
TOP = 0.049
WALL_TOP = 0.045


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vertices(stage):
    cache = UsdGeom.XformCache()
    result = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        matrix = cache.GetLocalToWorldTransform(prim)
        result[str(prim.GetPath())] = np.array(
            [matrix.Transform(Gf.Vec3d(*p)) for p in mesh.GetPointsAttr().Get()]
        )
    return result


def audit(folder):
    source = folder.parent / "v1"
    old = Usd.Stage.Open(str(source / "asset.usd"))
    new = Usd.Stage.Open(str(folder / "asset.usd"))
    before, after = vertices(old), vertices(new)
    assert before.keys() == after.keys()
    floors = []
    xy_delta = 0.0
    for path, points in before.items():
        xy_delta = max(xy_delta, float(np.abs(points[:, :2] - after[path][:, :2]).max()))
        assert np.allclose(points[:, :2], after[path][:, :2], atol=1e-12, rtol=0), path
        if "/BasinFloor/" in path:
            assert np.array_equal(points, after[path]), path
            floors.append(path)
    assert len(floors) == 1
    old_colliders = [str(p.GetPath()) for p in old.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    new_colliders = [str(p.GetPath()) for p in new.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert old_colliders == new_colliders and len(new_colliders) == 97
    assert not any(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in new.Traverse())
    p = np.concatenate(list(after.values()))
    assert abs(p[:, 2].max() - TOP) < 1e-7
    floor = after[floors[0]]
    assert abs(floor[:, 2].max() - SUPPORT) < 1e-7
    for prim in new.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            assert prim.GetAttribute("physics:approximation").Get() == "convexHull"
    return {
        "collider_count": len(new_colliders),
        "floor_vertices_identical": True,
        "all_xy_vertices_equal_within_1pm": True,
        "max_xy_delta_m": xy_delta,
        "floor_top_m": float(floor[:, 2].max()),
        "bounds_m": [p.min(0).tolist(), p.max(0).tolist()],
        "scope": "CPU authored USD geometry; native delivery still required.",
    }


def build(texture="molded_polymer", color="ivory", version=2):
    if texture not in TEXTURES or color not in COLORS or version < 2:
        raise ValueError("Unsupported shallow receiver selection")
    variant = f"oval_basin_{texture}_{color}"
    source = FAMILY / "variants" / variant / "v1"
    folder = source.parent / f"v{version}"
    if folder.exists():
        raise FileExistsError(folder)
    frozen = {p: digest(p) for p in source.rglob("*") if p.is_file()}
    old = Usd.Stage.Open(str(source / "asset.usd"))
    cache = UsdGeom.XformCache()
    folder.mkdir(parents=True)
    stage = Usd.Stage.CreateNew(str(folder / "asset.usd"))
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root.GetReferences().AddReference("../v1/asset.usd", "/Model")
    changed = []
    for prim in old.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        component = prim.GetParent().GetName()
        if not component.startswith(("Wall", "Rim")):
            continue
        mesh = UsdGeom.Mesh(prim)
        matrix = cache.GetLocalToWorldTransform(prim)
        world = np.array([matrix.Transform(Gf.Vec3d(*p)) for p in mesh.GetPointsAttr().Get()])
        if component.startswith("Wall"):
            bottom, top = world[:, 2].min(), world[:, 2].max()
            factor = (WALL_TOP - bottom) / (top - bottom)
        else:
            factor = 1.0
        # Modify each wall/rim object's own Z placement/size, never the root.
        # Inherited mesh points and UVs remain exact, preserving XY and normals.
        parent = prim.GetParent()
        target = stage.OverridePrim(parent.GetPath())
        translation = list(parent.GetAttribute("xformOp:translate").Get())
        parent_world = cache.GetLocalToWorldTransform(parent)
        outer_world = cache.GetLocalToWorldTransform(parent.GetParent())
        center = float(parent_world.Transform(Gf.Vec3d(0, 0, 0))[2])
        outer_z_scale = float(outer_world[2][2])
        if component.startswith("Wall"):
            new_center = bottom + (center - bottom) * factor
            scale = list(parent.GetAttribute("xformOp:scale").Get())
            scale[2] *= factor
            target.GetAttribute("xformOp:scale").Set(Gf.Vec3f(*scale))
        else:
            original_top = world[:, 2].max()
            new_center = center + TOP - original_top
        translation[2] += (new_center - center) / outer_z_scale
        target.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*translation))
        changed.append(str(prim.GetPath()))
    assert len(changed) == 96
    stage.GetRootLayer().Save()
    recipe = yaml.safe_load((source / "parameters.yaml").read_text())
    recipe["parameters"].update(usd_path="asset.usd", support_height_m=SUPPORT)
    (folder / "parameters.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
    metadata = json.loads((source / "metadata.json").read_text())
    all_points = np.concatenate(list(vertices(stage).values()))
    metadata["geometry"].update(
        derivation="Task31 shallow wall/rim revision; floor and XY unchanged",
        maximum_local_z_m=TOP,
        support_height_m=SUPPORT,
        source_version=1,
        shared_design="../v1/asset.usd",
        bounds_m=[all_points.min(0).tolist(), all_points.max(0).tolist()],
        dimensions_m=np.ptp(all_points, axis=0).tolist(),
    )
    metadata["passive"]["regions"]["interior"].update(
        center=[0, 0, 0.026], half_size=[0.056, 0.048, 0.018]
    )
    metadata["physics"]["verification"] = "cpu_geometry_only"
    metadata["limitations"] = [
        "Native delivery, release and stability must be verified separately.",
        "Receiving region is conservative and does not require whole-cup containment.",
    ]
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    source_info = {
        "parent_asset": "../v1/asset.usd",
        "parent_sha256": digest(source / "asset.usd"),
        "license": "Apache-2.0",
        "changed_meshes": changed,
        "wall_floor_m": 0.0048,
        "wall_top_m": WALL_TOP,
        "rim_top_m": TOP,
        "rim_cross_section_preserved": True,
        "root_scale_unchanged": True,
        "floor_unchanged": True,
        "handles_present": False,
    }
    (folder / "source.json").write_text(json.dumps(source_info, indent=2) + "\n")
    manifest = json.loads((source / "asset.json").read_text())
    manifest.update(
        version=version,
        parameters="parameters.yaml",
        metadata="metadata.json",
        author_script="scripts/build_assets/fill_receiver.py",
        files=["asset.usd", "metadata.json", "parameters.yaml", "source.json"],
        dependencies=["../v1/asset.usd"],
    )
    manifest["acceptance"] = dict(
        collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2) + "\n")
    refresh_dependencies(folder / "asset.json")
    result = audit(folder)
    assert all(digest(p) == sha for p, sha in frozen.items())
    return folder, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texture", choices=TEXTURES, default="molded_polymer")
    parser.add_argument("--color", choices=COLORS, default="ivory")
    parser.add_argument("--version", type=int, default=2)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--audit", action="store_true")
    args = parser.parse_args()
    rows = []
    for texture in TEXTURES if args.all else (args.texture,):
        for color in COLORS if args.all else (args.color,):
            folder = FAMILY / "variants" / f"oval_basin_{texture}_{color}" / f"v{args.version}"
            if args.audit or (args.all and folder.exists()):
                rows.append(dict(path=str(folder), audit=audit(folder), built=False))
            else:
                folder, checked = build(texture, color, args.version)
                rows.append(dict(path=str(folder), audit=checked, built=True))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
