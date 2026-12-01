"""Package native RoboDojo mesh/material/collision data as independent compact hand tools."""

import argparse
import hashlib
import json
import os
import re
import shutil
import zipfile
from pathlib import Path

import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


def main():
    parser = argparse.ArgumentParser(
        description="Import two compact RoboDojo wrench variants without modifying existing packages."
    )
    parser.add_argument(
        "--source-root", type=Path, required=True, help="RoboDojo dataset root containing Assets/"
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    R = args.root.resolve()
    U = args.source_root.resolve()
    base = R / "assets/models/tools/wrench"
    rows = []
    for variant, rel, scale, axes in [
        (
            "robodojo_long_adjustable",
            "Assets/Object/RoboDojo/Rigid/wrench/00002/object.usdz",
            0.72,
            [(0, 0, 1), (1, 1, 1), (2, 2, 1)],
        ),
        (
            "robodojo_chrome_adjustable",
            "Assets/Object/RoboDojo/Clutter/wrench/00000/object.usdz",
            0.44,
            [(1, 0, 1), (0, 1, -1), (2, 2, 1)],
        ),
    ]:
        src = U / rel
        out = base / "variants" / variant / "v1"
        if out.exists():
            raise FileExistsError(f"Existing asset package: {out}")
        out.mkdir(parents=True)
        surf = base / "surfaces" / variant
        surf.mkdir(parents=True, exist_ok=True)
        source = Usd.Stage.Open(str(src))
        root = source.GetDefaultPrim()
        flat = source.Flatten()
        dst = Usd.Stage.CreateNew(str(out / "asset.usd"))
        model = UsdGeom.Xform.Define(dst, "/Model")
        dst.SetDefaultPrim(model.GetPrim())
        UsdGeom.SetStageUpAxis(dst, "Z")
        UsdGeom.SetStageMetersPerUnit(dst, 1)
        target = Sdf.Path("/Model/Placement/Source")
        placement = UsdGeom.Xform.Define(dst, "/Model/Placement")
        Sdf.CopySpec(flat, root.GetPath(), dst.GetRootLayer(), target)
        bbox = (
            UsdGeom.BBoxCache(0, ["default", "render"], False)
            .ComputeWorldBound(root)
            .ComputeAlignedRange()
        )
        center = (bbox.GetMin() + bbox.GetMax()) / 2
        dims = bbox.GetSize()
        m = Gf.Matrix4d(0)
        m[3, 3] = 1
        half = [0.0, 0.0, 0.0]
        for i, j, sign in axes:
            m[i, j] = sign * scale
            m[3, j] = -center[i] * m[i, j]
            half[j] = float(dims[i] * scale / 2)
        placement.AddTransformOp().Set(m)
        deps = []
        colliders = []
        for prim in list(dst.Traverse()):
            if prim.IsA(UsdPhysics.Joint):
                dst.RemovePrim(prim.GetPath())
                continue
            for api in (
                "PhysicsRigidBodyAPI",
                "PhysicsMassAPI",
                "PhysicsArticulationRootAPI",
                "PhysxArticulationAPI",
                "PhysxRigidBodyAPI",
            ):
                if api in prim.GetAppliedSchemas():
                    prim.RemoveAPI(api)
            for reln in prim.GetRelationships():
                ts = reln.GetTargets()
                if ts:
                    reln.SetTargets([x.ReplacePrefix(root.GetPath(), target) for x in ts])
            for a in prim.GetAttributes():
                ts = a.GetConnections()
                if ts:
                    a.SetConnections([x.ReplacePrefix(root.GetPath(), target) for x in ts])
                if a.GetTypeName() == Sdf.ValueTypeNames.Asset:
                    v = a.Get()
                    if not v or not v.path:
                        continue
                    if v.path in {"gltf/pbr.mdl", "OmniPBR.mdl", "OmniGlass.mdl"}:
                        continue
                    path = v.resolvedPath or v.path
                    match = re.match("(.*\\.usdz)\\[(.*)\\]$", path)
                    if match:
                        name = Path(match.group(2)).name
                        dest = surf / name
                        with zipfile.ZipFile(match.group(1)) as z:
                            dest.write_bytes(z.read(match.group(2)))
                    else:
                        real = Path(path) if Path(path).is_absolute() else src.parent / path
                        dest = surf / real.name
                        shutil.copy2(real, dest)
                    relative = os.path.relpath(dest, out)
                    a.Set(Sdf.AssetPath(relative))
                    deps.append(relative)
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                colliders.append(str(prim.GetPath()))
        assert len(colliders) == 1, colliders
        UsdPhysics.RigidBodyAPI.Apply(model.GetPrim())
        UsdPhysics.MassAPI.Apply(model.GetPrim()).CreateMassAttr(0.065)
        dst.GetRootLayer().Save()
        grasp = [-0.004, 0, 0.035 + half[2]]
        params = {
            "asset_id": "wrench_" + variant,
            "parameters": {
                "half_size": half,
                "mass_kg": 0.065,
                "grasp_local_offset_m": grasp,
                "grasp_offset_m": grasp[2],
                "place_offset_m": 0.064,
                "thin_attachment_radius_m": 0.01,
                "usd_path": "asset.usd",
            },
        }
        (out / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
        prov = {
            "repository": "https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo",
            "revision": "35efbc7dedfdbeeb6e95fb749bd885d73d483e41",
            "file": rel,
            "license": "Apache-2.0",
            "uniform_scale": scale,
            "axis_map": axes,
            "source_center_m": list(center),
            "original_textures": True,
            "sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
        }
        design = base / "designs" / variant
        design.mkdir(parents=True, exist_ok=True)
        (design / "SOURCE.json").write_text(json.dumps(prov, indent=2))
        source_metadata = src.with_name("metadata.json")
        if source_metadata.exists():
            shutil.copyfile(source_metadata, design / "upstream-metadata.json")
        deps.append(os.path.relpath(design / "SOURCE.json", out))
        (out / "metadata.json").write_text(
            json.dumps(
                {
                    "units": "m_kg_s",
                    "dimensions_m": [2 * x for x in half],
                    "functions": ["grasp", "support"],
                    "grasp": {
                        "position_m": [-0.004, 0, 0],
                        "legacy_hand_reference_offset_m": grasp,
                        "frame": "asset_root",
                        "quaternion_order": "WXYZ",
                        "status": "not_checked",
                    },
                    "collision": {
                        "source": "single native invisible collision mesh",
                        "approximation": "convexDecomposition",
                        "duplicate_visual_colliders": False,
                    },
                    "source": "RoboDojo",
                },
                indent=2,
            )
        )
        (out / "asset.json").write_text(
            json.dumps(
                {
                    "asset_id": params["asset_id"],
                    "version": 1,
                    "category": "tools",
                    "family": "wrench",
                    "variant": variant,
                    "units": "m_kg_s",
                    "usd": "asset.usd",
                    "parameters": "parameters.yaml",
                    "metadata": "metadata.json",
                    "license": "Apache-2.0",
                    "runtime_dependencies": ["gltf/pbr.mdl"],
                    "files": ["asset.usd", "parameters.yaml", "metadata.json", "asset.json"],
                    "dependencies": sorted(set(deps)),
                    "provenance": prov,
                    "acceptance": {
                        "collision_overlay": "not_checked",
                        "functions": "not_checked",
                        "robot_video": "not_checked",
                    },
                },
                indent=2,
            )
        )
        rows.append(
            {
                "variant": variant,
                "dimensions_m": [2 * x for x in half],
                "grasp": grasp,
                "source": rel,
                "colliders": colliders,
                "asset": str(out / "asset.usd"),
            }
        )
    if args.report:
        args.report.write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
