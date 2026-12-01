"""Fixed-revision ChemLab labware -> movable background USD; no scale/shape edits."""

import argparse
import hashlib
import json
import re
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--source-dir",
    type=Path,
    required=True,
    help="Cached fixed-revision ChemLab source folders and ChemLab-* license files",
)
parser.add_argument(
    "--asset-root",
    type=Path,
    required=True,
    help="Output external asset root (for example assets); refuses existing variants",
)
parser.add_argument("--report-dir", type=Path, default=Path("outputs/chemlab-background-build"))
parser.add_argument("--revision", default="3b67020dcccb22e60be3235f32b39d03da5959ab")
parser.add_argument(
    "--source-name",
    action="append",
    help="Optional cached asset folder name; repeat for multiple source-fixed labware types",
)
args = parser.parse_args()
S = args.source_dir.resolve()
A = args.asset_root.resolve()
Q = args.report_dir.resolve()
A.mkdir(parents=True, exist_ok=True)
Q.mkdir(parents=True, exist_ok=True)
REV = args.revision
OUT = []


def dump(p, d):
    p.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def quat(matrix):
    x, y, z, w = Rotation.from_matrix(matrix).as_quat()
    return Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z)))


for src in [
    S / name
    for name in (args.source_name or ["opentrons_flex_tiprack_200ul", "bochem_weighing_boat_3620"])
]:
    c = json.loads((src / "asset.contract.json").read_text())
    name = c["asset_type_id"].split(".")[-1]
    family = "chemlab_" + name
    dest = A / "models/laboratory" / family / "variants/source_original/v1"
    assert not dest.exists(), dest
    dest.mkdir(parents=True)
    source = dest / "source"
    source.mkdir()
    for f in src.iterdir():
        if f.is_file():
            shutil.copyfile(f, source / f.name)
    for f in S.glob("ChemLab-*"):
        if f.is_file():
            shutil.copyfile(f, source / f.name)
    if not (source / "ChemLab-LICENSE-ASSETS.txt").is_file():
        raise RuntimeError("Missing fixed-source full asset/data license")
    shutil.copyfile(source / "ChemLab-LICENSE-ASSETS.txt", dest / "LICENSE.txt")
    glb = (source / "model.glb").read_bytes()
    jsonlen, typ = struct.unpack_from("<II", glb, 12)
    gltf = json.loads(glb[20 : 20 + jsonlen])
    assert not gltf.get("images"), "texture import must be implemented rather than dropped"
    palette = {m.get("name"): m for m in gltf.get("materials", [])}
    scene = trimesh.load(source / "model.glb", force="scene", process=False)
    assert np.allclose(scene.bounds[:, 2], [0, scene.bounds[1, 2]], atol=1e-8), (
        "Expected Z-up source contract; never apply old Y-up converter"
    )
    stage = Usd.Stage.CreateNew(str(dest / "asset.usd"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, "/Model")
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateRigidBodyEnabledAttr(True)
    visroot = UsdGeom.Xform.Define(stage, "/Model/Visuals")
    visual = []
    for i, node in enumerate(scene.graph.nodes_geometry):
        transform, geometry = scene.graph[node]
        model = scene.geometry[geometry].copy()
        model.apply_transform(transform)
        nameclean = re.sub("[^a-zA-Z0-9_]", "_", node)
        path = "/Model/Visuals/" + nameclean
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(np.array(model.vertices, dtype=np.float32).tolist())
        mesh.CreateFaceVertexCountsAttr([3] * len(model.faces))
        mesh.CreateFaceVertexIndicesAttr(model.faces.ravel().tolist())
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateNormalsAttr(np.array(model.vertex_normals, dtype=np.float32).tolist())
        mesh.SetNormalsInterpolation("vertex")
        matname = model.visual.material.name
        original = palette[matname]
        pbr = original.get("pbrMetallicRoughness", {})
        rgba = pbr.get("baseColorFactor", [1, 1, 1, 1])
        mesh.CreateDoubleSidedAttr(bool(original.get("doubleSided", False)))
        mat = UsdShade.Material.Define(stage, path + "_Material")
        sh = UsdShade.Shader.Define(stage, path + "_Material/Shader")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgba[:3]))
        sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(rgba[3])
        sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(pbr.get("metallicFactor", 1))
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(pbr.get("roughnessFactor", 1))
        sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*original.get("emissiveFactor", [0, 0, 0]))
        )
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        visual.append(
            {
                "source_node": node,
                "usd_prim": path,
                "vertices": len(model.vertices),
                "triangles": len(model.faces),
                "bounds_m": model.bounds.tolist(),
                "source_material": original,
            }
        )
    proxy = json.loads((source / "collision_proxies.json").read_text())
    parts = []
    colliders = []
    for component, data in proxy["components"].items():
        assert data["parent"] == "base_link" and data.get("joint") is None
        for j, prim in enumerate(data["primitives"]):
            pos = np.array(data["origin_m"]) + np.array(prim["origin_m"])
            rot = Rotation.from_euler("xyz", prim["rpy_rad"]).as_matrix()
            key = f"{component}_collision_{j}"
            path = "/Model/" + key + "/geometry"
            parent = UsdGeom.Xform.Define(stage, "/Model/" + key)
            shape = prim["shape"]
            if shape == "box":
                geom = UsdGeom.Cube.Define(stage, path)
                geom.CreateSizeAttr(1)
                UsdGeom.Xformable(geom).AddScaleOp().Set(Gf.Vec3f(*prim["size_m"]))
                half = (np.array(prim["size_m"]) / 2).tolist()
            elif shape == "cylinder":
                geom = UsdGeom.Cylinder.Define(stage, path)
                radius, length = prim["size_m"]
                geom.CreateRadiusAttr(radius)
                geom.CreateHeightAttr(length)
                geom.CreateAxisAttr("Z")
                half = [radius, radius, length / 2]
            else:
                raise ValueError("Do not approximate unknown primitive " + shape)
            xf = UsdGeom.Xformable(parent)
            translate = xf.AddTranslateOp()
            orient = xf.AddOrientOp()
            translate.Set(Gf.Vec3d(*pos))
            orient.Set(quat(rot))
            ops = xf.GetOrderedXformOps()
            xf.SetXformOpOrder(
                [translate, orient]
                + [
                    op
                    for op in ops
                    if op.GetOpName() not in [translate.GetOpName(), orient.GetOpName()]
                ]
            )
            UsdGeom.Imageable(geom).CreateVisibilityAttr("invisible")
            UsdPhysics.CollisionAPI.Apply(geom.GetPrim()).CreateCollisionEnabledAttr(True)
            parts.append(
                {
                    "name": key,
                    "position": pos.tolist(),
                    "orientation_wxyz": [
                        float(quat(rot).GetReal()),
                        *map(float, quat(rot).GetImaginary()),
                    ],
                    "half_size": half,
                    "shape": shape,
                    "collision": True,
                    "visible": False,
                }
            )
            colliders.append(
                {
                    "usd_prim": path,
                    "component": component,
                    "source_primitive_index": j,
                    "source_primitive": prim,
                }
            )
    urdf = ET.parse(source / "model.urdf").getroot()
    jointtypes = [x.attrib["type"] for x in urdf.findall("joint")]
    assert all(t == "fixed" for t in jointtypes)
    inertials = [x.find("inertial") for x in urdf.findall("link") if x.find("inertial") is not None]
    assert len(inertials) == 1
    inertial = inertials[0]
    mass = float(inertial.find("mass").attrib["value"])
    origin = inertial.find("origin")
    com = list(map(float, origin.attrib.get("xyz", "0 0 0").split()))
    rpy = list(map(float, origin.attrib.get("rpy", "0 0 0").split()))
    ia = inertial.find("inertia").attrib
    tensor = np.array(
        [
            [float(ia["ixx"]), float(ia["ixy"]), float(ia["ixz"])],
            [float(ia["ixy"]), float(ia["iyy"]), float(ia["iyz"])],
            [float(ia["ixz"]), float(ia["iyz"]), float(ia["izz"])],
        ]
    )
    rr = Rotation.from_euler("xyz", rpy).as_matrix()
    tensor = rr @ tensor @ rr.T
    eig, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    assert np.all(eig > 0)
    api = UsdPhysics.MassAPI.Apply(root.GetPrim())
    api.CreateMassAttr(mass)
    api.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*eig))
    api.CreatePrincipalAxesAttr(quat(axes))
    stage.GetRootLayer().Save()
    # Whole authored envelope includes invisible source contact proxies; no lower bounds rounding.
    cache = UsdGeom.BBoxCache(0, ["default", "render"], False, True)
    bound = cache.ComputeWorldBound(root.GetPrim()).ComputeAlignedRange()
    bounds = np.array([list(bound.GetMin()), list(bound.GetMax())])
    dims = bounds[1] - bounds[0]
    eligible = bool(max(dims[:2]) <= 0.15 and dims[2] <= 0.18)
    params = {
        "usd_path": "asset.usd",
        "half_size": (dims / 2).tolist(),
        "mass_kg": mass,
        "robot_contact": True,
        "collider_contacts": True,
        "parts": parts,
    }
    (dest / "parameters.yaml").write_text(
        yaml.safe_dump({"asset_id": "template/compound", "parameters": params}, sort_keys=False)
    )
    srcurl = (
        "https://huggingface.co/datasets/MBZUAI/ChemLab-Assets/tree/"
        + REV
        + "/"
        + c["artifacts"]["model_glb"]["path"].rsplit("/", 1)[0]
    )
    metadata = {
        "visual": {
            "attributes": {
                "design": name,
                "texture": "source_factory_pbr",
                "color": "source_original",
            },
            "source_meshes": visual,
            "conversion": "Source GLB already contract Z-up. All scene node transforms baked without rescale/reorientation; original glTF PBR float factors retained. UsdPreviewSurface is a runtime representation, not proof of identical renderer optics.",
        },
        "geometry": {
            "bounds_m": bounds.tolist(),
            "dimensions_m": dims.tolist(),
            "source_coordinate_system": c["coordinate_system"],
            "origin": "Unchanged source bottom-centred asset root; tiny original numeric proxy extensions retained.",
        },
        "physics": {
            "rigid_body": "/Model",
            "mass_kg": mass,
            "center_of_mass_m": com,
            "inertia_tensor_kg_m2": tensor.tolist(),
            "colliders": colliders,
            "fixed_joint_collapse": "Only source base_link -> body fixed joint collapsed to one movable rigid body; no articulation/function invented.",
            "friction": "Not authored: existing renderer/physics consumer default; not a calibrated source coefficient.",
        },
        "source": {
            "repository": "MBZUAI/ChemLab-Assets",
            "revision": REV,
            "url": srcurl,
            "license": "CC-BY-NC-4.0",
            "manufacturer_cad_claim": False,
            "contract": "source/asset.contract.json",
        },
        "active": {},
        "passive": {
            "functions": [
                "ordinary background display",
                "rigid body gravity/contact (native preview pending)",
            ],
            "not_validated": [
                "grasp",
                "tip removal",
                "pipetting",
                "powder transfer",
                "liquid containment or pouring",
            ],
        },
        "acceptance": {
            "cpu_dependency_geometry_physics": "checked",
            "native_rest": "not_checked",
            "human": "not_checked",
        },
        "sampling": {
            "passes_unchanged_max_xy_15cm_height_18cm": eligible,
            "raw_max_xy_m": float(max(dims[:2])),
        },
    }
    dump(dest / "metadata.json", metadata)
    manifest = {
        "asset_id": family + "_source_original",
        "version": 1,
        "category": "laboratory",
        "family": family,
        "variant": "source_original",
        "usd": "asset.usd",
        "parameters": "parameters.yaml",
        "metadata": "metadata.json",
        "license": "CC-BY-NC-4.0",
        "units": "m_kg_s",
        "provenance": metadata["source"],
        "files": [str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()]
        + ["asset.json"],
        "dependencies": [],
        "author_script": "scripts/build_assets/chemlab_background.py",
    }
    dump(dest / "asset.json", manifest)
    entry = {
        "name": family,
        "category": "laboratory",
        "asset": "../../../../assets/" + str((dest / "parameters.yaml").relative_to(A)),
        "bounds_m": bounds.tolist(),
        "functional": False,
        "orientation_wxyz": [1, 0, 0, 0],
    }
    OUT.append(
        {
            "name": name,
            "bundle": str(dest.relative_to(A)),
            "id": manifest["asset_id"],
            "version": 1,
            "pool_entry": entry,
            "eligible": eligible,
            "dimensions_cm": (dims * 100).tolist(),
            "mass_kg": mass,
            "collider_count": len(colliders),
            "source_geometry": visual,
            "source_mass": {"mass_kg": mass, "com": com, "inertia": tensor.tolist()},
            "asset_sha256": sha(dest / "asset.usd"),
            "metadata_sha256": sha(dest / "metadata.json"),
        }
    )
    print(
        "BUILT",
        name,
        "cm",
        dims * 100,
        "mass",
        mass,
        "colliders",
        len(colliders),
        "eligible",
        eligible,
        flush=True,
    )
files = [
    {"path": str(p.relative_to(A)), "bytes": p.stat().st_size, "sha256": sha(p)}
    for p in A.rglob("*")
    if p.is_file()
]
dump(
    Q / "chemical-additional-file-manifest.json",
    {
        "status": "CPU_BUILT_PENDING_INDEPENDENT_AUDIT_NATIVE",
        "root": str(A),
        "source_revision": REV,
        "license": "CC-BY-NC-4.0",
        "files": files,
        "file_count": len(files),
        "bytes": sum(x["bytes"] for x in files),
        "assets": OUT,
        "changed_existing_asset_or_task": False,
    },
)
dump(Q / "chemical-eligible-entries.json", [x["pool_entry"] for x in OUT if x["eligible"]])
dump(Q / "chemical-packages.json", OUT)
