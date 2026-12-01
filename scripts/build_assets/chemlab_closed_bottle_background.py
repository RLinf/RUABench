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

parser = argparse.ArgumentParser(
    description="Build a closed-cap dynamic background derivative; source cap articulation is intentionally not preserved."
)
parser.add_argument("--source-dir", type=Path, required=True)
parser.add_argument("--asset-root", type=Path, required=True)
parser.add_argument("--report-dir", type=Path, default=Path("outputs/chemlab-closed-bottle-build"))
parser.add_argument("--revision", default="3b67020dcccb22e60be3235f32b39d03da5959ab")
args = parser.parse_args()
S = args.source_dir.resolve()
A = args.asset_root.resolve()
Q = args.report_dir.resolve()
A.mkdir(parents=True, exist_ok=True)
Q.mkdir(parents=True, exist_ok=True)
VARIANT = "closed_cap_rigid_background"
REV = args.revision
OUT = []


def dump(p, d):
    p.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def quat(matrix):
    x, y, z, w = Rotation.from_matrix(matrix).as_quat()
    return Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z)))


for src in [S / "duran_gl45_100ml_amber"]:
    c = json.loads((src / "asset.contract.json").read_text())
    name = c["asset_type_id"].split(".")[-1]
    family = "chemlab_" + name
    dest = A / "models/laboratory" / family / "variants" / VARIANT / "v1"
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
        raise RuntimeError("Missing data asset license")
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
        assert data["parent"] in ["base_link", "body"] and data.get("joint") in [None, "revolute"]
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
    joints = urdf.findall("joint")
    assert [(j.attrib["name"], j.attrib["type"]) for j in joints] == [
        ("body_joint", "fixed"),
        ("cap_joint", "revolute"),
    ]
    transforms = {"base_link": np.eye(4)}
    pending = list(joints)
    while pending:
        progressed = False
        for joint in list(pending):
            parentname = joint.find("parent").attrib["link"]
            child = joint.find("child").attrib["link"]
            if parentname not in transforms:
                continue
            origin = joint.find("origin")
            xyz = list(map(float, origin.attrib.get("xyz", "0 0 0").split()))
            rpy = list(map(float, origin.attrib.get("rpy", "0 0 0").split()))
            local = np.eye(4)
            local[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            local[:3, 3] = xyz
            transforms[child] = transforms[parentname] @ local
            pending.remove(joint)
            progressed = True
        assert progressed, "Unresolved URDF link graph"
    for comp, data in proxy["components"].items():
        assert np.allclose(transforms[comp][:3, :3], np.eye(3), atol=1e-12)
        assert np.allclose(transforms[comp][:3, 3], data["origin_m"], atol=1e-12)
    contributions = []
    for link in urdf.findall("link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        lm = float(inertial.find("mass").attrib["value"])
        origin = inertial.find("origin")
        local_com = np.array(list(map(float, origin.attrib.get("xyz", "0 0 0").split())))
        rpy = list(map(float, origin.attrib.get("rpy", "0 0 0").split()))
        ia = inertial.find("inertia").attrib
        local_tensor = np.array(
            [
                [float(ia["ixx"]), float(ia["ixy"]), float(ia["ixz"])],
                [float(ia["ixy"]), float(ia["iyy"]), float(ia["iyz"])],
                [float(ia["ixz"]), float(ia["iyz"]), float(ia["izz"])],
            ]
        )
        T = transforms[link.attrib["name"]]
        r = T[:3, :3] @ Rotation.from_euler("xyz", rpy).as_matrix()
        global_com = T[:3, :3] @ local_com + T[:3, 3]
        global_tensor = r @ local_tensor @ r.T
        contributions.append(
            {
                "link": link.attrib["name"],
                "mass_kg": lm,
                "closed_root_com_m": global_com.tolist(),
                "closed_root_inertia_at_link_com_kg_m2": global_tensor.tolist(),
                "default_link_transform": T.tolist(),
            }
        )
    mass = sum(x["mass_kg"] for x in contributions)
    com = (
        sum(x["mass_kg"] * np.array(x["closed_root_com_m"]) for x in contributions) / mass
    ).tolist()
    tensor = np.zeros((3, 3))
    for x in contributions:
        delta = np.array(x["closed_root_com_m"]) - com
        tensor += np.array(x["closed_root_inertia_at_link_com_kg_m2"]) + x["mass_kg"] * (
            np.dot(delta, delta) * np.eye(3) - np.outer(delta, delta)
        )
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
                "design": name + "_closed_cap",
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
            "closed_cap_rigid_background_approximation": {
                "source_cap_joint": "revolute",
                "source_cap_joint_name": "cap_joint",
                "closed_q_rad": 0,
                "derivative_policy": "Source cap rotation is intentionally disabled for background-only use, body and cap represented as one movable dynamic body. NOT source articulation equivalence or opening validation.",
                "source_link_inertial_contributions": contributions,
                "inertia_aggregation": "URDF default link transforms and rotated inertia, parallel-axis theorem about aggregate COM.",
            },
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
                "cap rotation",
                "unscrewing or opening",
                "liquid containment or pouring",
                "reagent transfer",
                "any laboratory procedure",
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
        "asset_id": family + "_" + VARIANT,
        "version": 1,
        "category": "laboratory",
        "family": family,
        "variant": VARIANT,
        "usd": "asset.usd",
        "parameters": "parameters.yaml",
        "metadata": "metadata.json",
        "license": "CC-BY-NC-4.0",
        "units": "m_kg_s",
        "provenance": metadata["source"],
        "files": [str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()]
        + ["asset.json"],
        "dependencies": [],
        "author_script": "scripts/build_assets/chemlab_closed_bottle_background.py",
        "license_file": "LICENSE.txt",
        "license_scope": "Models/contracts/data CC-BY-NC-4.0; source/ChemLab-LICENSE MIT applies only to upstream code.",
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
            "source_mass": {
                "mass_kg": mass,
                "com": com,
                "inertia": tensor.tolist(),
                "contributions": contributions,
            },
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
    Q / "manifest.json",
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
dump(Q / "pool-entries.json", [x["pool_entry"] for x in OUT if x["eligible"]])
dump(Q / "packages.json", OUT)
