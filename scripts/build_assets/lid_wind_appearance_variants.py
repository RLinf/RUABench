"""Create isolated rod finish variants and textured miniature YCB ball styles."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from rbench.env.scene.assets import AssetLibrary
from scripts.build_assets.package import refresh_dependencies, register


def save_package(root, folder, identity, params, metadata, provenance):
    (folder / "parameters.yaml").write_text(yaml.safe_dump(params, sort_keys=False))
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2))
    manifest = dict(
        asset_id=identity,
        version=1,
        category="objects",
        family=folder.parents[2].name,
        variant=folder.parent.name,
        units="m_kg_s",
        usd="asset.usd",
        parameters="parameters.yaml",
        files=["asset.usd", "asset.json", "metadata.json", "parameters.yaml"]
        + (["LICENSE.txt"] if (folder / "LICENSE.txt").exists() else []),
        provenance=provenance,
        acceptance=dict(
            collision_overlay="not_checked", functions="not_checked", robot_video="not_checked"
        ),
    )
    (folder / "asset.json").write_text(json.dumps(manifest, indent=2))
    refresh_dependencies(folder / "asset.json")
    register(AssetLibrary(root / "assets"), folder.relative_to(root / "assets"), manifest)


def rods(root):
    for length in ("long", "short"):
        source = root / f"assets/models/objects/support_rod/variants/straight_capped_{length}/v1"
        for finish, color, metallic, roughness in [
            ("black_anodized", (0.035, 0.045, 0.06), 0.65, 0.42),
            ("champagne_anodized", (0.44, 0.29, 0.12), 0.80, 0.25),
        ]:
            folder = source.parents[1] / f"{finish}_{length}" / "v1"
            folder.mkdir(parents=True, exist_ok=False)
            stage = Usd.Stage.CreateNew(str(folder / "asset.usd"))
            model = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
            stage.SetDefaultPrim(model)
            UsdGeom.SetStageMetersPerUnit(stage, 1)
            UsdGeom.SetStageUpAxis(stage, "Z")
            model.GetReferences().AddReference(f"../../straight_capped_{length}/v1/asset.usd")
            shader = UsdShade.Shader(stage.GetPrimAtPath("/Model/Materials/brushed_metal/Shader"))
            shader.GetInput("diffuseColor").Set(Gf.Vec3f(*color))
            shader.GetInput("metallic").Set(metallic)
            shader.GetInput("roughness").Set(roughness)
            stage.GetRootLayer().Save()
            params = yaml.safe_load((source / "parameters.yaml").read_text())
            params["parameters"]["usd_path"] = "asset.usd"
            metadata = json.loads((source / "metadata.json").read_text())
            metadata["visual"]["finish"] = finish
            metadata["visual"]["scope"] = (
                "Same mesh and rubber caps; only shaft visual PBR finish differs. Physics material remains unchanged."
            )
            save_package(
                root,
                folder,
                f"support_rod_{finish}_{length}",
                params,
                metadata,
                {
                    "source": "Original straight_capped mesh referenced without modification",
                    "derived_from": str(source.relative_to(root)),
                    "adaptation": "Thin visual anodized finish; unchanged dimensions, mass, inertia, colliders and rubber friction.",
                },
            )


def obj(path):
    vertices = []
    uv = []
    normals = []
    faces = []
    for line in path.read_text().splitlines():
        a = line.split()
        if not a:
            continue
        if a[0] == "v":
            vertices.append([float(x) for x in a[1:4]])
        elif a[0] == "vt":
            uv.append([float(x) for x in a[1:3]])
        elif a[0] == "vn":
            normals.append([float(x) for x in a[1:4]])
        elif a[0] == "f":
            faces.append([[int(x) - 1 if x else None for x in token.split("/")] for token in a[1:]])
    return np.asarray(vertices), uv, normals, faces


def balls(root, source_root):
    for source_id, variant in [
        ("053_mini_soccer_ball", "ycb_mini_soccer_wind"),
        ("056_tennis_ball", "ycb_mini_tennis_wind"),
    ]:
        source = source_root / source_id / "google_16k"
        points, uv, normals, faces = obj(source / "textured.obj")
        center_radius = np.linalg.lstsq(
            np.c_[2 * points, np.ones(len(points))], np.sum(points * points, axis=1), rcond=None
        )[0]
        center = center_radius[:3]
        scale = 0.018 / np.max(abs(points - center))
        points = (points - center) * scale
        radial = np.linalg.norm(points, axis=1)
        error = abs(radial - 0.018)
        points *= (0.018 / radial)[:, None]
        if float(np.quantile(error, 0.99)) > 0.0015:
            raise ValueError(f"{source_id}: source is insufficiently spherical")
        family = root / "assets/models/objects/ball"
        design = family / "designs" / source_id
        design.mkdir(parents=True, exist_ok=False)
        for f in ["textured.obj", "textured.mtl", "texture_map.png"]:
            shutil.copy2(source / f, design / f)
        url = f"https://ycb-benchmarks.s3.amazonaws.com/data/google/{source_id}_google_16k.tgz"
        provenance = dict(
            source="YCB Object and Model Set",
            source_id=source_id,
            url=url,
            license="CC-BY-4.0",
            license_url="https://ycb-benchmarks.s3.amazonaws.com/index.html",
            attribution="Calli et al., YCB Object and Model Set",
            source_files_sha256={
                f: hashlib.sha256((design / f).read_bytes()).hexdigest()
                for f in ["textured.obj", "textured.mtl", "texture_map.png"]
            },
            adaptation="Recentered, uniformly scaled, then radially repaired to an 18 mm sphere; original topology/UV/texture retained. Task mass 35 g and matched wind-task friction/restitution, not full-size YCB physics.",
        )
        (design / "SOURCE.json").write_text(json.dumps(provenance, indent=2))
        (design / "LICENSE.txt").write_text(
            "YCB Object and Model Set\nCreative Commons Attribution 4.0 International (CC BY 4.0)\nhttps://creativecommons.org/licenses/by/4.0/\nAttribution: Calli et al., YCB Object and Model Set\nSource: "
            + url
            + "\nChanges: mesh recentered and uniformly scaled for a miniature appearance; USD conversion with original UV and diffuse texture; radial scan-noise repair to a true sphere.\n"
        )
        folder = family / "variants" / variant / "v1"
        folder.mkdir(parents=True, exist_ok=False)
        stage = Usd.Stage.CreateNew(str(folder / "asset.usd"))
        model = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
        stage.SetDefaultPrim(model)
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, "Z")
        mesh = UsdGeom.Mesh.Define(stage, "/Model/Source")
        mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
        mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
        mesh.CreateFaceVertexIndicesAttr([v[0] for f in faces for v in f])
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDoubleSidedAttr(True)
        mesh.CreateExtentAttr(
            [Gf.Vec3f(*map(float, points.min(axis=0))), Gf.Vec3f(*map(float, points.max(axis=0)))]
        )
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        ).Set([Gf.Vec2f(*uv[v[1]]) for f in faces for v in f])
        mesh.CreateNormalsAttr(
            [Gf.Vec3f(*map(float, points[v[0]] / 0.018)) for f in faces for v in f]
        )
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        mat = UsdShade.Material.Define(stage, "/Model/Materials/Surface")
        shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Shader"))
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0)
        read = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("UV"))
        read.CreateIdAttr("UsdPrimvarReader_float2")
        read.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        read.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        tex = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Texture"))
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
            Sdf.AssetPath(f"../../../designs/{source_id}/texture_map.png")
        )
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            read.ConnectableAPI(), "result"
        )
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.ConnectableAPI(), "rgb"
        )
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        UsdPhysics.RigidBodyAPI.Apply(model)
        mass = UsdPhysics.MassAPI.Apply(model)
        mass.CreateMassAttr(0.035)
        mass.CreateCenterOfMassAttr(Gf.Vec3f(0))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*([0.4 * 0.035 * 0.018**2] * 3)))
        sphere = UsdGeom.Sphere.Define(stage, "/Model/ContactSphere")
        sphere.CreateRadiusAttr(0.018)
        sphere.CreateVisibilityAttr("invisible")
        UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
        material = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
        material.CreateStaticFrictionAttr(0.25)
        material.CreateDynamicFrictionAttr(0.18)
        material.CreateRestitutionAttr(0.15)
        UsdShade.MaterialBindingAPI.Apply(model).Bind(mat, materialPurpose="physics")
        stage.GetRootLayer().Save()
        shutil.copy2(design / "LICENSE.txt", folder / "LICENSE.txt")
        params = yaml.safe_load(
            (family / "variants/robodojo_baseball_wind/v4/parameters.yaml").read_text()
        )
        params["parameters"]["parts"][0]["half_size"] = np.max(abs(points), axis=0).tolist()
        params["parameters"]["usd_path"] = "asset.usd"
        metadata = dict(
            geometry=dict(
                units="m",
                up_axis="Z",
                source_center_m=center.tolist(),
                source_uniform_scale=scale,
                vertices=len(points),
                faces=len(faces),
                sphere_fit_p99_error_m=float(np.quantile(error, 0.99)),
                sphere_fit_max_error_m=float(error.max()),
            ),
            physics=dict(
                radius_m=0.018,
                mass_kg=0.035,
                source="Matched wind-task mass/inertia estimates; not real sports-ball measurements",
                collision="Analytic sphere matched to radially repaired spherical appearance",
            ),
            visual=dict(
                source_texture="original YCB texture_map.png", uv="original face-varying OBJ UV"
            ),
            passive=dict(functional={"rolling_surface": {"radius_m": 0.018}}),
            provenance=provenance,
        )
        save_package(root, folder, variant, params, metadata, provenance)
        print(variant, "P99 deviation mm", float(np.quantile(error, 0.99)) * 1000, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    rods(root)
    balls(root, args.source_root)
