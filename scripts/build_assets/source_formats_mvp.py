"""Offline source-format helpers; runtime continues to load USD only."""

import zipfile
from pathlib import Path, PurePosixPath


def unpack_usdz(source, target):
    """Preserve archive contents and authored layers, exporting its entry as asset.usd."""
    from pxr import Sdf, UsdUtils

    source, target = Path(source), Path(target)
    if target.exists():
        raise FileExistsError(target)
    with zipfile.ZipFile(source) as archive:
        members = [info for info in archive.infolist() if not info.is_dir()]
        entry = PurePosixPath(members[0].filename)
        if entry.suffix.lower() not in {".usd", ".usda", ".usdc"} or entry.parent != PurePosixPath(
            "."
        ):
            raise ValueError("This intake requires a top-level USD entry")
        mapping = {str(entry): "asset.usd"}
        names = [info.filename for info in members]
        if len(set(names)) != len(names) or ("asset.usd" in names and str(entry) != "asset.usd"):
            raise ValueError("Archive has ambiguous destination names")
        for info in members:
            relative = PurePosixPath(info.filename)
            if relative.is_absolute() or ".." in relative.parts or "\\" in info.filename:
                raise ValueError("Unsafe archive member")
        target.mkdir(parents=True)
        for info in members:
            destination = target / mapping.get(info.filename, info.filename)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(info))
        for info in members:
            old = PurePosixPath(info.filename)
            if old.suffix.lower() not in {".usd", ".usda", ".usdc"}:
                continue
            destination = target / mapping.get(str(old), str(old))
            layer = Sdf.Layer.FindOrOpen(str(destination))
            if not layer:
                raise ValueError(f"Cannot read layer {destination}")

            def rewrite(authored):
                if not authored:
                    return authored
                import posixpath

                relative = posixpath.normpath(str(old.parent / authored))
                if relative not in mapping:
                    return authored
                return posixpath.relpath(
                    mapping[relative], destination.parent.relative_to(target).as_posix()
                )

            clone = Sdf.Layer.CreateAnonymous(".usda")
            clone.TransferContent(layer)
            UsdUtils.ModifyAssetPaths(clone, rewrite, keepEmptyPathsInArrays=True)
            if str(old) == str(entry) or clone.ExportToString() != layer.ExportToString():
                encoding = "usda" if archive.read(info).startswith(b"#usda") else "usdc"
                clone.Export(str(destination), args={"format": encoding})
    return target / "asset.usd"


def stl_to_usd(source, destination, color=(0.55, 0.55, 0.55)):
    """Import triangle geometry; STL supplies no UVs or texture material."""
    import trimesh
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    mesh = trimesh.load(source, force="mesh", process=False)
    stage = Usd.Stage.CreateNew(str(destination))
    root = UsdGeom.Xform.Define(stage, "/Model")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, "Z")
    visual = UsdGeom.Mesh.Define(stage, "/Model/Visual")
    replace_mesh(visual, mesh.vertices, mesh.faces)
    visual.CreateNormalsAttr([Gf.Vec3f(*n) for n in mesh.face_normals])
    visual.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
    material = UsdShade.Material.Define(stage, "/Model/Material")
    shader = UsdShade.Shader.Define(stage, "/Model/Material/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.55)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(visual.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()
    return mesh


def replace_mesh(mesh, vertices, faces):
    """Replace mesh topology only, retaining material bindings and physics attributes."""
    import numpy as np
    from pxr import Gf

    vertices, faces = np.asarray(vertices), np.asarray(faces)
    mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in vertices])
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
    mesh.CreateExtentAttr([Gf.Vec3f(*vertices.min(0)), Gf.Vec3f(*vertices.max(0))])
    mesh.CreateSubdivisionSchemeAttr("none")


def normalize_identity_root_orientation(path):
    """Match the existing placement contract, only when conversion is numerically exact."""
    from pxr import Gf, Sdf, Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    attr = root.GetAttribute("xformOp:orient")
    if not attr or attr.GetTypeName() != Sdf.ValueTypeNames.Quatd:
        return []
    value = attr.Get()
    if value != Gf.Quatd(1) or attr.GetNumTimeSamples():
        raise ValueError("Non-identity or animated root rotation needs explicit validation")
    order = UsdGeom.Xformable(root).GetXformOpOrderAttr().Get()
    custom, variability = attr.IsCustom(), attr.GetVariability()
    root.RemoveProperty("xformOp:orient")
    root.CreateAttribute(
        "xformOp:orient", Sdf.ValueTypeNames.Quatf, custom=custom, variability=variability
    ).Set(Gf.Quatf(1))
    UsdGeom.Xformable(root).GetXformOpOrderAttr().Set(order)
    stage.GetRootLayer().Save()
    return [
        {
            "attribute": str(root.GetPath()) + ".xformOp:orient",
            "before": "quatd",
            "after": "quatf",
            "identity_exact": True,
        }
    ]
