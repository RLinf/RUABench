"""Inspect prepared assets, dependencies and authored collision geometry.

Collision overlays reconstruct authored hulls, not PhysX cooked buffers or
contact/rest offsets.
"""

import argparse
import json
import math
from contextlib import contextmanager
from itertools import combinations, product
from pathlib import Path


def collider_shape_overlay(stage, prefixes):
    """Copy actual collider shapes into a visual-only translucent overlay."""
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    root = "/World/AssetReviewOverlay"
    if stage.GetPrimAtPath(root):
        stage.RemovePrim(root)
    sources = [
        p
        for p in stage.Traverse()
        if p.HasAPI(UsdPhysics.CollisionAPI)
        and p.IsA(UsdGeom.Gprim)
        and any(
            str(p.GetPath()) == prefix or str(p.GetPath()).startswith(prefix + "/")
            for prefix in prefixes
        )
    ]
    UsdGeom.Xform.Define(stage, root)
    material = UsdShade.Material.Define(stage, root + "/Material")
    shader = UsdShade.Shader.Define(stage, root + "/Material/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 0.12, 0.05))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.4)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    cache = UsdGeom.XformCache()
    flattened = stage.Flatten()
    for i, prim in enumerate(sources):
        path = root + f"/collider_{i}"
        if not Sdf.CopySpec(flattened, prim.GetPath(), stage.GetRootLayer(), path):
            raise RuntimeError(f"cannot copy collider {prim.GetPath()}")
        copy = stage.GetPrimAtPath(path)
        copy.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit([]))
        xform = UsdGeom.Xformable(copy)
        xform.ClearXformOpOrder()
        xform.AddTransformOp(opSuffix="review_world").Set(cache.GetLocalToWorldTransform(prim))
        UsdGeom.Imageable(copy).MakeVisible()
        UsdShade.MaterialBindingAPI.Apply(copy).Bind(material)
        assert not copy.HasAPI(UsdPhysics.CollisionAPI)
        assert not copy.HasAPI(UsdPhysics.RigidBodyAPI)
    return root, len(sources)


def touching(pairs, first, second):
    def under(path, prefix):
        return path == prefix or path.startswith(prefix + "/")

    return any(
        (under(a, first) and under(b, second)) or (under(b, first) and under(a, second))
        for a, b in pairs
    )


def entity_paths(specifications):
    """Return the authored prim path of each built scene entity."""
    return {
        name: spec.prim_path or "/World/Objects/" + name for name, spec in specifications.items()
    }


def sustained(states, predicate, duration=0.5):
    since = None
    for state in states:
        now = state["sim_time_s"]
        if predicate(state):
            since = now if since is None else since
            if now - since >= duration - 1e-8:
                return True
        else:
            since = None
    return False


def check_usd(path, *, dependencies=True, runtime_dependencies=()):
    """Open an asset and check references, textures, units and physical values."""
    from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils

    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    stage = Usd.Stage.Open(path.as_posix())
    if not stage or not stage.GetDefaultPrim():
        raise ValueError(f"USD requires defaultPrim: {path}")
    if UsdGeom.GetStageMetersPerUnit(stage) != 1 or UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError(f"USD must use metres and Z up: {path}")
    if dependencies:
        _, _, missing = UsdUtils.ComputeAllDependencies(str(path))
        missing = [p for p in missing if p not in runtime_dependencies]
        if missing:
            raise FileNotFoundError(f"Unresolved USD dependencies in {path}: {missing}")
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            for rel in (joint.GetBody0Rel(), joint.GetBody1Rel()):
                for target in rel.GetTargets():
                    if not stage.GetPrimAtPath(target):
                        raise ValueError(f"Missing joint body {target} in {path}")
            lo, hi = (
                prim.GetAttribute("physics:lowerLimit"),
                prim.GetAttribute("physics:upperLimit"),
            )
            if lo and hi and lo.Get() is not None and hi.Get() is not None and lo.Get() > hi.Get():
                raise ValueError(f"Reversed joint limits at {prim.GetPath()}")
        if prim.HasAPI(UsdPhysics.MassAPI):
            mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
            if mass is not None and (not math.isfinite(mass) or mass < 0):
                raise ValueError(f"Invalid mass at {prim.GetPath()}")
    return stage


def material_bindings(stage):
    """Read materials from the stage already opened by the caller."""
    from pxr import UsdGeom, UsdShade

    path = Path(stage.GetRootLayer().realPath)
    rows = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Gprim):
            continue
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not material:
            continue
        shader = material.ComputeSurfaceSource()[0]
        if not shader:
            continue
        values = {}
        for channel, default in [
            ("diffuseColor", [0.5, 0.5, 0.5]),
            ("roughness", 0.5),
            ("metallic", 0.0),
            ("opacity", 1.0),
            ("emissiveColor", [0.0, 0.0, 0.0]),
        ]:
            inp = shader.GetInput(channel)
            value = inp.Get() if inp else default
            values[channel] = (
                list(value) if hasattr(value, "__len__") and not isinstance(value, str) else value
            )
        textures = {}
        for channel in ("diffuseColor", "roughness", "metallic", "normal"):
            inp = shader.GetInput(channel)
            if not inp or not inp.HasConnectedSource():
                continue
            tex = UsdShade.Shader(inp.GetConnectedSource()[0])
            asset = tex.GetInput("file").Get()
            st = tex.GetInput("st")
            scale = [1.0, 1.0]
            if st and st.HasConnectedSource():
                uv = UsdShade.Shader(st.GetConnectedSource()[0])
                s = uv.GetInput("scale")
                if s:
                    scale = list(s.Get())
            tint = tex.GetInput("scale")
            bias = tex.GetInput("bias")
            textures[channel] = {
                "file": asset.resolvedPath or str(path.parent / asset.path),
                "color_space": tex.GetInput("sourceColorSpace").Get(),
                "uv_scale": scale,
                "scale": list(tint.Get()) if tint else [1, 1, 1, 1],
                "bias": list(bias.Get()) if bias else [0, 0, 0, 0],
            }
        rows[str(prim.GetPath())] = {
            "material": str(material.GetPath()),
            "type": prim.GetTypeName(),
            "values": values,
            "textures": textures,
        }
    return rows


def _json_value(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if hasattr(value, "__iter__") and not isinstance(value, str):
        return [_json_value(item) for item in value]
    return value


def surface_meshes(stage, root, *, collision=False, live_pose=None):
    """Read visible or authored collision surfaces without changing the stage.

    Convex hulls are reconstructed, not read from PhysX cooked buffers. Returned
    meshes use stage coordinate units (metres in RBench), or the supplied
    measured rigid pose in those same units.
    """
    import numpy as np
    import trimesh
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    prim = stage.GetPrimAtPath(root)
    if not prim:
        raise ValueError(f"missing review root: {root}")
    correction = Gf.Matrix4d(1)
    if live_pose is not None:
        authored = Gf.Transform(cache.GetLocalToWorldTransform(prim))
        old = Gf.Matrix4d(1)
        old.SetRotate(authored.GetRotation())
        old.SetTranslateOnly(authored.GetTranslation())
        position, quaternion = live_pose
        live = Gf.Matrix4d(1)
        live.SetRotate(Gf.Rotation(Gf.Quatd(quaternion[0], Gf.Vec3d(*quaternion[1:]))))
        live.SetTranslateOnly(Gf.Vec3d(*position))
        correction = old.GetInverse() * live
    result = []
    for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not child.IsA(UsdGeom.Gprim):
            continue
        collider = child.HasAPI(UsdPhysics.CollisionAPI)
        if collision:
            if (
                not collider
                or UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Get() is False
            ):
                continue
        else:
            imageable = UsdGeom.Imageable(child)
            if imageable.ComputeVisibility() == "invisible" or imageable.ComputePurpose() not in {
                "default",
                "render",
            }:
                continue
        approximation = "analytic"
        if child.IsA(UsdGeom.Cube):
            size = float(UsdGeom.Cube(child).GetSizeAttr().Get())
            mesh = trimesh.creation.box(extents=[size] * 3)
        elif child.IsA(UsdGeom.Mesh):
            usd_mesh = UsdGeom.Mesh(child)
            vertices = np.asarray(usd_mesh.GetPointsAttr().Get(), dtype=float)
            faces, offset = [], 0
            indices = list(usd_mesh.GetFaceVertexIndicesAttr().Get())
            for size in usd_mesh.GetFaceVertexCountsAttr().Get():
                face = indices[offset : offset + size]
                faces.extend((face[0], face[i], face[i + 1]) for i in range(1, size - 1))
                offset += size
            mesh = trimesh.Trimesh(vertices, faces, process=False)
            if collision:
                approximation = (
                    UsdPhysics.MeshCollisionAPI(child).GetApproximationAttr().Get() or "none"
                )
                if approximation == "convexHull":
                    mesh = mesh.convex_hull
                elif approximation != "none":
                    raise ValueError(
                        f"unsupported collision approximation {approximation}: {child.GetPath()}"
                    )
        else:
            raise ValueError(
                f"unsupported surface primitive {child.GetTypeName()}: {child.GetPath()}"
            )
        matrix = np.asarray(cache.GetLocalToWorldTransform(child) * correction, dtype=float).T
        mesh.apply_transform(matrix)
        result.append((str(child.GetPath()), mesh, approximation))
    if not result:
        raise ValueError(f"no {'collision' if collision else 'visible'} surfaces under {root}")
    return result


def project_collision_lines(pixels, points, position, target, vertical_fov_degrees):
    """Draw pinhole-projected wireframes on a copy; no scene or RGB mutation.

    This is an x-ray overlay: hidden edges remain visible. It does not apply
    depth testing, distortion, PhysX cooking or contact offsets.
    """
    import numpy as np
    from PIL import Image, ImageDraw

    position, target = np.asarray(position, float), np.asarray(target, float)
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-8:
        raise ValueError("review view direction is parallel to world up")
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    width, height = pixels.shape[1], pixels.shape[0]
    focal = height / (2 * np.tan(np.deg2rad(vertical_fov_degrees) / 2))
    camera_points = (np.asarray(points, float).reshape(-1, 3) - position) @ np.stack(
        [right, up, forward], axis=1
    )
    image = Image.fromarray(pixels.copy())
    draw = ImageDraw.Draw(image)
    for a, b in camera_points.reshape(-1, 2, 3):
        a, b = a.copy(), b.copy()
        near = 0.01
        if a[2] < near and b[2] < near:
            continue
        if a[2] < near:
            a += (b - a) * ((near - a[2]) / (b[2] - a[2]))
        if b[2] < near:
            b += (a - b) * ((near - b[2]) / (a[2] - b[2]))
        endpoints = [
            (width / 2 + focal * p[0] / p[2], height / 2 - focal * p[1] / p[2]) for p in (a, b)
        ]
        draw.line(endpoints, fill=(0, 255, 80), width=1)
    return np.asarray(image).copy()


def collision_lines(stage, roots, live_poses=None):
    import numpy as np
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    corrections = {}
    for path, (position, quaternion) in (live_poses or {}).items():
        authored = Gf.Transform(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))
        old = Gf.Matrix4d(1)
        old.SetRotate(authored.GetRotation())
        old.SetTranslateOnly(authored.GetTranslation())
        live = Gf.Matrix4d(1)
        live.SetRotate(Gf.Rotation(Gf.Quatd(quaternion[0], Gf.Vec3d(*quaternion[1:]))))
        live.SetTranslateOnly(Gf.Vec3d(*position))
        # Correct rigid pose while preserving authored collider/parent scales.
        corrections[path] = old.GetInverse() * live
    points, manifest = [], []
    seen = set()
    for root in roots:
        prim = stage.GetPrimAtPath(root)
        if not prim:
            raise ValueError(f"missing review root: {root}")
        count = 0
        for prim in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            path = str(prim.GetPath())
            if path in seen or not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                continue
            seen.add(path)
            count += 1
            approximation = "analytic"
            if prim.IsA(UsdGeom.Cube):
                half = float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
                vertices = list(product((-half, half), repeat=3))
                edges = [
                    (a, b)
                    for a, b in combinations(range(8), 2)
                    if sum(x != y for x, y in zip(vertices[a], vertices[b])) == 1
                ]
            elif prim.IsA(UsdGeom.Mesh):
                mesh = UsdGeom.Mesh(prim)
                vertices = [tuple(map(float, p)) for p in mesh.GetPointsAttr().Get()]
                approximation = (
                    UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() or "none"
                )
                if approximation == "convexHull":
                    from scipy.spatial import ConvexHull

                    faces = ConvexHull(np.asarray(vertices)).simplices.tolist()
                elif approximation == "none":
                    faces, offset = [], 0
                    indices = list(mesh.GetFaceVertexIndicesAttr().Get())
                    for size in mesh.GetFaceVertexCountsAttr().Get():
                        faces.append(indices[offset : offset + size])
                        offset += size
                else:
                    raise ValueError(f"unsupported collision approximation {approximation}: {path}")
                edges = sorted(
                    {
                        tuple(sorted((a, b)))
                        for face in faces
                        for a, b in zip(face, face[1:] + face[:1])
                    }
                )
            else:
                raise ValueError(f"unsupported collision primitive {prim.GetTypeName()}: {path}")
            transform = cache.GetLocalToWorldTransform(prim)
            body = next(
                (
                    root
                    for root in sorted(corrections, key=len, reverse=True)
                    if path == root or path.startswith(root + "/")
                ),
                None,
            )
            if body is not None:
                transform = transform * corrections[body]
            world = [tuple(transform.Transform(Gf.Vec3d(*v))) for v in vertices]
            points.extend(world[index] for edge in edges for index in edge)
            manifest.append(
                {
                    "path": path,
                    "approximation": approximation,
                    "edges": len(edges),
                    "pose_source": body or "authored_static",
                }
            )
        if count == 0:
            raise ValueError(f"no enabled collision geometry under {root}")
    return points, manifest


@contextmanager
def collision_overlay(stage, roots, live_poses=None):
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    path = "/World/RBenchReviewOverlay"
    if stage.GetPrimAtPath(path):
        raise RuntimeError("a review overlay is already active")
    points, manifest = collision_lines(stage, roots, live_poses)
    try:
        UsdGeom.Xform.Define(stage, path)
        curves = UsdGeom.BasisCurves.Define(stage, path + "/Lines")
        curves.CreateTypeAttr("linear")
        curves.CreateWrapAttr("nonperiodic")
        curves.CreatePointsAttr(points)
        curves.CreateCurveVertexCountsAttr([2] * (len(points) // 2))
        curves.CreateWidthsAttr([0.0008])
        curves.SetWidthsInterpolation("constant")
        material = UsdShade.Material.Define(stage, path + "/Material")
        shader = UsdShade.Shader.Define(stage, path + "/Material/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 1, 0.2))
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(curves.GetPrim()).Bind(material)
        yield {
            "geometry": manifest,
            "scope": "authored primitives and reconstructed convex hulls; not PhysX cooked buffers or contact offsets",
            "wire_width_m": 0.0008,
        }
    finally:
        stage.RemovePrim(path)


def compare_surfaces(stage, root, *, samples=12000, seed=0):
    """Measure sampled authored-surface mismatch; not a physical grasp verdict."""
    import numpy as np
    import trimesh

    visual = surface_meshes(stage, root)
    colliders = surface_meshes(stage, root, collision=True)
    visible_mesh = trimesh.util.concatenate([mesh for _, mesh, _ in visual])

    def distances(mesh, points):
        return np.concatenate(
            [
                trimesh.proximity.closest_point(mesh, chunk)[1]
                for chunk in np.array_split(points, max(1, (len(points) + 255) // 256))
            ]
        )

    def summary(values):
        values = np.asarray(values) * 1000
        return {
            "samples": len(values),
            "median_mm": float(np.median(values)),
            "p95_mm": float(np.quantile(values, 0.95)),
            "max_sampled_mm": float(np.max(values)),
            "fraction_over_2mm": float(np.mean(values > 2)),
        }

    rows, outer_distances = [], []
    for index, (path, mesh, approximation) in enumerate(colliders):
        points, _ = trimesh.sample.sample_surface(mesh, samples, seed=seed + index)
        exposed = np.ones(len(points), dtype=bool)
        for other_path, other, _ in colliders:
            if other_path != path:
                exposed &= ~other.contains(points)
        points = points[exposed]
        if not len(points):
            rows.append({"path": path, "status": "inside_other_colliders"})
            continue
        delta = distances(visible_mesh, points)
        rows.append({"path": path, "approximation": approximation, **summary(delta)})
        outer_distances.append(delta)
    points, _ = trimesh.sample.sample_surface(visible_mesh, samples, seed=seed)
    nearest_collision = np.min(
        np.stack([distances(mesh, points) for _, mesh, _ in colliders]), axis=0
    )
    return {
        "root": root,
        "units": "mm",
        "seed": seed,
        "samples_per_collider": samples,
        "method": "area-weighted surface samples; nearest triangle distance; no alignment fitting",
        "scope": "authored analytic shapes and reconstructed convex hulls, excluding internal collider samples; no PhysX cooking or contact/rest offsets",
        "threshold_note": "2 mm is a review flag, not a task rule or a universal acceptance tolerance",
        "visible_paths": [path for path, _, _ in visual],
        "visible_mesh_watertight": bool(visible_mesh.is_watertight),
        "signed_distance_used": False,
        "collision_to_visual": summary(np.concatenate(outer_distances)),
        "visual_to_collision": summary(nearest_collision),
        "colliders": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare-surfaces", action="store_true")
    parser.add_argument("--root", help="USD prim to measure; defaults to defaultPrim")
    parser.add_argument("--samples", type=int, default=12000)
    args = parser.parse_args(argv)
    manifest = args.asset.parent / "asset.json"
    runtime_dependencies = (
        json.loads(manifest.read_text(encoding="utf-8")).get("runtime_dependencies", ())
        if manifest.is_file()
        else ()
    )
    stage = check_usd(args.asset, runtime_dependencies=runtime_dependencies)
    if args.compare_surfaces:
        report = compare_surfaces(
            stage, args.root or str(stage.GetDefaultPrim().GetPath()), samples=args.samples
        )
        text = json.dumps(report, indent=2)
        if args.output:
            args.output.write_text(text + "\n", encoding="utf-8")
        print(text)
        return

    from pxr import UsdGeom, UsdPhysics

    cache = UsdGeom.BBoxCache(0, ["default", "render"], False, True)
    bounds = cache.ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange()
    prims = []
    for prim in stage.Traverse():
        row = {"path": str(prim.GetPath()), "type": prim.GetTypeName()}
        if prim.IsA(UsdGeom.Boundable):
            box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if not box.IsEmpty():
                row["bounds"] = {"min": list(box.GetMin()), "max": list(box.GetMax())}
        physics = {
            attr.GetName(): attr.Get()
            for attr in prim.GetAuthoredAttributes()
            if attr.GetName().startswith(("physics:", "physx", "drive:"))
        }
        # USD vectors/arrays cross the JSON boundary as ordinary lists.
        physics = {name: _json_value(value) for name, value in physics.items()}
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            physics["physics:body0"] = [str(p) for p in joint.GetBody0Rel().GetTargets()]
            physics["physics:body1"] = [str(p) for p in joint.GetBody1Rel().GetTargets()]
        row["physics"] = physics
        row["physics_schemas"] = [
            name for name in prim.GetAppliedSchemas() if name.startswith(("Physics", "Physx"))
        ]
        prims.append(row)
    report = {
        "path": str(args.asset.resolve()),
        "default_prim": str(stage.GetDefaultPrim().GetPath()),
        "bounds": None
        if bounds.IsEmpty()
        else {
            "min": list(bounds.GetMin()),
            "max": list(bounds.GetMax()),
            "size": list(bounds.GetSize()),
        },
        "prims": prims,
        "materials": material_bindings(stage),
    }
    text = json.dumps(report, indent=2, default=str, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
