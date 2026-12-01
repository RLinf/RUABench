"""Prepare task-owned letter and document assets without editing shared models."""

import argparse
import json
import string
from pathlib import Path


def mesh(stage, path, points, faces, material=None, collision=False):
    import numpy as np
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    result = UsdGeom.Mesh.Define(stage, path)
    result.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in points])
    result.CreateFaceVertexCountsAttr([len(f) for f in faces])
    result.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    result.CreateSubdivisionSchemeAttr("none")
    normals = []
    vertices = np.asarray(points, dtype=float)
    for f in faces:
        n = np.cross(vertices[f[1]] - vertices[f[0]], vertices[f[2]] - vertices[f[0]])
        n = n / max(float(np.linalg.norm(n)), 1e-20)
        normals.extend([Gf.Vec3f(*map(float, n))] * len(f))
    result.CreateNormalsAttr(normals)
    result.SetNormalsInterpolation("faceVarying")
    if material:
        UsdShade.MaterialBindingAPI.Apply(result.GetPrim()).Bind(material)
    if collision:
        UsdPhysics.CollisionAPI.Apply(result.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(result.GetPrim()).CreateApproximationAttr("convexHull")
        result.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdGeom.Imageable(result).MakeInvisible()
        result.GetPrim().CreateAttribute("rbench:planningGroup", Sdf.ValueTypeNames.String).Set(
            "body"
        )
        result.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
        result.GetPrim().CreateAttribute(
            "physxCollision:contactOffset", Sdf.ValueTypeNames.Float
        ).Set(0.0005)
        result.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(
            0
        )
    return result


def surface(stage, path, color, *, roughness=0.48, metallic=0):
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def font_outline(font_path, letter, *, corner_radius_m=0.00045):
    import numpy as np
    from fontTools.pens.basePen import BasePen
    from fontTools.ttLib import TTFont
    from shapely.geometry import Polygon

    font = TTFont(font_path)
    glyphs = font.getGlyphSet()

    class OutlinePen(BasePen):
        def __init__(self):
            super().__init__(glyphs)
            self.contours, self.current = [], []

        def _moveTo(self, p):
            self.current = [p]

        def _lineTo(self, p):
            self.current.append(p)

        def _qCurveToOne(self, p1, p2):
            p0 = np.array(self.current[-1])
            for t in np.linspace(0, 1, 13)[1:]:
                self.current.append(
                    tuple((1 - t) ** 2 * p0 + 2 * t * (1 - t) * np.array(p1) + t * t * np.array(p2))
                )

        def _curveToOne(self, p1, p2, p3):
            p0 = np.array(self.current[-1])
            for t in np.linspace(0, 1, 17)[1:]:
                self.current.append(
                    tuple(
                        (1 - t) ** 3 * p0
                        + 3 * t * (1 - t) ** 2 * np.array(p1)
                        + 3 * t * t * (1 - t) * np.array(p2)
                        + t**3 * np.array(p3)
                    )
                )

        def _closePath(self):
            self.contours.append(self.current)

    pen = OutlinePen()
    glyphs[font.getBestCmap()[ord(letter)]].draw(pen)
    result = Polygon()
    for contour in pen.contours:
        result = result.symmetric_difference(Polygon(contour).buffer(0))
    from shapely import affinity

    x0, y0, x1, y1 = result.bounds
    result = affinity.translate(result, -(x0 + x1) / 2, -(y0 + y1) / 2)
    scale = 0.048 / (y1 - y0)
    result = affinity.scale(result, xfact=scale, yfact=scale, origin=(0, 0))
    return result.buffer(corner_radius_m, quad_segs=4).simplify(0.00006, preserve_topology=True)


def extruded(polygon, half_height):
    import numpy as np
    import shapely

    vertices, faces, pieces = [], [], []
    for triangle in shapely.get_parts(shapely.constrained_delaunay_triangles(polygon)):
        xy = np.array(triangle.exterior.coords[:3], dtype=float)
        points = np.vstack(
            (np.column_stack((xy, [-half_height] * 3)), np.column_stack((xy, [half_height] * 3)))
        )
        f = [[0, 2, 1], [3, 4, 5], [0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]]
        offset = len(vertices)
        vertices.extend(points.tolist())
        faces.extend([[i + offset for i in face] for face in f[:2]])
        pieces.append((points, f))
    for ring in [polygon.exterior, *polygon.interiors]:
        xy = np.array(ring.coords[:-1])
        count, offset = len(xy), len(vertices)
        vertices.extend(np.column_stack((xy, [-half_height] * count)).tolist())
        vertices.extend(np.column_stack((xy, [half_height] * count)).tolist())
        for i in range(count):
            j = (i + 1) % count
            faces.append([offset + i, offset + j, offset + count + j, offset + count + i])
    # Weld shared vertices so the visible surface is one continuous solid.
    import trimesh

    triangles = [[f[0], f[i], f[i + 1]] for f in faces for i in range(1, len(f) - 1)]
    model = trimesh.Trimesh(vertices, triangles, process=True)
    grouped = {}
    for face in model.faces:
        key = tuple(sorted(face))
        grouped.setdefault(key, []).append(face)
    model = trimesh.Trimesh(
        model.vertices, [v[0] for v in grouped.values() if len(v) == 1], process=True
    )
    model.fix_normals()
    return model.vertices, model.faces, pieces


def source_mesh(path, letter):
    import numpy as np
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.XformCache()
    prim = next(
        p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and "/visual/" in str(p.GetPath())
    )
    model = UsdGeom.Mesh(prim)
    points = np.array(
        [
            cache.GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(p))
            for p in model.GetPointsAttr().Get()
        ]
    )
    if letter != "T":
        points = points[:, [0, 2, 1]] * [1, 1, -1]
    else:
        points = points[:, [1, 0, 2]] * [1, -1, 1]
    center = (points.min(0) + points.max(0)) / 2
    points -= center
    points *= 0.048 / np.ptp(points[:, 1])
    indices = model.GetFaceVertexIndicesAttr().Get()
    faces, start = [], 0
    for count in model.GetFaceVertexCountsAttr().Get():
        f = list(indices[start : start + count])
        faces.extend([[f[0], f[i], f[i + 1]] for i in range(1, count - 1)])
        start += count
    return points, np.array(faces, dtype=int)


def letters(args):
    import coacd
    import numpy as np
    import yaml
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    coacd.set_log_level("error")
    library = args.library
    records = []
    for letter in args.select:
        target = library / ("letter_" + letter)
        target.mkdir(exist_ok=True)
        imported = letter in "BDJORT"
        if imported:
            points, faces = source_mesh(args.sources / letter.lower() / "object.usdz", letter)
            outline = (
                unary_union([Polygon(points[f, :2]) for f in faces])
                .buffer(0.000001)
                .buffer(-0.000001)
            )
            if letter == "T":
                points, faces, pieces = extruded(outline, float(np.ptp(points[:, 2]) / 2))
            else:
                model = coacd.Mesh(points, faces)
                pieces = coacd.run_coacd(
                    model,
                    threshold=0.012,
                    preprocess_mode="off",
                    resolution=3000,
                    mcts_iterations=100,
                    mcts_nodes=12,
                    seed=0,
                )
            origin = "RoboDojo / Rigid / " + letter.lower() + "/00000/object.usdz"
        else:
            outline = font_outline(args.font, letter)
            points, faces, pieces = extruded(outline, 0.007)
            origin = "Noto Sans Bold outline; original rigid extrusion"
        stage = Usd.Stage.CreateNew(str(target / "asset.usd"))
        root = UsdGeom.Xform.Define(stage, "/Model")
        stage.SetDefaultPrim(root.GetPrim())
        UsdGeom.SetStageUpAxis(stage, "Z")
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(0.06)
        finish = surface(stage, "/Model/body/Material", (0.26, 0.50, 0.70))
        visible = mesh(stage, "/Model/body/geometry", points, faces, finish)
        if imported and letter != "T":
            import trimesh

            smooth = trimesh.Trimesh(points, faces, process=False).vertex_normals
            visible.CreateNormalsAttr([Gf.Vec3f(*map(float, n)) for n in smooth])
            visible.SetNormalsInterpolation("vertex")
        physics = UsdShade.Material.Define(stage, "/Model/PhysicsMaterial")
        api = UsdPhysics.MaterialAPI.Apply(physics.GetPrim())
        api.CreateStaticFrictionAttr(0.7)
        api.CreateDynamicFrictionAttr(0.6)
        for i, (p, f) in enumerate(pieces):
            collider = mesh(stage, f"/Model/Collisions/part_{i}", p, f, collision=True)
            UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(
                physics, materialPurpose="physics"
            )
        stage.GetRootLayer().Save()
        # The widest inscribed region avoids the holes at the bounding-box centre.
        from shapely.ops import polylabel

        grip = polylabel(outline, tolerance=0.0001)
        if letter == "M":
            from shapely.geometry import Point

            # A centred cross-section keeps both outer stems inside the open fingers.
            grip = Point(0, -0.008)
        if letter == "O":
            from shapely.geometry import Point

            # Pinch the side of the ring rather than its curved lower cross-section.
            grip = Point(0.017, 0)
        half = np.ptp(points, axis=0) / 2
        params = dict(
            half_size=half.tolist(),
            mass_kg=0.06,
            usd_path="asset.usd",
            parts=[
                dict(
                    name="body",
                    half_size=half.tolist(),
                    position=[0, 0, 0],
                    color=[0.26, 0.50, 0.70],
                    collision=False,
                )
            ],
            grasp_local_offset_m=[grip.x, grip.y, float(half[2]) + 0.028],
            grasp_offset_m=float(half[2]) + 0.028,
            support_height_m=float(half[2]),
        )
        (target / "parameters.yaml").write_text(
            yaml.safe_dump(dict(asset_id="template/compound", parameters=params), sort_keys=False),
            encoding="utf-8",
        )
        record = dict(
            letter=letter,
            source=origin,
            upstream_revision="35efbc7dedfdbeeb6e95fb749bd885d73d483e41" if imported else None,
            size_m=np.ptp(points, axis=0).tolist(),
            colliders=len(pieces),
            grasp_xy_m=[grip.x, grip.y],
            holes=[
                list(Polygon(r).representative_point().coords)[0]
                for r in outline.interiors
                if Polygon(r).area > 2e-6
            ],
            font_license="SIL OFL 1.1" if not imported else None,
            upstream_url="https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo"
            if imported
            else None,
        )
        (target / "SOURCE.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        records.append(record)
        print(
            letter, "RoboDojo" if imported else "Noto outline", len(points), len(pieces), flush=True
        )
    args.output.write_text(json.dumps(records, indent=2), encoding="utf-8")


def documents(args):
    import numpy as np
    import yaml
    from PIL import Image, ImageDraw, ImageFont
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
    from shapely.geometry import box

    from rbench.env.scene.scene_types import EntitySpec
    from scripts.build_assets.geometry import author

    library = args.library
    records = []

    def rounded(hx, hy, r):
        return box(-hx + r, -hy + r, hx - r, hy - r).buffer(r, quad_segs=8)

    def solid(name, outline, half, color, *, dynamic=False, z=0):
        target = library / name
        target.mkdir(exist_ok=True)
        stage = Usd.Stage.CreateNew(str(target / "asset.usd"))
        root = UsdGeom.Xform.Define(stage, "/Model")
        stage.SetDefaultPrim(root.GetPrim())
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, "Z")
        if dynamic:
            UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
            UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(0.025)
        else:
            UsdPhysics.RigidBodyAPI.Apply(root.GetPrim()).CreateKinematicEnabledAttr(True)
        p, f, pieces = extruded(outline, half)
        p[:, 2] += z
        mat = surface(stage, "/Model/body/Material", color, roughness=0.65)
        mesh(stage, "/Model/body/geometry", p, f, mat)
        # These rounded plates are convex; their real boundary is the collider.
        mesh(stage, "/Model/Collisions/plate", p, f, collision=True)
        extents = np.ptp(p, axis=0) / 2
        params = dict(
            usd_path="asset.usd",
            half_size=extents.tolist(),
            mass_kg=0.025,
            support_height_m=z + half,
            parts=[
                dict(
                    name="body",
                    half_size=extents.tolist(),
                    position=[0, 0, z],
                    color=color,
                    collision=False,
                )
            ],
        )
        return target, stage, params

    def save(target, stage, params, source):
        stage.GetRootLayer().Save()
        (target / "parameters.yaml").write_text(
            yaml.safe_dump(
                dict(
                    asset_id="template/hinge" if "axis" in params else "template/compound",
                    parameters=params,
                ),
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        row = dict(asset=target.name, source=source, units="m_kg_s")
        (target / "SOURCE.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
        records.append(row)

    for page in (1, 2, 3):
        target, stage, params = solid(
            f"document_card_{page}",
            rounded(0.026, 0.036, 0.0018),
            0.0015,
            (0.92, 0.91, 0.86),
            dynamic=True,
        )
        params.update(grasp_local_offset_m=[0, 0, 0.047], grasp_offset_m=0.047)
        image = Image.new("RGB", (520, 720), (245, 243, 232))
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(str(args.font), 470)
        small = ImageFont.truetype(str(args.font), 34)
        draw.rounded_rectangle((18, 18, 502, 702), radius=14, outline=(95, 105, 110), width=3)
        draw.text((260, 55), f"PAGE {page} / 3", font=small, fill=(55, 65, 75), anchor="mt")
        bounds = draw.textbbox((0, 0), str(page), font=font, stroke_width=3)
        origin = (260 - (bounds[0] + bounds[2]) / 2, 475 - (bounds[1] + bounds[3]) / 2)
        draw.text(origin, str(page), font=font, fill=(15, 20, 25), stroke_width=3)
        image.save(target / "page.png")
        p = [
            [-0.026, -0.036, 0.00151],
            [0.026, -0.036, 0.00151],
            [0.026, 0.036, 0.00151],
            [-0.026, 0.036, 0.00151],
        ]
        ink = UsdShade.Material.Define(stage, "/Model/InkMaterial")
        tex = UsdShade.Shader.Define(stage, "/Model/InkMaterial/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath("page.png"))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        st = UsdShade.Shader.Define(stage, "/Model/InkMaterial/UV")
        st.CreateIdAttr("UsdPrimvarReader_float2")
        st.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            st.ConnectableAPI(), "result"
        )
        shader = UsdShade.Shader.Define(stage, "/Model/InkMaterial/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex.ConnectableAPI(), "rgb"
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
        ink.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        panel = mesh(stage, "/Model/Print", p, [[0, 1, 2, 3]], ink)
        UsdGeom.PrimvarsAPI(panel).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex"
        ).Set([(0, 0), (1, 0), (1, 1), (0, 1)])
        save(
            target,
            stage,
            params,
            "Original rounded rigid document card, 3 mm thick; deterministic page artwork",
        )

    from shapely import affinity

    target, stage, params = solid(
        "document_stack_board",
        affinity.translate(rounded(0.08, 0.055, 0.006), xoff=0.02),
        0.003,
        (0.47, 0.32, 0.19),
        z=0.003,
    )
    params["contact_target"] = True
    save(target, stage, params, "Original rounded clipboard base; one stack position")

    target = library / "document_stack_clip"
    target.mkdir(exist_ok=True)
    params = dict(
        axis=[0, -1, 0],
        angle_limits_rad=[0, 1.3],
        initial_angle_rad=1.2,
        mass_kg=0.03,
        half_size=[0.085, 0.032],
        joint_stiffness=0,
        joint_damping=0.08,
        effort_limit_nm=0.1,
        handle_offset_m=[0.065, 0, 0.012],
        excluded_collision_pairs=[["fixed/base", "moving/bar"]],
        fixed_parts=[
            dict(
                name="base",
                half_size=[0.008, 0.026, 0.01],
                position=[0, 0, -0.004],
                color=[0.5, 0.52, 0.55],
            )
        ],
        moving_parts=[
            dict(
                name="bar",
                half_size=[0.04, 0.025, 0.002],
                position=[0.035, 0, 0],
                color=[0.65, 0.68, 0.7],
            )
        ],
    )
    stage = author(
        target / "asset.usd",
        EntitySpec("clip", "mechanism", "template/hinge", (0, 0, 0), params),
        "hinge",
    )
    stage.GetPrimAtPath("/Model/moving").CreateAttribute(
        "physxRigidBody:solverVelocityIterationCount", Sdf.ValueTypeNames.Int, custom=False
    ).Set(2)
    for path, outline, half, z, offset in [
        ("/Model/fixed/base", rounded(0.008, 0.028, 0.004), 0.01, -0.004, 0),
        ("/Model/moving/bar", rounded(0.04, 0.025, 0.005), 0.0015, 0, 0.035),
        ("/Model/moving/pad", rounded(0.009, 0.023, 0.003), 0.0025, -0.0055, 0.065),
    ]:
        old = stage.GetPrimAtPath(path + "/geometry")
        if old:
            stage.RemovePrim(path + "/geometry")
        p, f, _ = extruded(outline, half)
        p[:, 0] += offset
        p[:, 2] += z
        mat = surface(
            stage,
            path + "/Finish",
            (0.1, 0.12, 0.13) if path.endswith("pad") else (0.65, 0.68, 0.7),
            metallic=0 if path.endswith("pad") else 0.85,
            roughness=0.3,
        )
        # Primitive authoring translates part Xforms; geometry here is in link coordinates.
        UsdGeom.Xformable(stage.GetPrimAtPath(path)).ClearXformOpOrder() if stage.GetPrimAtPath(
            path
        ) else None
        obj = mesh(stage, path + "/geometry", p, f, mat)
        UsdPhysics.CollisionAPI.Apply(obj.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(obj.GetPrim()).CreateApproximationAttr("convexHull")
        obj.GetPrim().AddAppliedSchema("PhysxCollisionAPI")
        obj.GetPrim().CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(
            0.0005
        )
        obj.GetPrim().CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0)
    # The connected pivot surfaces overlap by design; filter their actual collider prims.
    UsdPhysics.FilteredPairsAPI.Apply(
        stage.GetPrimAtPath("/Model/fixed/base/geometry")
    ).CreateFilteredPairsRel().AddTarget("/Model/moving/bar/geometry")
    params["usd_path"] = "asset.usd"
    save(
        target,
        stage,
        params,
        "Original spring clipboard clamp with a real rubber pressure pad; passive hinge",
    )
    args.output.write_text(json.dumps(records, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument(
        "--library",
        type=Path,
        required=True,
        help="Offline workspace for candidate geometry and inputs",
    )
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=["letters", "documents"], default="letters")
    parser.add_argument("--select", default=string.ascii_uppercase)
    args = parser.parse_args()
    args.library = args.library.resolve()
    if args.library.is_relative_to(args.repo.resolve() / "assets"):
        parser.error("--library must be an offline workspace outside production assets")
    (letters if args.stage == "letters" else documents)(args)


if __name__ == "__main__":
    main()
