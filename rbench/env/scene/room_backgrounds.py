"""Optional room scenery around the shared physical workcell."""

import json
import os
from pathlib import Path

from rbench.env.scene.assets import UsdAssetLoader, asset_root

_WAREHOUSE_ROOM_CHILDREN = ("workroom", "feed_wall", "ClosedPorts")


def set_warehouse_back_wall(stage, roles, robot_x):
    """Place the standard warehouse wall and its collider 2 m behind the rearmost robot."""
    from pxr import Gf, UsdGeom

    room = roles.get("workroom", {})
    if room.get("asset") != "warehouse_workcell_standard@5":
        return

    root = room["bodies"]["root"]
    wall = stage.GetPrimAtPath(root + "/back_wall")
    bounds = UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])
    wall_range = bounds.ComputeWorldBound(wall).ComputeAlignedRange()
    wall_x = robot_x - 2.0
    shift = wall_x - wall_range.GetMax()[0]
    transforms = UsdGeom.XformCache()
    for name in ("back_wall", "back_conduit", "back_wainscot"):
        prim = stage.GetPrimAtPath(root + "/" + name)
        if prim and prim.IsActive():
            inverse = transforms.GetLocalToWorldTransform(prim).GetInverse()
            offset = inverse.TransformDir(Gf.Vec3d(shift, 0, 0))
            UsdGeom.Xformable(prim).AddTranslateOp(opSuffix="rbenchWallDepth").Set(offset)

    # Bring the horizontal slabs under and over the full wall thickness. The
    # two side panels end at its inside face, without shifting the belt ports.
    outer_x = wall_range.GetMin()[0] + shift
    _extend_mesh_edge(stage.GetPrimAtPath(root + "/floor"), 0, outer_x)
    ceiling = stage.GetPrimAtPath(root + "/ceiling")
    _extend_mesh_edge(ceiling, 0, outer_x)
    # Close the authored 1 cm gap above the wall, keeping the roof top fixed.
    _extend_mesh_edge(ceiling, 2, wall_range.GetMax()[2])
    feed = roles["feed_wall"]["bodies"]["root"]
    for name in ("inlet_aisle", "outlet_aisle"):
        _extend_mesh_edge(stage.GetPrimAtPath(feed + "/" + name), 0, wall_x)


def _extend_mesh_edge(prim, axis, target):
    """Move a box mesh's low edge and extrapolate its authored UV charts."""
    import numpy as np
    from pxr import UsdGeom, Vt

    mesh = UsdGeom.Mesh(prim)
    transform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    world = np.c_[points, np.ones(len(points))] @ transform
    low = np.isclose(world[:, axis], world[:, axis].min(), atol=1e-6, rtol=0)
    delta = target - world[low, axis][0]

    st = UsdGeom.PrimvarsAPI(prim).GetPrimvar("st")
    uv = np.asarray(st.Get(), dtype=np.float64).copy()
    if st.IsIndexed() or st.GetInterpolation() != UsdGeom.Tokens.faceVarying:
        raise ValueError(f"Expected unindexed face-varying UVs on {prim.GetPath()}")
    # A face parallel to the moved edge keeps its chart. On adjoining faces,
    # extrapolate from an edge pointing along the adjusted axis.
    start = 0
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    for size in mesh.GetFaceVertexCountsAttr().Get():
        face = slice(start, start + size)
        vertices = indices[face]
        corners = world[vertices]
        edges = np.roll(corners, -1, axis=0) - corners
        lengths = edges[:, axis]
        paired = np.flatnonzero(
            (np.abs(lengths) > 1e-6)
            & (np.linalg.norm(edges[:, :3], axis=1) < np.abs(lengths) + 1e-6)
        )
        if len(paired):
            i = paired[0]
            chart = uv[face]
            slope = (chart[(i + 1) % size] - chart[i]) / lengths[i]
            chart[low[vertices]] += slope * delta
        start += size

    world[low, axis] = target
    points = (world @ np.linalg.inv(transform))[:, :3].astype(np.float32)
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
    mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.stack((points.min(0), points.max(0)))))
    st.Set(Vt.Vec2fArray.FromNumpy(uv.astype(np.float32)))


def _warehouse_background(config):
    workcell = config.get("workcell", {})
    background = workcell.get("room_background")
    if background:
        profile = dict(background)
        profile["profile"] = "workcell_room"
        path = (Path(config["workcell_path"]).parent / profile["source"]).resolve()
        profile["asset_path"] = str(path)
        if (
            path.parts[-4:] == ("scenes", "warehouse", "closed", "asset.usd")
            and profile["source_prim"] == "/World/Workcell"
        ):
            profile.setdefault("source_children", list(_WAREHOUSE_ROOM_CHILDREN))
        return profile
    if not workcell.get("usd_scene"):
        return None

    existing = Path(workcell["asset_library"]) / workcell["usd_scene"]
    authored = json.loads((existing / "asset.json").read_text(encoding="utf-8"))
    roles = authored["bindings"]["roles"]
    has_conveyor = "conveyor" in roles
    source = asset_root() / "scenes/warehouse" / ("conveyor" if has_conveyor else "closed")
    standard = json.loads((source / "asset.json").read_text(encoding="utf-8"))
    standard_room = standard["bindings"]["roles"]["workroom"]
    if roles.get("workroom", {}).get("asset") == standard_room["asset"]:
        return None
    return {
        "profile": "warehouse",
        "asset_path": str((source / standard["usd"]).resolve()),
        "source_prim": standard["source_prim"],
        "position": [0, 0, 0],
        "disabled_graphs": [],
        "source_children": list(
            _WAREHOUSE_ROOM_CHILDREN[:2] if has_conveyor else _WAREHOUSE_ROOM_CHILDREN
        ),
        "replace_workcell_visuals": True,
        "seat_frame": False,
    }


def resolve_room(config, read, sources):
    """Resolve the fixed background for a scene, independently of episode seed."""
    if config.get("room") is not None or "layout" in config:
        raise ValueError("Use scene.kind and scene.sources; scene.layout is not supported")
    category = config["kind"]
    if category == "warehouse":
        return _warehouse_background(config)
    if category not in {"laboratory", "home"}:
        raise ValueError("scene.kind must be warehouse, laboratory or home")
    root = (
        config.get("sources")
        or os.environ.get("RBENCH_ROOM_SOURCES")
        or asset_root() / "scenes/rooms"
    )
    descriptor = Path(root) / category / "room.yaml"
    profile = dict(read(descriptor, sources))
    profile["profile"] = category
    profile["asset_path"] = str((descriptor.parent / profile["source"]).resolve())
    profile["position"] = list(profile["position"])
    profile["position"][2] -= profile["floor_height_m"]
    profile["replace_workcell_visuals"] = True
    return profile


def _physical_floor(stage, workcell_path, imports):
    """Resolve authored floors without adding physics to floorless workcells."""
    from pxr import Sdf, Usd, UsdPhysics

    floor = stage.GetPrimAtPath(workcell_path + "/workroom/root/floor")
    if floor.IsValid():
        return floor, stage.GetPrimAtPath(workcell_path + "/workroom")
    # Earlier exported workcells retain their physical floor in the Room group.
    floor = stage.GetPrimAtPath(workcell_path + "/Room/floor")
    if floor.IsValid() and floor.IsActive() and floor.HasAPI(UsdPhysics.CollisionAPI):
        if UsdPhysics.CollisionAPI(floor).GetCollisionEnabledAttr().Get() is not False:
            return floor, stage.GetPrimAtPath(workcell_path + "/Room")
    candidates = []
    declared_floor = False
    for imported in imports:
        metadata = Path(imported["local_path"]).with_name("asset.json")
        if not metadata.is_file() or imported.get("visual_only"):
            continue
        data = json.loads(metadata.read_text())
        room = data.get("bindings", {}).get("roles", {}).get("workroom", {})
        source = Sdf.Path(imported.get("source_prim") or data.get("source_prim", ""))
        if not source.IsAbsolutePath():
            continue
        asset = Sdf.Path(imported["prim_path"] + "/Asset")
        for path in room.get("colliders", ()):
            path = Sdf.Path(path)
            if path.name != "floor" or not path.HasPrefix(source):
                continue
            declared_floor = True
            actual = asset.AppendPath(path.MakeRelativePath(source))
            floor = stage.GetPrimAtPath(actual)
            if floor.IsValid():
                shell = Sdf.Path(room["bodies"]["root"]).GetParentPath()
                if not shell.HasPrefix(source):
                    continue
                shell = asset.AppendPath(shell.MakeRelativePath(source))
                candidates.append((floor, stage.GetPrimAtPath(shell)))
    if not candidates and not declared_floor:
        workcell = stage.GetPrimAtPath(workcell_path)
        if workcell.IsValid() and not any(
            prim.GetName() == "floor"
            and prim.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
            for prim in Usd.PrimRange(workcell)
        ):
            return None, None
    if len(candidates) != 1:
        raise ValueError(
            f"Room backgrounds require one bound physical floor; found {len(candidates)} "
            f"for {workcell_path}"
        )
    return candidates[0]


def load_room(stage, profile, *, workcell_path, room_path, imports=()):
    from pxr import Usd, UsdGeom, UsdLux

    floor, shell = _physical_floor(stage, workcell_path, imports)
    floor_path = str(floor.GetPath()) if floor is not None else None
    if floor is not None and profile["profile"] != "warehouse":
        # Keep the original floor's collision and planner geometry, hiding only its appearance.
        for prim in reversed(list(Usd.PrimRange(shell))):
            path = str(prim.GetPath())
            if path != floor_path and not floor_path.startswith(path + "/"):
                prim.SetActive(False)
        UsdGeom.Imageable(floor).MakeInvisible()
        for name in ("feed_wall", "ClosedPorts"):
            prim = stage.GetPrimAtPath(workcell_path + "/" + name)
            if prim:
                prim.SetActive(False)
    if profile.get("replace_workcell_visuals"):
        # The room can be replaced even when the workcell has no physical floor.
        for name in ("room", "Room", *_WAREHOUSE_ROOM_CHILDREN):
            root = stage.GetPrimAtPath(workcell_path + "/" + name)
            if not root or not root.IsActive():
                continue
            prims = iter(Usd.PrimRange(root))
            for prim in prims:
                imageable = UsdGeom.Imageable(prim)
                if imageable:
                    imageable.MakeInvisible()
                    prims.PruneChildren()
    imported = UsdAssetLoader(stage).load(
        profile["asset_path"],
        room_path,
        source_prim=profile["source_prim"],
        position=profile["position"],
        rotate_z_degrees=profile.get("rotate_z_degrees", 0),
        visual_only=True,
        disabled_graphs=profile["disabled_graphs"],
    )
    source_children = profile.get("source_children")
    if source_children is not None:
        asset = stage.GetPrimAtPath(room_path + "/Asset")
        available = {child.GetName() for child in asset.GetChildren()}
        if not source_children or not set(source_children) <= available:
            raise ValueError("Room source_children must name existing direct asset children")
        for child in asset.GetChildren():
            if child.GetName() not in source_children:
                child.SetActive(False)
    for relative_path in profile.get("visible_prims", ()):
        if not relative_path or relative_path.startswith("/") or ".." in relative_path.split("/"):
            raise ValueError("visible_prims must contain relative USD paths")
        prim = stage.GetPrimAtPath(room_path + "/Asset/" + relative_path)
        if not prim or not prim.IsA(UsdGeom.Imageable):
            raise ValueError(f"Room visibility target is not imageable: {relative_path}")
        UsdGeom.Imageable(prim).MakeVisible()
    surface_overrides = _apply_surface_overrides(stage, profile, room_path)
    panels = _complete_enclosure(stage, profile, room_path)
    disabled_lights = []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(room_path)):
        if prim.HasAPI(UsdLux.LightAPI):
            disabled_lights.append(str(prim.GetPath()))
            prim.SetActive(False)
    adjustment = (
        _seat_frame(stage, workcell_path)
        if floor is not None and profile.get("seat_frame", True)
        else 0.0
    )
    return {
        "profile": profile["profile"],
        "enclosure_panels": panels,
        "surface_overrides": surface_overrides,
        "wall_surfaces": [],
        "import": imported,
        "physical_floor": floor_path,
        "source_lights_disabled": disabled_lights,
        "frame_height_adjustment_m": adjustment,
        "floor_height_m": 0.0,
    }


def _apply_surface_overrides(stage, profile, room_path):
    """Override individual room finishes without changing referenced assets or shared materials."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    reports = []
    for index, spec in enumerate(profile.get("surface_overrides", ())):
        relative = spec["prim"]
        if not relative or relative.startswith("/") or ".." in relative.split("/"):
            raise ValueError("surface_overrides must contain relative USD paths")
        prim = stage.GetPrimAtPath(room_path + "/Asset/" + relative)
        if not prim or not prim.IsA(UsdGeom.Gprim):
            raise ValueError(f"Room surface override target is not geometry: {relative}")
        color = spec["diffuse_color"]
        roughness = float(spec["roughness"])
        if len(color) != 3 or not all(0 <= v <= 1 for v in color) or not 0 <= roughness <= 1:
            raise ValueError("Room diffuse color and roughness must be within [0, 1]")
        material = UsdShade.Material.Define(stage, f"{room_path}/SurfaceOverrides/material_{index}")
        shader = UsdShade.Shader.Define(stage, str(material.GetPath()) + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        api = UsdShade.MaterialBindingAPI.Apply(prim)
        physics, _ = api.ComputeBoundMaterial("physics")
        if physics:
            api.Bind(physics, UsdShade.Tokens.weakerThanDescendants, "physics")
        api.Bind(material, UsdShade.Tokens.strongerThanDescendants)
        reports.append({"prim": str(prim.GetPath()), "material": str(material.GetPath())})
    return reports


def _complete_enclosure(stage, profile, room_path):
    """Close configured visual openings using the room's existing architectural bounds."""
    from pxr import Gf, UsdGeom, UsdShade

    room = stage.GetPrimAtPath(room_path)
    asset = stage.GetPrimAtPath(room_path + "/Asset")
    bounds = UsdGeom.BBoxCache(0, ["default", "render"])
    transforms = UsdGeom.XformCache()
    to_asset = (
        transforms.GetLocalToWorldTransform(room)
        * transforms.GetLocalToWorldTransform(asset).GetInverse()
    )
    added = []
    for panel in profile.get("enclosure_panels", ()):
        axis = {"x": 0, "y": 1}[panel["axis"]]
        side = {"min": -1, "max": 1}[panel["side"]]
        references = {
            key: stage.GetPrimAtPath(str(asset.GetPath()) + "/" + panel[key])
            for key in ("bounds_prim", "floor_prim", "ceiling_prim")
        }
        if not all(references.values()):
            raise ValueError("Room enclosure references must exist in the source asset")
        ranges = {
            key: bounds.ComputeRelativeBound(prim, room).ComputeAlignedRange()
            for key, prim in references.items()
        }
        low = ranges["bounds_prim"].GetMin()
        high = ranges["bounds_prim"].GetMax()
        floor = ranges["floor_prim"].GetMax()[2]
        ceiling = ranges["ceiling_prim"].GetMin()[2]
        thickness = float(panel["thickness_m"])
        size = list(high - low)
        size[axis], size[2] = thickness, ceiling - floor
        center = list((low + high) / 2)
        edge = low[axis] if side < 0 else high[axis]
        center[axis] = edge + side * thickness / 2
        center[2] = (floor + ceiling) / 2
        if min(size) <= 0:
            raise ValueError("Room enclosure dimensions must be positive")
        path = str(asset.GetPath()) + "/Enclosure/" + panel["name"]
        if profile.get("appearance_wall_projection"):
            import trimesh
            from pxr import Vt

            box = trimesh.creation.box()
            cube = UsdGeom.Mesh.Define(stage, path)
            cube.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*point) for point in box.vertices]))
            cube.CreateFaceVertexCountsAttr([3] * len(box.faces))
            cube.CreateFaceVertexIndicesAttr(box.faces.reshape(-1).tolist())
            cube.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            cube.CreateExtentAttr([Gf.Vec3f(-0.5), Gf.Vec3f(0.5)])
        else:
            cube = UsdGeom.Cube.Define(stage, path)
            cube.CreateSizeAttr(1)
        transform = Gf.Matrix4d().SetScale(Gf.Vec3d(*size))
        transform.SetTranslateOnly(Gf.Vec3d(*center))
        UsdGeom.Xformable(cube).MakeMatrixXform().Set(transform * to_asset)
        material_prim = stage.GetPrimAtPath(
            str(asset.GetPath()) + "/" + panel.get("material_prim", panel["bounds_prim"])
        )
        material, _ = UsdShade.MaterialBindingAPI(material_prim).ComputeBoundMaterial()
        if material:
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
        added.append({"path": str(cube.GetPath()), "size_m": size, "center_room_m": center})
    return added


def _seat_frame(stage, workcell_path):
    from pxr import Gf, UsdGeom

    # The shared frame is 0.74 m tall, while the slab starts at 0.75 m.
    # Close this authored gap without moving the feet, tabletop or task objects.
    cache = UsdGeom.BBoxCache(0, ["default", "render"])
    frame = stage.GetPrimAtPath(workcell_path + "/table_frame")
    slab = stage.GetPrimAtPath(workcell_path + "/table_slab")
    if frame and slab:
        fb = cache.ComputeWorldBound(frame).ComputeAlignedRange()
        sb = cache.ComputeWorldBound(slab).ComputeAlignedRange()
        gap = sb.GetMin()[2] - fb.GetMax()[2]
        if 0 < gap < 0.025:
            scale = (fb.GetSize()[2] + gap) / fb.GetSize()[2]
            UsdGeom.Xformable(frame).AddScaleOp(opSuffix="seatSlab").Set(Gf.Vec3f(1, 1, scale))
            return gap
    return 0.0


def _prepare_wall_surfaces(stage, targets, projection):
    """Bind finish only to vertical wall faces and supply metric texture coordinates."""
    import numpy as np
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    repeat_m = float(projection["texture_repeat_m"])
    normal_limit = float(projection["max_abs_normal_z"])
    if repeat_m <= 0 or not 0 <= normal_limit < 1:
        raise ValueError("Wall projection requires a positive repeat and a normal limit below one")
    transforms = UsdGeom.XformCache()
    reports = []
    for prim in targets:
        relative = str(prim.GetPath())
        if not prim or not prim.IsA(UsdGeom.Mesh):
            raise ValueError(f"Projected wall target must be a mesh: {relative}")
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if np.any(counts < 3):
            raise ValueError(f"Wall faces require at least three vertices: {relative}")
        world = np.c_[points, np.ones(len(points))] @ np.asarray(
            transforms.GetLocalToWorldTransform(prim)
        )
        corners = world[indices, :3]
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        normals = np.cross(
            corners[starts + 1] - corners[starts],
            corners[starts + 2] - corners[starts],
        )
        lengths = np.linalg.norm(normals, axis=1)
        selected = (lengths > 1e-10) & (np.abs(normals[:, 2]) <= normal_limit * lengths)
        faces = np.flatnonzero(selected)
        if not len(faces):
            raise ValueError(f"No vertical faces in wall target: {relative}")
        primvars = UsdGeom.PrimvarsAPI(prim)
        original = primvars.GetPrimvar("st")
        values = original.Get() if original else None
        flat = (
            np.asarray(original.ComputeFlattened())
            if values is not None and len(values)
            else np.empty((0, 2))
        )
        if (
            original
            and original.GetInterpolation() in ("vertex", "varying")
            and len(flat) == len(points)
        ):
            uv = flat[indices].copy()
        elif (
            original
            and original.GetInterpolation() == "faceVarying"
            and flat.shape == (len(indices), 2)
        ):
            uv = flat.copy()
        else:
            uv = np.zeros((len(indices), 2), dtype=np.float32)
        # Architectural walls stay axis-aligned after the configured Z rotation.
        # One texture repeat spans repeat_m metres horizontally and vertically.
        horizontal_axis = np.where(np.abs(normals[:, 0]) >= np.abs(normals[:, 1]), 1, 0)
        corner_axes = np.repeat(horizontal_axis, counts)
        wall_corners = np.repeat(selected, counts)
        projected = np.c_[corners[np.arange(len(corners)), corner_axes], corners[:, 2]] / repeat_m
        uv[wall_corners] = projected[wall_corners]
        primvars.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying").Set(
            Vt.Vec2fArray([Gf.Vec2f(float(u), float(v)) for u, v in uv])
        )
        st = primvars.GetPrimvar("st")
        if st.IsIndexed():
            st.BlockIndices()
        api = UsdShade.MaterialBindingAPI.Apply(prim)
        subset = api.CreateMaterialBindSubset("WallFinish", Vt.IntArray(faces.tolist()))
        api.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.nonOverlapping)
        reports.append(
            {
                "mesh": str(prim.GetPath()),
                "subset": str(subset.GetPath()),
                "wall_faces": len(faces),
                "original_faces_preserved": int(len(counts) - len(faces)),
                "texture_repeat_m": repeat_m,
            }
        )
    return reports
