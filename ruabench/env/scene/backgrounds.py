"""Optional room scenery around the shared physical workcell."""

import json
import os
from pathlib import Path

from ruabench.env.scene.assets import UsdAssetLoader, asset_root

_WORKCELL_ROOM_GROUPS = ("room", "Room", "workroom", "feed_wall", "ClosedPorts")


def resolve_room(config, read, sources):
    """Resolve the fixed background for a scene, independently of episode seed."""
    if config.get("room") is not None or "layout" in config:
        raise ValueError("Use scene.kind and scene.sources; scene.layout is not supported")
    category = config["kind"]
    if category not in {"warehouse", "laboratory", "home"}:
        raise ValueError("scene.kind must be warehouse, laboratory or home")
    root = (
        config.get("sources")
        or os.environ.get("RUABENCH_ROOM_SOURCES")
        or asset_root() / "scenes/rooms"
    )
    descriptor = Path(root) / category / "room.yaml"
    if not descriptor.is_file():
        raise FileNotFoundError(f"Missing room descriptor: {descriptor}")
    profile = dict(read(descriptor, sources))
    profile["profile"] = category
    profile["asset_path"] = str((descriptor.parent / profile["source"]).resolve())
    profile["position"] = list(profile["position"])
    profile["position"][2] -= profile["floor_height_m"]
    profile["replace_workcell_visuals"] = True
    return profile


def _physical_floor(stage, workcell_path, imports, *, strict_colliders=False):
    """Resolve authored floors without adding physics to floorless workcells."""
    from pxr import Sdf, Usd, UsdPhysics

    def has_floor_collision(prim):
        return (
            prim.IsValid()
            and prim.IsActive()
            and prim.HasAPI(UsdPhysics.CollisionAPI)
            and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
        )

    floor = stage.GetPrimAtPath(workcell_path + "/workroom/root/floor")
    if has_floor_collision(floor) if strict_colliders else floor.IsValid():
        return floor, stage.GetPrimAtPath(workcell_path + "/workroom")
    # Earlier exported workcells retain their physical floor in the Room group.
    floor = stage.GetPrimAtPath(workcell_path + "/Room/floor")
    if has_floor_collision(floor):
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
            if has_floor_collision(floor) if strict_colliders else floor.IsValid():
                shell = Sdf.Path(room["bodies"]["root"]).GetParentPath()
                if not shell.HasPrefix(source):
                    continue
                shell = asset.AppendPath(shell.MakeRelativePath(source))
                candidates.append((floor, stage.GetPrimAtPath(shell)))
    if not candidates and not declared_floor:
        workcell = stage.GetPrimAtPath(workcell_path)
        if workcell.IsValid() and not any(
            prim.GetName() == "floor" and has_floor_collision(prim)
            for prim in Usd.PrimRange(workcell)
        ):
            return None, None
    if len(candidates) != 1:
        raise ValueError(
            f"Room backgrounds require one bound physical floor; found {len(candidates)} "
            f"for {workcell_path}"
        )
    return candidates[0]


def _keep_floor(shell, floor):
    from pxr import Usd, UsdGeom

    floor_path = floor.GetPath()
    for prim in reversed(list(Usd.PrimRange(shell))):
        if not floor_path.HasPrefix(prim.GetPath()):
            prim.SetActive(False)
    UsdGeom.Imageable(floor).MakeInvisible()


def normalize_room_imports(stage, workcell_path, imports, *, replacing_room):
    """Reconcile explicitly declared legacy room shells after each import pass."""
    from pxr import Sdf

    floor, floor_shell = _physical_floor(stage, workcell_path, imports, strict_colliders=True)
    if not replacing_room and (
        floor is None or not floor.GetPath().HasPrefix(Sdf.Path(workcell_path))
    ):
        return

    for item in imports:
        if not item.get("room_shell"):
            continue
        path = Sdf.Path(item["prim_path"])
        shell = stage.GetPrimAtPath(path)
        if not shell:
            continue
        if floor is not None and floor.GetPath().HasPrefix(path):
            asset = shell.GetChild("Asset")
            for name in ("feed_wall", "ClosedPorts"):
                fixture = asset.GetChild(name)
                if fixture:
                    fixture.SetActive(False)
            _keep_floor(floor_shell, floor)
        else:
            shell.SetActive(False)


def load_room(
    stage,
    profile,
    *,
    workcell_path,
    room_path,
    imports=(),
    conveyor=False,
):
    from pxr import Usd, UsdGeom, UsdLux

    floor, shell = _physical_floor(
        stage,
        workcell_path,
        imports,
        strict_colliders=any(item.get("room_shell") for item in imports),
    )
    floor_path = str(floor.GetPath()) if floor is not None else None
    if floor is not None:
        # Keep the original floor's collision and planner geometry.
        _keep_floor(shell, floor)
        for name in ("feed_wall", "ClosedPorts"):
            prim = stage.GetPrimAtPath(workcell_path + "/" + name)
            if prim:
                prim.SetActive(False)
    if any(item.get("room_shell") for item in imports):
        legacy_room = stage.GetPrimAtPath(workcell_path + "/room")
        if legacy_room.IsValid():
            legacy_room.SetActive(False)
    if profile.get("replace_workcell_visuals"):
        # The room can be replaced even when the workcell has no physical floor.
        for name in _WORKCELL_ROOM_GROUPS:
            root = stage.GetPrimAtPath(workcell_path + "/" + name)
            if not root or not root.IsActive():
                continue
            prims = iter(Usd.PrimRange(root))
            for prim in prims:
                imageable = UsdGeom.Imageable(prim)
                if imageable:
                    imageable.MakeInvisible()
                    prims.PruneChildren()
    disabled_graphs = list(profile.get("disabled_graphs", ()))
    if conveyor:
        disabled_graphs.extend(profile.get("conveyor_disabled_graphs", ()))
    imported = UsdAssetLoader(stage).load(
        profile["asset_path"],
        room_path,
        source_prim=profile["source_prim"],
        position=profile["position"],
        rotate_z_degrees=profile.get("rotate_z_degrees", 0),
        visual_only=True,
        disabled_graphs=disabled_graphs,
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


def prepare_wall_surfaces(stage, targets, projection):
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


def disable_room_background_physics(stage, namespaces):
    """Ensure visual-only RoomBackground scenery has authored physics attributes disabled."""
    from pxr import PhysxSchema, Usd, UsdPhysics

    for namespace in namespaces:
        room = stage.GetPrimAtPath(f"{namespace}/Static/RoomBackground")
        if not room or not room.IsValid():
            continue
        for prim in Usd.PrimRange(room):
            if prim.IsInstanceProxy():
                continue
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr().Set(False)
            if prim.HasAPI(PhysxSchema.PhysxArticulationAPI):
                PhysxSchema.PhysxArticulationAPI(prim).CreateArticulationEnabledAttr().Set(False)
            if prim.IsA(UsdPhysics.Joint):
                UsdPhysics.Joint(prim).CreateJointEnabledAttr().Set(False)


# Compatibility names for existing callers.
_prepare_wall_surfaces = prepare_wall_surfaces
