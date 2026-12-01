import copy
import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from math import cos, degrees, isfinite, pi, sin, sqrt
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

from rbench.env.scene.mechanisms import (
    HingeDefinition,
    JointChainDefinition,
    SliderDefinition,
)


def validate_parts(parts):
    if not isinstance(parts, Sequence) or not parts:
        raise ValueError("compound requires parts")
    names = set()
    for part in parts:
        if not isinstance(part, Mapping) or set(part) - {
            "name",
            "half_size",
            "position",
            "color",
            "opacity",
            "collision",
            "orientation_wxyz",
            "shape",
            "physics_material",
            "contact_offset_m",
            "torsional_patch_radius_m",
            "min_torsional_patch_radius_m",
            "visible",
        }:
            raise ValueError("unknown compound part fields")
        name = part.get("name", "")
        if not isinstance(name, str) or not name.isidentifier() or name in names:
            raise ValueError("compound names must be unique identifiers")
        names.add(name)
        for key in ("half_size", "position", "color"):
            values = part.get(key)
            if (
                not isinstance(values, Sequence)
                or len(values) != 3
                or any(type(v) not in (int, float) or not isfinite(v) for v in values)
            ):
                raise ValueError(f"compound {key} requires finite xyz")
            if key == "half_size" and min(values) <= 0:
                raise ValueError("compound half sizes must be positive")
            if key == "color" and any(not 0 <= v <= 1 for v in values):
                raise ValueError("compound RGB requires [0,1]")
        opacity = part.get("opacity", 1)
        shape = part.get("shape", "box")
        if shape not in {"box", "sphere", "cylinder"}:
            raise ValueError("part shape must be box, sphere or cylinder")
        half = part["half_size"]
        if shape in {"sphere", "cylinder"} and half[0] != half[1]:
            raise ValueError("round part requires equal XY radius")
        if shape == "sphere" and half[0] != half[2]:
            raise ValueError("sphere requires equal XYZ radius")
        material = part.get("physics_material", {})
        if (
            not isinstance(material, Mapping)
            or set(material) - {"static_friction", "dynamic_friction", "restitution"}
            or any(
                type(v) not in (int, float) or not isfinite(v) or v < 0 for v in material.values()
            )
        ):
            raise ValueError("invalid part physics material")
        if material.get("restitution", 0) > 1:
            raise ValueError("restitution requires [0,1]")
        offset = part.get("contact_offset_m", 0.001)
        if type(offset) not in (int, float) or not isfinite(offset) or offset <= 0:
            raise ValueError("contact offset must be positive")
        for key in ("torsional_patch_radius_m", "min_torsional_patch_radius_m"):
            if key in part:
                radius = part[key]
                if type(radius) not in (int, float) or not isfinite(radius) or radius < 0:
                    raise ValueError(f"{key} must be a finite nonnegative number")
        orientation = part.get("orientation_wxyz", (1, 0, 0, 0))
        if (
            not isinstance(orientation, Sequence)
            or len(orientation) != 4
            or any(type(v) not in (int, float) or not isfinite(v) for v in orientation)
            or abs(sum(v * v for v in orientation) - 1) > 1e-6
        ):
            raise ValueError("part orientation requires a unit wxyz quaternion")
        if (
            type(part.get("collision", True)) is not bool
            or type(part.get("visible", True)) is not bool
            or type(opacity) not in (int, float)
            or not isfinite(opacity)
            or not 0 <= opacity <= 1
        ):
            raise ValueError("invalid part collision or opacity")


def compound_parts(entity):
    """Expand a container/bottle recipe into explicit half-size component records."""
    p = entity.parameters
    if "parts" in p:
        return copy.deepcopy(p["parts"])
    color = p.get("color", (0.5, 0.6, 0.7))

    def part(name, half_size, position, **kwargs):
        return dict(name=name, half_size=half_size, position=position, color=color, **kwargs)

    if p.get("shape") == "bottle":
        hx, hy, hz = p["half_size"]
        cap = part("cap", (0.009, 0.009, 0.004), (0, 0, hz), shape="cylinder")
        cap["color"] = (0.2, 0.2, 0.2)
        return [part("body", (hx, hy, hz), (0, 0, 0), shape="cylinder"), cap]
    hx, hy = p["half_size"]
    tray = entity.role == "movable_container"
    half_z = p.get("floor_half_height", 0.005)
    floor_center = 0.0 if tray else -half_z
    wall_height = p.get("wall_height_m", 0.014 if tray else 0.060)
    wall_center = (half_z if tray else 0.0) + p.get("wall_bottom_offset_m", 0.0) + wall_height / 2
    parts = [
        part(
            "floor",
            (hx + (0 if tray else 0.006), hy + (0 if tray else 0.006), half_z),
            (0, 0, floor_center),
        )
    ]
    for axis in (0, 1):
        for sign in (-1, 1):
            center = [0.0, 0.0, wall_center]
            center[axis] = sign * ((hx, hy)[axis] + (0 if tray else 0.004))
            size = [hx + (0 if tray else 0.008), hy + (0 if tray else 0.008), wall_height / 2]
            size[axis] = 0.004
            side = "neg" if sign < 0 else "pos"
            parts.append(part(f"wall_{axis}_{side}", size, center))
    return parts


def transform(prim, position=(0, 0, 0), orientation=(1, 0, 0, 0)):
    x = UsdGeom.Xformable(prim)
    x.AddTranslateOp().Set(Gf.Vec3d(*position))
    x.AddOrientOp().Set(Gf.Quatf(orientation[0], Gf.Vec3f(*orientation[1:])))


def physx(prim, schema, attrs):
    prim.AddAppliedSchema(schema)
    for name, (kind, value) in attrs.items():
        prim.CreateAttribute(name, kind, custom=False).Set(value)


def cylinder_collider(stage, path, radius, half_height):
    """Flat-ended convex collision mesh; the separate cylinder keeps its appearance."""
    count = 32
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(
        [
            Gf.Vec3f(radius * cos(2 * pi * i / count), radius * sin(2 * pi * i / count), z)
            for z in (-half_height, half_height)
            for i in range(count)
        ]
    )
    mesh.CreateFaceVertexCountsAttr([count, count] + [4] * count)
    mesh.CreateFaceVertexIndicesAttr(
        list(reversed(range(count)))
        + list(range(count, 2 * count))
        + [
            index
            for i in range(count)
            for index in (i, (i + 1) % count, (i + 1) % count + count, i + count)
        ]
    )
    mesh.CreateSubdivisionSchemeAttr("none")
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    UsdGeom.Imageable(mesh).MakeInvisible()
    return mesh.GetPrim()


def parts(stage, path, items, *, bottle_colliders=False):
    for item in items:
        base = path + "/" + item["name"]
        prim = UsdGeom.Xform.Define(stage, base).GetPrim()
        transform(prim, item["position"], item.get("orientation_wxyz", (1, 0, 0, 0)))
        half = item["half_size"]
        kind = item.get("shape", "box")
        if kind == "box":
            shape = UsdGeom.Cube.Define(stage, base + "/geometry")
            shape.CreateSizeAttr(2)
            UsdGeom.Xformable(shape).AddScaleOp().Set(Gf.Vec3f(*half))
        elif kind == "sphere":
            shape = UsdGeom.Sphere.Define(stage, base + "/geometry")
            shape.CreateRadiusAttr(half[0])
        elif kind == "cylinder":
            shape = UsdGeom.Cylinder.Define(stage, base + "/geometry")
            shape.CreateRadiusAttr(half[0])
            shape.CreateHeightAttr(2 * half[2])
            shape.CreateAxisAttr("Z")
        else:
            raise ValueError(f"Unsupported offline shape: {kind}")
        mat = UsdShade.Material.Define(stage, base + "/Material")
        shader = UsdShade.Shader.Define(stage, base + "/Material/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*item.get("color", (0.5, 0.6, 0.7)))
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.5)
        shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(item.get("opacity", 1)))
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(mat)
        if item.get("collision", True):
            collider = (
                cylinder_collider(stage, base + "/collider", half[0], half[2])
                if bottle_colliders and kind == "cylinder"
                else shape.GetPrim()
            )
            UsdPhysics.CollisionAPI.Apply(collider)
            physics = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            material = item.get("physics_material") or {"static_friction": 1, "dynamic_friction": 1}
            physics.CreateStaticFrictionAttr(float(material.get("static_friction", 0.5)))
            physics.CreateDynamicFrictionAttr(float(material.get("dynamic_friction", 0.5)))
            physics.CreateRestitutionAttr(float(material.get("restitution", 0)))
            UsdShade.MaterialBindingAPI.Apply(collider).Bind(mat, materialPurpose="physics")
            contact_offset = item.get(
                "contact_offset_m", 0.002 if bottle_colliders and kind == "cylinder" else None
            )
            if contact_offset is not None:
                physx(
                    collider,
                    "PhysxCollisionAPI",
                    {
                        "physxCollision:contactOffset": (
                            Sdf.ValueTypeNames.Float,
                            contact_offset,
                        ),
                        "physxCollision:restOffset": (Sdf.ValueTypeNames.Float, 0.0),
                    },
                )
            torsional = {
                "physxCollision:" + attribute: (Sdf.ValueTypeNames.Float, float(item[key]))
                for key, attribute in (
                    ("torsional_patch_radius_m", "torsionalPatchRadius"),
                    ("min_torsional_patch_radius_m", "minTorsionalPatchRadius"),
                )
                if key in item
            }
            if torsional:
                physx(collider, "PhysxCollisionAPI", torsional)
        if not item.get("visible", True):
            UsdGeom.Imageable(prim).MakeInvisible()


def rigid(prim, p, *, kinematic=False):
    UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(kinematic)
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(float(p.get("mass_kg", 0.28)))
    if "inertia_diagonal_kg_m2" in p:
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*p["inertia_diagonal_kg_m2"]))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*p.get("center_of_mass_m", (0, 0, 0))))
        axes = p.get("principal_axes_wxyz", (1, 0, 0, 0))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(axes[0], Gf.Vec3f(*axes[1:])))
    attrs = {}
    for key, value in p.get("rigid_properties", {}).items():
        attr = {"linear_damping": "linearDamping", "angular_damping": "angularDamping"}[key]
        attrs["physxRigidBody:" + attr] = (Sdf.ValueTypeNames.Float, value)
    # Contact sensor activation writes sleepThreshold through this applied API.
    physx(prim, "PhysxRigidBodyAPI", attrs)


def drive(joint, rotary, stiffness=0, damping=2, effort=25, initial=0):
    api = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "angular" if rotary else "linear")
    scale = pi / 180 if rotary else 1
    api.CreateTypeAttr("force")
    api.CreateStiffnessAttr(stiffness * scale)
    api.CreateDampingAttr(damping * scale)
    api.CreateMaxForceAttr(effort)
    api.CreateTargetPositionAttr(degrees(initial) if rotary else initial)
    api.CreateTargetVelocityAttr(0)


def author(path, spec, kind):
    stage = Usd.Stage.Open(Sdf.Layer.CreateNew(str(path), args={"format": "usdc"}))
    UsdGeom.SetStageUpAxis(stage, "Z")
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    root = UsdGeom.Xform.Define(stage, "/Model").GetPrim()
    transform(root)
    stage.SetDefaultPrim(root)
    p = spec.parameters
    if kind in {"slider", "hinge", "joint_chain", "mounted_tool"}:
        for group in ("fixed", "moving"):
            prim = UsdGeom.Xform.Define(stage, "/Model/" + group).GetPrim()
            transform(
                prim,
                p.get("joint_origin_m", (0, 0, 0))
                if kind == "mounted_tool" and group == "moving"
                else (0, 0, 0),
            )
            parts(stage, "/Model/" + group, p.get(group + "_parts", []))
        rigid(stage.GetPrimAtPath("/Model/moving"), p)
        if kind in {"slider", "hinge"}:
            rotary = kind == "hinge"
            definition = (HingeDefinition if rotary else SliderDefinition)(p)
            joint = (UsdPhysics.RevoluteJoint if rotary else UsdPhysics.PrismaticJoint).Define(
                stage, "/Model/" + ("hinge" if rotary else "slide")
            )
            joint.CreateBody1Rel().SetTargets(["/Model/moving"])
            joint.CreateLocalPos0Attr(Gf.Vec3f(0))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0))
            axis = definition.axis
            q = (0, 0, 0, 1) if axis[0] < -0.999999 else (1 + axis[0], 0, -axis[2], axis[1])
            length = sqrt(sum(x * x for x in q))
            q = [v / length for v in q]
            quat = Gf.Quatf(q[0], Gf.Vec3f(*q[1:]))
            joint.CreateLocalRot0Attr(quat)
            joint.CreateLocalRot1Attr(quat)
            joint.CreateAxisAttr("X")
            convert = degrees if rotary else float
            joint.CreateLowerLimitAttr(convert(definition.lower))
            joint.CreateUpperLimitAttr(convert(definition.upper))
            drive(
                joint,
                rotary,
                p.get("joint_stiffness", 0),
                p.get("joint_damping", 2),
                p.get(definition.effort_key, 25),
                definition.initial,
            )
        elif kind == "joint_chain":
            definition = JointChainDefinition(p)
            UsdPhysics.ArticulationRootAPI.Apply(root)
            links = ["base", *("link_" + j["name"] for j in definition.joints[:-1]), "moving"]
            for name in links[:-1]:
                prim = UsdGeom.Xform.Define(stage, "/Model/" + name).GetPrim()
                rigid(
                    prim,
                    {
                        "mass_kg": definition.virtual_mass,
                        "inertia_diagonal_kg_m2": [definition.virtual_mass * 0.01] * 3,
                    },
                )
            anchor = UsdPhysics.FixedJoint.Define(stage, "/Model/anchor")
            anchor.CreateBody1Rel().SetTargets(["/Model/base"])
            anchor.CreateLocalPos0Attr(Gf.Vec3f(0))
            for i, c in enumerate(definition.joints):
                rotary = c["kind"] == "revolute"
                joint = (UsdPhysics.RevoluteJoint if rotary else UsdPhysics.PrismaticJoint).Define(
                    stage, "/Model/joint_" + c["name"]
                )
                joint.CreateBody0Rel().SetTargets(["/Model/" + links[i]])
                joint.CreateBody1Rel().SetTargets(["/Model/" + links[i + 1]])
                joint.CreateAxisAttr(c["axis"])
                convert = degrees if rotary else float
                lo, hi = c["limits_rad" if rotary else "limits_m"]
                joint.CreateLowerLimitAttr(convert(lo))
                joint.CreateUpperLimitAttr(convert(hi))
                drive(
                    joint,
                    rotary,
                    c["stiffness"],
                    c["damping"],
                    c["effort_limit_nm" if rotary else "effort_limit_n"],
                    c.get("initial", 0),
                )
        else:
            rigid(stage.GetPrimAtPath("/Model/fixed"), p)
            rigid(
                stage.GetPrimAtPath("/Model/moving"),
                {
                    "mass_kg": p["moving_mass_kg"],
                    "inertia_diagonal_kg_m2": p["moving_inertia_diagonal_kg_m2"],
                },
            )
            mount = UsdPhysics.FixedJoint.Define(stage, "/Model/mount")
            mount.CreateBody1Rel().SetTargets(["/Model/fixed"])
            mount.CreateLocalPos0Attr(Gf.Vec3f(*p["mount_position_m"]))
            joint = UsdPhysics.PrismaticJoint.Define(stage, "/Model/" + p["joint_name"])
            joint.CreateBody0Rel().SetTargets(["/Model/fixed"])
            joint.CreateBody1Rel().SetTargets(["/Model/moving"])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*p["joint_origin_m"]))
            joint.CreateAxisAttr(p["axis"])
            from rbench.env.scene.mechanisms import MountedToolDefinition

            definition = MountedToolDefinition(p)
            joint.CreateLowerLimitAttr(definition.lower)
            joint.CreateUpperLimitAttr(definition.upper)
            drive(joint, False, damping=p["joint_damping"])
            physx(
                joint.GetPrim(),
                "PhysxMimicJointAPI:rotX",
                {
                    "physxMimicJoint:rotX:gearing": (Sdf.ValueTypeNames.Float, p["gearing"]),
                    "physxMimicJoint:rotX:offset": (Sdf.ValueTypeNames.Float, p["offset_m"]),
                },
            )
        for a, b in p.get("excluded_collision_pairs", []):
            left, right = "/Model/" + a, "/Model/" + b
            UsdPhysics.FilteredPairsAPI.Apply(
                stage.GetPrimAtPath(left + "/geometry")
            ).CreateFilteredPairsRel().AddTarget(right + "/geometry")
    else:
        if kind == "cuboid":
            half = p["half_size"]
            half = [half] * 3 if isinstance(half, (int, float)) else half
            items = [
                dict(
                    name="body",
                    half_size=half,
                    position=[0, 0, 0],
                    color=p.get("color", [0.9, 0.035, 0.025]),
                    collision=p.get("collision", True),
                    physics_material=p.get(
                        "physics_material", {"static_friction": 0.5, "dynamic_friction": 0.5}
                    ),
                )
            ]
        else:
            spec = replace(spec, parameters={**p, "shape": "bottle"}) if kind == "bottle" else spec
            items = compound_parts(spec)
        parts(stage, "/Model", items, bottle_colliders=kind == "bottle")
        dynamic = spec.role in {"movable", "movable_container"}
        if dynamic or p.get("contact_target") or spec.role == "conveyor":
            rigid(root, p, kinematic=not dynamic)
        if dynamic and kind == "bottle":
            # Small convex bottles need velocity solves to settle after release.
            physx(
                root,
                "PhysxRigidBodyAPI",
                {
                    "physxRigidBody:solverPositionIterationCount": (Sdf.ValueTypeNames.Int, 32),
                    "physxRigidBody:solverVelocityIterationCount": (Sdf.ValueTypeNames.Int, 4),
                },
            )
        if p.get("visual_usd_path"):
            visual = UsdGeom.Xform.Define(stage, "/Model/visual")
            visual.GetPrim().GetReferences().AddReference(
                os.path.relpath(p["visual_usd_path"], Path(path).parent).replace("\\", "/")
            )
    if not p.get("visible", True):
        UsdGeom.Imageable(root).MakeInvisible()
    stage.GetRootLayer().Save()
    return stage


def finish_surface(stage, path, color, roughness=0.45, metallic=0):
    material = UsdShade.Material.Define(stage, path + "/Surface")
    sh = UsdShade.Shader.Define(stage, path + "/Surface/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    sh.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
        if prim.IsA(UsdGeom.Gprim):
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
