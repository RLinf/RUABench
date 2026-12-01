"""Complete asset dictionaries from existing USD and measured local annotations."""

from copy import deepcopy

from pxr import UsdGeom, UsdPhysics


def complete_metadata(stage, metadata, parameters):
    """Add dictionary annotations without changing USD or runtime parameters."""
    result = deepcopy(metadata)
    root = str(stage.GetDefaultPrim().GetPath())
    geometry = result.setdefault("geometry", {})
    geometry.setdefault("up_axis", str(UsdGeom.GetStageUpAxis(stage)))
    geometry.setdefault("meters_per_unit", UsdGeom.GetStageMetersPerUnit(stage))
    if "bounds_local_m" in result:
        geometry.setdefault("bounds_local_m", result["bounds_local_m"])
    physics = result.setdefault("physics", {})
    physics.setdefault(
        "rigid_bodies",
        [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)],
    )
    physics.setdefault(
        "joints", [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
    )
    physics.setdefault(
        "colliders",
        [
            str(p.GetPath())
            for p in stage.Traverse()
            if p.HasAPI(UsdPhysics.CollisionAPI)
            and p.GetAttribute("physics:collisionEnabled").Get() is not False
        ],
    )
    result.setdefault("visual", {})["usd"] = "asset.usd"
    result.setdefault("active", {})
    passive = result.setdefault("passive", {})
    grasp = result.get("grasp", {})
    if "surface_center_m" in grasp:
        passive.setdefault("functional", {}).setdefault(
            "handle",
            {
                "base_link": root,
                "frame": [[*grasp["surface_center_m"], 1, 0, 0, 0]],
                "approach_axis": [0, 0, -1],
            },
        )
    if "slot_offsets_y_m" in geometry:
        passive.setdefault("functional", {}).setdefault(
            "support",
            {
                "base_link": root + "/moving",
                "frame": [
                    [0, y, geometry["support_height_m"], 1, 0, 0, 0]
                    for y in geometry["slot_offsets_y_m"]
                ],
            },
        )
    elif "support_height_m" in parameters:
        height = geometry.get("support_height_m", parameters["support_height_m"])
        passive.setdefault("functional", {}).setdefault(
            "support", {"base_link": root, "frame": [[0, 0, height, 1, 0, 0, 0]]}
        )
    return result
