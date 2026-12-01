"""Explicit promotion changes only the selected dynamic scene instance."""

import pytest

from rbench.env.scene.assets import apply_instance_physics

Usd = pytest.importorskip("pxr.Usd")
UsdGeom = pytest.importorskip("pxr.UsdGeom")
UsdPhysics = pytest.importorskip("pxr.UsdPhysics")


def source_and_instance():
    source = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(source, "/Cup").GetPrim()
    source.SetDefaultPrim(root)
    mesh = UsdGeom.Mesh.Define(source, "/Cup/Wall").GetPrim()
    UsdPhysics.CollisionAPI.Apply(mesh)
    UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr("none")
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/World/Cup").GetReferences().AddReference(source.GetRootLayer().identifier)
    return source, stage


def test_promoted_cup_is_dynamic_without_changing_shared_source():
    source, stage = source_and_instance()
    settings = {"mass_kg": 0.2, "rigid_properties": {"create_body": True, "enable_ccd": True}}
    for _ in range(2):  # Rebinding a cloned/reset scene must also work.
        apply_instance_physics(stage, "/World/Cup", settings, dynamic=True)
    root = stage.GetPrimAtPath("/World/Cup")
    body = UsdPhysics.RigidBodyAPI(root)
    assert body.GetRigidBodyEnabledAttr().Get() is True
    assert body.GetKinematicEnabledAttr().Get() is False
    assert UsdPhysics.MassAPI(root).GetMassAttr().Get() == pytest.approx(0.2)
    mesh = stage.GetPrimAtPath("/World/Cup/Wall")
    assert UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get() == "convexDecomposition"
    assert not source.GetDefaultPrim().HasAPI(UsdPhysics.RigidBodyAPI)
    assert (
        UsdPhysics.MeshCollisionAPI(source.GetPrimAtPath("/Cup/Wall")).GetApproximationAttr().Get()
        == "none"
    )


def test_assets_without_opt_in_are_unchanged():
    source, stage = source_and_instance()
    apply_instance_physics(stage, "/World/Cup", {}, dynamic=True)
    assert not stage.GetPrimAtPath("/World/Cup").HasAPI(UsdPhysics.RigidBodyAPI)


def test_sleep_threshold_overrides_sleep_default_without_changing_damping():
    _, stage = source_and_instance()
    apply_instance_physics(
        stage,
        "/World/Cup",
        {"allow_sleep": True, "rigid_properties": {"create_body": True, "sleep_threshold": 0.0}},
        dynamic=True,
    )
    body = stage.GetPrimAtPath("/World/Cup")
    assert body.GetAttribute("physxRigidBody:sleepThreshold").Get() == 0.0
    assert body.GetAttribute("physxRigidBody:linearDamping").Get() == pytest.approx(0.8)
    assert body.GetAttribute("physxRigidBody:angularDamping").Get() == pytest.approx(0.8)


@pytest.mark.parametrize("approximation", ["sdf", "convexHull", "convexDecomposition"])
@pytest.mark.parametrize("preserve_colliders", [False, True])
def test_promotion_preserves_authored_dynamic_collision_shapes(approximation, preserve_colliders):
    source, stage = source_and_instance()
    UsdPhysics.MeshCollisionAPI(source.GetPrimAtPath("/Cup/Wall")).GetApproximationAttr().Set(
        approximation
    )
    apply_instance_physics(
        stage,
        "/World/Cup",
        {
            "rigid_properties": {
                "create_body": True,
                "preserve_authored_colliders": preserve_colliders,
            }
        },
        dynamic=True,
    )
    assert UsdPhysics.MeshCollisionAPI(
        stage.GetPrimAtPath("/World/Cup/Wall")
    ).GetApproximationAttr().Get() == (
        approximation if preserve_colliders else "convexDecomposition"
    )


def test_disabled_source_joint_does_not_anchor_promoted_body():
    source, stage = source_and_instance()
    joint = UsdPhysics.FixedJoint.Define(source, "/Cup/UnusedJoint")
    joint.CreateJointEnabledAttr(False)
    original = source.GetRootLayer().ExportToString()
    apply_instance_physics(
        stage,
        "/World/Cup",
        {"rigid_properties": {"create_body": True, "preserve_authored_colliders": True}},
        dynamic=True,
    )
    assert stage.GetPrimAtPath("/World/Cup").HasAPI(UsdPhysics.RigidBodyAPI)
    assert not stage.GetPrimAtPath("/World/Cup/UnusedJoint").IsActive()
    assert (
        not UsdPhysics.Joint(stage.GetPrimAtPath("/World/Cup/UnusedJoint"))
        .GetJointEnabledAttr()
        .Get()
    )
    assert source.GetRootLayer().ExportToString() == original


def test_disabled_sdf_rotor_is_visual_only_on_promoted_instance():
    source, stage = source_and_instance()
    visual = source.GetPrimAtPath("/Cup/Wall")
    UsdPhysics.CollisionAPI(visual).GetCollisionEnabledAttr().Set(False)
    UsdPhysics.MeshCollisionAPI(visual).GetApproximationAttr().Set("sdf")
    original = source.GetRootLayer().ExportToString()
    apply_instance_physics(
        stage,
        "/World/Cup",
        {"rigid_properties": {"create_body": True, "preserve_authored_colliders": True}},
        dynamic=True,
    )
    mesh = stage.GetPrimAtPath("/World/Cup/Wall")
    assert not mesh.HasAPI(UsdPhysics.CollisionAPI)
    assert not mesh.HasAPI(UsdPhysics.MeshCollisionAPI)
    assert source.GetRootLayer().ExportToString() == original


@pytest.mark.parametrize("invalid", ["static", "child_body", "joint"])
def test_promotion_rejects_unsupported_assets(invalid):
    source, stage = source_and_instance()
    if invalid == "child_body":
        UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath("/World/Cup/Wall"))
    if invalid == "joint":
        UsdPhysics.FixedJoint.Define(stage, "/World/Cup/Joint")
    with pytest.raises(ValueError):
        apply_instance_physics(
            stage,
            "/World/Cup",
            {"rigid_properties": {"create_body": True}},
            dynamic=invalid != "static",
        )
