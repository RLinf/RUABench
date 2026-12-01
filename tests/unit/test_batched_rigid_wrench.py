"""Regression for the SDK lazy-pose contract used by world-frame wrenches."""

import sys
from copy import copy
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from rbench.env.scene.objects import SceneObject, _scene_rigid_object_type
from rbench.env.scene.scene_types import EntitySpec


@pytest.mark.parametrize("angle", [np.pi / 2, np.pi])
@pytest.mark.parametrize("world_force", [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
@pytest.mark.parametrize("batched,refresh", [(False, False), (True, False), (True, True)])
def test_body_pose_refresh_respects_opt_in(monkeypatch, angle, world_force, batched, refresh):
    # Model the SDK's documented lazy pose cache: update advances its clock,
    # and the first subsequent pose read refreshes it from the physics view.
    class Data:
        def __init__(self):
            self.clock = self.cached_at = 0.0
            self.physics_rotation = self.cached_rotation = np.eye(3)

        def update(self, dt):
            self.clock += dt

        @property
        def rotation(self):
            if self.cached_at < self.clock:
                self.cached_rotation = self.physics_rotation.copy()
                self.cached_at = self.clock
            return self.cached_rotation

    class RigidObject:
        instantaneous_wrench_composer = None
        permanent_wrench_composer = None

        def __init__(self):
            self.data = Data()

        def update(self, dt):
            self.data.update(dt)

    package = ModuleType("isaaclab")
    assets = ModuleType("isaaclab.assets")
    assets.RigidObject = RigidObject
    package.assets = assets
    monkeypatch.setitem(sys.modules, "isaaclab", package)
    monkeypatch.setitem(sys.modules, "isaaclab.assets", assets)
    _scene_rigid_object_type.cache_clear()
    try:
        body = _scene_rigid_object_type()()
        body._rbench_batched = batched
        spec = EntitySpec(
            "cart",
            "movable",
            "cart",
            (0, 0, 0),
            {"half_size": (0.1, 0.1, 0.1)},
        )
        if refresh:
            spec.parameters["refresh_batched_wrench_pose"] = True
        SceneObject(spec, None, "/World/cart", body=body)
        # Prime the old SDK pose, then rotate only the actual physics body.
        assert np.array_equal(body.data.rotation, np.eye(3))
        c, s = np.cos(angle), np.sin(angle)
        actual = np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))
        body.data.physics_rotation = actual
        body.update(0.005)
        # WrenchComposer converts the requested world force to the link frame;
        # PhysX then applies that local vector in the body's actual orientation.
        local_force = body.data.rotation.T @ np.asarray(world_force)
        applied_world_force = actual @ local_force
        needs_update = not batched or refresh
        expected_force = world_force if needs_update else actual @ world_force
        np.testing.assert_allclose(applied_world_force, expected_force, atol=1e-12)
        assert body.data.clock == pytest.approx(0.005 if needs_update else 0.0)
    finally:
        _scene_rigid_object_type.cache_clear()


@pytest.mark.parametrize("refresh_modes", [(False, False), (True, True), (True, False)])
def test_rigid_view_sharing_preserves_pose_refresh_scope(monkeypatch, refresh_modes):
    from rbench.env.scene import objects

    class Body:
        def __init__(self, cfg):
            self.cfg = cfg

    torch = ModuleType("torch")
    torch.tensor = lambda rows, device: rows
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(objects, "_scene_rigid_object_type", lambda: Body)

    scenes = []
    for index, refresh in enumerate(refresh_modes):
        path = f"/World/env_{index}/cart"
        spec = EntitySpec(
            "cart",
            "movable",
            "cart",
            (0, 0, 0),
            {"half_size": (0.1, 0.1, 0.1), "refresh_batched_wrench_pose": refresh},
        )
        cfg = SimpleNamespace(prim_path=path, spawn=None)
        cfg.copy = lambda cfg=cfg: copy(cfg)
        obj = SceneObject(spec, SimpleNamespace(device="cpu"), path, body=Body(cfg))
        scenes.append(SimpleNamespace(objects={"cart": obj}))

    groups = SceneObject.share_bodies(scenes)
    if refresh_modes[0] == refresh_modes[1]:
        assert len(groups) == 1
        body, members = groups[0]
        assert all(obj.body is body for obj in members)
        assert getattr(body, "_rbench_refresh_batched_wrench_pose", False) == refresh_modes[0]
    else:
        assert not groups
        assert scenes[0].objects["cart"].body is not scenes[1].objects["cart"].body
