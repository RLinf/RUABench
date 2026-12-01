"""Unit coverage for real-time physics, collider simplification, and visual delta paths."""

import numpy as np
import pytest

from rbench.env.scene.assets import apply_instance_physics
from rbench.env.scene.scene_manager import scene_prim_path
from rbench.motion.curobo import _simplified_convex_spheres
from rbench.runtime.environment import RBenchEnvironment
from rbench.runtime.resources import FrameStorage
from rbench.task.tasks.distillation_snuffer_visuals import snuffer_flame_meshes


def test_snuffer_flame_meshes_caches_by_value_and_validates():
    source_a = {
        "Visuals/BlueFlame": ((0.0, 0.0, 0.103), (0.005, 0.0, 0.130), (-0.005, 0.0, 0.155)),
        "Visuals/FlameInner": ((0.0, 0.0, 0.104), (0.003, 0.0, 0.120), (-0.003, 0.0, 0.134)),
    }
    source_b = {
        "Visuals/BlueFlame": ((0.0, 0.0, 0.103), (0.010, 0.0, 0.130), (-0.010, 0.0, 0.155)),
        "Visuals/FlameInner": ((0.0, 0.0, 0.104), (0.003, 0.0, 0.120), (-0.003, 0.0, 0.134)),
    }
    rot = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    first = snuffer_flame_meshes(source_a, (0.5, 0.5, 0.9), rot, (0.0, 0.0, 0.8), True)
    second = snuffer_flame_meshes(source_a, (0.5, 0.5, 0.9), rot, (0.0, 0.0, 0.8), True)
    other = snuffer_flame_meshes(source_b, (0.5, 0.5, 0.9), rot, (0.0, 0.0, 0.8), True)
    assert first[0]["mesh_points"] is second[0]["mesh_points"]
    assert other[0]["mesh_points"][1][0] == pytest.approx(0.010)

    # Mutable lists still work without corrupting cache state, and invalid vertices fail.
    mutable = {k: [list(pt) for pt in pts] for k, pts in source_a.items()}
    assert snuffer_flame_meshes(mutable, (0.5, 0.5, 0.9), rot, (0.0, 0.0, 0.8), False)
    with pytest.raises(ValueError, match="expected finite frozen source mesh vertices"):
        snuffer_flame_meshes(
            {
                "Visuals/BlueFlame": ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
                "Visuals/FlameInner": source_a["Visuals/FlameInner"],
            },
            (0.5, 0.5, 0.9),
            rot,
            (0.0, 0.0, 0.8),
            True,
        )


def test_frame_storage_honors_override_and_cleans_up(tmp_path, monkeypatch):
    buf_root = tmp_path / "shm_mock"
    buf_root.mkdir()
    out_dir = tmp_path / "run_out"
    monkeypatch.setenv("RBENCH_BUFFER_DIR", str(buf_root))
    storage = FrameStorage(out_dir, buffers=(("frames.bin", 16),))
    buf_path = storage.path
    assert buf_path.parent == buf_root.resolve()
    assert FrameStorage.locate(out_dir) == buf_path
    assert (buf_path / "frames.bin").read_bytes() == bytes(16)
    storage.close()
    assert not buf_path.exists()


def test_emit_visual_entries_splits_material_from_scalar_updates():
    entries = []
    RBenchEnvironment._emit_visual_entries(
        entries,
        "/World/envs/env_0/Obj",
        "Visuals/Part",
        {"material_mode": "tinted", "color": (0.2, 0.3, 0.4), "opacity": 0.5},
    )
    assert entries == [
        (
            "/World/envs/env_0/Obj",
            "Visuals/Part",
            {"material_mode": "tinted", "color": (0.2, 0.3, 0.4)},
        ),
        ("/World/envs/env_0/Obj", "Visuals/Part", {"color": (0.2, 0.3, 0.4), "opacity": 0.5}),
    ]


def test_scene_prim_path_maps_env_namespace():
    assert (
        scene_prim_path("/World/Static/Workcell", "/World/envs/env_0")
        == "/World/envs/env_0/Static/Workcell"
    )


def test_simplified_convex_spheres_respects_bottom_clearance():
    theta = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    ring_lo = np.column_stack((0.08 * np.cos(theta), 0.08 * np.sin(theta), np.zeros_like(theta)))
    ring_hi = np.column_stack(
        (0.09 * np.cos(theta), 0.09 * np.sin(theta), np.full_like(theta, 0.02))
    )
    verts = np.vstack((ring_lo, ring_hi))
    spheres = _simplified_convex_spheres(
        verts, max_radius=0.03, bottom=0.0, padding=0.004, compact=True
    )
    assert spheres
    assert min(s[2] - s[3] for s in spheres) >= -0.004 - 1e-6


def test_simplify_convex_collider_uses_analytic_cylinder_dimensions():
    Usd = pytest.importorskip("pxr.Usd")
    UsdGeom = pytest.importorskip("pxr.UsdGeom")
    UsdPhysics = pytest.importorskip("pxr.UsdPhysics")

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/World/Bottle").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(root)
    for idx in range(5):
        cyl = UsdGeom.Cylinder.Define(stage, f"/World/Bottle/Part{idx}")
        cyl.CreateRadiusAttr(0.028)
        cyl.CreateHeightAttr(0.10)
        UsdPhysics.CollisionAPI.Apply(cyl.GetPrim()).CreateCollisionEnabledAttr(True)

    for _ in range(2):
        apply_instance_physics(
            stage,
            "/World/Bottle",
            {"simplify_convex_collider": True},
            dynamic=True,
        )

    hull = UsdGeom.Mesh(stage.GetPrimAtPath("/World/Bottle/SimplifiedColliders/hull_0"))
    assert hull
    pts = np.asarray(hull.GetPointsAttr().Get(), dtype=float)
    assert np.max(np.abs(pts[:, :2])) <= 0.028 + 1e-5
    assert np.max(np.abs(pts[:, 2])) <= 0.05 + 1e-5
    for idx in range(5):
        part = stage.GetPrimAtPath(f"/World/Bottle/Part{idx}")
        assert UsdPhysics.CollisionAPI(part).GetCollisionEnabledAttr().Get() is False


def test_defer_visual_usd_updates_state_and_revisions_without_stage_authoring():
    Sdf = pytest.importorskip("pxr.Sdf")
    Usd = pytest.importorskip("pxr.Usd")
    UsdGeom = pytest.importorskip("pxr.UsdGeom")
    UsdShade = pytest.importorskip("pxr.UsdShade")

    from types import SimpleNamespace

    from rbench.env.scene.objects import SceneObject
    from rbench.env.scene.scene_types import EntitySpec, VisualCommand

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World/Beaker")
    mesh = UsdGeom.Mesh.Define(stage, "/World/Beaker/liquid/geometry")
    mesh.CreatePointsAttr([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)])
    mat = UsdShade.Material.Define(stage, "/World/Beaker/liquid/Looks/LiquidMat")
    shader = UsdShade.Shader.Define(stage, "/World/Beaker/liquid/Looks/LiquidMat/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    color_in = shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    color_in.Set((0.1, 0.2, 0.3))
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)

    spec = EntitySpec(
        "beaker",
        "static",
        "template/compound",
        (0.0, 0.0, 0.0),
        {"parts": [{"name": "liquid", "collision": False}]},
    )
    obj = SceneObject(spec, SimpleNamespace(stage=stage), "/World/Beaker")
    obj.apply_visual(VisualCommand("beaker", "liquid", color=(0.2, 0.3, 0.4), opacity=0.5))
    rev0 = obj._visual_revision

    obj.defer_visual_usd = True
    obj.apply_visual(VisualCommand("beaker", "liquid", color=(0.8, 0.9, 1.0), opacity=0.9))
    assert obj._visual_revision > rev0
    assert obj.visual_state["liquid"]["color"] == (0.8, 0.9, 1.0)
    assert obj.visual_state["liquid"]["opacity"] == pytest.approx(0.9)
    # Physics stage shader remains untouched when deferred to RenderProcess.
    authored = tuple(color_in.Get())
    assert authored == pytest.approx((0.2, 0.3, 0.4), abs=1e-5)

    with pytest.raises(ValueError, match="preserve the declared vertex count"):
        obj.apply_visual(
            VisualCommand(
                "beaker",
                "liquid",
                mesh_points=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)),
            )
        )


def test_stage_contact_dispatcher_isolates_namespaces():
    from types import SimpleNamespace

    from rbench.env.scene.contacts import ContactPairs, _StageContactDispatcher

    class _StageToken:
        pass

    stage = _StageToken()
    cp0 = ContactPairs(
        stage,
        entity_paths={"knife": "/World/envs/env_0/Objects/knife"},
        robot_paths=("/World/envs/env_0/Robot",),
        namespace="/World/envs/env_0",
    )
    cp1 = ContactPairs(
        stage,
        entity_paths={"knife": "/World/envs/env_1/Objects/knife"},
        robot_paths=("/World/envs/env_1/Robot",),
        namespace="/World/envs/env_1",
    )
    cp0.colliders[10] = ("/World/envs/env_0/Objects/knife/blade", 0.0)
    cp0.colliders[11] = ("/World/envs/env_0/Robot/panda_leftfinger", 0.0)
    cp0.colliders[20] = ("/World/envs/env_1/Objects/knife/blade", 0.0)
    cp0.colliders[21] = ("/World/envs/env_1/Robot/panda_leftfinger", 0.0)
    cp0._contact_lost_type = cp1._contact_lost_type = 99

    cp1.colliders.update(cp0.colliders)
    dispatcher = _StageContactDispatcher(99)
    dispatcher.owners.extend([cp0, cp1])
    cp0.begin_step(0.05)
    cp1.begin_step(0.05)

    headers = [
        SimpleNamespace(
            collider0=10, collider1=11, num_contact_data=1, contact_data_offset=0, type=1
        ),
        SimpleNamespace(
            collider0=20, collider1=21, num_contact_data=1, contact_data_offset=1, type=1
        ),
    ]
    data = [SimpleNamespace(separation=-0.001), SimpleNamespace(separation=-0.002)]
    dispatcher._dispatch(headers, data)

    assert cp0.get_pairs() == [
        ("/World/envs/env_0/Objects/knife/blade", "/World/envs/env_0/Robot/panda_leftfinger")
    ]
    assert cp1.get_pairs() == [
        ("/World/envs/env_1/Objects/knife/blade", "/World/envs/env_1/Robot/panda_leftfinger")
    ]
    assert "knife" in cp0.get_robot_contacts()
    assert "knife" in cp1.get_robot_contacts()

    cp0.begin_step(0.10)
    cp1.begin_step(0.10)
    with cp0.paused():
        dispatcher._dispatch(headers, data)
    assert cp0.get_pairs() == []
    assert cp0.get_robot_contacts()["knife"]["last_time_s"] == 0.05
    assert cp1.get_robot_contacts()["knife"]["last_time_s"] == 0.10

    dispatcher._dispatch(headers, data)
    assert cp0.get_robot_contacts()["knife"]["last_time_s"] == 0.10


def test_limewater_endpoint_reset_uses_local_valve_spec_in_multi_env():
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from rbench.env.scene.scene_types import EntitySpec
    from rbench.task.tasks.limewater_clean_endpoint import LimewaterEndpointTask

    cfg = OmegaConf.create(
        {
            "entities": [],
            "timeout_s": 90.0,
            "required_dwell_s": 4.0,
            "liquid_top_m": 0.075,
            "process_parameters": {},
            "target_solid_mmol": 0.4,
            "target_finish_solid_mmol": 0.54,
            "episode_timeout_s": 90.0,
            "closed_flow_ml_s": 0.005,
            "pending_carbon_limit_mmol": 0.001,
            "solid_rate_limit_mmol_s": 0.0001,
            "closure_duration_s": 11.15,
            "optical_reference_mmol": 0.6,
            "optical_gain": 0.85,
            "optical_gamma": 4.0,
        }
    )
    task = LimewaterEndpointTask(cfg)
    recorded_poses = []
    local_spec = EntitySpec(
        "valve",
        "mechanism",
        "template/hinge",
        (-0.1, -0.1, 0.9),
        {"initial_orientation_wxyz": (0.70710678, 0.0, 0.0, 0.70710678)},
    )
    world_offset_spec = EntitySpec(
        "valve",
        "mechanism",
        "template/hinge",
        (63.9, -0.1, 0.9),
        {"initial_orientation_wxyz": (0.70710678, 0.0, 0.0, 0.70710678)},
    )
    fake_sim = SimpleNamespace(has_rtx_sensors=lambda: False)
    fake_valve = SimpleNamespace(
        spec=world_offset_spec,
        sim=fake_sim,
        get_state=lambda: {"angle_rad": -1.5707963},
        apply_visual=lambda cmd: None,
    )
    fake_beaker = SimpleNamespace(sim=fake_sim, apply_visual=lambda cmd: None)
    fake_flowmeter = SimpleNamespace(sim=fake_sim, apply_visual=lambda cmd: None)
    objects = {"valve": fake_valve, "beaker": fake_beaker, "flowmeter": fake_flowmeter}
    context = SimpleNamespace(
        entity_specs={"valve": local_spec},
        get=objects.__getitem__,
        set_initial_pose=lambda name, pos, ori=(1, 0, 0, 0): recorded_poses.append(
            (name, pos, ori)
        ),
    )
    task.reset(context, None)
    assert recorded_poses == [("valve", (-0.1, -0.1, 0.9), (0.70710678, 0.0, 0.0, 0.70710678))]


def test_rust_pickling_model_observe_cache_is_detached_and_exact():
    import numpy as np

    from rbench.task.tasks.rust_pickling import RustPicklingModel

    model = RustPicklingModel(seed=2)
    dry = np.zeros(model.patch_count, dtype=float)
    obs0 = model.observe()
    obs0["patch_rust_coverage"][0] = -999.0

    model.advance(0.005, dry)
    obs1 = model.observe()
    assert obs1["time_s"] == pytest.approx(0.005)
    assert obs1["patch_rust_coverage"][0] == pytest.approx(0.75)

    wet = np.ones(model.patch_count, dtype=float)
    model.advance(1.0, wet)
    obs2 = model.observe()
    assert obs2["rust_coverage_fraction"] < obs1["rust_coverage_fraction"]


def test_planner_pool_can_dispatch_gates_queued_requests():
    from types import SimpleNamespace

    from rbench.motion.curobo import PlannerPool
    from rbench.motion.types import JointGoal

    pool = PlannerPool({"device": "cuda:0"}, replicas=1)
    submitted = []

    class _FakeTransport:
        def __init__(self):
            self.replies = []
            self.metadata = {}
            self.process = SimpleNamespace(pid=12345)

        def _check(self):
            return None

        def poll(self):
            return self.replies.pop(0) if self.replies else None

        def submit(self, serial, goal, current, scene, *, robot):
            submitted.append((serial, goal.positions_rad))

        def close(self):
            return None

    fake_transport = _FakeTransport()
    robot_desc = {
        "robot_id": "panda",
        "planner_model": "franka.yml",
        "joint_names": ("j1",),
        "tool_frame": "panda_hand",
        "base_pose": {"position_m": (0, 0, 0), "orientation_wxyz": (1, 0, 0, 0)},
    }
    h0 = pool.handle(0, robot_desc, "/tmp/out0")
    pool._owners[h0.group] = SimpleNamespace(
        transport=fake_transport, active=None, serial=0, error=None
    )
    h0.started = True
    goal = JointGoal(robot_id="panda", joint_names=("j1",), positions_rad=(0.25,))
    h0.submit(7, goal, [0.0], {"sim_time_s": 0.1})

    pool.service(can_dispatch=False)
    assert submitted == []

    pool.service(can_dispatch=True)
    assert submitted == [(1, (0.25,))]

    fake_transport.replies.append({"command_id": 1, "status": "succeeded"})
    pool.service(can_dispatch=False)
    reply = h0.poll()
    assert reply is not None and reply["status"] == "succeeded" and reply["command_id"] == 7

    # Held-object lift/transport requests preempt unattached approach requests in FIFO order.
    submitted.clear()
    h1 = pool.handle(1, robot_desc, "/tmp/out1")
    h1.group = h0.group
    h1.started = True
    h0.submit(
        8,
        JointGoal(robot_id="panda", joint_names=("j1",), positions_rad=(0.4,)),
        [0.0],
        {"sim_time_s": 0.2},
    )
    h1.submit(
        9,
        JointGoal(robot_id="panda", joint_names=("j1",), positions_rad=(0.8,)),
        [0.0],
        {"sim_time_s": 0.2, "attachment": {"entity_id": "clutter_0"}},
    )
    pool.service(can_dispatch=True)
    assert submitted == [(2, (0.8,))]


def test_contact_pairs_tracked_paths_skips_untracked_and_keeps_robot_contacts():
    from types import SimpleNamespace

    from rbench.env.scene.contacts import ContactPairs, _StageContactDispatcher

    class _StageToken:
        pass

    class _PoisonPoint:
        @property
        def separation(self):
            raise AssertionError("untracked pair should not read ContactData.separation")

    stage = _StageToken()
    cp = ContactPairs(
        stage,
        entity_paths={
            "knife": "/World/envs/env_0/Objects/knife",
            "plate": "/World/envs/env_0/Objects/plate",
            "clutter_1": "/World/envs/env_0/Objects/clutter_1",
        },
        robot_paths=("/World/envs/env_0/Robot",),
        namespace="/World/envs/env_0",
        tracked_paths=("/World/envs/env_0/Objects/knife",),
    )
    cp.colliders[1] = ("/World/envs/env_0/Objects/plate/hull_0", 0.0)
    cp.colliders[2] = ("/World/envs/env_0/Static/Workcell/table", 0.0)
    cp.colliders[3] = ("/World/envs/env_0/Objects/knife/blade", 0.0)
    cp.colliders[4] = ("/World/envs/env_0/Objects/banana_left/body", 0.0)
    cp.colliders[5] = ("/World/envs/env_0/Objects/clutter_1/body", 0.0)
    cp.colliders[6] = ("/World/envs/env_0/Robot/panda_leftfinger", 0.0)
    cp._contact_lost_type = 99

    dispatcher = _StageContactDispatcher(99)
    dispatcher.owners.append(cp)
    cp._dispatcher = dispatcher
    cp.begin_step(0.1)

    headers = [
        SimpleNamespace(
            collider0=1, collider1=2, num_contact_data=2, contact_data_offset=0, type=1
        ),
        SimpleNamespace(
            collider0=3, collider1=4, num_contact_data=1, contact_data_offset=2, type=1
        ),
        SimpleNamespace(
            collider0=5, collider1=6, num_contact_data=1, contact_data_offset=3, type=1
        ),
    ]
    data = [
        _PoisonPoint(),
        _PoisonPoint(),
        SimpleNamespace(separation=-0.0005),
        SimpleNamespace(separation=-0.0002),
    ]
    dispatcher._dispatch(headers, data)
    # Second step exercises the fast-path routes_cache hit on (1, 2)
    cp.begin_step(0.2)
    dispatcher._dispatch(headers, data)

    assert cp.get_pairs() == [
        ("/World/envs/env_0/Objects/banana_left/body", "/World/envs/env_0/Objects/knife/blade"),
        ("/World/envs/env_0/Objects/clutter_1/body", "/World/envs/env_0/Robot/panda_leftfinger"),
    ]
    assert "clutter_1" in cp.get_robot_contacts()

    cp.begin_step(0.3)
    assert cp.get_pairs() == []


def test_scene_object_get_state_pair_reuses_stationary_and_invalidates_on_motion():
    from types import SimpleNamespace

    from rbench.env.scene.objects import SceneObject
    from rbench.env.scene.scene_types import EntitySpec

    fake_sim = SimpleNamespace(has_rtx_sensors=lambda: False)
    static_spec = EntitySpec(
        "board",
        "static",
        "template/box",
        (32.1, -31.8, 0.8),
        {"half_size": (0.1, 0.1, 0.01), "support_height_m": 0.01},
    )
    static_obj = SceneObject(static_spec, fake_sim, "/World/envs/env_0/Objects/board")
    w0, l0 = static_obj.get_state_pair(
        {"finger_gap": 0.08, "finger_mid_position": [0, 0, 1]}, (32.0, -32.0, 0.0)
    )
    w1, l1 = static_obj.get_state_pair(
        {"finger_gap": 0.08, "finger_mid_position": [0, 0, 1]}, (32.0, -32.0, 0.0)
    )
    assert w0 is w1 and l0 is l1
    assert l0["position"] == pytest.approx([0.1, 0.2, 0.8])

    fake_body = SimpleNamespace(
        _rbench_state_cache=(
            [[32.2, -31.7, 0.85]],
            [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0]],
        )
    )
    dyn_spec = EntitySpec(
        "clutter_1",
        "movable",
        "template/box",
        (32.2, -31.7, 0.85),
        {"half_size": (0.04, 0.04, 0.04)},
    )
    dyn_obj = SceneObject(dyn_spec, fake_sim, "/World/envs/env_0/Objects/clutter_1", body=fake_body)
    robot = {"finger_gap": 0.08, "finger_mid_position": [31.5, -32.0, 1.1]}
    dw0, dl0 = dyn_obj.get_state_pair(robot, (32.0, -32.0, 0.0))
    dw1, dl1 = dyn_obj.get_state_pair(robot, (32.0, -32.0, 0.0))
    assert dw0 is dw1 and dl0 is dl1
    assert dl0["position"] == pytest.approx([0.2, 0.3, 0.85])

    # Triggering motion immediately invalidates the cached pair and returns fresh coordinates.
    fake_body._rbench_state_cache = (
        [[32.25, -31.7, 0.85]],
        [[0.12, 0.0, 0.0, 0.0, 0.0, 0.0]],
        [[1.0, 0.0, 0.0, 0.0]],
        [[0.12, 0.0, 0.0]],
    )
    dw2, dl2 = dyn_obj.get_state_pair(robot, (32.0, -32.0, 0.0))
    assert dl2 is not dl0
    assert dl2["position"] == pytest.approx([0.25, 0.3, 0.85])
    assert dl2["velocity"] == pytest.approx([0.12, 0.0, 0.0])

    # Stationary sensor-equipped body also reuses cached pair until force or pose changes.
    fake_sensor = SimpleNamespace(
        _rbench_state_cache=(
            [[[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 4.9]]]],
            [[[0.0, 0.0, 4.9]]],
        ),
        _rbench_contact_norms=([[0.0, 0.0, 4.9]], [4.9]),
    )
    sensor_obj = SceneObject(
        dyn_spec,
        fake_sim,
        "/World/envs/env_0/Objects/reflector",
        body=fake_body,
        contact=fake_sensor,
    )
    sensor_obj.support_names = ("table_support",)
    sw0, sl0 = sensor_obj.get_state_pair(robot, (32.0, -32.0, 0.0))
    sw1, sl1 = sensor_obj.get_state_pair(robot, (32.0, -32.0, 0.0))
    assert sw0 is sw1 and sl0 is sl1
    assert sl0["support_contact_n"]["table_support"] == pytest.approx(4.9)

    fake_sensor._rbench_state_cache = (
        [[[[2.5, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 0.0, 4.9]]]],
        [[[5.0, 0.0, 4.9]]],
    )
    fake_sensor._rbench_contact_norms = ([[2.5, 2.5, 4.9]], [7.0])
    sw2, sl2 = sensor_obj.get_state_pair(robot, (32.0, -32.0, 0.0))
    assert sl2 is not sl0
    assert sl2["grasped"] is True


def test_copy_state_fields_preserves_immutable_tuples_without_deepcopy():
    from rbench.task.base import _copy_state_fields

    shared_tuple = (0.1, 0.2, 0.3, 0.4)
    state = {"process": {"coverage": shared_tuple, "forces": [1.0, 2.0]}}
    copied = _copy_state_fields(state)
    assert copied["process"]["coverage"] is shared_tuple
    assert copied["process"]["forces"] == [1.0, 2.0]
    assert copied["process"]["forces"] is not state["process"]["forces"]


def test_batch_frame_recorder_async_copy_preserves_order_and_flushes():
    import queue
    from types import SimpleNamespace

    from rbench.recording.writers import BatchFrameRecorder

    rec = BatchFrameRecorder.__new__(BatchFrameRecorder)
    rec.pixels = np.zeros((3, 2, 8, 8, 4), dtype=np.uint8)
    rec.free = [2, 1, 0]
    rec.pending = set()
    rec.commands = queue.Queue()
    rec.replies = queue.Queue()
    rec.statistics = ()
    rec.closed = False
    rec.finished = True
    rec.error = None
    rec._async_copy = False
    rec._copy_queue = None
    rec._copy_thread = None
    rec._copy_done = None
    rec._reply_ready = None
    rec._exit_ready = None
    rec.process = SimpleNamespace(is_alive=lambda: True)

    rec.enable_async_copy()
    src = np.full((2, 8, 8, 4), 42, dtype=np.uint8)
    assert rec.submit(src, 0.05, metadata={"frame": 1})
    rec.flush_copy()
    src.fill(99)
    assert rec.submit(src, 0.10, metadata={"frame": 2})
    rec.flush_copy()

    idx1, t1, m1 = rec.commands.get_nowait()
    idx2, t2, m2 = rec.commands.get_nowait()
    assert (idx1, t1, m1["frame"]) == (0, 0.05, 1)
    assert (idx2, t2, m2["frame"]) == (1, 0.10, 2)
    assert np.all(rec.pixels[0] == 42)
    assert np.all(rec.pixels[1] == 99)

    rec._copy_queue.put_nowait(None)
    rec._copy_thread.join(timeout=2.0)
    assert not rec._copy_thread.is_alive()


def test_frame_storage_falls_back_when_shared_depth_reservation_fails(tmp_path, monkeypatch):
    import errno

    from rbench.runtime import resources

    shared = tmp_path / "shared"
    shared.mkdir()
    original_directory = resources.tempfile.TemporaryDirectory
    reserved = []

    def reserve(fd, offset, size):
        reserved.append(size)
        if size == 32:
            raise OSError(errno.ENOSPC, "shared memory full")
        resources.os.ftruncate(fd, size)

    monkeypatch.delenv("RBENCH_BUFFER_DIR", raising=False)
    monkeypatch.setattr(resources.sys, "platform", "linux")
    monkeypatch.setattr(
        resources.tempfile,
        "TemporaryDirectory",
        lambda *, prefix, dir: original_directory(prefix=prefix, dir=shared),
    )
    monkeypatch.setattr(resources.os, "posix_fallocate", reserve, raising=False)
    output = tmp_path / "output"
    storage = FrameStorage(output, buffers=(("frames.bin", 16), ("depth.bin", 32)))
    assert reserved == [16, 32]
    assert list(shared.iterdir()) == []
    assert storage.path == FrameStorage.locate(output) == output
    assert (output / "frames.bin").stat().st_size == 16
    assert (output / "depth.bin").stat().st_size == 32


def test_collision_contact_shell_preserves_authored_values():
    pytest.importorskip("pxr.Usd")
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    from rbench.env.scene.assets import tighten_default_contact_offsets

    stage = Usd.Stage.CreateInMemory()
    path = "/World/Authored"
    authored = UsdGeom.Cube.Define(stage, path).GetPrim()
    default = UsdGeom.Cube.Define(stage, "/World/Default").GetPrim()
    for prim in (authored, default):
        UsdPhysics.CollisionAPI.Apply(prim)
    authored.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.012)
    default.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.004)

    tighten_default_contact_offsets(stage.GetPrimAtPath("/World"))

    assert authored.GetAttribute("physxCollision:contactOffset").Get() == pytest.approx(0.012)
    assert default.GetAttribute("physxCollision:contactOffset").Get() == pytest.approx(0.0055)


def test_rebinding_contacts_reads_rebuilt_colliders_and_releases_stage(monkeypatch):
    import sys
    import weakref
    from types import SimpleNamespace

    pxr = pytest.importorskip("pxr")

    from rbench.env.scene import contacts as contact_module
    from rbench.env.scene.contacts import ContactPairs

    interface = SimpleNamespace(subscribe_contact_report_events=lambda callback: object())
    monkeypatch.setitem(
        sys.modules, "omni.physx", SimpleNamespace(get_physx_simulation_interface=lambda: interface)
    )
    monkeypatch.setitem(
        sys.modules,
        "omni.physx.bindings._physx",
        SimpleNamespace(ContactEventType=SimpleNamespace(CONTACT_LOST=99)),
    )
    monkeypatch.setattr(
        pxr,
        "PhysicsSchemaTools",
        SimpleNamespace(intToSdfPath={1: "/A", 2: "/B"}.__getitem__),
        raising=False,
    )

    def missing_native(name):
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(contact_module, "import_module", missing_native)

    class Stage:
        def __init__(self):
            self.prims = {}

        def GetPrimAtPath(self, path):
            return self.prims[path]

    stage = Stage()

    def collider(path, offset):
        stage.prims[path] = SimpleNamespace(
            GetAppliedSchemas=lambda: ["PhysxCollisionAPI"],
            GetAttribute=lambda name: SimpleNamespace(Get=lambda: offset),
        )

    def contacts_at(contacts, separation):
        header = SimpleNamespace(
            collider0=1, collider1=2, num_contact_data=1, contact_data_offset=0, type=1
        )
        contacts.begin_step()
        contacts._dispatcher._dispatch([header], [SimpleNamespace(separation=separation)])
        return contacts.get_pairs()

    collider("/A", 0.0)
    collider("/B", 0.0)
    first = ContactPairs(stage)
    first.bind()
    assert contacts_at(first, 0.002) == []
    first.close()

    collider("/A", 0.004)
    second = ContactPairs(stage)
    second.bind()
    assert contacts_at(second, 0.002) == [("/A", "/B")]
    second.close()

    reference = weakref.ref(stage)
    del first, second
    stage = None
    assert reference() is None


def test_rigid_state_refresh_reports_newly_stopped_body():
    from types import SimpleNamespace

    from rbench.env.scene.objects import RigidStateBatch

    class Tensor(np.ndarray):
        def all(self, *, dim):
            return np.asarray(self).all(axis=dim)

        def clone(self):
            return self.copy()

    pose = np.array([[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]]).view(Tensor)
    speed = np.array([[0.07, 0.0, 0.0, 0.0, 0.0, 0.0]]).view(Tensor)
    body = SimpleNamespace()
    batch = RigidStateBatch.__new__(RigidStateBatch)
    batch.data = SimpleNamespace(
        root_link_pose_w=pose, root_vel_w=speed, root_link_vel_w=speed, update=lambda dt: None
    )
    batch.bodies, batch.indices = (body,), ((0,),)
    batch.contacts = batch.sensors = ()
    batch.refresh(0.005)
    assert body._rbench_state_cache[1][0][0] == 0.07

    speed[:] = 0.0
    batch.refresh(0.005)
    assert body._rbench_state_cache[1][0] == [0.0] * 6
    assert body._rbench_state_cache[3][0] == [0.0] * 3


def test_parallel_snapshot_keeps_local_contact_points_and_task_measurements():
    from types import SimpleNamespace

    from rbench.env.scene.scene_manager import SceneManager
    from rbench.env.world import IsaacWorld

    scene = SceneManager(None)
    scene.objects["cup"] = SimpleNamespace(
        spec=SimpleNamespace(role="movable"),
        get_state=lambda robot: {"position": [3, 4, 5]},
    )

    def measure(scene, entities, robot):
        entities["cup"]["center_of_mass_w"] = [3, 4, 6]

    scene.set_state_reader(measure)
    namespace = "/World/envs/env_1"
    target = namespace + "/Objects/cup"
    support = namespace + "/Static/Workcell/slab"
    scene.contact_pairs = SimpleNamespace(
        point_pairs=((target, support),),
        points=[(target, support, (3, 4, 5), (0, 0, 1))],
        get_pairs=lambda: [(target, support)],
    )
    world = IsaacWorld.__new__(IsaacWorld)
    world.scene = scene
    world.robot = SimpleNamespace(get_state=dict)
    world.profiled = False
    world.steps, world.physics_dt, world.namespace = 1, 0.005, namespace

    runtime = RBenchEnvironment.__new__(RBenchEnvironment)
    runtime.expert_enabled = True
    slot = SimpleNamespace(
        world=world,
        offset=(2, 3, 4),
        start_step=0,
        local_contact_pairs={},
        task=SimpleNamespace(state_fields=dict),
    )
    runtime.snapshot_slot(slot, include_contact_history=False)
    assert slot.world_state["entities"]["cup"]["center_of_mass_w"] == [3, 4, 6]
    assert slot.state["entities"]["cup"]["center_of_mass_w"] == [1, 1, 2]
    assert slot.state["contact_points"] == [
        ("/World/Objects/cup", "/World/Workcell/slab", (1, 1, 1), (0, 0, 1))
    ]


def test_apply_cpu_wrench_supports_multi_env_rotation_exact():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from rbench.env.scene.objects import _apply_cpu_wrench, _rotation_matrix

    num_envs = 4
    quats = torch.tensor(
        [
            [[1.0, 0.0, 0.0, 0.0]],
            [[0.70710678, 0.0, 0.0, 0.70710678]],
            [[0.5, 0.5, 0.5, 0.5]],
            [[0.0, 0.70710678, -0.70710678, 0.0]],
        ],
        dtype=torch.float32,
    )
    force_buf = torch.zeros((num_envs, 1, 3), dtype=torch.float32)
    torque_buf = torch.zeros((num_envs, 1, 3), dtype=torch.float32)
    composer = SimpleNamespace(
        device="cpu",
        num_envs=num_envs,
        num_bodies=1,
        composed_force_as_torch=force_buf,
        composed_torque_as_torch=torque_buf,
        _get_link_quaternion_fn=lambda: quats,
        _active=False,
    )
    body = SimpleNamespace(
        num_instances=num_envs,
        num_bodies=1,
        instantaneous_wrench_composer=composer,
    )
    sim = SimpleNamespace(device="cpu")
    wrenches = [
        ((1.5, -2.0, 3.25), (0.1, -0.2, 0.3)),
        ((-4.0, 0.5, 1.0), (0.4, 0.0, -0.5)),
        ((0.0, 2.5, -1.5), (-0.3, 0.6, 0.2)),
        ((3.0, 4.0, 5.0), (-0.1, -0.2, -0.3)),
    ]
    for env_idx, (f_w, t_w) in enumerate(wrenches):
        obj = SimpleNamespace(
            body=body,
            sim=sim,
            body_env_ids=torch.tensor([env_idx], dtype=torch.long),
            _cpu_wrench_command=None,
        )
        assert _apply_cpu_wrench(obj, f_w, t_w) is True
        assert composer._active is True
        rot = np.asarray(_rotation_matrix(quats[env_idx, 0].tolist()), dtype=np.float64)
        expected_f = rot.T @ np.asarray(f_w, dtype=np.float64)
        expected_t = rot.T @ np.asarray(t_w, dtype=np.float64)
        assert force_buf[env_idx, 0].numpy() == pytest.approx(expected_f, abs=1e-5)
        assert torque_buf[env_idx, 0].numpy() == pytest.approx(expected_t, abs=1e-5)


def test_apply_cpu_wrench_falls_back_when_warp_runtime_uninspectable_or_tape_active(monkeypatch):
    import sys
    import types

    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from rbench.env.scene.objects import _apply_cpu_wrench, _apply_cpu_wrench_fast

    def _make_obj():
        quats = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]] * 4, dtype=torch.float32)
        composer = SimpleNamespace(
            device="cpu",
            num_envs=4,
            num_bodies=1,
            composed_force_as_torch=torch.zeros((4, 1, 3), dtype=torch.float32),
            composed_torque_as_torch=torch.zeros((4, 1, 3), dtype=torch.float32),
            _get_link_quaternion_fn=lambda: quats,
            _active=False,
        )
        body = SimpleNamespace(
            num_instances=4,
            num_bodies=1,
            instantaneous_wrench_composer=composer,
            _rbench_fast_cache=(
                (
                    None,
                    None,
                    None,
                    None,
                    None,
                    (((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),),
                ),
                (0,),
            ),
        )
        return SimpleNamespace(
            body=body,
            body_index=0,
            sim=SimpleNamespace(device="cpu"),
            body_env_ids=torch.tensor([0], dtype=torch.long),
            _cpu_wrench_command=None,
            _cpu_wrench_fast=None,
        )

    # Case 1: Warp lacks wp.context.runtime and has no _src fallback -> safe False (no AttributeError).
    fake_warp_uninspectable = types.ModuleType("warp")
    fake_warp_uninspectable.context = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "warp", fake_warp_uninspectable)
    obj1 = _make_obj()
    assert _apply_cpu_wrench(obj1, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0)) is False
    assert obj1.body.instantaneous_wrench_composer._active is False

    # Case 2: Warp exposes runtime without a tape attribute -> safe False.
    fake_warp_no_tape = types.ModuleType("warp")
    fake_warp_no_tape.context = SimpleNamespace(runtime=SimpleNamespace())
    monkeypatch.setitem(sys.modules, "warp", fake_warp_no_tape)
    obj2 = _make_obj()
    assert _apply_cpu_wrench(obj2, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0)) is False

    # Case 3: Warp 1.11+/1.19+ exposes _src.context.runtime -> works when tape is None,
    # and both cached _apply_cpu_wrench and _apply_cpu_wrench_fast bail out once a tape activates.
    runtime = SimpleNamespace(tape=None)
    fake_src_ctx = SimpleNamespace(runtime=runtime)
    fake_warp_v19 = types.ModuleType("warp")
    fake_warp_v19.context = SimpleNamespace()
    fake_warp_v19._src = SimpleNamespace(context=fake_src_ctx)
    monkeypatch.setitem(sys.modules, "warp", fake_warp_v19)
    obj3 = _make_obj()
    assert _apply_cpu_wrench(obj3, (2.0, -1.0, 0.5), (0.1, 0.2, 0.3)) is True
    assert obj3._cpu_wrench_fast is not None

    runtime.tape = object()
    assert _apply_cpu_wrench(obj3, (2.0, -1.0, 0.5), (0.1, 0.2, 0.3)) is False
    assert _apply_cpu_wrench_fast(obj3, 2.0, -1.0, 0.5, 0.1, 0.2, 0.3) is False


def test_scene_manager_dexterous_hand_grasp_entity_parity_across_all_three_paths():
    from types import SimpleNamespace

    from rbench.env.scene.objects import SceneObject, _translate_entity_state
    from rbench.env.scene.scene_manager import SceneManager
    from rbench.env.scene.scene_types import EntitySpec

    fake_sim = SimpleNamespace(has_rtx_sensors=lambda: False)
    scene = SceneManager(None)
    offset = (64.0, -32.0, 0.0)
    robot = {
        "contact_link_names": ("left_thumb_dp", "left_index_dp"),
        "contact_link_groups": {"left_thumb_dp": "thumb", "left_index_dp": "index"},
    }

    # Carton base has zero hand contact; jointed flap ("north") has thumb 0.4 N and index 0.3 N.
    base_sensor = SimpleNamespace(
        _rbench_state_cache=([[[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]], [[[0.0, 0.0, 2.0]]])
    )
    flap_sensor = SimpleNamespace(
        _rbench_state_cache=([[[[0.4, 0.0, 0.0], [0.0, 0.3, 0.0]]]], [[[0.4, 0.3, 0.0]]])
    )
    base_body = SimpleNamespace(
        _rbench_state_cache=(
            [[64.2, -31.5, 0.85]],
            [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0]],
        )
    )
    flap_body = SimpleNamespace(
        _rbench_state_cache=(
            [[64.3, -31.4, 0.90]],
            [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0]],
        )
    )
    base_obj = SceneObject(
        EntitySpec(
            "base",
            "movable",
            "template/box",
            (64.2, -31.5, 0.85),
            {"half_size": (0.08, 0.08, 0.05)},
        ),
        fake_sim,
        "/World/envs/env_1/Objects/base",
        body=base_body,
        contact=base_sensor,
    )
    flap_obj = SceneObject(
        EntitySpec(
            "north",
            "movable",
            "template/box",
            (64.3, -31.4, 0.90),
            {"half_size": (0.05, 0.05, 0.01), "grasp_local_offset_m": (0.0, 0.0, 0.02)},
        ),
        fake_sim,
        "/World/envs/env_1/Objects/north",
        body=flap_body,
        contact=flap_sensor,
    )
    scene.objects = {"base": base_obj, "north": flap_obj}
    scene.grasp_entities = {"base": "north"}

    world_only = scene.get_state(robot)
    pair_world, pair_local = scene.get_state_pair(robot, offset)
    direct_local = scene.get_state_local(robot, offset)

    assert pair_world == world_only
    assert direct_local == pair_local
    translated_world = {
        name: _translate_entity_state(entity, offset) for name, entity in world_only.items()
    }
    assert direct_local == translated_world

    for states in (world_only, pair_world, pair_local, direct_local):
        base = states["base"]
        assert base["grasped"] is True
        assert base["grasped_source"] == "jointed_part_multi_link_contact"
        assert base["contact_force_n"]["engagement_n"] == pytest.approx(0.3)
        assert base["contact_force_n"]["hand_max_n"] == pytest.approx(0.4)
        assert base["contact_force_n"]["by_group_n"] == {
            "thumb": pytest.approx(0.4),
            "index": pytest.approx(0.3),
        }


def test_scene_manager_get_ray_results_prefers_closest_and_falls_back(monkeypatch):
    import sys
    from types import SimpleNamespace

    from rbench.env.scene.scene_manager import SceneManager
    from rbench.env.scene.scene_types import RaySpec

    calls = []

    class _FakeQuery:
        def __init__(self, closest_hit, all_hits):
            self._closest_hit = closest_hit
            self._all_hits = all_hits

        def raycast_closest(self, origin, direction, max_dist):
            calls.append("closest")
            return self._closest_hit

        def raycast_all(self, origin, direction, max_dist, report):
            calls.append("all")
            for hit in self._all_hits:
                report(hit)

    scene = SceneManager(None)
    scene.loader = SimpleNamespace(namespace="/World/envs/env_0")
    scene.objects["work"] = SimpleNamespace(prim_path="/World/envs/env_0/Objects/work")
    scene.objects["separator"] = SimpleNamespace(prim_path="/World/envs/env_0/Objects/separator")
    scene.rays = (RaySpec("pour", (0.0, 0.0, 1.0), exclude_entities=("work",)),)

    # Case 1: closest hit is inside namespace and not excluded -> raycast_all must NOT be called.
    q1 = _FakeQuery(
        {
            "hit": True,
            "collision": "/World/envs/env_0/Objects/separator/floor",
            "position": (0.0, 0.0, 0.8),
            "distance": 0.2,
        },
        [],
    )
    monkeypatch.setitem(
        sys.modules,
        "omni.physx",
        SimpleNamespace(get_physx_scene_query_interface=lambda: q1),
    )
    res1 = scene.get_ray_results({"entities": {}})
    assert calls == ["closest"]
    assert res1["pour"]["entity_id"] == "separator"
    assert res1["pour"]["part_id"] == "floor"
    assert res1["pour"]["distance_m"] == pytest.approx(0.2)

    # Case 2: closest hit is excluded ("work") -> falls back to raycast_all and skips "work".
    calls.clear()
    q2 = _FakeQuery(
        {
            "hit": True,
            "collision": "/World/envs/env_0/Objects/work/rim",
            "position": (0.0, 0.0, 0.95),
            "distance": 0.05,
        },
        [
            SimpleNamespace(
                collision="/World/envs/env_0/Objects/work/rim",
                position=SimpleNamespace(x=0.0, y=0.0, z=0.95),
                distance=0.05,
            ),
            SimpleNamespace(
                collision="/World/envs/env_1/Objects/separator/floor",
                position=SimpleNamespace(x=0.0, y=0.0, z=0.85),
                distance=0.15,
            ),
            SimpleNamespace(
                collision="/World/envs/env_0/Objects/separator/floor",
                position=SimpleNamespace(x=0.0, y=0.0, z=0.80),
                distance=0.20,
            ),
        ],
    )
    monkeypatch.setitem(
        sys.modules,
        "omni.physx",
        SimpleNamespace(get_physx_scene_query_interface=lambda: q2),
    )
    res2 = scene.get_ray_results({"entities": {}})
    assert calls == ["closest", "all"]
    assert res2["pour"]["entity_id"] == "separator"
    assert res2["pour"]["distance_m"] == pytest.approx(0.20)


def test_scene_manager_get_ray_results_skips_closest_when_origin_excluded_and_caches_stationary(
    monkeypatch,
):
    import sys
    from types import SimpleNamespace

    from rbench.env.scene.scene_manager import SceneManager
    from rbench.env.scene.scene_types import RaySpec

    calls = []

    class _FakeQuery:
        def raycast_closest(self, origin, direction, max_dist):
            calls.append(("closest", origin))
            return {"hit": False}

        def raycast_all(self, origin, direction, max_dist, report):
            calls.append(("all", origin))
            report(
                SimpleNamespace(
                    collision="/World/envs/env_0/Objects/separator/floor",
                    position=SimpleNamespace(x=0.1, y=0.2, z=0.8),
                    distance=0.2,
                )
            )

    scene = SceneManager(None)
    scene.loader = SimpleNamespace(namespace="/World/envs/env_0")
    scene.objects["work"] = SimpleNamespace(
        prim_path="/World/envs/env_0/Objects/work", body=object()
    )
    scene.objects["separator"] = SimpleNamespace(
        prim_path="/World/envs/env_0/Objects/separator", body=None
    )
    scene.rays = (
        RaySpec(
            "lip0",
            (0.0, 0.0, 0.05),
            origin_entity="work",
            exclude_entities=("work",),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "omni.physx",
        SimpleNamespace(get_physx_scene_query_interface=lambda: _FakeQuery()),
    )
    entities = {
        "work": {
            "position": [0.1, 0.2, 0.95],
            "rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
        }
    }
    robot = {"joint_positions": [0.0, 0.1, 0.2]}

    r1 = scene.get_ray_results(entities, robot_state=robot)
    assert len(calls) == 1 and calls[0][0] == "all"
    assert r1["lip0"]["entity_id"] == "separator"
    assert r1["lip0"]["origin"] == pytest.approx([0.1, 0.2, 1.0])

    # Stationary scene (within 1e-5) reuses cached hit without calling PhysX and returns fresh lists.
    r1["lip0"]["position"][0] = 999.0
    r2 = scene.get_ray_results(entities, robot_state=robot)
    assert len(calls) == 1
    assert r2["lip0"]["position"] == pytest.approx([0.1, 0.2, 0.8])

    # Moving a dynamic body > 1e-5 invalidates the stationary cache.
    entities["work"]["position"][0] += 0.001
    r3 = scene.get_ray_results(entities, robot_state=robot)
    assert len(calls) == 2 and calls[1][0] == "all"
    assert r3["lip0"]["origin"] == pytest.approx([0.101, 0.2, 1.0])


def test_scene_rigid_object_write_data_to_sim_cpu_fast_path(monkeypatch):
    import sys
    import types

    import torch

    from rbench.env.scene.objects import _scene_rigid_object_type

    super_calls = []

    class _FakeComposer:
        def __init__(self, active=False):
            self._active = active
            self.device = "cpu"
            self.composed_force_as_torch = torch.ones((2, 1, 3), dtype=torch.float32)
            self.composed_torque_as_torch = torch.full((2, 1, 3), 2.0, dtype=torch.float32)

        @property
        def active(self):
            return self._active

    class _FakeRigidObject:
        instantaneous_wrench_composer = None
        permanent_wrench_composer = None

        def write_data_to_sim(self):
            super_calls.append("super")

    fake_assets = types.ModuleType("isaaclab.assets")
    fake_assets.RigidObject = _FakeRigidObject
    fake_isaaclab = types.ModuleType("isaaclab")
    fake_isaaclab.assets = fake_assets
    monkeypatch.setitem(sys.modules, "isaaclab", fake_isaaclab)
    monkeypatch.setitem(sys.modules, "isaaclab.assets", fake_assets)
    _scene_rigid_object_type.cache_clear()
    try:
        cls = _scene_rigid_object_type()
        applied = []

        class _FakeView:
            def apply_forces_and_torques_at_position(
                self, *, force_data, torque_data, position_data, indices, is_global
            ):
                applied.append(
                    (force_data.clone(), torque_data.clone(), position_data, indices, is_global)
                )

        obj = cls()
        obj.instantaneous_wrench_composer = _FakeComposer(active=True)
        obj.permanent_wrench_composer = _FakeComposer(active=False)
        obj._ALL_INDICES = torch.tensor([0, 1], dtype=torch.int32)
        obj.root_physx_view = _FakeView()

        obj.write_data_to_sim()
        assert super_calls == []
        assert len(applied) == 1
        assert applied[0][0].shape == (2, 3)
        assert applied[0][2] is None
        assert applied[0][4] is False
        assert obj.instantaneous_wrench_composer.active is False
        assert float(obj.instantaneous_wrench_composer.composed_force_as_torch.abs().sum()) == 0.0
        assert float(obj.instantaneous_wrench_composer.composed_torque_as_torch.abs().sum()) == 0.0

        # When permanent wrench composer is also active, defer to super().write_data_to_sim().
        obj.instantaneous_wrench_composer._active = True
        obj.permanent_wrench_composer._active = True
        obj.write_data_to_sim()
        assert super_calls == ["super"]
    finally:
        _scene_rigid_object_type.cache_clear()


def test_scene_manager_get_state_local_matches_get_state_pair():
    from types import SimpleNamespace

    from rbench.env.scene.objects import SceneObject
    from rbench.env.scene.scene_manager import SceneManager
    from rbench.env.scene.scene_types import EntitySpec

    fake_sim = SimpleNamespace(has_rtx_sensors=lambda: False)
    scene = SceneManager(None)
    offset = (64.0, -32.0, 0.0)
    robot = {"finger_gap": 0.08, "finger_mid_position": [64.0, -32.0, 1.1]}

    static_obj = SceneObject(
        EntitySpec(
            "table",
            "static",
            "template/box",
            (64.1, -31.8, 0.8),
            {"half_size": (0.2, 0.2, 0.02), "support_height_m": 0.02},
        ),
        fake_sim,
        "/World/envs/env_1/Static/table",
    )
    mat_np = np.array(
        [[[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 3.5], [0.1, 0.0, 0.0]]],
        dtype=np.float32,
    )
    mat_norms = np.sqrt((mat_np * mat_np).sum(axis=-1)).tolist()
    net_norms = [3.5]
    sensor_a = SimpleNamespace(_rbench_contact_np=(mat_np, mat_norms, net_norms, (0,)))
    body_a = SimpleNamespace(
        _rbench_state_cache=(
            [[64.2, -31.5, 0.85]],
            [[0.01, -0.02, 0.0, 0.0, 0.0, 0.1]],
            [[1.0, 0.0, 0.0, 0.0]],
            [[0.01, -0.02, 0.0]],
        )
    )
    base_obj = SceneObject(
        EntitySpec(
            "base",
            "movable",
            "template/box",
            (64.2, -31.5, 0.85),
            {"half_size": (0.08, 0.08, 0.05), "support_height_m": 0.01},
        ),
        fake_sim,
        "/World/envs/env_1/Objects/base",
        body=body_a,
        contact=sensor_a,
    )
    base_obj.support_names = ("table", "tray")
    base_obj.support_filter_indices = {"table": (2,), "tray": (3,)}
    base_obj.robot_filter_count = 1

    sensor_b = SimpleNamespace(_rbench_contact_np=(mat_np, mat_norms, net_norms, (0,)))
    body_b = SimpleNamespace(
        _rbench_state_cache=(
            [[64.3, -31.4, 0.90]],
            [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
            [[1.0, 0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0]],
        )
    )
    flap_obj = SceneObject(
        EntitySpec(
            "north",
            "movable",
            "template/box",
            (64.3, -31.4, 0.90),
            {"half_size": (0.05, 0.05, 0.01), "grasp_local_offset_m": (0.0, 0.0, 0.02)},
        ),
        fake_sim,
        "/World/envs/env_1/Objects/north",
        body=body_b,
        contact=sensor_b,
    )
    flap_obj.robot_filter_count = 1

    scene.objects = {"table": static_obj, "base": base_obj, "north": flap_obj}
    scene.grasp_entities = {"base": "north"}

    _, pair_local = scene.get_state_pair(robot, offset)
    direct_local = scene.get_state_local(robot, offset)
    assert direct_local == pair_local
    assert direct_local["base"]["support_contact_n"]["table"] == 0.0
    assert list(direct_local["base"]["support_contact_force_w"]["table"]) == [0.0, 0.0, 0.0]
    assert direct_local["base"]["support_contact_n"]["tray"] == pytest.approx(3.5)
    assert direct_local["base"]["grasp_position"] == pytest.approx([0.3, 0.6, 0.92])


def test_slider_mechanism_reads_zero_row_contact_cache_without_norms():
    from types import SimpleNamespace

    from rbench.env.scene.mechanisms import Slider
    from rbench.env.scene.scene_types import EntitySpec

    spec = EntitySpec(
        "stopcock",
        "mechanism",
        "template/box",
        (0.0, 0.0, 0.8),
        {
            "half_size": (0.02, 0.02, 0.02),
            "axis": (0.0, 0.0, 1.0),
            "travel_m": 0.1,
            "mass_kg": 0.2,
        },
    )
    mech = Slider.__new__(Slider)
    mech.spec = spec
    mech.axis = (0.0, 0.0, 1.0)
    mech.travel = 0.1
    mech.rotational = False
    mech.body = SimpleNamespace(
        _rbench_fast_cache=(
            [
                [[0.0, 0.0, 0.82]],
                [[0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0]],
                [[1.0, 0.0, 0.0, 0.0]],
                [[0.0, 0.0, 0.0]],
                [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
                None,
                None,
            ],
            (0,),
            None,
        )
    )
    mech.contact = SimpleNamespace(
        _rbench_contact_np=(np.zeros((1, 2, 3), dtype=np.float32), None, [0.0], (0,), [False])
    )
    mech.visual_state = {}
    state = mech.get_state()
    assert state["contact_force_n"] == {
        "left_finger_n": 0.0,
        "right_finger_n": 0.0,
        "net_contact_n": 0.0,
    }
    assert state["displacement_m"] == pytest.approx(0.02)


def test_stage_contact_dispatcher_shares_subscription_for_loaded_and_point_pairs(monkeypatch):
    import sys
    from types import SimpleNamespace as NS

    from rbench.env.scene import contacts as contact_module
    from rbench.env.scene.contacts import ContactPairs

    callbacks = []
    interface = NS(subscribe_contact_report_events=lambda cb: (callbacks.append(cb), cb)[1])
    monkeypatch.setitem(
        sys.modules, "omni.physx", NS(get_physx_simulation_interface=lambda: interface)
    )
    monkeypatch.setitem(
        sys.modules, "omni.physx.bindings._physx", NS(ContactEventType=NS(CONTACT_LOST=99))
    )

    def missing_native(name):
        raise ModuleNotFoundError(name=name)

    monkeypatch.setattr(contact_module, "import_module", missing_native)

    class _Stage:
        def __init__(self, paths):
            self.paths = paths
            self.lookups = 0

        def GetPrimAtPath(self, path):
            self.lookups += 1
            return NS(
                GetAppliedSchemas=lambda: ["PhysxCollisionAPI"],
                GetAttribute=lambda attr: NS(Get=lambda: 0.0),
            )

    paths = {
        1: "/World/envs/env_0/Objects/blue_large/body/collision",
        2: "/World/envs/env_0/Objects/blue_tray/ContactGeometry/floor_000",
        3: "/World/envs/env_1/Objects/blue_large/body/collision",
        4: "/World/envs/env_1/Objects/blue_tray/ContactGeometry/floor_000",
        5: "/World/envs/env_0/Objects/cream_tray/ContactGeometry/floor_000",
        6: "/World/envs/env_0/Static/Workcell/conveyor",
    }
    monkeypatch.setitem(
        sys.modules, "pxr", NS(PhysicsSchemaTools=NS(intToSdfPath=paths.__getitem__))
    )
    stage = _Stage(paths)
    cp0 = ContactPairs(
        stage,
        namespace="/World/envs/env_0",
        tracked_paths=("/World/envs/env_0/Objects/blue_large",),
        loaded_point_paths=("/World/envs/env_0/Objects/blue_large",),
    )
    cp1 = ContactPairs(
        stage,
        namespace="/World/envs/env_1",
        tracked_paths=("/World/envs/env_1/Objects/blue_large",),
        loaded_point_paths=("/World/envs/env_1/Objects/blue_large",),
    )
    cp0.bind()
    cp1.bind()
    assert len(callbacks) == 1
    assert cp0._dispatcher is cp1._dispatcher

    class _PoisonData:
        @property
        def separation(self):
            raise AssertionError("unmatched tray-conveyor header must not read ContactData")

    headers = [
        NS(collider0=1, collider1=2, num_contact_data=3, contact_data_offset=0, type=1),
        NS(collider0=4, collider1=3, num_contact_data=1, contact_data_offset=3, type=1),
        NS(collider0=5, collider1=6, num_contact_data=1, contact_data_offset=4, type=1),
    ]
    data = [
        NS(
            separation=float("nan"),
            impulse=(0.0, 0.0, 1.0),
            position=(1.0, 0.0, 0.0),
            normal=(0.0, 0.0, 1.0),
        ),
        NS(
            separation=0.002,
            impulse=(0.0, 0.0, 0.0),
            position=(2.0, 0.0, 0.0),
            normal=(0.0, 0.0, 1.0),
        ),
        NS(
            separation=0.002,
            impulse=(0.0, 0.0, 3.0),
            position=(3.0, 0.0, 0.0),
            normal=(0.0, 0.0, 1.0),
        ),
        NS(
            separation=-0.0001,
            impulse=(0.0, 0.0, 2.0),
            position=(4.0, 0.0, 0.0),
            normal=(0.0, 0.0, -1.0),
        ),
        _PoisonData(),
    ]

    cp0.begin_step(0.05)
    cp1.begin_step(0.05)
    callbacks[0](headers, data)
    # Stage-level collider cache resolves each of the 6 collider handles only once across both envs.
    assert stage.lookups == 6
    assert cp0.points == [(paths[1], paths[2], (3.0, 0.0, 0.0), (0.0, 0.0, 1.0))]
    assert cp1.points == [(paths[3], paths[4], (4.0, 0.0, 0.0), (0.0, 0.0, 1.0))]
    assert cp0.get_pairs() == []
    assert cp1.get_pairs() == [(paths[3], paths[4])]

    # Paused slot skips point and pair accumulation while active slot continues receiving.
    cp0.begin_step(0.10)
    cp1.begin_step(0.10)
    with cp0.paused():
        callbacks[0](headers, data)
    assert stage.lookups == 6
    assert cp0.points == []
    assert cp1.points == [(paths[3], paths[4], (4.0, 0.0, 0.0), (0.0, 0.0, 1.0))]

    cp0.close()
    cp1.close()


def test_simplify_concave_collider_flat_foot_isolates_floor_manifold():
    Usd = pytest.importorskip("pxr.Usd")
    UsdGeom = pytest.importorskip("pxr.UsdGeom")
    UsdPhysics = pytest.importorskip("pxr.UsdPhysics")

    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/World/Bowl").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(root)

    def _add_box_mesh(name, center, half):
        mesh = UsdGeom.Mesh.Define(stage, f"/World/Bowl/{name}")
        cx, cy, cz = center
        hx, hy, hz = half
        pts = [
            (cx + sx * hx, cy + sy * hy, cz + sz * hz)
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
            for sz in (-1.0, 1.0)
        ]
        mesh.CreatePointsAttr(pts)
        mesh.CreateFaceVertexCountsAttr([3] * 12)
        mesh.CreateFaceVertexIndicesAttr(
            [
                0,
                1,
                3,
                0,
                3,
                2,
                4,
                7,
                5,
                4,
                6,
                7,
                0,
                4,
                5,
                0,
                5,
                1,
                2,
                3,
                7,
                2,
                7,
                6,
                0,
                2,
                6,
                0,
                6,
                4,
                1,
                5,
                7,
                1,
                7,
                3,
            ]
        )
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)

    # 4 center floor boxes (z in [0, 0.007]) + 36 rim boxes reaching down to z=0 and up to z=0.06
    for i in range(4):
        ang = i * np.pi / 2.0
        _add_box_mesh(
            f"floor_{i}", (0.01 * np.cos(ang), 0.01 * np.sin(ang), 0.0035), (0.01, 0.01, 0.0035)
        )
    for i in range(18):
        ang = i * 2.0 * np.pi / 18.0
        _add_box_mesh(
            f"low_{i}", (0.05 * np.cos(ang), 0.05 * np.sin(ang), 0.006), (0.008, 0.008, 0.006)
        )
        _add_box_mesh(
            f"hi_{i}", (0.075 * np.cos(ang), 0.075 * np.sin(ang), 0.045), (0.008, 0.008, 0.015)
        )

    apply_instance_physics(
        stage,
        "/World/Bowl",
        {"simplify_concave_collider": "flat_foot"},
        dynamic=True,
    )

    simplified = [
        p
        for p in stage.GetPrimAtPath("/World/Bowl/SimplifiedColliders").GetChildren()
        if UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False
    ]
    assert len(simplified) >= 13
    floor_hulls = []
    rim_hulls = []
    for prim in simplified:
        pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        if pts[:, 2].min() < 0.002:
            floor_hulls.append(pts)
        else:
            rim_hulls.append(pts)
    # Exactly one floor hull touches the bottom plane; all rim hulls stay >= 4.5 mm above z_min
    # (clear of the 2 mm + 2 mm default contactOffset sum against a flat conveyor/tray floor).
    assert len(floor_hulls) == 1
    assert floor_hulls[0][:, 2].max() <= 0.0075
    assert all(pts[:, 2].min() >= 0.0044 for pts in rim_hulls)
