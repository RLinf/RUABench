"""Exercise the render snapshot boundary without starting Isaac Sim."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
from omegaconf import OmegaConf

from ruabench.env.camera import CameraManager, CameraMounts
from ruabench.env.camera.render import Renderer, scene_sync
from ruabench.env.camera.render.client import RenderClient
from ruabench.env.task_env import TaskEnv


class CpuRows(np.ndarray):
    def cpu(self):
        return self


def test_pose_order_matches_unique_exported_paths():
    arm = NS(_ruabench_link_transforms=np.array([[[1, 2, 3, 4, 5, 6, 7]]]).view(CpuRows))
    rows = [[i, 0, 0, 1, 0, 0, 0] for i in (10, 20)]
    scene = NS(
        articulations={"arm": arm},
        _ruabench_rigid_state=NS(indices=[[1, 0], [1]], render_poses_list=lambda: rows),
    )
    assert scene_sync.collect_poses(scene, [0, 1, 2]) == [[1, 2, 3, 7, 4, 5, 6], rows[1], rows[0]]


def test_usd_paths_rebind_and_world_transforms():
    usd = pytest.importorskip("pxr.Usd")
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/arm")
    root.AddTranslateOp().Set(Gf.Vec3d(10, 0, 0))
    link = UsdGeom.Xform.Define(stage, "/arm/link")
    link.AddScaleOp().Set(Gf.Vec3f(2, 2, 2))
    UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
    UsdGeom.Xform.Define(stage, "/prop")
    scene = NS(
        articulations={"arm": NS(body_names=["link"], root_physx_view=NS(prim_paths=["/arm"]))},
        rigid_objects={"prop": NS(root_physx_view=NS(prim_paths=["/prop", "/arm/link"]))},
    )
    paths, indices = scene_sync.collect_paths(scene, stage)
    assert paths == ["/arm/link", "/prop"]
    assert indices == [0, 1]
    for x in (1.0, 3.0):
        bindings = scene_sync.bind_transforms(stage, paths)
        poses = [[x, 2, 3, 1, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0]]
        previous = [None, None]
        scene_sync.apply_poses(bindings, poses, previous)
        scene_sync.apply_poses(bindings, poses, previous)
        transform = Gf.Transform(UsdGeom.XformCache().GetLocalToWorldTransform(link.GetPrim()))
        assert tuple(transform.GetTranslation()) == (x, 2, 3)
        assert tuple(transform.GetScale()) == (2, 2, 2)
        assert len(link.GetOrderedXformOps()) == 1
    with pytest.raises(ValueError, match="missing"):
        scene_sync.bind_transforms(stage, ["/missing"])


def test_usd_visual_updates_apply_to_replica():
    usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom

    stage = usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/display")
    target = UsdGeom.Xform.Define(stage, "/display/indicator")
    inputs, state = {}, {}
    for x in (0.25, 0.5):
        visuals = [("/display", "indicator", {"translation": (x, 0.0, 0.0)})]
        scene_sync.apply_visuals(stage, visuals, inputs, state, batch_notices=True)
        assert tuple(target.GetLocalTransformation().ExtractTranslation()) == (x, 0, 0)


def test_grouping_requires_equal_clipping_planes_for_all_views():
    config = OmegaConf.create(
        dict(
            enabled=True,
            depth=True,
            width=640,
            height=480,
            vertical_fov_degrees=60,
            wrist=dict(enabled=True, arm_ids=["left", "right"], clipping_range_m=[0.01, 5]),
        )
    )
    assert not CameraMounts.can_group_rgbd_views(config, 1)
    config.wrist.clipping_range_m = [0.01, 100]
    assert CameraMounts.can_group_rgbd_views(config, 1)
    config.wrist.per_arm = {"right": {"clipping_range_m": [0.01, 2]}}
    assert not CameraMounts.can_group_rgbd_views(config, 1)


@pytest.mark.parametrize("planes", [[0, 5], [2, 1], [1, 1], [1], [1, float("inf")]])
def test_invalid_camera_clipping_planes_are_rejected(planes):
    with pytest.raises(ValueError):
        CameraMounts.clipping_range_m({"clipping_range_m": planes})


def test_dual_wrist_binding_uses_arm_and_slot():
    config = OmegaConf.create(
        dict(
            enabled=True,
            frequency_hz=20,
            wrist=dict(enabled=True, arm_ids=["right", "left"], parent_frame="link6"),
        )
    )
    camera = CameraManager(config)
    worlds = [
        NS(robots={a: NS(prim_path=f"/e{i}/{a}") for a in ("left", "right")}) for i in range(2)
    ]
    paths = ["/e0/right/link6", "/e1/left/link6", "/e1/right/link6", "/e0/left/link6"]
    poses = [{}, {}]
    captured = []
    camera.sync_source_wrist_poses = captured.append
    camera.bind_wrist_parents(worlds, poses, paths, [0, 1, 2, 3])
    assert captured == [{"wrist_left": [3, 1], "wrist_right": [0, 2]}]
    assert poses[0]["wrist_parent_paths"]["wrist_right"] == paths[0]
    with pytest.raises(ValueError, match="wrist_left"):
        camera.bind_wrist_parents(worlds, poses, paths[:-1], [0, 1, 2])


def test_submission_retries_the_same_material_and_only_commits_on_success():
    obj = NS(
        prim_path="/screen",
        _visual_stage=object(),
        _visual_revision=1,
        visual_state={"panel": {"material_mode": "solid", "color": (1, 0, 0), "opacity": 1.0}},
    )
    env = TaskEnv(interactive_scene=NS(articulations={}, rigid_objects={}))
    env.render_indices = None
    env.slots = []
    env.visual_objects = [obj]
    renderer = env.renderer = object.__new__(Renderer)
    renderer.visual_revisions = scene_sync.VisualRevisions()
    submissions = []

    def submit(*args, **kwargs):
        submissions.append(kwargs["visuals"])
        if len(submissions) == 1:
            raise RuntimeError("queue full")

    renderer.submit = submit

    def capture():
        env.submit_render_frame(0.05)

    with pytest.raises(RuntimeError, match="queue full"):
        capture()
    assert renderer.visual_revisions.objects == {}
    capture()
    capture()
    assert (
        submissions[0]
        == submissions[1]
        == [
            ("/screen", "panel", dict(material_mode="solid", color=(1, 0, 0))),
            ("/screen", "panel", dict(color=(1, 0, 0), opacity=1.0)),
        ]
    )
    assert submissions[2] == []
    obj._visual_revision = 2
    obj._part_field_revisions = {"panel": {"opacity": 2, "color": 1}}
    obj.visual_state["panel"]["opacity"] = 0.5
    capture()
    assert submissions[3] == [("/screen", "panel", {"opacity": 0.5})]
    renderer.visual_revisions.forget({"/screen"})
    capture()
    assert submissions[4] == env.render_visuals()


def test_full_snapshot_keeps_mesh_colors_and_drops_count():
    colors = np.ones((2, 3), dtype=np.float32)
    obj = NS(
        prim_path="/mesh",
        visual_state={"body": {"mesh_color_count": 2}},
        visual_inputs={("body", "mesh_colors"): colors},
    )
    updates, pending = scene_sync.collect_visuals([obj])
    assert pending is None
    assert len(updates) == 1
    assert list(updates[0][2]) == ["mesh_colors"]
    assert updates[0][2]["mesh_colors"] is colors


def test_reset_invalidates_only_submitted_paths_after_send():
    r = object.__new__(Renderer)
    client = object.__new__(RenderClient)
    client.sent, client.pending, client.paths = 0, {}, ()
    r.clients, r._parallel, r._pending, r.sent = [client], False, {}, 0
    r.visuals, r._worker_material_styles = {}, {}
    r._initial_frame_deadline = lambda now: now + 1
    r.wait_for_frame = lambda _: None
    client.check_startup = client.verify_priority = lambda: None
    client.has_reply = lambda: True
    client.receive = lambda: {"buffer": 0}
    r._publish = lambda *args: None
    r.snapshot = lambda *_: None
    r.last = None
    colors = np.ones((1, 3), dtype=np.float32)
    paths = ("/a", "/b")
    client._submitted_mesh_colors = {(path, ""): colors for path in paths}
    r.visual_revisions = scene_sync.VisualRevisions(
        objects={path: (0, 1) for path in paths}, parts={(path, ""): 1 for path in paths}
    )
    updates = [(path, "", {"mesh_colors": colors}) for path in paths]
    request = {"poses": [], "reset_visual_paths": ["/a"]}

    def broken(message):
        raise BrokenPipeError()

    client.send_command = broken
    with pytest.raises(RuntimeError, match="disconnected"):
        r.wait_initial(request, visuals=updates)
    assert set(r.visual_revisions.objects) == set(paths)
    assert client._submitted_mesh_colors["/a", ""] is colors
    messages = []
    client.send_command = messages.append
    r.wait_initial(request, visuals=updates)
    assert [path for path, _, _ in messages[0]["visuals"]] == ["/a"]
    assert r.visual_revisions.objects == {"/b": (0, 1)}
    assert r.visual_revisions.parts == {("/b", ""): 1}


@pytest.mark.parametrize("pooled", [False, True])
def test_renderer_startup_exports_once_and_warms_all_views(tmp_path, monkeypatch, pooled):
    from ruabench.env.camera import render

    events = []
    devices = [{"gpu": 1}, {"gpu": 2, "cpus": [3]}] if pooled else []
    config = OmegaConf.create(
        dict(
            camera={"enabled": True, "wrist": {"enabled": False}},
            rendering={"render_pool": devices, "submission_phase_s": 0.02},
        )
    )
    stage = NS(GetRootLayer=lambda: NS(Export=lambda path: events.append("export")))
    env = TaskEnv(
        session=NS(own=lambda r: r), sim=NS(stage=stage, forward=lambda: events.append("forward"))
    )
    env.config = NS(environment=config, run=OmegaConf.create(dict(mode="realtime", max_lag_s=0.5)))
    env.output = tmp_path
    env.device_roles = {"renderer": 1, "renderer_1": 2}
    env.slots = []
    env.resource_meter = NS(pids=set())
    env._render_paths = lambda: ["/prop"]
    env.render_poses = lambda: [[0, 0, 0, 1, 0, 0, 0]]
    env._start_render_recording = lambda: events.append("record")
    env.visual_objects = []

    def warm(poses, **kw):
        assert kw == dict(warmup=True, visuals=[], frame_processors=[])
        events.append("warm")
        return "frame"

    def create(config, output, paths, poses, **kw):
        assert paths == ["/prop"] and kw["submission_phase_s"] == 0.02
        if pooled:
            assert kw["workers"] == [(1, ()), (2, [3])]
        else:
            assert kw["workers"] == [(1, ())]
        events.append("create")
        return NS(worker_pids=[1, 2] if pooled else [1], wait_initial=warm)

    monkeypatch.setattr(render, "Renderer", create)
    env._build_renderer(config, [{}], max_pending=4, submission_phase_s=0.02)
    assert events == ["forward", "export", "create", "warm", "record"]
    assert env.frames == "frame"
    assert env.resource_meter.pids == ({1, 2} if pooled else {1})
