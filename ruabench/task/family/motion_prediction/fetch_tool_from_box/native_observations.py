"""Measured toolbox contacts, visibility and display selection."""

import re
from copy import deepcopy

import numpy as np

from ruabench.core.state import contact_forces_by_arm
from ruabench.core.types import Pose
from ruabench.env.planner.geometry import rotation_distance

from .bridge import MissingCapability, numbers
from .schema import MEASUREMENT_SCHEMA

# ========================================================================
# Measured contacts and rendered visibility; simulator imports stay lazy
# ========================================================================


def camera_mount_error(parent_state, offset, measured):
    """Compare measured sensor pose with the measured physical link6 pose."""
    parent = Pose(tuple(parent_state["hand_position"]), tuple(parent_state["hand_quaternion"]))
    expected = parent.compose(offset)
    return {
        "position_error_m": float(
            np.linalg.norm(np.asarray(expected.position_m) - measured.position_m)
        ),
        "orientation_error_rad": rotation_distance(
            expected.orientation_wxyz, measured.orientation_wxyz
        ),
        "expected_world_pose": {
            "position_m": expected.position_m,
            "orientation_wxyz": expected.orientation_wxyz,
        },
        "measured_world_pose": {
            "position_m": measured.position_m,
            "orientation_wxyz": measured.orientation_wxyz,
        },
    }


def configure_drop_support_contacts(world, *, offset=(0.0, 0.0, 0.0)):
    """Append named static contact filters, never alter geometry/collision flags.

    Called after scene construction and before physics/sensor initialization.
    Existing finger, box and delivery-pad indices remain exactly unchanged.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    obj = world.scene.objects["wrench"]
    if obj.contact is None:
        raise MissingCapability("drop monitoring requires real contact sensor")
    stage = world.sim.stage
    ns = getattr(world, "namespace", "/World") or "/World"
    table = []
    seen_paths = set()
    candidate_roots = [
        f"{ns}/Static/Workcell/table_slab",
        f"{ns}/Static/Workcell/TableSupport",
        f"{ns}/Workcell/table_slab",
        f"{ns}/Workcell/TableSupport",
    ]
    if ns == "/World":
        candidate_roots.extend(
            [
                "/World/Workcell/table_slab",
                "/World/Workcell/TableSupport",
            ]
        )
    for root_path in candidate_roots:
        root = stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            continue
        for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
            p_str = str(prim.GetPath())
            if (
                p_str not in seen_paths
                and prim.IsA(UsdGeom.Cube)
                and prim.HasAPI(UsdPhysics.CollisionAPI)
                and UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False
            ):
                seen_paths.add(p_str)
                table.append(prim)
    belt = stage.GetPrimAtPath(f"{ns}/Static/Workcell/conveyor/root/transport_surface")
    if not belt.IsValid():
        belt = stage.GetPrimAtPath(f"{ns}/Workcell/conveyor/root/transport_surface")
    if not belt.IsValid() and ns == "/World":
        belt = stage.GetPrimAtPath("/World/Workcell/conveyor/root/transport_surface")
    if not table or not belt.IsA(UsdGeom.Cube) or not belt.HasAPI(UsdPhysics.CollisionAPI):
        raise MissingCapability("verified table and belt support colliders are absent")
    cache = UsdGeom.XformCache()
    surfaces = []
    paths = list(obj.contact.cfg.filter_prim_paths_expr)
    groups = dict(obj.support_filter_indices)
    names = list(obj.support_names)
    for name, prim in [(f"workbench_{i}", v) for i, v in enumerate(table)] + [("conveyor", belt)]:
        matrix = cache.GetLocalToWorldTransform(prim)
        axes = np.array(
            [
                tuple(matrix.TransformDir(Gf.Vec3d(*(1 if j == i else 0 for j in range(3)))))
                for i in range(3)
            ]
        )
        scale = np.linalg.norm(axes, axis=1)
        rot = (axes / scale[:, None]).T
        if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-6) or rot[2, 2] < 0.999999:
            raise MissingCapability("drop support must be a horizontal unskewed physical slab")
        half = scale * float(UsdGeom.Cube(prim).GetSizeAttr().Get()) / 2
        path = str(prim.GetPath())
        filter_path = (
            re.sub(r"/env_\d+/", "/env_.*/", path)
            if "/env_.*/" in obj.contact.cfg.prim_path
            else path
        )
        if filter_path not in paths:
            paths.append(filter_path)
        groups[name] = (paths.index(filter_path),)
        if name not in names:
            names.append(name)
        surfaces.append(
            {
                "name": name,
                "paths": [path],
                "position": [
                    float(matrix.Transform(Gf.Vec3d(0))[0]) - float(offset[0]),
                    float(matrix.Transform(Gf.Vec3d(0))[1]) - float(offset[1]),
                    float(matrix.Transform(Gf.Vec3d(0))[2]) - float(offset[2]),
                ],
                "rotation": rot.tolist(),
                "half_size": half.tolist(),
                "top_local_z_m": float(half[2]),
                "velocity": [
                    0.0,
                    float(world.scene.objects["conveyor"].spec.parameters["speed_m_s"])
                    if name == "conveyor"
                    else 0.0,
                    0.0,
                ],
            }
        )
    obj.contact.cfg.filter_prim_paths_expr = paths
    obj.support_filter_indices = groups
    obj.support_names = tuple(names)
    return {
        "surfaces": surfaces,
        "filter_paths": paths,
        "filter_indices": groups,
        "source": "named PhysX contact sensor filters on unchanged actual USD colliders",
    }


class NativeToolboxObservations:
    def __init__(self, world, camera, task, paths, *, wrist_cameras=None, wrist_offsets=None):
        from pxr import UsdPhysics

        self.world, self.camera, self.task, self.paths = world, camera, task, paths
        self.joint = UsdPhysics.RevoluteJoint(
            world.sim.stage.GetPrimAtPath("/World/Toolbox/Asset/lid_joint")
        )
        if not self.joint:
            raise MissingCapability("native passive lid joint is absent")
        self.visibility = None
        self.last_rgb = None
        self.wrist_cameras = wrist_cameras or {}
        self.wrist_offsets = wrist_offsets or {}
        self.last_rgbs = {}
        self.wrist_evidence = {}
        self.drop_bindings = None

    def capture(self):
        # Follow the measured articulation link, as the framework's own wrist
        # CameraManager does. This writes camera transforms only, never bodies.
        # A child camera's authored USD parent may retain its rest pose when
        # physics updates go through Fabric instead of the USD stage.
        if self.wrist_cameras:
            import torch

            for arm, camera in self.wrist_cameras.items():
                state = self.world.get_robot(arm).get_state()
                pose = Pose(tuple(state["hand_position"]), tuple(state["hand_quaternion"])).compose(
                    self.wrist_offsets[arm]
                )
                camera.set_world_poses(
                    torch.tensor([pose.position_m], device=camera.device),
                    torch.tensor([pose.orientation_wxyz], device=camera.device),
                    convention="opengl",
                )
        # Physics is paused during these draws. Use the actual ID segmentation,
        # including robot occlusion, rather than assuming an open lid is visible.
        for _ in range(6):
            self.world.sim.render()
            self.camera.update(self.world.physics_dt, force_recompute=True)
            for camera in self.wrist_cameras.values():
                camera.update(self.world.physics_dt, force_recompute=True)
        segmentation = (
            self.camera.data.output["instance_id_segmentation_fast"][0].cpu().numpy().squeeze()
        )
        info = self.camera.data.info[0]["instance_id_segmentation_fast"]
        labels = info["idToLabels"]
        if not labels or segmentation.ndim != 2:
            raise MissingCapability("instance segmentation data/label map is absent")
        counts = {}
        for name in ("wrench", "pliers"):
            ids = [int(key) for key, value in labels.items() if self.paths[name] in str(value)]
            if not self.world.sim.stage.GetPrimAtPath(self.paths[name]).IsValid():
                raise MissingCapability(f"task visual target is absent: {name}")
            # A completely occluded target can be absent from idToLabels. With
            # a valid segmentation frame this is negative visibility, never a
            # positive observation; target geometry still must exist above.
            counts[name] = int(np.isin(segmentation, ids).sum())
        self.last_rgb = self.camera.data.output["rgb"][0].cpu().numpy()[:, :, :3].copy()
        min_visible_pixels = max(3, round(3 * segmentation.size / (640 * 480)))
        self.visibility = {
            "time_s": self.world.steps * self.world.physics_dt,
            "visible_tools": [
                name for name, count in counts.items() if count >= min_visible_pixels
            ],
            "pixel_counts": counts,
            "id_to_labels": labels,
        }
        self.last_rgbs = {"head": self.last_rgb}
        self.wrist_evidence = {}
        for arm, camera in self.wrist_cameras.items():
            data = camera.data
            rgb = data.output["rgb"][0].cpu().numpy()[:, :, :3].copy()
            segmentation = data.output["instance_id_segmentation_fast"][0].cpu().numpy().squeeze()
            labels = data.info[0]["instance_id_segmentation_fast"]["idToLabels"]
            if not labels or segmentation.ndim != 2 or rgb.shape[:2] != segmentation.shape:
                raise MissingCapability("missing actual wrist image or segmentation")
            pose = Pose(
                tuple(data.pos_w[0].cpu().tolist()), tuple(data.quat_w_opengl[0].cpu().tolist())
            )
            evidence = camera_mount_error(
                self.world.get_robot(arm).get_state(), self.wrist_offsets[arm], pose
            )
            if evidence["position_error_m"] > 0.003 or evidence["orientation_error_rad"] > 0.02:
                raise MissingCapability(
                    f"{arm} wrist camera is not synchronized to its measured parent: {evidence}"
                )
            counts = {
                name: int(
                    np.isin(
                        segmentation, [int(k) for k, v in labels.items() if path in str(v)]
                    ).sum()
                )
                for name, path in self.paths.items()
            }
            robot_path = self.world.get_robot(arm).prim_path
            robot_pixels = int(
                np.isin(
                    segmentation, [int(k) for k, v in labels.items() if robot_path + "/" in str(v)]
                ).sum()
            )
            self.last_rgbs[arm + "_wrist"] = rgb
            self.wrist_evidence[arm] = {
                "time_s": self.world.steps * self.world.physics_dt,
                **evidence,
                "mount_source": "measured articulation link6; explicit render-camera pose update",
                "pixel_counts": counts,
                "own_robot_pixel_fraction": robot_pixels / segmentation.size,
                "rgb_shape": list(rgb.shape),
                "rgb_std": float(rgb.std()),
                "scoring_visibility_source": False,
                "purpose": "real wrist recording; head visibility gate unchanged",
            }
        return self.last_rgb

    def read_task_state(self):
        state = self.world.get_state()
        # The legacy movable_container state appends floor thickness to xyz.
        # Expose the task's three spatial extents without treating that fourth
        # scalar as another dimension, retaining it separately for diagnostics.
        box_state = state["entities"]["toolbox"]
        if len(box_state.get("half_size", ())) == 4:
            box_state["floor_half_height_m"] = box_state["half_size"][3]
            box_state["half_size"] = box_state["half_size"][:3]
        if self.visibility is None:
            raise MissingCapability("no rendered visibility frame")
        contacts = {name: {} for name in ("left", "right")}
        for name in ("lid", "wrench", "pliers"):
            raw = contact_forces_by_arm(state["entities"][name]) or None
            if not isinstance(raw, dict) or set(raw) != {"left", "right"}:
                raise MissingCapability(f"four measured finger contacts missing for {name}")
            for arm in contacts:
                values = numbers([raw[arm]["left_finger_n"], raw[arm]["right_finger_n"]], (2,))
                if min(values) < 0:
                    raise MissingCapability("negative contact magnitude")
                contacts[arm][name] = values.tolist()
        box, lid = state["entities"]["toolbox"], state["entities"]["lid"]
        anchor0 = np.asarray(box["position"]) + np.asarray(box["rotation"]) @ np.asarray(
            self.joint.GetLocalPos0Attr().Get()
        )
        anchor1 = np.asarray(lid["position"]) + np.asarray(lid["rotation"]) @ np.asarray(
            self.joint.GetLocalPos1Attr().Get()
        )
        anchor_error = float(np.linalg.norm(anchor0 - anchor1))
        body_paths = [
            str(self.joint.GetBody0Rel().GetTargets()[0]),
            str(self.joint.GetBody1Rel().GetTargets()[0]),
        ]
        unbreakable = (
            self.joint.GetBreakForceAttr().Get() > 1e30
            and self.joint.GetBreakTorqueAttr().Get() > 1e30
        )
        connected = (
            self.joint.GetJointEnabledAttr().Get() is not False
            and unbreakable
            and body_paths == [self.paths["toolbox"], self.paths["lid"]]
            and anchor_error < 0.005
        )
        state["toolbox_measurements"] = {
            "schema": MEASUREMENT_SCHEMA,
            "finger_contacts_n": contacts,
            "joint_connected": bool(connected),
            "joint_anchor_error_m": anchor_error,
            "joint_evidence": "enabled unbreakable body-to-body constraint and measured anchors",
            "visibility_checked": True,
            "visibility_source": "rendered_instance_segmentation",
            "visibility_time_s": self.visibility["time_s"],
            "visible_tools": list(self.visibility["visible_tools"]),
            "visible_pixel_counts": dict(self.visibility["pixel_counts"]),
        }
        if "delivery_pad" in state["entities"]:
            offset = getattr(self, "grasp_offset", None)
            if not isinstance(offset, Pose):
                raise MissingCapability("delivery requires calibrated measured grasp frame")
            robot = state["robots"]["left"]
            grasp = Pose(tuple(robot["hand_position"]), tuple(robot["hand_quaternion"])).compose(
                offset
            )
            state["toolbox_measurements"]["delivery"] = {
                "schema": "b_toolbox.delivery.v1",
                "arm_id": "left",
                "grasp_position_world_m": list(grasp.position_m),
                "gripper_width_m": float(robot["finger_gap"]),
            }
        if getattr(self, "drop_bindings", None) is not None:
            surfaces = deepcopy(self.drop_bindings["surfaces"])
            box = state["entities"]["toolbox"]
            surfaces.append(
                {
                    "name": "toolbox",
                    "paths": [self.paths["toolbox"]],
                    "position": box["position"],
                    "rotation": box["rotation"],
                    "half_size": box["half_size"],
                    "top_local_z_m": float(self.task.config.floor_height_m),
                    "velocity": box["velocity"],
                }
            )
            forces = state["entities"]["wrench"].get("support_contact_n", {})
            for surface in surfaces:
                value = forces.get(surface["name"])
                if (
                    (
                        not isinstance(value, (int, float, np.integer, np.floating))
                        or isinstance(value, (bool, np.bool_))
                    )
                    or not np.isfinite(value)
                    or value < 0
                ):
                    raise MissingCapability(
                        "missing measured non-delivery support channel: " + surface["name"]
                    )
                surface["force_n"] = float(value)
            state["toolbox_measurements"]["drop_supports"] = {
                "schema": "b_toolbox.drop_supports.v1",
                "time_s": state["sim_time_s"],
                "source": "named_physx_contact_matrix",
                "surfaces": surfaces,
            }
        return state


def select_tool_display(stage, target, *, namespace="/World"):
    """Show the requested tool on the workcell monitor when the scene has one."""
    display = stage.GetPrimAtPath(f"{namespace}/ToolTargetDisplay/Asset")
    if not display.IsValid():
        display = stage.GetPrimAtPath("/World/ToolTargetDisplay/Asset")
    if display:
        pages = display.GetVariantSet("targetTool")
        if target not in pages.GetVariantNames() or not pages.SetVariantSelection(target):
            raise ValueError(f"no monitor image for requested tool {target!r}")
