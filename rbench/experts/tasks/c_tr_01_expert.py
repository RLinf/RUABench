"""Sequential parcel inspection; the requested identity is learned only after exposure.

This is a geometry-gated symbolic reading oracle, not OCR. It does not alter
scene initialization or scoring, and never consults the scorer's target entity.
"""

import json
from functools import lru_cache
from itertools import product
from math import cos, pi, sin
from pathlib import Path

import numpy as np

from rbench.experts.base import ExpertStepUnavailable
from rbench.experts.geometry import multiply
from rbench.motion.types import Pose


def segment_hits_box(eye, point, low, high):
    """Conservative open sight-line test, excluding the labelled endpoint."""
    near, far = 0.0, 1.0 - 1e-5
    for origin, end, lo, hi in zip(eye, point, low, high):
        direction = end - origin
        if abs(direction) < 1e-10:
            if not lo <= origin <= hi:
                return False
            continue
        a, b = sorted(((lo - origin) / direction, (hi - origin) / direction))
        near, far = max(near, a), min(far, b)
        if near > far:
            return False
    return far > 1e-5 and near < 1.0 - 1e-5


def segment_hits_triangles(eye, point, triangles):
    """Two-sided ray/triangle test over a finite camera-to-label segment."""
    vertices = np.asarray(triangles)
    if not len(vertices):
        return False
    direction = np.asarray(point) - eye
    edge1, edge2 = vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]
    cross = np.cross(direction, edge2)
    determinant = np.einsum("ij,ij->i", edge1, cross)
    valid = abs(determinant) > 1e-10
    inverse = np.divide(1.0, determinant, out=np.zeros_like(determinant), where=valid)
    offset = np.asarray(eye) - vertices[:, 0]
    u = inverse * np.einsum("ij,ij->i", offset, cross)
    q = np.cross(offset, edge1)
    v = inverse * (q @ direction)
    distance = inverse * np.einsum("ij,ij->i", edge2, q)
    return bool(
        np.any(
            valid & (u >= 0) & (v >= 0) & (u + v <= 1) & (distance > 1e-5) & (distance < 1 - 1e-5)
        )
    )


def load_label_metadata(usd_path):
    """Read label identity before SDK startup without importing USD."""
    path = Path(usd_path)
    metadata = json.loads(path.with_name("metadata.json").read_text())
    number, face = metadata["number"], metadata["label_face"]
    if type(number) is not int or face not in {"front", "back"}:
        raise ValueError("number label metadata requires an integer number and front/back face")
    return {"number": number, "normal": [0, 0, 1 if face == "front" else -1]}


@lru_cache(maxsize=128)
def load_label_annotation(usd_path):
    """Read asset-owned labels without initializing USD before the Isaac application."""
    import builtins
    from importlib.util import find_spec

    sdk = find_spec("isaacsim")
    if sdk is not None and not getattr(builtins, "ISAACSIM_APP_LAUNCHED", False):
        import os
        import subprocess
        import sys
        import sysconfig

        sdk_root = Path(sdk.origin).parent
        libraries = [
            path
            for path in (sdk_root / "extscache").glob("omni.usd.libs-*")
            if (path / "pxr" / "Usd").is_dir()
        ]
        if len(libraries) != 1:
            raise RuntimeError("Expected one SDK USD library for annotation inspection")
        usd = libraries[0]
        environment = os.environ.copy()
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(usd), *sys.path, environment.get("PYTHONPATH", "")]
        )
        loader = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        environment[loader] = os.pathsep.join(
            [
                str(usd / "bin"),
                str(usd / "bin" / "deps"),
                sysconfig.get_config_var("LIBDIR") or sys.base_prefix,
                environment.get(loader, ""),
            ]
        )
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import json,sys; from rbench.experts.tasks.c_tr_01_expert import "
                "_read_label_annotation; print(json.dumps(_read_label_annotation(sys.argv[1])))",
                str(usd_path),
            ],
            env=environment,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if result.returncode:
            raise RuntimeError("USD annotation inspection failed: " + result.stderr)
        return json.loads(result.stdout)
    return _read_label_annotation(usd_path)


def _read_label_annotation(usd_path):
    """Read actual label geometry after the SDK has registered USD schemas."""
    from pxr import Usd, UsdGeom

    path = Path(usd_path)
    annotation = load_label_metadata(usd_path)
    stage = Usd.Stage.Open(str(path))
    root = stage.GetDefaultPrim()
    mesh = UsdGeom.Mesh(stage.GetPrimAtPath(root.GetPath().AppendChild("NumberLabel")))
    if not mesh:
        raise ValueError("numbered asset requires a NumberLabel mesh")
    transform = UsdGeom.XformCache().ComputeRelativeTransform(mesh.GetPrim(), root)[0]
    points = np.asarray([transform.Transform(p) for p in mesh.GetPointsAttr().Get()])
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError("number label requires finite mesh points")
    # The asset contract defines front/back in model-local +Z/-Z.
    return {
        **annotation,
        "points_m": points.tolist(),
    }


def label_surface(spec, item):
    annotation = spec.parameters["number_label"]
    if "points_m" not in annotation:
        annotation = load_label_annotation(spec.parameters["usd_path"])
    points = np.asarray(annotation["points_m"])
    points = np.vstack((points.mean(axis=0), points))
    rotation = np.asarray(item["rotation"])
    return (points @ rotation.T + np.asarray(item["position"]), rotation @ annotation["normal"])


def camera_resolution(stage, camera_path):
    """Use the active render product authored from CameraCfg width/height."""
    from pxr import UsdRender

    sizes = set()
    for prim in stage.Traverse():
        if prim.IsA(UsdRender.Product):
            product = UsdRender.Product(prim)
            if camera_path in product.GetCameraRel().GetTargets():
                size = tuple(product.GetResolutionAttr().Get() or ())
                if len(size) == 2 and all(v > 0 for v in size):
                    sizes.add(size)
    if len(sizes) != 1:
        raise RuntimeError("parcel inspection requires one unambiguous main-camera resolution")
    return np.asarray(next(iter(sizes)))


class LabelObserver:
    """Read the original main camera and conservative actual occluder bounds."""

    def bind(self, context):
        from pxr import Usd, UsdGeom

        self.stage = context.get("conveyor").sim.stage
        camera_path = getattr(context, "main_camera_path", None)
        prim = self.stage.GetPrimAtPath(camera_path or "/World/AgentView")
        if not prim and camera_path is None:
            prim = self.stage.GetPrimAtPath("/World/Camera")
        if not prim or not prim.IsA(UsdGeom.Camera):
            raise RuntimeError("parcel inspection requires the actual main camera")
        self.resolution = (
            np.asarray(context.main_camera_resolution)
            if camera_path is not None
            else camera_resolution(self.stage, prim.GetPath())
        )
        camera = UsdGeom.Camera(prim)
        transform = camera.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        self.eye = np.asarray(transform.ExtractTranslation())
        self.world_to_camera = transform.GetInverse()
        focal = camera.GetFocalLengthAttr().Get()
        self.aperture = np.array(
            [camera.GetHorizontalApertureAttr().Get(), camera.GetVerticalApertureAttr().Get()]
        ) / (2 * focal)
        # Read current PhysX link poses: Fabric need not author moving poses to USD.
        import omni.physics.tensors as tensors

        self.physics = tensors.create_simulation_view("numpy")
        self.physics.set_subspace_roots("/")
        robot = next(spec for spec in context.entity_specs.values() if spec.role == "robot")
        robot_path = getattr(context, "entity_prim_paths", {}).get(robot.entity_id)
        self.robot = self.physics.create_articulation_view(
            robot_path or robot.prim_path or "/World/Robot"
        )
        paths = self.robot.link_paths[0]
        self.link_names = [Path(path).name for path in paths]
        if "panda_hand" not in self.link_names:
            raise RuntimeError("cannot verify parcel label occlusion without robot hand geometry")
        bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])

        def corners(path):
            bound = bounds.ComputeUntransformedBound(self.stage.GetPrimAtPath(path))
            extent = bound.ComputeAlignedRange()
            if extent.IsEmpty():
                raise RuntimeError(f"missing visibility bounds: {path}")
            return np.asarray(list(product(*zip(extent.GetMin(), extent.GetMax()))))

        self.link_corners = [corners(path) for path in paths]
        self.link_triangles = {}
        for path in paths:
            root = self.stage.GetPrimAtPath(path)
            world_to_link = (
                UsdGeom.Xformable(root)
                .ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                .GetInverse()
            )
            triangles = []
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                mesh = UsdGeom.Mesh(prim)
                if mesh.ComputeVisibility() == "invisible" or mesh.ComputePurpose() not in {
                    "default",
                    "render",
                }:
                    continue
                to_link = mesh.ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * world_to_link
                points = np.asarray([to_link.Transform(p) for p in mesh.GetPointsAttr().Get()])
                indices = mesh.GetFaceVertexIndicesAttr().Get()
                offset = 0
                for count in mesh.GetFaceVertexCountsAttr().Get():
                    face = indices[offset : offset + count]
                    triangles.extend(
                        points[[face[0], face[i], face[i + 1]]] for i in range(1, count - 1)
                    )
                    offset += count
            if not triangles:
                raise RuntimeError(f"missing robot visual mesh for visibility: {path}")
            self.link_triangles[f"robot:{Path(path).name}"] = np.asarray(triangles)

        self.entity_corners = {
            name: corners(context.get(name).prim_path)
            for name, spec in context.entity_specs.items()
            if spec.role != "robot"
        }

    def occluders(self, state):
        boxes = []
        self.oriented_robot_boxes = {}
        self.physics.update_articulations_kinematic()
        poses = self.robot.get_link_transforms()[0]
        for name, pose, corners in zip(self.link_names, poses, self.link_corners):
            # Tensor API returns xyzw; Pose accepts wxyz.
            transform = Pose(tuple(map(float, pose[:3])), tuple(map(float, pose[[6, 3, 4, 5]])))
            points = np.asarray([transform.apply(point) for point in corners])
            key = f"robot:{name}"
            boxes.append((key, points.min(axis=0), points.max(axis=0)))
            self.oriented_robot_boxes[key] = (
                transform.inverse(),
                corners.min(axis=0),
                corners.max(axis=0),
            )
            if (
                name == "panda_hand"
                and np.linalg.norm(
                    np.asarray(transform.position_m) - state["robot"]["hand_position"]
                )
                > 0.005
            ):
                raise RuntimeError("visibility sensor robot pose disagrees with measured hand")
        for name, item in state["entities"].items():
            half = item.get("extents", item.get("half_size"))
            center = np.asarray(item["position"])
            if half is not None and np.shape(half) == (3,):
                half = np.asarray(half)
                boxes.append((name, center - half, center + half))
            else:
                # Containers expose a 2-D opening, not their full body bounds.
                # Transform the actual local mesh bounds by the measured entity pose.
                corners = self.entity_corners[name]
                rotation = np.asarray(item.get("rotation", np.eye(3)))
                points = corners @ rotation.T + center
                boxes.append((name, points.min(axis=0), points.max(axis=0)))
        return boxes

    def project(self, points):
        from pxr import Gf

        view = np.asarray(
            [self.world_to_camera.Transform(Gf.Vec3d(*map(float, p))) for p in points]
        )
        if np.any(view[:, 2] >= -0.05):
            return None
        return view[:, :2] / -view[:, 2:3] / self.aperture

    def visible(self, spec, state, boxes):
        item = state["entities"][spec.entity_id]
        points, normal = label_surface(spec, item)
        direction = self.eye - points[0]
        # Require an upward exposed face, not a glimpse through its underside.
        if normal[2] < 0.7 or np.dot(normal, direction) / np.linalg.norm(direction) < 0.25:
            return False
        projected = self.project(points)
        if projected is None or np.any(np.abs(projected) >= 0.94):
            return False
        # Visible label footprint in pixels at the actual configured resolution.
        if np.any(np.ptp(projected, axis=0) * (self.resolution / 2) < [10, 6]):
            return False
        blocked, loose_blocked = [], []
        oriented = getattr(self, "oriented_robot_boxes", {})
        for name, low, high in boxes:
            if name == spec.entity_id:
                continue
            if any(segment_hits_box(self.eye, p, low, high) for p in points):
                loose_blocked.append(name)
            if name in oriented:
                inverse, lo, hi = oriented[name]
                eye = inverse.apply(self.eye)
                triangles = self.link_triangles[name]
                occluded = any(
                    segment_hits_box(eye, inverse.apply(p), lo, hi)
                    and segment_hits_triangles(eye, inverse.apply(p), triangles)
                    for p in points
                )
            else:
                occluded = any(segment_hits_box(self.eye, p, low, high) for p in points)
            if occluded:
                blocked.append(name)
        if not hasattr(self, "checks"):
            self.checks = {}
        self.checks[spec.entity_id] = dict(
            sim_time_s=state.get("sim_time_s"),
            occluded_by=blocked,
            loose_world_bounds_occluded_by=loose_blocked,
        )
        return not blocked

    @staticmethod
    def read_exposed_number(spec):
        # Called only after the sustained geometric exposure gate succeeds.
        return spec.parameters["number_label"]["number"]


class ParcelSearch:
    def __init__(self, task, observer=None):
        self.task = task
        self.observer = observer or LabelObserver()
        self.active = None
        self.known = {}
        self.since = {}
        self.revealed_at = {}
        self.decisions = []
        self.next_sample = 0.0
        self.bound = False
        self.return_position = None

    def bind(self, context):
        self.observer.bind(context)
        self.bound = True

    def observe(self, state):
        now = state["sim_time_s"]
        if not self.bound or now < self.next_sample:
            return
        self.next_sample = now + 0.05
        boxes = self.observer.occluders(state)
        for spec in self.task.parcels:
            name = spec.entity_id
            if name in self.known:
                continue
            if not self.observer.visible(spec, state, boxes):
                self.since.pop(name, None)
                continue
            since = self.since.setdefault(name, now)
            if now - since >= 0.20:
                self.known[name] = self.observer.read_exposed_number(spec)
                self.revealed_at[name] = now
                self.decisions.append(
                    dict(
                        event="number_exposed",
                        object_id=name,
                        number=self.known[name],
                        sim_time_s=now,
                    )
                )

    @property
    def requested(self):
        return self.task.sampled["requested_number"]

    def candidates(self, state, completed):
        if self.active in completed and self.known.get(self.active) == self.requested:
            return [], True
        # Ordering depends on public pose only; hidden identity never breaks ties.
        ordered = sorted(
            self.task.parcels,
            key=lambda p: (-state["entities"][p.entity_id]["position"][1], p.entity_id),
        )
        visible_match = [p for p in ordered if self.known.get(p.entity_id) == self.requested]
        for spec in visible_match or ordered:
            name = spec.entity_id
            if name in completed or (name in self.known and self.known[name] != self.requested):
                continue
            item = state["entities"][name]
            x, y, z = item["position"]
            # Wait for a candidate in the original camera and arm workspace.
            if not (0.0 <= x <= 0.22 and -0.34 <= y <= 0.43 and z > 0.8):
                continue
            if name != self.active:
                self.active = name
                self.return_position = None
                self.task._capture_time = None
                self.task._capture_history = []
                self.task._expert_capture_retries = 0
                self.decisions.append(
                    dict(event="inspect_candidate", object_id=name, sim_time_s=state["sim_time_s"])
                )
            return [dict(key=name, object_id=name)], False
        return [], False

    def faces(self, state, completed):
        if self.active in self.known or self.observed_target_elsewhere():
            return [], True
        if len(completed) == 4:
            return [], True
        # Same fixed scan for all hidden labels; never choose a turn from face metadata.
        pitch = (cos(pi / 12), 0, sin(pi / 12), 0)
        return [
            dict(
                key=str(i),
                object_id=self.active,
                orientation_wxyz=list(multiply(pitch, (cos(i * pi / 4), sin(i * pi / 4), 0, 0))),
            )
            for i in range(4)
        ], False

    def observed_target_elsewhere(self):
        return any(
            name != self.active and number == self.requested for name, number in self.known.items()
        )

    def delivery(self, state):
        if self.active not in self.known:
            # If the actual requested label appears elsewhere during this inspection,
            # stop searching this object and return it safely before collecting the target.
            if self.observed_target_elsewhere():
                return "conveyor"
            raise ExpertStepUnavailable("cannot dispatch a parcel before its number is exposed")
        if self.known[self.active] == self.requested:
            return "receiver"
        return "conveyor"

    def belt(self, state):
        belt = state["entities"].get("conveyor")
        if belt is None:
            spec = self.task.entities["conveyor"]
            belt = dict(position=spec.position, half_size=spec.parameters["half_size"])
        return {**belt, "floor_z": belt["position"][2] + belt["half_size"][2]}

    def destination(self, state):
        target = self.delivery(state)
        if target == "receiver":
            return state["entities"][target]
        belt = self.belt(state)
        item = state["entities"][self.active]
        if self.return_position is None:
            candidates = []
            for y in (0.35, 0.18, 0.0, -0.18, -0.32):
                gap = min(
                    (
                        abs(other["position"][1] + 3 * other.get("velocity", (0, 0, 0))[1] - y)
                        - other.get("extents", other.get("half_size", (0.1, 0.1, 0.1)))[1]
                        - item.get("extents", item["half_size"])[1]
                        for name, other in state["entities"].items()
                        if name != self.active
                        and (name.startswith("parcel_") or name.startswith("background_clutter"))
                        and abs(other["position"][0] - 0.1) < 0.20
                    ),
                    default=1.0,
                )
                candidates.append((gap, y))
            gap, y = max(candidates)
            if gap < 0.08:
                raise ExpertStepUnavailable("no clear conveyor gap for the inspected non-target")
            self.return_position = (0.1, y, belt["position"][2])
        return {
            **belt,
            "position": self.return_position,
            "floor_z": belt["position"][2] + belt["half_size"][2],
        }

    def audit(self):
        return dict(
            candidate=self.active,
            observed_numbers=dict(self.known),
            revealed_at=dict(self.revealed_at),
            decisions=list(self.decisions),
            visibility_checks=getattr(self.observer, "checks", {}),
        )
