import json
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from math import acos, atan2, cos, hypot, isfinite, pi, sin, sqrt
from typing import ClassVar

import numpy as np
from omegaconf import OmegaConf

from rbench.env.scene.assets import asset_root
from rbench.env.scene.objects import _rotation_matrix
from rbench.env.scene.scene_types import EntitySpec, VisualCommand, configured_entities
from rbench.experts.geometry import multiply
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.base import _copy_state_fields
from rbench.task.language import instruction_template
from rbench.task.registry import public_task_id as public_task_id
from rbench.task.shared.assembly import AssemblyTask as AssemblyTask
from rbench.task.shared.assembly import touching as touching
from rbench.task.shared.assembly import touching_paths
from rbench.task.shared.progress_score import weighted_score

__all__ = [
    "DOCUMENTS",
    "EDGE_M",
    "PAPER_HALF_M",
    "PICKUP_REGION_M",
    "PaperState",
    "STAMP_CODES",
    "TARGET_EXTENT_M",
    "TARGET_SIZE_M",
    "Task",
    "_clip_ink",
    "evaluate_stamp",
    "evidence",
    "ink_command",
    "ink_coverage",
    "ink_pattern",
    "print_frame",
    "relative",
    "rotate",
    "sample_document",
    "stamp_bundle",
    "stamp_metadata",
    "wrap",
]

# One source-derived print frame for contact evidence and the deposited ink quad.


def print_frame(info):
    """Minimum-area rectangle enclosing the source print outline; metres in stamp space."""
    return _print_frame(tuple(tuple(p) for p in info["footprint_xy_m"]), info["face_center_m"][2])


@lru_cache(maxsize=8)
def _print_frame(points, z):
    candidates = []
    for a, b in zip(points, points[1:] + points[:1]):
        if a == b:
            continue
        yaw = (atan2(b[1] - a[1], b[0] - a[0]) + pi / 4) % (pi / 2) - pi / 4
        c, s = cos(yaw), sin(yaw)
        local = [(c * x + s * y, -s * x + c * y) for x, y in points]
        lo = [min(p[i] for p in local) for i in (0, 1)]
        hi = [max(p[i] for p in local) for i in (0, 1)]
        size = [hi[i] - lo[i] for i in (0, 1)]
        candidates.append((size[0] * size[1], abs(yaw), yaw, lo, hi, size))
    if not candidates:
        raise ValueError("print outline must enclose an area")
    _, _, yaw, lo, hi, size = min(candidates)
    if min(size) <= 0:
        raise ValueError("print outline must enclose an area")
    c, s = cos(yaw), sin(yaw)

    def stamp_point(x, y):
        return [c * x - s * y, s * x + c * y, z]

    return dict(
        yaw_rad=yaw,
        size_xy_m=size,
        center_m=stamp_point((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2),
        corners_m=[
            stamp_point(x, y)
            for x, y in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))
        ],
    )


def ink_command(ink, paper_id="carrier0", part_id="moving/ink_mark"):
    """Freeze the actual print on its sheet, including clipped UVs and a second mark slot."""
    clipped = _clip_ink(ink["footprint_paper_xy_m"])
    if not clipped:
        return VisualCommand(paper_id, part_id, opacity=0.0)
    cx, cy = ink["center_xy_m"]
    yaw = ink["yaw_rad"]
    c, s = cos(yaw), sin(yaw)
    points = tuple(
        (c * (p[0] - cx) + s * (p[1] - cy), -s * (p[0] - cx) + c * (p[1] - cy), 0.0)
        for p in clipped
    )
    return VisualCommand(
        paper_id,
        part_id,
        translation=(cx, cy, 0.00518),
        orientation_wxyz=(cos(yaw / 2), 0, 0, sin(yaw / 2)),
        mesh_points=points,
        mesh_uvs=tuple(p[2:] for p in clipped),
    )


@lru_cache(maxsize=4)
def ink_pattern(bundle):
    """Normalized UV samples and opacity-area weights from the authored ink texture."""
    import json
    from pathlib import Path

    import numpy as np
    from PIL import Image

    bundle = Path(bundle)
    spec = json.loads((bundle / "metadata.json").read_text())["ink_pattern"]
    image = np.asarray(Image.open(bundle / spec["texture"]).convert("RGB"))
    alpha = np.clip(
        spec["opacity_green_bias"]
        + spec["opacity_green_scale"] * image[:, :, 1].astype(float) / 255,
        0,
        1,
    )
    alpha[alpha < spec["opacity_threshold"]] = 0
    rows, cols = np.nonzero(alpha)
    if not len(rows):
        raise ValueError("Ink pattern has no visible area")
    h, w = alpha.shape
    uv = np.column_stack(((cols + 0.5) / w, 1 - (rows + 0.5) / h))
    return uv, alpha[rows, cols] / (w * h)


def ink_coverage(corners, target, pattern):
    """Opacity-weighted visible ink area, before clipping, in the paper coordinate frame."""
    import numpy as np

    uv, weights = pattern
    q = np.asarray(corners, dtype=float)
    axes = np.array([q[1] - q[0], q[3] - q[0]])
    points = q[0] + np.asarray(uv) @ axes
    c, s = cos(target["yaw_rad"]), sin(target["yaw_rad"])
    local = (points - target["xy_m"]) @ np.array([[c, -s], [s, c]])
    inside = np.all(np.abs(local) <= np.asarray(target["size_xy_m"]) / 2 + 1e-12, axis=1)
    on_paper = np.all(np.abs(points) <= np.array([0.105, 0.074]) + 1e-12, axis=1)
    total = float(weights.sum())
    determinant = abs(float(np.linalg.det(axes)))
    return dict(
        outside_fraction=max(0.0, min(1.0, 1 - float(weights[inside].sum()) / total)),
        outside_paper_fraction=max(0.0, min(1.0, 1 - float(weights[on_paper].sum()) / total)),
        visible_ink_area_m2=determinant * total,
    )


def _clip_ink(corners):
    """Clip a print quad to the sheet, carrying UVs; pad its <=8 vertices for a fixed fan."""
    polygon = [(*p, *uv) for p, uv in zip(corners, ((0, 0), (1, 0), (1, 1), (0, 1)))]
    for axis, edge, sign in ((0, -0.105, -1), (0, 0.105, 1), (1, -0.074, -1), (1, 0.074, 1)):
        result = []
        for a, b in zip(polygon, polygon[1:] + polygon[:1]):
            ina, inb = sign * (a[axis] - edge) <= 0, sign * (b[axis] - edge) <= 0
            if ina:
                result.append(a)
            if ina != inb:
                t = (edge - a[axis]) / (b[axis] - a[axis])
                result.append(tuple(a[i] + t * (b[i] - a[i]) for i in range(4)))
        polygon = []
        for point in result:
            if not polygon or max(abs(point[i] - polygon[-1][i]) for i in (0, 1)) > 1e-12:
                polygon.append(point)
        if len(polygon) > 1 and max(abs(polygon[0][i] - polygon[-1][i]) for i in (0, 1)) <= 1e-12:
            polygon.pop()
        if len(polygon) < 3:
            return ()
    return tuple(polygon + [polygon[-1]] * (8 - len(polygon)))


def rotate(r, p):
    return [sum(r[i][j] * p[j] for j in range(3)) for i in range(3)]


def relative(r, p):
    return [sum(r[j][i] * p[j] for j in range(3)) for i in range(3)]


def wrap(a):
    return (a + pi) % (2 * pi) - pi


def _stamp_world_geometry(item, info):
    frame = print_frame(info)
    rotation, position = item["rotation"], item["position"]
    center_offset = rotate(rotation, frame["center_m"])
    center = [position[i] + center_offset[i] for i in range(3)]
    corners = []
    for point in frame["corners_m"]:
        offset = rotate(rotation, point)
        corners.append([position[i] + offset[i] for i in range(3)])
    yaw = frame["yaw_rad"]
    xaxis = rotate(rotation, [cos(yaw), sin(yaw), 0])
    velocity = item.get("link_velocity", item["velocity"])
    omega = item.get("angular_velocity", [0, 0, 0])
    face_velocity = [
        velocity[0] + omega[1] * center_offset[2] - omega[2] * center_offset[1],
        velocity[1] + omega[2] * center_offset[0] - omega[0] * center_offset[2],
        velocity[2] + omega[0] * center_offset[1] - omega[1] * center_offset[0],
    ]
    return frame, center, corners, xaxis, face_velocity


def evidence(state, info, target, paper_id="carrier0", *, stamp_geometry=None):
    item, paper = (state["entities"][k] for k in ("part0", paper_id))
    paths = state["assembly"]["paths"]
    if stamp_geometry is None:
        stamp_geometry = _stamp_world_geometry(item, info)
    frame, center_world, corners, xaxis_world, face_velocity = stamp_geometry
    center = relative(paper["rotation"], [center_world[i] - paper["position"][i] for i in range(3)])
    projected = []
    paper_points = []
    c, s = cos(target["yaw_rad"]), sin(target["yaw_rad"])
    for point in corners:
        q = relative(paper["rotation"], [point[i] - paper["position"][i] for i in range(3)])
        paper_points.append(q[:2])
        dx, dy = q[0] - target["xy_m"][0], q[1] - target["xy_m"][1]
        projected.append([c * dx + s * dy, -s * dx + c * dy])
    margins = [target["size_xy_m"][i] / 2 - abs(p[i]) for p in projected for i in (0, 1)]
    on_paper = all(abs(p[0]) <= 0.105 and abs(p[1]) <= 0.074 for p in paper_points)
    stamp_root = paths["part0"] + "/"
    contact_names = [
        path.removeprefix(stamp_root)
        for path in touching_paths(
            state,
            (stamp_root + name for name in info["print_colliders"]),
            paths[paper_id] + "/paper_surface",
        )
    ]
    normal = relative(paper["rotation"], [item["rotation"][i][2] for i in range(3)])
    tilt = acos(max(-1, min(1, normal[2])))
    xaxis = relative(paper["rotation"], xaxis_world)
    yaw = atan2(xaxis[1], xaxis[0])
    v = relative(paper["rotation"], [face_velocity[i] - paper["velocity"][i] for i in range(3)])
    force = item.get("support_contact_n", {}).get(paper_id, 0.0)
    data = dict(
        face_center_paper_m=center,
        footprint_paper_xy_m=paper_points,
        print_frame_local=frame,
        face_height_m=center[2] - 0.005,
        footprint_inside_paper=on_paper,
        footprint_inside_target=min(margins) >= 0,
        minimum_target_margin_m=min(margins),
        tilt_rad=tilt,
        yaw_rad=yaw,
        yaw_error_rad=abs(wrap(yaw - target["yaw_rad"])),
        relative_xy_speed_m_s=sqrt(v[0] ** 2 + v[1] ** 2),
        paper_contact_n=force,
        print_contact_colliders=contact_names,
        print_face_contact=bool(contact_names),
    )
    data["physical_press"] = bool(
        contact_names and force > 0.02 and -0.002 <= data["face_height_m"] <= 0.003
    )
    data["center_error_m"] = hypot(
        *(data["face_center_paper_m"][i] - target["xy_m"][i] for i in (0, 1))
    )
    return data


# W-U08: stamp the two blank sheets in a finite five-sheet stream.


STAMP_CODES = {"S02", "S04", "S05"}
DOCUMENTS = ("incoming", "process", "outgoing")
TARGET_SIZE_M = (0.056, 0.056)
PAPER_HALF_M = (0.105, 0.074)
EDGE_M = 0.005
TARGET_EXTENT_M = tuple(PAPER_HALF_M[i] - TARGET_SIZE_M[i] / 2 - EDGE_M for i in (0, 1))
PICKUP_REGION_M = (-0.30, -0.08, -0.30, 0.30)


def sample_document(rng, pickup_region=PICKUP_REGION_M, target_extent=TARGET_EXTENT_M):
    xy = [rng.uniform(-e, e) for e in target_extent]
    return dict(
        pickup=[rng.uniform(*pickup_region[:2]), rng.uniform(*pickup_region[2:]), 0.811],
        target=dict(
            xy_m=xy, yaw_rad=0.0, size_xy_m=list(TARGET_SIZE_M), containment="print_rectangle"
        ),
        document=dict(
            kind=rng.choice(DOCUMENTS),
            content_side="left" if xy[0] >= 0 else "right",
            target_extent_xy_m=list(target_extent),
            paper_edge_margin_m=EDGE_M,
        ),
    )


def stamp_bundle(code):
    return (
        asset_root()
        / "models/objects/embodiedgen_stamp/variants"
        / code.lower()
        / ("v4" if code == "S04" else "v2")
    )


@lru_cache(maxsize=5)
def stamp_metadata(code):
    return json.loads((stamp_bundle(code) / "metadata.json").read_text())


@dataclass
class PaperState:
    target: dict
    document: dict
    prestamped: bool
    imprint: bool = False
    pending_failure: dict | None = None
    maximum_imprint_slip_m: float = 0.0
    ink: dict | None = None
    ink_sent: bool = False
    mark_count: int = 0
    press_armed: bool = True
    stamp_evidence: dict = field(default_factory=dict)
    since: dict = field(default_factory=dict)
    completed: dict = field(default_factory=dict)
    current: dict = field(default_factory=dict)
    outcome: TaskResult | None = None


class Task(AssemblyTask):
    task_id = "W-U08"
    instruction = instruction_template("W-U08")
    subtask_weights = {"blank_paper_1": 45, "blank_paper_2": 45, "completion": 10}
    kind_choices: ClassVar[set[str]] = {"stamp"}
    document_pickup_limits = (-0.34, -0.10, -0.55, 0.55)
    config_fields = AssemblyTask.config_fields | {
        "stamp_variant",
        "press_dwell_s",
        "lift_clearance_m",
        "lift_dwell_s",
        "target_xy_extent_m",
        "pickup_region_xy_m",
        "max_ink_outside_fraction",
        "target_size_xy_m",
        "paper_asset",
        "paper_count",
        "prestamped_count",
        "paper_spacing_m",
        "first_paper_y_m",
        "expert_ready_y_m",
        "clutter_assets",
        "clutter_count",
    }

    @property
    def stamp_info(self):
        return stamp_metadata(self.config.stamp_variant)

    def paper_asset_bundle(self):
        return (asset_root().parent / self.config.paper_asset).parent

    def stamp_target(self, paper_id="carrier0"):
        return self.papers[paper_id].target

    def validate_config(self):
        super().validate_config()
        if self.config.stamp_variant not in STAMP_CODES:
            raise ValueError("Select a reviewed stamp")
        for key, lo, hi in [
            ("press_dwell_s", 0.2, 1),
            ("lift_clearance_m", 0.03, 0.1),
            ("lift_dwell_s", 0.1, 1),
            ("max_ink_outside_fraction", 0, 1),
        ]:
            value = self.config[key]
            if not isfinite(value) or not lo <= value <= hi:
                raise ValueError("invalid stamp gate " + key)
        region = self.config.pickup_region_xy_m
        limits = self.document_pickup_limits
        if len(region) != 4 or not (
            limits[0] <= region[0] < region[1] <= limits[1]
            and limits[2] <= region[2] < region[3] <= limits[3]
        ):
            raise ValueError("stamp pickup region exceeds clear desk")
        extent = self.config.target_xy_extent_m
        if len(extent) != 2 or any(
            not isfinite(x) or not 0 <= x <= (0.072, 0.041)[i] + 1e-12 for i, x in enumerate(extent)
        ):
            raise ValueError("invalid target range")
        if list(self.config.target_size_xy_m) != list(TARGET_SIZE_M):
            raise ValueError("W-U08 requires a 56mm square target")
        if self.config.paper_count != 5 or self.config.prestamped_count != 3:
            raise ValueError("W-U08 requires five sheets, three already stamped")
        if not 0.18 <= self.config.paper_spacing_m <= 0.25:
            raise ValueError("Paper spacing must prevent carrier overlap")

    def sample_episode(self, seed):
        self.begin_episode(seed)
        declared = configured_entities(self.task_id, self.config.entities)
        paper = next(e for e in declared if e.entity_id == "carrier0")
        papers = tuple(
            replace(
                paper,
                entity_id=f"carrier{i}",
                prim_path=f"/World/Assembly/carrier{i}",
                position=(
                    0.13,
                    self.config.first_paper_y_m - i * self.config.paper_spacing_m,
                    0.845,
                ),
            )
            for i in range(self.config.paper_count)
        )
        self._set_entities(
            (*[e for e in declared if e.entity_id != "carrier0"], *papers),
            [
                dict(
                    entity_id=e.entity_id,
                    floor_part="body_floor",
                    yaw_rad=0,
                    moving=True,
                    source=False,
                )
                for e in papers
            ],
            [(0, 0)],
            ["stamp"],
            seed,
        )
        self.ink_pattern = ink_pattern(str(self.paper_asset_bundle()))
        pickup = tuple(
            sample_document(
                self.rng, self.config.pickup_region_xy_m, self.config.target_xy_extent_m
            )["pickup"]
        )
        self.definitions = tuple(
            replace(e, position=pickup) if e.entity_id == "part0" else e for e in self.definitions
        )
        prestamped = set(
            self.rng.sample(range(self.config.paper_count), self.config.prestamped_count)
        )
        self.papers = {}
        for i in range(self.config.paper_count):
            sample = sample_document(
                self.rng, self.config.pickup_region_xy_m, self.config.target_xy_extent_m
            )
            self.papers[f"carrier{i}"] = PaperState(
                target=sample["target"],
                document=sample["document"],
                prestamped=i in prestamped,
                mark_count=int(i in prestamped),
            )
        self.preset_ink_sent = set()
        self.sampled.update(
            stamp_variant=self.config.stamp_variant,
            stamp_initial_position_m=list(pickup),
            paper_size_xy_m=[0.21, 0.148],
            paper_model="rigid paper mounted to moving carrier",
            papers=[
                dict(
                    entity_id=e.entity_id,
                    position_m=list(e.position),
                    prestamped=self.papers[e.entity_id].prestamped,
                    target=deepcopy(self.papers[e.entity_id].target),
                    document=deepcopy(self.papers[e.entity_id].document),
                )
                for e in self.definitions
                if e.entity_id in self.papers
            ],
        )
        self._sample_clutter(seed)
        bundle = self.paper_asset_bundle()
        self.definitions += (
            EntitySpec(
                "stamp_exit_line",
                "static",
                "template/compound",
                (0.15, float(self.config.departure_y_m), 0.842),
                dict(
                    usd_path=str(bundle / "parts/exit_line.usd"),
                    half_size=[0.14, 0.003, 0.0001],
                ),
                "/World/Assembly/stamp_exit_line",
            ),
        )

    def scene_spec(self):
        spec = super().scene_spec()
        expected = {
            "part0": stamp_bundle(self.config.stamp_variant),
            "carrier0": self.paper_asset_bundle(),
        }
        from pathlib import Path

        for entity in spec.entities:
            if (
                entity.entity_id in expected
                and (expected[entity.entity_id] / "asset.usd").resolve()
                != Path(entity.parameters.get("usd_path", "")).resolve()
            ):
                raise ValueError(f"{public_task_id('W-U08')} geometry and selected frames disagree")
        entities = []
        for entity in spec.entities:
            if entity.entity_id in self.papers:
                paper = self.papers[entity.entity_id]
                params = deepcopy(entity.parameters)
                params["initial_subtree_poses"] = [
                    dict(
                        paths=["moving/target_" + str(i) for i in range(7)],
                        translation_m=[*paper.target["xy_m"], 0],
                        yaw_rad=paper.target["yaw_rad"],
                    )
                ]
                for kind in DOCUMENTS:
                    params["initial_subtree_poses"].append(
                        dict(
                            paths=["moving/doc_" + kind],
                            translation_m=[
                                -0.065 if paper.document["content_side"] == "left" else 0.065,
                                0,
                                0 if kind == paper.document["kind"] else -1,
                            ],
                            yaw_rad=0.0,
                        )
                    )
                entity = replace(entity, parameters=params)
            elif entity.entity_id == "part0":
                entity = replace(
                    entity, parameters={**entity.parameters, "support_contacts": list(self.papers)}
                )
            entities.append(entity)
        return replace(spec, entities=tuple(entities))

    def reset(self, context, rng):
        super().reset(context, rng)
        for entity in self.definitions:
            if entity.entity_id.startswith("clutter"):
                context.set_initial_pose(
                    entity.entity_id, entity.position, entity.parameters["initial_orientation_wxyz"]
                )
        self.papers = {
            name: PaperState(
                target=paper.target,
                document=paper.document,
                prestamped=paper.prestamped,
                mark_count=int(paper.prestamped),
            )
            for name, paper in self.papers.items()
        }
        self.preset_ink_sent = set()
        for name, paper in self.papers.items():
            if paper.prestamped:
                context.get(name).apply_visual(ink_command(self.preset_ink(name), name))
                self.preset_ink_sent.add(name)

    def expert_condition(self, name, state, context, condition):
        paper_id = condition.get("target_id", "carrier0")
        paper = self.papers[paper_id]
        if name == "paper_imprinted":
            return paper.imprint
        if name == "stamp_complete":
            return bool(paper.outcome and paper.outcome.status == TaskStatus.SUCCESS)
        if name == "stamp_aligned":
            region = paper.target
            d = evidence(state, self.stamp_info, region, paper_id)
            error = sqrt(
                sum((d["face_center_paper_m"][i] - region["xy_m"][i]) ** 2 for i in (0, 1))
            )
            return bool(
                state["entities"]["part0"].get("grasped")
                and error <= 0.0035
                and 0.004 <= d["face_height_m"] <= 0.014
                and d["tilt_rad"] <= pi / 60
                and d["yaw_error_rad"] <= pi / 60
                and d["footprint_inside_target"]
            )
        return super().expert_condition(name, state, context, condition)

    def _sample_clutter(self, seed):
        rng = self.rng
        self.clutter = []
        pool = list(self.config.get("clutter_assets", ()))
        if not pool:
            return
        categories = sorted({item.category for item in pool})
        selected_categories = rng.sample(categories, rng.randint(3, 4))
        candidates = [item for item in pool if item.category in selected_categories]
        chosen = [
            rng.choice([item for item in candidates if item.category == category])
            for category in selected_categories
        ]
        remaining = [item for item in candidates if item not in chosen]
        chosen += rng.sample(
            remaining, min(len(remaining), rng.randint(*self.config.clutter_count) - len(chosen))
        )
        occupied = []
        stamp = next(e for e in self.definitions if e.entity_id == "part0")
        grasp_clearance = np.array([0.035, 0.055])
        occupied.append((np.array(stamp.position[:2]), grasp_clearance))
        near_count = rng.randint(1, 2)
        self.sampled["stamp_pickup_region_xy_m"] = list(self.config.pickup_region_xy_m)
        self.sampled["stamp_grasp_clearance_xy_m"] = grasp_clearance.tolist()
        entities = []
        for i, item in enumerate(chosen):
            path = asset_root().parent / item.asset
            geometry = json.loads(path.with_name("metadata.json").read_text())["geometry"]
            orientations = [
                multiply((cos(yaw / 2), 0, 0, sin(yaw / 2)), geometry["broad_face_down_wxyz"])
                for yaw in (0, pi / 2)
            ]
            orientation = min(
                orientations,
                key=lambda q: (
                    np.abs(
                        np.asarray(geometry["obb_half_axes_local_m"])
                        @ np.array(_rotation_matrix(q)).T
                    ).sum(0)
                )[0],
            )
            yaw = rng.uniform(-pi / 24, pi / 24)
            orientation = multiply((cos(yaw / 2), 0, 0, sin(yaw / 2)), orientation)
            rotation = np.array(_rotation_matrix(orientation))
            extent = np.abs(np.asarray(geometry["obb_half_axes_local_m"]) @ rotation.T).sum(0)
            offset = rotation @ np.array(geometry["grasp_center_local_m"])
            for _ in range(2000):
                y_bounds = (-0.82 + extent[1], 0.82 - extent[1])
                if i < near_count:
                    y_bounds = (
                        max(y_bounds[0], stamp.position[1] - 0.22),
                        min(y_bounds[1], stamp.position[1] + 0.22),
                    )
                xy = np.array(
                    [rng.uniform(-0.39 + extent[0], -0.105 - extent[0]), rng.uniform(*y_bounds)]
                )
                if i < near_count and np.linalg.norm(xy - stamp.position[:2]) > 0.23:
                    continue
                if all(
                    np.any(np.abs(xy - center) > extent[:2] + half + 0.012)
                    for center, half in occupied
                ):
                    break
            else:
                raise ValueError("No clear tabletop position for stamp-task clutter")
            position = np.array([*xy, 0.802 + extent[2]]) - offset
            data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
            params = data["parameters"]
            params.update(
                usd_path=str((path.parent / params["usd_path"]).resolve()),
                initial_orientation_wxyz=orientation,
                robot_contact=True,
                collider_contacts=True,
            )
            name = f"clutter{i}"
            entities.append(
                EntitySpec(
                    name,
                    "movable",
                    data["asset_id"],
                    tuple(map(float, position)),
                    params,
                    "/World/Assembly/" + name,
                )
            )
            self.clutter.append(
                dict(
                    entity_id=name,
                    kind=item.kind,
                    category=item.category,
                    asset=item.asset,
                    center_xy_m=xy.tolist(),
                    half_extent_m=extent.tolist(),
                    position_m=position.tolist(),
                    orientation_wxyz=list(orientation),
                )
            )
            occupied.append((xy, extent[:2]))
        self.definitions += tuple(entities)
        self.sampled["clutter"] = deepcopy(self.clutter)

    def expert_targets(self, selector, state, completed, context):
        if selector == "blank_papers":
            blanks = [
                name for i, name in enumerate(self.papers) if not self.papers[name].prestamped
            ]
            ready = [
                name
                for name in blanks
                if state["entities"][name]["position"][1] >= self.config.expert_ready_y_m
            ]
            return [dict(key=name, target_id=name) for name in ready], len(ready) == len(blanks)
        return super().expert_targets(selector, state, completed, context)

    def preset_ink(self, name):
        cx, cy = self.papers[name].target["xy_m"]
        hx, hy = [s / 2 for s in print_frame(self.stamp_info)["size_xy_m"]]
        return dict(
            center_xy_m=[cx, cy],
            yaw_rad=0.0,
            footprint_paper_xy_m=[
                [cx + x, cy + y] for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
            ],
        )

    def update(self, state, dt):
        commands = list(AssemblyTask.update(self, state, dt))
        for i, name in enumerate(self.papers):
            attempt = self.papers[name]
            if self.papers[name].prestamped and name not in self.preset_ink_sent:
                commands.append(ink_command(self.preset_ink(name), name))
                self.preset_ink_sent.add(name)
            if attempt.ink and not attempt.ink_sent:
                part = "moving/ink_mark" if attempt.mark_count == 1 else "moving/ink_repeat"
                commands.append(ink_command(attempt.ink, name, part))
                attempt.ink_sent = True
        return tuple(commands)

    def evaluate(self, state):
        if self.outcome:
            return self.outcome
        failures, successes = [], 0
        blank_papers = []
        stamp_info = self.stamp_info
        stamp_geometry = _stamp_world_geometry(state["entities"]["part0"], stamp_info)
        for name, attempt in self.papers.items():
            result = evaluate_stamp(
                attempt,
                state,
                self.config,
                stamp_info,
                self.papers[name].target,
                name,
                pattern=self.ink_pattern,
                required=not attempt.prestamped,
                stamp_geometry=stamp_geometry,
            )
            if result.status == TaskStatus.FAILURE:
                failures.append((name, result))
            if not attempt.prestamped:
                successes += result.status == TaskStatus.SUCCESS
                blank_papers.append((name, "lift" in attempt.completed))
        metrics = {}
        if failures:
            name, result = failures[0]
            status, reason = TaskStatus.FAILURE, result.reason
            metrics["paper_index"] = int(name[7:])
        elif successes == self.config.paper_count - self.config.prestamped_count:
            status, reason = TaskStatus.SUCCESS, "all_blank_papers_stamped_and_lifted"
        else:
            status, reason = TaskStatus.RUNNING, ""
        # Number the two blank papers in scene order, independent of stamping order.
        checks = {"completion": status == TaskStatus.SUCCESS}
        for i, (name, lifted) in enumerate(blank_papers, 1):
            checks[f"blank_paper_{i}"] = lifted
            metrics[f"blank_{i}_paper_index"] = int(name[7:])
        score, breakdown = weighted_score(status, self.subtask_weights, checks)
        result = TaskResult(status, reason, {**metrics, **breakdown}, score=score)
        if status != TaskStatus.RUNNING:
            self.outcome = result
        return result

    def video_labels(self, state):
        papers = state["operation"]["papers"]
        done = sum(p["complete"] for p in papers.values())
        inks = [p["ink"] for p in papers.values() if p["ink"]]
        latest = max(inks, key=lambda x: x["time_s"]) if inks else None
        fraction = f"{latest['outside_fraction']:.1%}" if latest else "--"
        reason = (
            self.outcome.reason
            if self.outcome and self.outcome.status == TaskStatus.FAILURE
            else "Duplicate, >10% outside, or missed blank: failure"
        )
        return (
            f"Stamp only blank papers | t={state['sim_time_s']:.2f}s",
            f"5 sheets | 3 already stamped | blank sheets completed {done}/2",
            f"Latest ink outside: {fraction} | limit 10% | press 0.25s then lift",
            reason,
        )

    def expert_step(self, step, state):
        region = self.stamp_target(step.get("target_id", "carrier0"))
        if step.get("skill") in {"move_object", "seat"}:
            yaw = region["yaw_rad"]
            paper_r = state["entities"][step.get("target_id", "carrier0")]["rotation"]
            yaw += atan2(paper_r[1][0], paper_r[0][0]) - print_frame(self.stamp_info)["yaw_rad"]
            step = dict(step, yaw_rad=yaw)
        if step.get("target_query") == "paper_lift":
            step["orientation_wxyz"] = tuple(state["entities"]["part0"]["orientation_wxyz"])
        return step

    def expert_target(self, name, state, context, step):
        if name.startswith("paper_"):
            paper_id = step.get("target_id", "carrier0")
            region = self.stamp_target(paper_id)
            paper = state["entities"][paper_id]
            item = state["entities"]["part0"]
            if name == "paper_lift":
                anchor = context.setdefault("stamp_lift_anchors", {}).setdefault(
                    paper_id, tuple(item["position"][:2])
                )
                fc = print_frame(self.stamp_info)["center_m"]
                face_z = rotate(item["rotation"], fc)[2]
                return [*anchor, paper["position"][2] + 0.005 + 0.07 - face_z]
            heights = {"paper_approach": 0.09, "paper_align": 0.008, "paper_press": -0.0006}
            local = [*region["xy_m"], 0.005 + heights[name]]
            offset = rotate(paper["rotation"], local)
            fc = self.stamp_info["face_center_m"]
            yaw = region["yaw_rad"]
            frame = print_frame(self.stamp_info)
            fc = frame["center_m"]
            yaw += atan2(paper["rotation"][1][0], paper["rotation"][0][0]) - frame["yaw_rad"]
            fc = [cos(yaw) * fc[0] - sin(yaw) * fc[1], sin(yaw) * fc[0] + cos(yaw) * fc[1], fc[2]]
            target = [
                paper["position"][i] + offset[i] - fc[i] + step.get("offset_m", [0, 0, 0])[i]
                for i in range(3)
            ]
            if name in {"paper_align", "paper_press"}:
                for i in (0, 1):
                    error = target[i] - item["position"][i]
                    target[i] += max(-0.008, min(0.008, 0.75 * error))
            return target
        return super().expert_target(name, state, context, step)

    def state_fields(self):
        result = super().state_fields()
        result["operation"] = dict(
            kind="stamp",
            papers={
                name: dict(
                    target=_copy_state_fields(p.target),
                    document=_copy_state_fields(p.document),
                    prestamped=p.prestamped,
                    imprint=p.imprint,
                    ink=p.ink,
                    mark_count=p.mark_count,
                    complete=bool(p.outcome and p.outcome.status == TaskStatus.SUCCESS),
                    evidence=_copy_state_fields(p.stamp_evidence),
                )
                for name, p in self.papers.items()
            },
        )
        return result


def evaluate_stamp(
    self,
    state,
    config,
    info,
    target,
    paper_id="carrier0",
    *,
    pattern,
    required=True,
    stamp_geometry=None,
):
    """One imprint per continuous press/lift cycle; grade visible ink, not angle or drift."""
    if self.outcome and self.outcome.status == TaskStatus.FAILURE:
        return self.outcome
    now = state["sim_time_s"]
    item, paper = state["entities"]["part0"], state["entities"][paper_id]
    d = evidence(state, info, target, paper_id, stamp_geometry=stamp_geometry)
    self.stamp_evidence = d
    if self.pending_failure:
        if self.ink_sent and now >= self.pending_failure["time_s"] + 0.08:
            self.outcome = TaskResult(TaskStatus.FAILURE, self.pending_failure["reason"])
        return (
            TaskResult(TaskStatus.RUNNING)
            if self.outcome is None or self.outcome.status == TaskStatus.SUCCESS
            else self.outcome
        )
    if item["position"][2] < 0.65:
        self.outcome = TaskResult(TaskStatus.FAILURE, "object_lost")
        return self.outcome
    if required and not self.outcome and paper["position"][1] > config.departure_y_m:
        self.outcome = TaskResult(TaskStatus.FAILURE, "missed_window")
        return self.outcome
    if d["physical_press"] and self.press_armed:
        self.since.setdefault("press", now)
        if now - self.since["press"] >= config.press_dwell_s:
            area = ink_coverage(d["footprint_paper_xy_m"], target, pattern)
            if area["visible_ink_area_m2"] > 1e-10:
                duplicate = self.mark_count > 0
                self.mark_count += 1
                self.press_armed = False
                reason = (
                    "duplicate_stamp"
                    if duplicate
                    else "stamp_outside_paper"
                    if area["outside_paper_fraction"] > 1e-9
                    else "stamp_outside_target"
                    if area["outside_fraction"] > config.max_ink_outside_fraction + 1e-9
                    else None
                )
                self.ink = dict(
                    center_xy_m=d["face_center_paper_m"][:2],
                    yaw_rad=d["yaw_rad"],
                    footprint_paper_xy_m=[list(q) for q in d["footprint_paper_xy_m"]],
                    time_s=now,
                    valid=reason is None,
                    **area,
                )
                self.ink_sent = False
                if reason:
                    self.pending_failure = dict(reason=reason, time_s=now)
                else:
                    self.imprint = True
                    self.completed.setdefault("imprint", now)
    elif not d["physical_press"]:
        self.since.pop("press", None)
    if self.imprint and self.ink and d["physical_press"]:
        slip = max(
            sqrt(sum((a[i] - b[i]) ** 2 for i in (0, 1)))
            for a, b in zip(d["footprint_paper_xy_m"], self.ink["footprint_paper_xy_m"])
        )
        self.maximum_imprint_slip_m = max(self.maximum_imprint_slip_m, slip)
    lifted = (
        self.imprint
        and d["face_height_m"] >= config.lift_clearance_m
        and not d["print_face_contact"]
        and item.get("grasped", False)
    )
    if lifted:
        self.since.setdefault("lift", now)
        if now - self.since["lift"] >= config.lift_dwell_s:
            self.press_armed = True
            self.completed.setdefault("lift", now)
            self.outcome = TaskResult(
                TaskStatus.SUCCESS,
                "target_imprint_and_lift",
                dict(
                    outside_ink_fraction=self.ink["outside_fraction"],
                    maximum_post_imprint_slip_m=self.maximum_imprint_slip_m,
                ),
            )
    else:
        self.since.pop("lift", None)
    self.current = dict(physical_press=d["physical_press"], lifted=lifted)
    return self.outcome or TaskResult(TaskStatus.RUNNING)
