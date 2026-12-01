"""CUP-only clearance targets from measured held geometry.

Selection is deterministic and bounded, and never changes scene randomization.
Only the original clear-site endpoint is adjusted; the native planner retains all
full-arm collision constraints and tolerances. Source geometry OBBs can reject
otherwise feasible points, so a pass is not a full kinematic or trajectory proof.
"""

from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from itertools import product
from math import acos, atan2, ceil, cos, dist, pi, sqrt

import numpy as np

from rbench.experts.geometry import _object_orientation_action, cartesian_target, multiply
from rbench.motion.types import Pose

# Canonical Panda palm collision cover:
# Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 (see the repository LICENSE).
# Source: curobo/content/configs/robot/franka.yml,
# robot_cfg.kinematics.collision_spheres.panda_hand, lines 251-287.
# Centers are in panda_hand; buffer is 0 m. These 18 values are unchanged.
# This task-local subset is a conservative endpoint prefilter, not a replacement
# for the planner's complete arm/finger/attachment collision model.
PANDA_PALM_SOURCE_SHA256 = "91d48371b9cd2358b0b5594bb5e93d7abbd05af436b2c28d05c41b5667e65e55"
PANDA_PALM_MODEL = {
    "link_name": "panda_hand",
    "collision_sphere_buffer_m": 0.0,
    "spheres": [
        {"center": [0.0, -0.075, 0.01], "radius": 0.023},
        {"center": [0.0, -0.045, 0.01], "radius": 0.023},
        {"center": [0.0, -0.015, 0.01], "radius": 0.023},
        {"center": [0.0, 0.015, 0.01], "radius": 0.023},
        {"center": [0.0, 0.045, 0.01], "radius": 0.023},
        {"center": [0.0, 0.075, 0.01], "radius": 0.023},
        {"center": [0.0, -0.08, 0.03], "radius": 0.022},
        {"center": [0.0, -0.045, 0.03], "radius": 0.022},
        {"center": [0.0, -0.015, 0.03], "radius": 0.022},
        {"center": [0.0, 0.015, 0.03], "radius": 0.022},
        {"center": [0.0, 0.045, 0.03], "radius": 0.022},
        {"center": [0.0, 0.08, 0.03], "radius": 0.022},
        {"center": [0.0, -0.08, 0.045], "radius": 0.022},
        {"center": [0.0, -0.045, 0.045], "radius": 0.022},
        {"center": [0.0, -0.015, 0.045], "radius": 0.022},
        {"center": [0.0, 0.015, 0.045], "radius": 0.022},
        {"center": [0.0, 0.045, 0.045], "radius": 0.022},
        {"center": [0.0, 0.08, 0.045], "radius": 0.022},
    ],
}


@dataclass(frozen=True)
class Box:
    identity: str
    bounds_m: tuple
    position: tuple
    orientation_wxyz: tuple

    def corners(self):
        pose = Pose(self.position, self.orientation_wxyz)
        return np.asarray([pose.apply(p) for p in product(*zip(*self.bounds_m))])

    def sphere_gap(self, center, radius):
        """Exact signed sphere distance to this enclosing OBB, not the USD mesh."""
        local = np.asarray(Pose(self.position, self.orientation_wxyz).inverse().apply(center))
        lo, hi = np.asarray(self.bounds_m)
        q = np.abs(local - (lo + hi) / 2) - (hi - lo) / 2
        return float(np.linalg.norm(np.maximum(q, 0)) + min(float(q.max()), 0) - radius)

    @cached_property
    def inverse_rotation(self):
        rotation = Pose((0, 0, 0), self.orientation_wxyz)
        return np.asarray([rotation.apply(p) for p in np.eye(3)])

    def sphere_gaps(self, centers, radii, translation_half_width_m=None):
        local = (np.asarray(centers) - self.position) @ self.inverse_rotation.T
        lo, hi = np.asarray(self.bounds_m)
        half = (hi - lo) / 2
        if translation_half_width_m is not None:
            # Enclose obstacle minus every allowed world-frame center offset
            # in its local AABB. Distance to this superset is a lower bound on
            # the true minimum over the continuous translation box.
            half = half + np.abs(self.inverse_rotation) @ np.asarray(translation_half_width_m)
        q = np.abs(local - (lo + hi) / 2) - half
        return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(axis=1), 0) - radii


def task_palm_boxes(spec, measured):
    """Enclose authored colliding parts, preserving their root-relative offsets.

    Asset half_size alone loses the positive-Z Source/Coaster offset. The
    prefilter uses each part's box and orientation; native mesh checks remain
    authoritative. Moving mechanism parts follow measured link pose, fixed
    parts follow the authored root pose.
    """
    parameters = spec.parameters
    moving_pose = Pose(tuple(measured["position"]), tuple(measured["orientation_wxyz"]))
    fixed_pose = Pose(
        tuple(spec.position), tuple(parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
    )
    groups = []
    for key, pose in (
        ("parts", moving_pose),
        ("moving_parts", moving_pose),
        ("fixed_parts", fixed_pose),
    ):
        if key in parameters:
            groups.extend((part, pose) for part in parameters[key])
    if not groups:
        half = list(parameters["half_size"])
        if len(half) == 2:
            half.append(parameters["support_height_m"])
        groups = [({"half_size": half}, moving_pose)]
    boxes = []
    for part, root in groups:
        if not part.get("collision", True):
            continue
        half = np.asarray(part["half_size"], dtype=float)
        if half.shape != (3,) or not np.isfinite(half).all() or np.any(half <= 0):
            raise ValueError("Task palm prefilter requires finite positive collider half extents")
        if part.get("shape") == "sphere":
            # Match CuroboScene's conservative UsdGeom.Sphere mesh export.
            # A radius-18 mm ball becomes 18.712190338 mm there; this changes
            # only the prefilter envelope, never the native collision margin.
            half = half / cos(pi / 16) ** 2
        position = root.apply(tuple(part.get("position", (0, 0, 0))))
        orientation = multiply(root.orientation_wxyz, part.get("orientation_wxyz", (1, 0, 0, 0)))
        boxes.append(Box(spec.entity_id, tuple(map(tuple, (-half, half))), position, orientation))
    return boxes


def predict_lower_pose(state, item_id, target, settings):
    """Native CUP lower pose before tracking bias, using the measured held offset.

    Mirrors Manipulation.advance lines 969/1102/1208/1220 plus cartesian_target:
    object_root' = [target.xy, floor + entry_root_height + clearance]
    hand' = object_root' + R_correction @ (hand - object_root).
    Finger midpoint cancels algebraically; the implementation retains the native
    two-stage conversion to preserve its quaternion normalization numerics.
    Only this task's existing setting subset is supported; fail on drift.
    """
    if not all(
        settings.get(k, False)
        for k in ("align_held_object", "held_offset_follows_rotation", "keep_object_upright")
    ):
        raise ValueError("CUP placement settings are outside the checked subset")
    for name in (
        "placement_yaw_rad",
        "placement_yaw_candidates_rad",
        "placement_orientation_wxyz",
        "held_orientation_path_tolerance_rad",
        "recovery_rotation_budget_rad",
    ):
        if settings.get(name) is not None:
            raise ValueError("Unsupported placement setting: " + name)
    if settings.get("use_measured_bottom_offset") or settings.get("placement_follow_target_yaw"):
        raise ValueError("Unsupported measured-bottom/target-yaw placement mode")
    if settings.get("placement_rotation_step_rad"):
        raise ValueError("Unsupported stepped placement rotation")
    item, robot = state["entities"][item_id], state["robot"]
    if not item.get("grasped", False):
        raise ValueError("Measured object is not held; do not invent a held transform")
    rotation = item["rotation"]
    tilt = acos(max(-1.0, min(1.0, rotation[2][2])))
    correction = (
        (1.0, 0.0, 0.0, 0.0)
        if tilt <= settings.get("upright_deadband_rad", 0.0)
        else _object_orientation_action(rotation, atan2(rotation[1][0], rotation[0][0]))[0]
    )
    root_height = settings.get("placement_root_height_m")
    if root_height is None:
        raise ValueError("Resolved place-entry root height is required")
    root = (
        float(target[0]),
        float(target[1]),
        float(target[2] + root_height + settings.get("placement_clearance_m", 0.0)),
    )
    offset = Pose((0, 0, 0), correction).apply(
        tuple(robot["finger_mid_position"][i] - item["position"][i] for i in range(3))
    )
    finger_target = tuple(root[i] + offset[i] for i in range(3))
    hand = cartesian_target(state, finger_target, correction, -1).pose
    object_pose = Pose(root, multiply(correction, item["orientation_wxyz"]))
    return hand, object_pose, tuple(correction)


def candidate_offsets(step_m=0.01, radius_m=0.12):
    """Bounded distance order, original first; no RNG or preferred +X move."""
    if step_m <= 0 or radius_m < 0:
        raise ValueError("Invalid candidate grid")
    n = ceil(radius_m / step_m)
    points = [
        (i, j)
        for i in range(-n, n + 1)
        for j in range(-n, n + 1)
        if (i * step_m) ** 2 + (j * step_m) ** 2 <= radius_m**2 + 1e-12
    ]
    return [
        (i * step_m, j * step_m)
        for i, j in sorted(points, key=lambda p: (p[0] ** 2 + p[1] ** 2, p[0], p[1]))
    ]


def select_clear_site(
    *,
    state,
    item_id,
    original_target,
    settings,
    item_bounds_m,
    footprint_obstacles,
    clutter_boxes,
    table_interior_xy_m,
    anchor_xy_m,
    clear_anchor_xy_m,
    palm_model=PANDA_PALM_MODEL,
    step_m=0.01,
    radius_m=0.12,
    optimizer_margin_m=0.01,
    tracking_margin_m=0.002,
    object_gap_m=0.025,
    robot_base_xy_m=(-0.56, 0.0),
    max_reach_m=0.70,
):
    """Return a selection/audit, or explicit no_candidate; never mutate inputs.

    OBBs are actual asset-local bounds_m under each measured pose. They enclose
    the irregular geometry, so rejection can be conservative. Palm screening is
    the endpoint only, not full-arm/trajectory feasibility. The planner remains
    authoritative. Opt-in local contact search covers the full original 10 mm
    per-axis bias box by conservatively enclosing its obstacle-local Minkowski sum.
    This covers translations of the entry measured held transform; changed
    geometry/orientation and the full arm still require native plan validation.
    """
    if len(palm_model["spheres"]) != 18 or palm_model["link_name"] != "panda_hand":
        raise ValueError("Expected the audited canonical 18-sphere Panda palm")
    required = optimizer_margin_m + tracking_margin_m
    bias_half_width = (
        0.01 if settings.get("placement_contact_search_joint_limit_rad") is not None else 0.0
    )
    bias_radius = sqrt(3) * bias_half_width
    if min(required, object_gap_m, optimizer_margin_m, tracking_margin_m) < 0:
        raise ValueError("Margins must be nonnegative")
    interior = np.asarray(table_interior_xy_m, dtype=float)
    hand, object_pose, correction = predict_lower_pose(state, item_id, original_target, settings)
    obj = Box(
        item_id,
        tuple(map(tuple, item_bounds_m)),
        object_pose.position_m,
        object_pose.orientation_wxyz,
    )
    corners = obj.corners()
    offset_lo = corners[:, :2].min(0) - original_target[:2] - bias_half_width
    offset_hi = corners[:, :2].max(0) - original_target[:2] + bias_half_width
    half = (offset_hi - offset_lo) / 2
    center_offset = (offset_hi + offset_lo) / 2
    footprints = []
    for box in footprint_obstacles:
        if box.identity == item_id:
            continue
        p = box.corners()[:, :2]
        footprints.append((box.identity, (p.min(0) + p.max(0)) / 2, (p.max(0) - p.min(0)) / 2))
    base_spheres = [
        (hand.apply(tuple(s["center"])), float(s["radius"])) for s in palm_model["spheres"]
    ]
    centers = np.asarray([p for p, r in base_spheres])
    radii = np.asarray([r for p, r in base_spheres])
    initial = selected = None
    rejected = Counter()
    checked_count = 0
    for dx, dy in candidate_offsets(step_m, radius_m):
        xy = np.asarray(original_target[:2]) + (dx, dy)
        lo, hi, center = xy + offset_lo, xy + offset_hi, xy + center_offset
        reasons = []
        if np.any(lo < interior[0]) or np.any(hi > interior[1]):
            reasons.append("outside_inset_table")
        if center[0] > -0.15:
            reasons.append("outside_original_clear_site_x_domain")
        radial = dist(center, robot_base_xy_m) + max(half)
        if radial > max_reach_m:
            reasons.append("outside_original_reach_proxy")
        if (
            dist(center, anchor_xy_m) < 0.18 + sqrt(2) * bias_half_width
            or dist(xy, clear_anchor_xy_m) <= 0.14 + sqrt(2) * bias_half_width
        ):
            reasons.append("insufficient_anchor_clearance")
        overlaps = [
            name
            for name, pos, size in footprints
            if np.all(np.abs(center - pos) < half + size + object_gap_m)
        ]
        if overlaps:
            reasons.append("object_footprint_overlap")
        closest = None
        moved_centers = centers + (dx, dy, 0)
        for box in clutter_boxes:
            if box.identity == item_id:
                continue
            gaps = box.sphere_gaps(moved_centers, radii)
            corridor_gaps = box.sphere_gaps(moved_centers, radii, [bias_half_width] * 3)
            sphere_index = int(np.argmin(corridor_gaps))
            gap = float(gaps[sphere_index])
            corridor_gap = float(corridor_gaps[sphere_index])
            if closest is None or corridor_gap < closest["search_corridor_gap_lower_bound_m"]:
                closest = dict(
                    identity=box.identity,
                    palm_local_sphere_index=sphere_index,
                    gap_m=gap,
                    search_corridor_gap_lower_bound_m=corridor_gap,
                    center_world_m=moved_centers[sphere_index].tolist(),
                    radius_m=float(radii[sphere_index]),
                )
        if closest is not None and closest["search_corridor_gap_lower_bound_m"] < required:
            reasons.append(
                "palm_obb_search_corridor_clearance" if bias_radius else "palm_obb_clearance"
            )
        row = dict(
            offset_xy_m=[dx, dy],
            target_m=[float(xy[0]), float(xy[1]), float(original_target[2])],
            accepted=not reasons,
            reasons=reasons,
            object_overlap_ids=overlaps,
            radial_measure_m=float(radial),
            nearest_palm_obb=closest,
        )
        checked_count += 1
        if initial is None:
            initial = row
        rejected.update(reasons)
        if not reasons:
            selected = row
            break
    return dict(
        schema="cup-clear-site/v1",
        status="selected" if selected else "no_candidate",
        selected_target_m=selected["target_m"] if selected else None,
        original_target_m=list(original_target),
        selected=selected,
        initial=initial,
        checked_count=checked_count,
        rejection_counts=dict(rejected),
        correction_wxyz=list(correction),
        hand_at_original_target=hand.as_dict()
        if hasattr(hand, "as_dict")
        else dict(position=list(hand.position_m), orientation_wxyz=list(hand.orientation_wxyz)),
        required_palm_gap_m=required,
        search_bias_box_half_width_m=[bias_half_width] * 3,
        search_translation_radius_bound_m=bias_radius,
        search_bound_method="obstacle_local_AABB_encloses_world_translation_box",
        conservative_ball_nominal_gap_sufficient_m=required + bias_radius,
        max_candidate_radius_m=radius_m,
        candidate_step_m=step_m,
        changed=bool(selected and selected["offset_xy_m"] != [0.0, 0.0]),
        proof_scope=(
            "Measured-entry palm/object prefilter including bounded translation search box; "
            "full native planner and physical predicates remain authoritative"
        ),
    )
