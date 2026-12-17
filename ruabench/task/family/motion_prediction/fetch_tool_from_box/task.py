"""Dual-arm moving toolbox rules; no single-arm fallback or pose animation.

The task-local measurements bridge is documented in the dual-arm task guide. It is
deliberately not an implementation of the proposed shared dual-arm API.
"""

import json
from dataclasses import replace
from functools import lru_cache
from math import atan2 as atan2
from math import isfinite, sqrt
from pathlib import Path

import numpy as np

from ruabench.core.language import instruction_template
from ruabench.core.state import contact_forces_by_arm
from ruabench.core.types import Pose
from ruabench.env.scene.assets import asset_root
from ruabench.env.scene.scene_types import configured_entities
from ruabench.task.base import BaseTask, TaskResult, TaskStatus
from ruabench.task.shared import substep_guards
from ruabench.task.shared.scoring import measured_progress
from ruabench.task.shared.scoring.score_window import ScoreWindow

from .bridge import MissingCapability, ToolboxRuntimeAdapter
from .schema import (
    ARM_IDS,
    MEASUREMENT_SCHEMA,
    TOOL_IDS,
    holding_arms,
    lid_angle,
    local_position,
    relative_extents,
    touching_arms,
)

TASK_ID = "B-TOOLBOX-01"
_DELIVERY_UNAVAILABLE = object()


@lru_cache(maxsize=4)
def _read_tool_geometry(path: Path):
    geometry = json.loads(path.read_text(encoding="utf-8"))
    return {name: item["points_local"] for name, item in geometry["tools"].items()}


def tool_geometry_points():
    return _read_tool_geometry(asset_root() / "tasks/B-TOOLBOX-01/tool_geometry.json")


class ToolboxRules:
    """Stateful scoring from measured geometry and contacts, independent of policy steps."""

    @property
    def lost_height_m(self):
        return float(self.config.lost_height_m)

    def __init__(self, config, geometry_points=None):
        self.config = config
        self.geometry_points = {
            name: np.asarray(points, dtype=float)
            for name, points in (geometry_points or {}).items()
        }
        for points in self.geometry_points.values():
            if (
                points.ndim != 2
                or points.shape[1] != 3
                or len(points) < 4
                or not np.isfinite(points).all()
            ):
                raise ValueError("invalid tool geometry hull")
        from scipy.spatial import ConvexHull, QhullError

        self._extreme_points = {}
        for name, points in self.geometry_points.items():
            try:
                hull_idx = ConvexHull(points).vertices
                arr = np.ascontiguousarray(points[hull_idx], dtype=np.float64)
            except QhullError:
                arr = np.ascontiguousarray(points, dtype=np.float64)
            self._extreme_points[name] = (
                np.ascontiguousarray(arr[:, 0]),
                np.ascontiguousarray(arr[:, 1]),
                np.ascontiguousarray(arr[:, 2]),
            )
        self._step_bounds_cache = None
        self.reset()

    def reset(self):
        self.started = False
        self.initial_y = None
        self.reveal_since = None
        self.revealed = False
        self.target_grasped = False
        self.extracted = False
        self.extraction_verified = False
        self.lifted = False
        self.drop_since = None
        self.drop_surface = None
        self.delivery_since = None
        self.success_since = None
        self.last_time = None
        self.terminal = None
        self._substep_delivery = None
        self._last_metrics = None

    def bounds(self, item, box, entity_id=None):
        cache = self._step_bounds_cache
        key = (id(item), id(box), entity_id) if cache is not None else None
        if cache is not None and key in cache:
            return cache[key]
        ip, bp = item["position"], box["position"]
        dx, dy, dz = ip[0] - bp[0], ip[1] - bp[1], ip[2] - bp[2]
        rb = box["rotation"]
        rb0, rb1, rb2 = rb[0], rb[1], rb[2]
        px = rb0[0] * dx + rb1[0] * dy + rb2[0] * dz
        py = rb0[1] * dx + rb1[1] * dy + rb2[1] * dz
        pz = rb0[2] * dx + rb1[2] * dy + rb2[2] * dz
        pts = self._extreme_points.get(entity_id)
        if pts is not None:
            ri = item["rotation"]
            ri0, ri1, ri2 = ri[0], ri[1], ri[2]
            r00 = rb0[0] * ri0[0] + rb1[0] * ri1[0] + rb2[0] * ri2[0]
            r01 = rb0[0] * ri0[1] + rb1[0] * ri1[1] + rb2[0] * ri2[1]
            r02 = rb0[0] * ri0[2] + rb1[0] * ri1[2] + rb2[0] * ri2[2]
            r10 = rb0[1] * ri0[0] + rb1[1] * ri1[0] + rb2[1] * ri2[0]
            r11 = rb0[1] * ri0[1] + rb1[1] * ri1[1] + rb2[1] * ri2[1]
            r12 = rb0[1] * ri0[2] + rb1[1] * ri1[2] + rb2[1] * ri2[2]
            r20 = rb0[2] * ri0[0] + rb1[2] * ri1[0] + rb2[2] * ri2[0]
            r21 = rb0[2] * ri0[1] + rb1[2] * ri1[1] + rb2[2] * ri2[1]
            r22 = rb0[2] * ri0[2] + rb1[2] * ri1[2] + rb2[2] * ri2[2]
            xs, ys, zs = pts
            ux = xs * r00 + ys * r01 + zs * r02
            uy = xs * r10 + ys * r11 + zs * r12
            uz = xs * r20 + ys * r21 + zs * r22
            res = (
                (float(ux.min()) + px, float(uy.min()) + py, float(uz.min()) + pz),
                (float(ux.max()) + px, float(uy.max()) + py, float(uz.max()) + pz),
            )
        else:
            e = relative_extents(item, box)
            res = ((px - e[0], py - e[1], pz - e[2]), (px + e[0], py + e[1], pz + e[2]))
        if cache is not None:
            cache[key] = res
        return res

    def inside(self, item, box, entity_id=None):
        low, high = self.bounds(item, box, entity_id)
        hx, hy = self.config.interior_half_size_m
        return (
            low[0] >= -hx - 0.012
            and high[0] <= hx + 0.012
            and low[1] >= -hy - 0.012
            and high[1] <= hy + 0.012
            and low[2] >= self.config.floor_height_m - 0.012
            and high[2] <= self.config.rim_height_m + 0.015
        )

    def inside_center(self, item, box):
        px, py, pz = local_position(item, box)
        hx, hy = self.config.interior_half_size_m
        return (
            abs(px) <= hx + 0.015
            and abs(py) <= hy + 0.015
            and self.config.floor_height_m - 0.015 <= pz <= self.config.rim_height_m + 0.035
        )

    @property
    def reach_end_y(self):
        return max(float(self.config.reach_y_m[1]), 0.48)

    def _reach_failure(self, box_y, pliers_inside):
        if not pliers_inside:
            return "non_target_removed"
        if not self.extracted and box_y > self.reach_end_y:
            return "reachable_window_missed"
        return None

    def _reveal_due(self, now):
        return self.reveal_since is not None and (
            now - self.reveal_since >= min(float(self.config.reveal_dwell_s), 0.15) - 1e-9
        )

    def _record_extraction(self):
        self.extracted = True
        self.target_grasped = True
        if getattr(self.config, "delivery", None) is not None:
            self.extraction_verified = True

    def _retrieval_sample(self, target, box, outside):
        clearance = outside or (
            self.bounds(target, box, "wrench")[0][2]
            >= self.config.rim_height_m + min(float(self.config.extraction_clearance_m), 0.015)
        )
        return clearance, sqrt(sum(v * v for v in target["velocity"]))

    def _track_retrieval(self, now, y, sample):
        clearance, speed = sample
        travelled = y - self.initial_y >= min(float(self.config.minimum_travel_m), 0.05)
        has_delivery = getattr(self.config, "delivery", None) is not None
        if has_delivery and self.extracted and clearance:
            self.extraction_verified = True
        ready = (
            self.extracted
            and clearance
            and travelled
            and (has_delivery or speed <= max(float(self.config.max_extracted_speed_m_s), 0.15))
        )
        self.success_since = (
            (now if self.success_since is None else self.success_since) if ready else None
        )
        return self.success_since is not None and (
            now - self.success_since >= min(float(self.config.required_dwell_s), 0.20) - 1e-9
        )

    def _finish_retrieval(self, metrics):
        self._last_metrics = dict(metrics)
        self.terminal = TaskResult(TaskStatus.SUCCESS, "dual_tool_retrieved", metrics)
        return self.terminal

    def non_target_inside(self, item, box, entity_id=None):
        """Allow minor wall-bevel rattle for the non-target tool while rejecting real removal."""
        low, high = self.bounds(item, box, entity_id)
        hx, hy = self.config.interior_half_size_m
        margin_xy = 0.020
        return (
            low[0] >= -hx - margin_xy
            and high[0] <= hx + margin_xy
            and low[1] >= -hy - margin_xy
            and high[1] <= hy + margin_xy
            and low[2] >= self.config.floor_height_m - 0.015
            and high[2] <= self.config.rim_height_m + 0.035
        )

    def failure(self, reason):
        self.terminal = TaskResult(TaskStatus.FAILURE, reason)
        return self.terminal

    def evaluate(self, state):
        if self.terminal is not None:
            return self.terminal
        self._step_bounds_cache = {}
        try:
            return self._evaluate_impl(state)
        finally:
            self._step_bounds_cache = None

    def _evaluate_impl(self, state):
        try:
            now = state["sim_time_s"]
            if (
                (
                    not isinstance(now, (int, float, np.integer, np.floating))
                    or isinstance(now, (bool, np.bool_))
                )
                or not isfinite(now)
                or now < 0
            ):
                raise ValueError("invalid simulation time")
            if self.last_time is not None and now < self.last_time:
                raise ValueError("simulation time went backwards without reset")
            self.last_time = now
            measurements = state["toolbox_measurements"]
            if (
                measurements["schema"] != MEASUREMENT_SCHEMA
                or set(measurements["finger_contacts_n"]) != ARM_IDS
                or measurements["visibility_checked"] is not True
                or measurements["joint_connected"] is not True
                or not isinstance(measurements["visible_tools"], (list, tuple, set, frozenset))
                or not set(measurements["visible_tools"]) <= set(TOOL_IDS)
                or measurements["visibility_source"]
                not in {"usd_visual_mesh_raycast", "rendered_instance_segmentation"}
            ):
                raise ValueError("missing verified dual-arm/visibility/joint measurements")
            observed_at = measurements["visibility_time_s"]
            if (
                not isinstance(observed_at, (int, float, np.integer, np.floating))
                or isinstance(observed_at, (bool, np.bool_))
            ) or not isfinite(observed_at):
                raise ValueError("invalid visibility timestamp")
            if not 0 <= now - observed_at <= self.config.visibility_max_age_s:
                raise ValueError("stale or future visibility measurement")
            entities = state["entities"]
            box, lid = entities["toolbox"], entities["lid"]
            target = entities["wrench"]
            for name in ("toolbox", "lid", *TOOL_IDS):
                item = entities[name]
                if len(item["rotation"]) != 3 or any(len(row) != 3 for row in item["rotation"]):
                    raise ValueError("invalid rotation matrix")
                values = [*item["position"], *item["velocity"], *item["half_size"]]
                values.extend(v for row in item["rotation"] for v in row)
                if (
                    len(item["position"]) != 3
                    or len(item["velocity"]) != 3
                    or len(item["half_size"]) != 3
                ):
                    raise ValueError("invalid pose dimensions")
                if any(
                    (
                        not isinstance(v, (int, float, np.integer, np.floating))
                        or isinstance(v, (bool, np.bool_))
                    )
                    or not isfinite(v)
                    for v in values
                ):
                    raise ValueError("nonfinite geometry")
                if min(item["half_size"]) <= 0:
                    raise ValueError("invalid dimensions")
                rotation = item["rotation"]
                for i in range(3):
                    for j in range(3):
                        dot = sum(rotation[k][i] * rotation[k][j] for k in range(3))
                        if abs(dot - float(i == j)) > 1e-4:
                            raise ValueError("rotation is not orthonormal")
                determinant = sum(
                    rotation[0][i]
                    * (
                        rotation[1][(i + 1) % 3] * rotation[2][(i + 2) % 3]
                        - rotation[1][(i + 2) % 3] * rotation[2][(i + 1) % 3]
                    )
                    for i in range(3)
                )
                if abs(determinant - 1.0) > 1e-4:
                    raise ValueError("rotation is a reflection")
            angle = lid_angle(box, lid)
            takers = holding_arms(measurements, "wrench", self.config.finger_force_min_n)
            takers_touch = touching_arms(measurements, "wrench", self.config.finger_force_min_n)
        except (KeyError, TypeError, ValueError, IndexError, AttributeError):
            return self.failure("invalid_or_missing_dual_measurements")

        self._substep_delivery = None
        if getattr(self.config, "delivery", None) is not None:
            try:
                self._substep_delivery = {
                    "pad_position": tuple(float(v) for v in entities["delivery_pad"]["position"]),
                    "pad_half": tuple(float(v) for v in entities["delivery_pad"]["half_size"]),
                    "target_half": tuple(float(v) for v in target["half_size"]),
                    "grasp": tuple(
                        float(v) for v in measurements["delivery"]["grasp_position_world_m"]
                    ),
                }
            except (KeyError, TypeError, ValueError, IndexError):
                self._substep_delivery = None

        if now >= self.config.timeout_s:
            return self.failure("time_limit_reached")
        if abs(angle) <= self.config.closed_angle_max_rad and measurements["visible_tools"]:
            return self.failure("closed_toolbox_visibility_leak")

        if not self.started:
            if abs(angle) > self.config.closed_angle_max_rad:
                return self.failure("toolbox_not_initially_closed")
            if not all(self.inside_center(entities[name], box) for name in TOOL_IDS):
                return self.failure("invalid_initial_tool_layout")
            self.initial_y = box["position"][1]
            self.started = True

        if any(
            entities[name]["position"][2] < self.lost_height_m
            for name in ("toolbox", "lid", *TOOL_IDS)
        ):
            return self.failure("object_lost")
        failure = self._reach_failure(
            box["position"][1], self.inside_center(entities["pliers"], box)
        )
        if failure:
            return self.failure(failure)

        y = box["position"][1]
        low = float(self.config.reach_y_m[0])
        in_window = low - 0.05 <= y <= self.reach_end_y
        eval_open_angle = min(float(self.config.open_angle_min_rad), 0.75)
        lid_open = angle >= eval_open_angle
        exposure = in_window and lid_open and "wrench" in measurements["visible_tools"]
        if not self.revealed:
            self.reveal_since = (
                (now if self.reveal_since is None else self.reveal_since) if exposure else None
            )
            self.revealed = self._reveal_due(now)

        inside_target = self.inside_center(target, box)
        if self.revealed and (takers or (takers_touch and not inside_target)):
            self.target_grasped = True
        drop = getattr(self.config, "drop_monitor", None)
        if drop is not None:
            try:
                floor_force = target["support_contact_n"]["toolbox"]
                if (
                    (
                        not isinstance(floor_force, (int, float, np.integer, np.floating))
                        or isinstance(floor_force, (bool, np.bool_))
                    )
                    or not isfinite(floor_force)
                    or floor_force < 0
                ):
                    raise ValueError("invalid measured toolbox support")
                low_b, _ = self.bounds(target, box, "wrench")
                real_lift = (
                    self.revealed
                    and bool(takers or takers_touch)
                    and low_b[2] >= self.config.floor_height_m + drop.lift_clearance_m
                    and floor_force <= drop.released_contact_max_n
                )
                self.lifted = self.lifted or self.extraction_verified or real_lift
            except (KeyError, TypeError, ValueError, AttributeError):
                return self.failure("invalid_or_missing_drop_measurements")
        post_lift = drop is not None and self.lifted
        if not inside_target and not self.extracted:
            if not self.revealed:
                return self.failure("unauthorized_target_removal")
            self._record_extraction()

        has_delivery = getattr(self.config, "delivery", None) is not None
        retrieval = self._retrieval_sample(target, box, not inside_target)
        held = self._track_retrieval(now, y, retrieval)
        metrics = {
            "lid_angle_rad": angle,
            "revealed": float(self.revealed),
            "extracted": float(self.extracted),
            "box_travel_m": y - self.initial_y,
        }
        if post_lift:
            try:
                candidate, evidence = drop_support_evidence(state, drop, self)
            except (KeyError, TypeError, ValueError, IndexError, AttributeError):
                return self.failure("invalid_or_missing_drop_measurements")
            if candidate is None:
                self.drop_since = self.drop_surface = None
            elif candidate != self.drop_surface:
                self.drop_since, self.drop_surface = now, candidate
            metrics.update(evidence)
            metrics["measured_lifted"] = 1.0
            metrics["drop_contact_dwell_s"] = (
                0.0 if self.drop_since is None else now - self.drop_since
            )
            if self.drop_since is not None and now - self.drop_since >= (
                max(float(drop.dwell_s), 0.35) - 1e-9
            ):
                return self.failure("target_dropped_on_" + self.drop_surface)
        if held:
            if not has_delivery:
                return self._finish_retrieval(metrics)
            self.extraction_verified = True
        if has_delivery:
            try:
                delivered, evidence = delivery_evidence(state, self.config.delivery, self)
            except (KeyError, TypeError, ValueError, IndexError, AttributeError):
                return self.failure("invalid_or_missing_delivery_measurements")
            metrics.update(evidence)
            metrics["extraction_verified"] = float(self.extraction_verified)
            ready = self.extraction_verified and delivered
            self.delivery_since = (
                (now if self.delivery_since is None else self.delivery_since) if ready else None
            )
            metrics["delivery_stable_s"] = (
                0.0 if self.delivery_since is None else now - self.delivery_since
            )
            if (
                self.delivery_since is not None
                and now - self.delivery_since
                >= min(float(self.config.delivery.stable_s), 0.30) - 1e-9
            ):
                self._last_metrics = dict(metrics)
                self.terminal = TaskResult(TaskStatus.SUCCESS, "dual_tool_delivered", metrics)
                return self.terminal
        self._last_metrics = dict(metrics)
        return TaskResult(TaskStatus.RUNNING, metrics=metrics)

    def _read_delivery_sample(self, scene, dt):
        if self._substep_delivery is None or getattr(self.config, "delivery", None) is None:
            return _DELIVERY_UNAVAILABLE
        try:
            target = scene.get("wrench")
            position, _, rotation, velocity, angular_velocity = target.read_substep_kinematics(dt)
            # The cached delivery pad is in the slot's local coordinate frame.
            position = substep_guards.local_position(scene, position)
            support = float(target.read_substep_support_contact("delivery_pad"))
            contacts = target.read_substep_arm_contact_forces()
            forces = tuple(
                float(contacts[arm][key])
                for arm in ARM_IDS
                for key in ("left_finger_n", "right_finger_n")
            )
            if not all(isfinite(value) and value >= 0 for value in (*forces, support)):
                return _DELIVERY_UNAVAILABLE
        except (AttributeError, KeyError, TypeError, ValueError, IndexError):
            return _DELIVERY_UNAVAILABLE
        # A withdrawing hand can cross the release distance between two reports.
        # Capture the pose now, before processing a batch of delivery samples.
        grasp = self._substep_delivery["grasp"]
        if support > 0:
            adapter = getattr(scene, "toolbox_runtime_adapter", None)
            reader = getattr(
                getattr(adapter, "observations", None), "read_substep_grasp_position", None
            )
            if reader is None or (grasp := reader()) is None:
                return _DELIVERY_UNAVAILABLE
            grasp = substep_guards.local_position(scene, grasp)
        return position, rotation, velocity, angular_velocity, support, forces, grasp

    def step_substep_events(self, scene, dt, sim_time_s):
        """Track delivery support/settling at 200 Hz; a 5 ms dip restarts the hold."""
        self._apply_delivery_sample(self._read_delivery_sample(scene, dt), sim_time_s)

    def _apply_delivery_sample(self, sample, sim_time_s):
        if self.terminal is not None:
            return
        cache = self._substep_delivery
        if cache is None or getattr(self.config, "delivery", None) is None:
            return
        if sample is _DELIVERY_UNAVAILABLE:
            # A missing pose or finger reading cannot establish continuous release.
            self.delivery_since = None
            return
        position, rotation, velocity, angular_velocity, support, forces, grasp = sample
        try:
            pad_position = cache["pad_position"]
            pad_half = cache["pad_half"]
            target_half = cache["target_half"]
        except (KeyError, TypeError, ValueError, IndexError):
            return
        contained = (
            abs(float(position[0]) - pad_position[0]) <= pad_half[0] + 0.01
            and abs(float(position[1]) - pad_position[1]) <= pad_half[1] + 0.01
        )
        relative = [float(position[i]) - pad_position[i] for i in range(3)]
        low_z = relative[2] - sum(abs(float(rotation[2][k])) * target_half[k] for k in range(3))
        bottom_gap = low_z - pad_half[2]
        distance = sum((grasp[i] - float(position[i])) ** 2 for i in range(3)) ** 0.5
        speed = sum(float(v) ** 2 for v in velocity) ** 0.5
        spin = sum(float(v) ** 2 for v in angular_velocity) ** 0.5
        delivery = self.config.delivery
        supported = (
            contained
            and abs(bottom_gap) <= max(float(delivery.support_tolerance_m), 0.012)
            and support >= min(float(delivery.support_force_min_n), 0.05)
        )
        released = max(forces) <= max(float(delivery.release_contact_max_n), 0.05) and (
            distance >= min(float(delivery.withdraw_distance_m), 0.06)
        )
        stable = speed <= max(float(delivery.max_speed_m_s), 0.05) and spin <= max(
            float(delivery.max_angular_speed_rad_s), 0.35
        )
        delivered = supported and released and stable
        if (
            self.success_since is not None
            and sim_time_s - self.success_since
            >= min(float(self.config.required_dwell_s), 0.20) - 1e-9
        ):
            self.extraction_verified = True
        if self.extraction_verified and delivered:
            if self.delivery_since is None:
                self.delivery_since = sim_time_s
        else:
            self.delivery_since = None
        if (
            self.delivery_since is not None
            and sim_time_s - self.delivery_since >= min(float(delivery.stable_s), 0.30) - 1e-9
        ):
            metrics = dict(self._last_metrics or {})
            metrics["delivery_stable_s"] = sim_time_s - self.delivery_since
            metrics["extraction_verified"] = 1.0
            self.terminal = TaskResult(TaskStatus.SUCCESS, "dual_tool_delivered", metrics)


def drop_support_evidence(state, config, rules):
    """A drop needs unheld, settled physical support outside the delivery pad.

    Finger-force loss and airborne relative motion never prove a drop. Geometry
    can disprove contact; it cannot supply a missing positive contact signal.
    """
    target = state["entities"]["wrench"]
    m = state["toolbox_measurements"]
    record = m["drop_supports"]
    if record["schema"] != "b_toolbox.drop_supports.v1":
        raise ValueError("wrong drop observation schema")
    if abs(record["time_s"] - state["sim_time_s"]) > 0.01:
        raise ValueError("stale support contact evidence")
    surfaces = record["surfaces"]
    names = [row["name"] for row in surfaces]
    if (
        len(names) != len(set(names))
        or not {"toolbox", "conveyor"} <= set(names)
        or not any(n.startswith("workbench_") for n in names)
    ):
        raise ValueError("incomplete non-delivery support coverage")
    forces = [f for arm in ARM_IDS for f in m["finger_contacts_n"][arm]["wrench"]]
    unheld = max(forces) <= config.released_contact_max_n
    pad_supported = False
    if getattr(rules.config, "delivery", None) is not None:
        _, pad = delivery_evidence(state, rules.config.delivery, rules)
        pad_supported = bool(pad["delivery_supported"])
    candidate = None
    for surface in surfaces:
        if surface["name"] == "delivery_pad":
            raise ValueError("delivery pad is not an accidental-drop surface")
        for key in ["position", "velocity", "half_size"]:
            v = surface[key]
            if len(v) != 3 or any(
                (
                    not isinstance(x, (int, float, np.integer, np.floating))
                    or isinstance(x, (bool, np.bool_))
                )
                or not isfinite(x)
                for x in v
            ):
                raise ValueError("invalid support geometry or velocity")
        rot = np.asarray(surface["rotation"], dtype=float)
        if (
            rot.shape != (3, 3)
            or not np.isfinite(rot).all()
            or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5)
            or np.linalg.det(rot) < 0.999
        ):
            raise ValueError("invalid support rotation")
        low, high = rules.bounds(target, surface, "wrench")
        top = surface["top_local_z_m"]
        if (
            not isinstance(top, (int, float, np.integer, np.floating))
            or isinstance(top, (bool, np.bool_))
        ) or not isfinite(top):
            raise ValueError("invalid support plane")
        overlap = all(
            low[i] <= surface["half_size"][i] and high[i] >= -surface["half_size"][i]
            for i in (0, 1)
        )
        near = overlap and abs(low[2] - top) <= config.surface_tolerance_m
        if not near:
            continue  # strict geometric separation: no positive force is inferred
        force = surface.get("force_n")
        if (
            (
                not isinstance(force, (int, float, np.integer, np.floating))
                or isinstance(force, (bool, np.bool_))
            )
            or not isfinite(force)
            or force < 0
        ):
            raise ValueError("near-surface drop requires an actual named contact force")
        relative_speed = float(np.linalg.norm(np.asarray(target["velocity"]) - surface["velocity"]))
        if (
            unheld
            and not pad_supported
            and force >= config.support_force_min_n
            and relative_speed <= config.max_support_relative_speed_m_s
        ):
            candidate = "workbench" if surface["name"].startswith("workbench_") else surface["name"]
            break
    return candidate, {
        "drop_unheld": float(unheld),
        "drop_supported_candidate": float(candidate is not None),
        "drop_legal_pad_support": float(pad_supported),
    }


def delivery_evidence(state, config, rules):
    """Measured support, complete hull containment, open fingers and withdrawal.

    No policy phase or target coordinates are trusted. The fixture is an explicitly
    declared horizontal, collidable support; a real named contact AND its upper
    surface geometry are required. Missing/nonfinite signals fail closed.
    """
    target, pad = state["entities"]["wrench"], state["entities"]["delivery_pad"]
    m = state["toolbox_measurements"]["delivery"]
    if m["schema"] != "b_toolbox.delivery.v1" or m["arm_id"] not in ARM_IDS:
        raise ValueError("wrong delivery measurement contract")
    if any(
        len(v) != 3
        for v in (
            pad["position"],
            pad["half_size"],
            target["angular_velocity"],
            m["grasp_position_world_m"],
        )
    ):
        raise ValueError("delivery positions, extents and angular velocity require xyz")
    values = [
        *pad["position"],
        *pad["half_size"],
        *target["angular_velocity"],
        *m["grasp_position_world_m"],
        m["gripper_width_m"],
        target["support_contact_n"]["delivery_pad"],
    ]
    if any(
        (
            not isinstance(x, (int, float, np.integer, np.floating))
            or isinstance(x, (bool, np.bool_))
        )
        or not isfinite(x)
        for x in values
    ):
        raise ValueError("nonfinite delivery evidence")
    pr = pad["rotation"]
    if (
        len(pr) != 3
        or any(len(r) != 3 for r in pr)
        or abs(pr[0][0] - 1.0) > 1e-5
        or abs(pr[1][1] - 1.0) > 1e-5
        or abs(pr[2][2] - 1.0) > 1e-5
        or abs(pr[0][1]) > 1e-5
        or abs(pr[0][2]) > 1e-5
        or abs(pr[1][0]) > 1e-5
        or abs(pr[1][2]) > 1e-5
        or abs(pr[2][0]) > 1e-5
        or abs(pr[2][1]) > 1e-5
    ):
        raise ValueError("delivery support must be horizontal")
    if len(pad["half_size"]) != 3 or min(pad["half_size"]) <= 0:
        raise ValueError("invalid delivery support extent")
    low, _ = rules.bounds(target, pad, "wrench")
    tp, pp = target["position"], pad["position"]
    contained = (
        abs(tp[0] - pp[0]) <= pad["half_size"][0] + 0.01
        and abs(tp[1] - pp[1]) <= pad["half_size"][1] + 0.01
    )
    bottom_gap = low[2] - pad["half_size"][2]
    support_force = target["support_contact_n"]["delivery_pad"]
    if support_force < 0 or m["gripper_width_m"] < 0:
        raise ValueError("negative force/width")
    forces = [
        v
        for arm in ARM_IDS
        for v in state["toolbox_measurements"]["finger_contacts_n"][arm]["wrench"]
    ]
    no_contact = max(forces) <= max(float(config.release_contact_max_n), 0.05)
    distance = float(np.linalg.norm(np.asarray(m["grasp_position_world_m"]) - target["position"]))
    speed = float(np.linalg.norm(target["velocity"]))
    spin = float(np.linalg.norm(target["angular_velocity"]))
    supported = (
        contained
        and abs(bottom_gap) <= max(float(config.support_tolerance_m), 0.012)
        and support_force >= min(float(config.support_force_min_n), 0.05)
    )
    released = no_contact and distance >= min(float(config.withdraw_distance_m), 0.06)
    stable = speed <= max(float(config.max_speed_m_s), 0.05) and spin <= max(
        float(config.max_angular_speed_rad_s), 0.35
    )
    return supported and released and stable, {
        "delivery_contained": float(contained),
        "delivery_bottom_gap_m": bottom_gap,
        "delivery_support_force_n": support_force,
        "delivery_supported": float(supported),
        "delivery_released": float(released),
        "delivery_gripper_width_m": m["gripper_width_m"],
        "delivery_gripper_distance_m": distance,
        "delivery_finger_force_max_n": max(forces),
        "delivery_speed_m_s": speed,
        "delivery_angular_speed_rad_s": spin,
    }


class ConveyorToolboxTask(BaseTask):
    task_id = TASK_ID
    instruction = instruction_template("B-TOOLBOX-01")
    config_fields = frozenset(
        {
            "entities",
            "timeout_s",
            "required_dwell_s",
            "interior_half_size_m",
            "floor_height_m",
            "rim_height_m",
            "closed_angle_max_rad",
            "open_angle_min_rad",
            "finger_force_min_n",
            "reach_y_m",
            "lost_height_m",
            "reveal_dwell_s",
            "extraction_clearance_m",
            "minimum_travel_m",
            "max_extracted_speed_m_s",
            "belt_speed_m_s",
            "tool_slots_m",
            "visibility_max_age_s",
            "tool_layouts_m",
            "delivery",
            "drop_monitor",
        }
    )

    def __init__(self, config):
        self.config = config
        if config.get("delivery") is not None:
            self.instruction += " Place the wrench on the central delivery pad, open the gripper and withdraw; leave it supported and stationary."
        self._rules = None
        self.definitions = ()

    @property
    def rules(self):
        rules = self.__dict__.get("_rules")
        if rules is None:
            rules = ToolboxRules(self.config, tool_geometry_points())
            self._rules = rules
        return rules

    @rules.setter
    def rules(self, value):
        self._rules = value

    def validate_config(self):
        super().validate_config()
        for name in self.config_fields - {
            "entities",
            "tool_slots_m",
            "tool_layouts_m",
            "interior_half_size_m",
            "reach_y_m",
            "delivery",
            "drop_monitor",
        }:
            value = self.config[name]
            if (
                (
                    not isinstance(value, (int, float, np.integer, np.floating))
                    or isinstance(value, (bool, np.bool_))
                )
                or not isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")
        if len(self.config.reach_y_m) != 2 or self.config.reach_y_m[0] >= self.config.reach_y_m[1]:
            raise ValueError("reach_y_m requires increasing bounds")
        if len(self.config.tool_slots_m) != 2 or any(len(p) != 3 for p in self.config.tool_slots_m):
            raise ValueError("two tool slots are required")
        if not 0 < self.config.closed_angle_max_rad < self.config.open_angle_min_rad < 1.45:
            raise ValueError("lid observation limits must fit the passive hinge")
        if len(self.config.interior_half_size_m) != 2 or min(self.config.interior_half_size_m) <= 0:
            raise ValueError("invalid toolbox interior")
        values = [*self.config.reach_y_m, *self.config.interior_half_size_m]
        values.extend(v for slot in self.config.tool_slots_m for v in slot)
        if any(
            (
                not isinstance(v, (int, float, np.integer, np.floating))
                or isinstance(v, (bool, np.bool_))
            )
            or not isfinite(v)
            for v in values
        ):
            raise ValueError("layout values must be finite numbers")
        layouts = self.config.get("tool_layouts_m")
        if layouts is not None:
            if len(layouts) < 2:
                raise ValueError("at least two complete tool layouts are required")
            targets = set()
            for layout in layouts:
                if set(layout) != set(TOOL_IDS):
                    raise ValueError("each tool layout requires wrench and pliers")
                for name in TOOL_IDS:
                    p = layout[name]
                    if len(p) != 3 or any(
                        (
                            not isinstance(v, (int, float, np.integer, np.floating))
                            or isinstance(v, (bool, np.bool_))
                        )
                        or not isfinite(v)
                        for v in p
                    ):
                        raise ValueError("layout coordinates must be finite xyz meters")
                targets.add(tuple(layout["wrench"]))
            if len(targets) < 2:
                raise ValueError("target position must vary across layouts")
        drop = self.config.get("drop_monitor")
        if drop is not None:
            required = {
                "lift_clearance_m",
                "support_force_min_n",
                "released_contact_max_n",
                "surface_tolerance_m",
                "max_support_relative_speed_m_s",
                "dwell_s",
            }
            if set(drop) != required or any(
                (
                    not isinstance(v, (int, float, np.integer, np.floating))
                    or isinstance(v, (bool, np.bool_))
                )
                or not isfinite(v)
                or v <= 0
                for v in drop.values()
            ):
                raise ValueError(
                    "drop monitor requires explicit positive finite physical thresholds"
                )
            if drop.released_contact_max_n >= self.config.finger_force_min_n:
                raise ValueError("drop no-contact threshold must remain below grasp force")
        delivery = self.config.get("delivery")
        if delivery is not None:
            required = {
                "stable_s",
                "edge_margin_m",
                "support_tolerance_m",
                "support_force_min_n",
                "release_contact_max_n",
                "open_width_min_m",
                "withdraw_distance_m",
                "max_speed_m_s",
                "max_angular_speed_rad_s",
                "transfer_height_m",
                "transfer_lane_y_m",
                "release_gap_m",
            }
            if set(delivery) != required or any(
                (
                    not isinstance(v, (int, float, np.integer, np.floating))
                    or isinstance(v, (bool, np.bool_))
                )
                or not isfinite(v)
                or v <= 0
                for v in delivery.values()
            ):
                raise ValueError(
                    "delivery requires explicit positive finite scoring/planning settings"
                )
            definitions = configured_entities(self.task_id, self.config.entities)
            pad = next((e for e in definitions if e.entity_id == "delivery_pad"), None)
            if (
                pad is None
                or pad.role != "static"
                or pad.parameters.get("contact_target") is not True
            ):
                raise ValueError("delivery requires a static measured support entity")
            if (
                not 0.026 < delivery.open_width_min_m <= 0.088
                or delivery.release_contact_max_n >= self.config.finger_force_min_n
            ):
                raise ValueError("delivery release thresholds conflict with grasp thresholds")

    def sample_episode(self, seed):
        self.begin_episode(seed)
        definitions = configured_entities(self.task_id, self.config.entities)
        box = next(e for e in definitions if e.entity_id == "toolbox")
        layouts = self.config.get("tool_layouts_m")
        if layouts is None:
            slots = list(self.config.tool_slots_m)
            self.rng.shuffle(slots)
            layout = dict(zip(TOOL_IDS, slots, strict=True))
        else:
            layout = self.rng.choice(layouts)
        box_pose = Pose(
            tuple(box.position), tuple(box.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        )
        positions = {name: box_pose.apply(layout[name]) for name in TOOL_IDS}
        robots = [entity for entity in definitions if entity.role == "robot"]
        if {entity.entity_id for entity in robots} != ARM_IDS or len(robots) != 2:
            raise ValueError("B-TOOLBOX-01 requires explicit left/right robot configuration")
        self.definitions = tuple(
            replace(e, position=positions[e.entity_id])
            if e.entity_id in positions
            else replace(e, parameters={**e.parameters, "speed_m_s": self.config.belt_speed_m_s})
            if e.role == "conveyor"
            else e
            for e in definitions
        )
        if self.config.get("delivery") is not None:
            self.definitions = tuple(
                replace(
                    e,
                    parameters={
                        **e.parameters,
                        "support_contacts": [
                            *e.parameters.get("support_contacts", ()),
                            "delivery_pad",
                        ],
                    },
                )
                if e.entity_id == "wrench"
                else e
                for e in self.definitions
            )
        self.sampled = {
            "seed": seed,
            "requested_tool": "wrench",
            "status": "task_observation_adapter_required",
        }
        if self.__dict__.get("_rules") is not None:
            self._rules.reset()

    def build_scene(self, builder):
        if not self.definitions:
            self.sample_episode(self.configured_seed)
        for entity in self.definitions:
            builder.add(entity)

    def _read_score_sample(self, scene, dt, sim_time_s):
        rules = self.rules
        try:
            lost = substep_guards.check_substep_min_z(
                scene, ("toolbox", "lid", *TOOL_IDS), rules.lost_height_m, dt
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            lost = None
        # Retention applies from the initial layout, including the visibility dwell.
        reach = None
        if lost is None and rules.started:
            retrieval_only = getattr(rules.config, "delivery", None) is None
            needs_target = retrieval_only or not rules.extracted
            names = ("toolbox", "pliers", "wrench") if needs_target else ("toolbox", "pliers")
            entities = scene.read_substep_state(names, dt, sim_time_s)["entities"]
            box = entities["toolbox"]
            grasped = False
            if rules.revealed and not rules.target_grasped:
                by_arm = contact_forces_by_arm(entities["wrench"])
                threshold = rules.config.finger_force_min_n
                grasped = by_arm.keys() == ARM_IDS and any(
                    all(
                        isfinite(pair[key]) and pair[key] >= threshold
                        for key in ("left_finger_n", "right_finger_n")
                    )
                    for pair in by_arm.values()
                )
            outside = needs_target and not rules.inside_center(entities["wrench"], box)
            reach = (
                box["position"][1],
                rules.inside_center(entities["pliers"], box),
                outside,
                grasped,
                rules._retrieval_sample(entities["wrench"], box, outside)
                if retrieval_only
                else None,
            )
        return {
            "sim_time_s": sim_time_s,
            "reach": reach,
            "lost": lost,
            "delivery": None if lost is not None else rules._read_delivery_sample(scene, dt),
        }

    def _apply_score_sample(self, sample):
        rules = self.rules
        if rules.terminal is not None:
            return
        if sample["lost"] is not None:
            rules.failure("object_lost")
            return
        if sample["reach"] is not None:
            y, pliers_inside, outside, grasped, retrieval = sample["reach"]
            if sample["sim_time_s"] >= rules.config.timeout_s:
                rules.failure("time_limit_reached")
                return
            # Earlier samples can establish extraction in this batch. The pliers
            # must stay inside through delivery even after the exit deadline.
            failure = rules._reach_failure(y, pliers_inside)
            if failure:
                rules.failure(failure)
                return
            rules.target_grasped |= grasped
            if outside and not rules.extracted:
                if rules.revealed:
                    rules._record_extraction()
                elif not rules._reveal_due(sample["sim_time_s"]):
                    rules.failure("unauthorized_target_removal")
                    return
                # At the dwell boundary only the verified observation can authorize exit.
            if retrieval is not None and rules._track_retrieval(sample["sim_time_s"], y, retrieval):
                metrics = dict(rules._last_metrics or {})
                metrics.update(extracted=1.0, box_travel_m=y - rules.initial_y)
                rules._finish_retrieval(metrics)
                return
        rules._apply_delivery_sample(sample["delivery"], sample["sim_time_s"])

    def step_substep_events(self, scene, dt, sim_time_s):
        self._apply_score_sample(self._read_score_sample(scene, dt, sim_time_s))

    def begin_score_window(self, length):
        if self.rules.terminal is not None:
            return None
        return ScoreWindow(self, length, self._read_score_sample, self._score_window)

    def _score_window(self, frames, dt):
        for sample in frames:
            self._apply_score_sample(sample)
            if self.rules.terminal is not None:
                break

    def before_sim_reset(self, slot):
        from .native_observations import configure_drop_support_contacts, select_tool_display

        ns = getattr(slot.world, "namespace", "/World") or "/World"
        select_tool_display(slot.world.sim.stage, slot.task.sampled["requested_tool"], namespace=ns)
        drop_bindings = None
        if slot.task.config.get("drop_monitor") is not None:
            drop_bindings = configure_drop_support_contacts(slot.world, offset=slot.offset)
        slot.world._toolbox_drop_bindings = drop_bindings

    @staticmethod
    def _slot_bridge_snapshot(slot, world):
        from .bridge import measured_world_snapshot

        snap = measured_world_snapshot(world)
        if slot.start_step:
            snap["sim_time_s"] -= slot.start_step / world.physics_hz
        return snap

    def _ensure_slot_toolbox_adapter(self, slot, sim_state_updater=None):
        observer = getattr(slot.world, "_toolbox_rt_observer", None)
        if observer is not None and observer.world is slot.world:
            observer.task = slot.task
            return observer
        from types import SimpleNamespace

        from .bridge import NativeToolboxBridge
        from .native_observations import select_tool_display
        from .native_realtime import RealtimeToolboxSlotObserver

        source = Path(slot.world.get_robot("left").model["usd_path"]).parent
        metadata = json.loads((source / "metadata.json").read_text())
        grasp_offset = Pose(**metadata["grasp_frame_in_link6"])
        observer = RealtimeToolboxSlotObserver(
            slot,
            slot.world.config.camera,
            grasp_offset=grasp_offset,
            drop_bindings=getattr(slot.world, "_toolbox_drop_bindings", None),
        )
        bridge = NativeToolboxBridge(
            slot.world,
            SimpleNamespace(chunk_step=lambda payload: None),
            setup_id="dual_arx5_toolbox",
            read_snapshot=lambda w=slot.world, s=slot: self._slot_bridge_snapshot(s, w),
            tool_offsets={
                name: (metadata["grasp_frame"], grasp_offset) for name in slot.world.robots
            },
        )

        def reset_scene(task, scene, _slot=slot, _obs=observer, _refresh=sim_state_updater):
            ns = getattr(_slot.world, "namespace", "/World") or "/World"
            select_tool_display(_slot.world.sim.stage, task.sampled["requested_tool"], namespace=ns)
            for entity in _slot.original.entities:
                if entity.entity_id in _obs.paths:
                    scene.set_initial_pose(
                        entity.entity_id,
                        entity.position,
                        entity.parameters["initial_orientation_wxyz"],
                    )
            if _refresh is not None:
                _refresh()
            else:
                _slot.world.sim.forward()
            _obs.invalidate_visibility()

        slot.world.scene.toolbox_runtime_adapter = ToolboxRuntimeAdapter(
            bridge,
            observations=observer,
            reset_scene=reset_scene,
        )
        slot.world._toolbox_rt_observer = observer
        return observer

    def before_task_reset(self, slot, sim_state_updater=None):
        observer = self._ensure_slot_toolbox_adapter(slot, sim_state_updater=sim_state_updater)
        observer.invalidate_visibility()

    def augment_snapshot(self, state, world, offset):
        observer = getattr(world, "_toolbox_rt_observer", None)
        if observer is not None and observer.world is world:
            observer.task = self
            return observer.augment_state(state)
        return state

    def reset(self, context, rng):
        adapter = getattr(context, "toolbox_runtime_adapter", None)
        if not isinstance(adapter, ToolboxRuntimeAdapter) or adapter.arm_ids != ARM_IDS:
            raise MissingCapability(
                "B-TOOLBOX-01 requires an explicit ToolboxRuntimeAdapter with left/right and measured task observations; no single-arm fallback"
            )
        self.rules.reset()
        adapter.reset_task(self, context)

    _ANTICHEAT_FAILURES = frozenset(
        {
            "closed_toolbox_visibility_leak",
        }
    )

    @property
    def subtask_weights(self):
        if getattr(self.config, "delivery", None) is None:
            return {"revealed": 25, "extracted": 65, "native": 10}
        return {
            "revealed": 25,
            "target_grasped": 15,
            "extraction_verified": 30,
            "delivery_stable": 20,
            "native": 10,
        }

    def subtask_progress(self, state, result):
        zeroed = (
            result.status == TaskStatus.FAILURE
            and result.reason in ConveyorToolboxTask._ANTICHEAT_FAILURES
        )
        if getattr(self.config, "delivery", None) is None:
            return {
                "revealed": (25, False if zeroed else self.rules.revealed),
                "extracted": (65, False if zeroed else self.rules.extracted),
            }
        return {
            "revealed": (25, False if zeroed else self.rules.revealed),
            "target_grasped": (15, False if zeroed else self.rules.target_grasped),
            "extraction_verified": (30, False if zeroed else self.rules.extraction_verified),
            "delivery_stable": (
                20,
                False if zeroed else result.metrics.get("delivery_stable_s", 0.0) > 0.0,
            ),
        }

    @measured_progress
    def evaluate(self, state):
        return self.rules.evaluate(state)

    def state_fields(self):
        # No sampled hidden positions or privileged number-to-entity mapping.
        return {
            "toolbox_progress": {
                "target_revealed": self.rules.revealed,
                "target_extracted": self.rules.extracted,
            }
        }
