"""DX-JET-01: Bimanual Dexterous Torricelli Jet Catching.

Physics model & task evaluator for synchronized dual-arm ARX5 + Sharpa Wave01
bimanual manipulation of a live Torricelli orifice jet:
  - Genuine PhysX PrismaticJoint sliding plug pulled open and pressed closed by
    the left Sharpa Wave01 hand.
  - Exact Torricelli draining ODE dh/dt = -(alpha * Cd * Ao / A_tank) * sqrt(2 g h)
    with horizontal range R(h) = 2 * sqrt(h * H_drop) contracting inward by ~6.8 cm
    as 200 mL drains over ~7.5 s.
  - Live 3D parabola-to-beaker-rim catching / spilling check and beaker tilt spill.
  - Real-time VisualCommand updates for descending tank water, live 402-vertex
    curved parabolic jet tube, splash impact ring, spill puddle, rising beaker
    water toward the red 200 mL band, and 7-segment laboratory volume display.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import acos, cos, degrees, hypot, isfinite, pi, radians, sin, sqrt

import numpy as np

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.core.state import contact_forces_by_arm
from ruabench.env.scene.scene_types import VisualCommand, configured_entities
from ruabench.task.base import BaseTask, TaskResult, TaskStatus
from ruabench.task.shared.domain.dexterous import (
    sample_xy_jitter,
)
from ruabench.task.shared.domain.dexterous import (
    torricelli_horizontal_range as torricelli_horizontal_range,
)
from ruabench.task.shared.liquids import cylindrical_retained_capacity_ml
from ruabench.task.shared.scoring import measured_progress
from ruabench.task.shared.scoring.score_window import ScoreWindow

GRAVITY_M_S2 = 9.81
JET_RING_SIDES = 16
JET_SEGMENTS = 24
JET_VERTEX_COUNT = JET_RING_SIDES * (JET_SEGMENTS + 1) + 2

_SCORE_ENTITIES = ("water_tank", "orifice_plug", "beaker")

_SEVEN_SEG = (
    "abcdef",  # 0
    "bc",  # 1
    "abdeg",  # 2
    "abcdg",  # 3
    "bcfg",  # 4
    "acdfg",  # 5
    "acdefg",  # 6
    "abc",  # 7
    "abcdefg",  # 8
    "abcdfg",  # 9
)


def plug_open_fraction(
    displacement_m: float,
    open_threshold_m: float = 0.016,
    full_open_m: float = 0.032,
) -> float:
    """Return smooth orifice opening fraction in [0, 1] from real slider displacement."""
    if displacement_m <= open_threshold_m:
        return 0.0
    span = max(1e-6, full_open_m - open_threshold_m)
    return min(1.0, (displacement_m - open_threshold_m) / span)


def torricelli_exit_speed(head_m: float, gravity_m_s2: float = GRAVITY_M_S2) -> float:
    """Torricelli horizontal exit velocity v = sqrt(2 g h)."""
    return sqrt(max(0.0, 2.0 * gravity_m_s2 * head_m))


def torricelli_drain_step(
    head_m: float,
    dt_s: float,
    *,
    tank_area_m2: float,
    effective_orifice_area_m2: float,
    open_fraction: float,
    gravity_m_s2: float = GRAVITY_M_S2,
) -> tuple[float, float]:
    """Exact analytical integration of dh/dt = -(alpha * CdAo / A_tank) * sqrt(2 g h).

    Returns ``(new_head_m, drained_volume_ml)``.
    """
    if head_m <= 0.0 or dt_s <= 0.0 or open_fraction <= 0.0:
        return max(0.0, head_m), 0.0
    k = (open_fraction * effective_orifice_area_m2 * sqrt(2.0 * gravity_m_s2)) / (
        2.0 * tank_area_m2
    )
    sqrt_h0 = sqrt(head_m)
    sqrt_h1 = max(0.0, sqrt_h0 - k * dt_s)
    new_head_m = sqrt_h1 * sqrt_h1
    drained_m3 = tank_area_m2 * (head_m - new_head_m)
    return new_head_m, drained_m3 * 1e6


def parabola_beaker_intersection(
    nozzle_world: tuple[float, float, float],
    jet_dir_xy: tuple[float, float],
    head_m: float,
    beaker_pos: tuple[float, float, float],
    beaker_rot,
    *,
    beaker_height_m: float,
    catch_radius_m: float,
    min_upright_cos: float = 0.85,
) -> tuple[bool, float, tuple[float, float, float], float]:
    """Evaluate exact 3D Torricelli parabola downward intersection with the tilted beaker rim plane.

    Returns ``(caught, horizontal_range_m, hit_point_world, in_plane_radial_offset_m)``.
    """
    nx = float(beaker_rot[0][2])
    ny = float(beaker_rot[1][2])
    nz = float(beaker_rot[2][2])
    upright_cos = nz
    if head_m <= 0.0 or nz <= 1e-6:
        return False, 0.0, nozzle_world, float("inf")

    d_norm = hypot(float(jet_dir_xy[0]), float(jet_dir_xy[1]))
    if d_norm <= 1e-12:
        return False, 0.0, nozzle_world, float("inf")
    dx = float(jet_dir_xy[0]) / d_norm
    dy = float(jet_dir_xy[1]) / d_norm

    rim_center = (
        float(beaker_pos[0]) + nx * beaker_height_m,
        float(beaker_pos[1]) + ny * beaker_height_m,
        float(beaker_pos[2]) + nz * beaker_height_m,
    )
    v0 = torricelli_exit_speed(head_m)

    # Solve (p(t) - rim_center) . n = 0 where p(t) = p0 + (v0*dx*t, v0*dy*t, -0.5*g*t^2)
    # A*t^2 + B*t + C = 0 with A = -0.5*g*nz < 0
    a_coef = -0.5 * GRAVITY_M_S2 * nz
    b_coef = v0 * (dx * nx + dy * ny)
    c_coef = (
        (float(nozzle_world[0]) - rim_center[0]) * nx
        + (float(nozzle_world[1]) - rim_center[1]) * ny
        + (float(nozzle_world[2]) - rim_center[2]) * nz
    )
    disc = b_coef * b_coef - 4.0 * a_coef * c_coef
    if disc < 0.0:
        return False, 0.0, nozzle_world, float("inf")

    # Since a_coef < 0, t_down = (-b_coef - sqrt(disc)) / (2 * a_coef) is the root with
    # p'(t) . n = b_coef + 2*a_coef*t = -sqrt(disc) <= 0 (entering from above the rim plane).
    sq = sqrt(disc)
    t_down = (-b_coef - sq) / (2.0 * a_coef)
    if t_down <= 0.0:
        return False, 0.0, nozzle_world, float("inf")

    drop_at_hit = 0.5 * GRAVITY_M_S2 * t_down * t_down
    if drop_at_hit <= 0.01:
        return False, 0.0, nozzle_world, float("inf")

    range_m = v0 * t_down
    hit_x = float(nozzle_world[0]) + dx * range_m
    hit_y = float(nozzle_world[1]) + dy * range_m
    hit_z = float(nozzle_world[2]) - drop_at_hit
    hit_point = (hit_x, hit_y, hit_z)

    # hit_point lies on the rim plane, so Euclidean distance to rim_center is the exact in-plane radius
    ox = hit_x - rim_center[0]
    oy = hit_y - rim_center[1]
    oz = hit_z - rim_center[2]
    offset = sqrt(ox * ox + oy * oy + oz * oz)
    caught = upright_cos >= min_upright_cos and offset <= catch_radius_m
    return caught, range_m, hit_point, offset


def parabolic_jet_mesh_points(
    nozzle_local: tuple[float, float, float],
    head_m: float,
    z_end_local: float,
    open_fraction: float,
    *,
    n_ring: int = JET_RING_SIDES,
    n_seg: int = JET_SEGMENTS,
    base_radius_m: float = 0.0044,
    gravity_m_s2: float = GRAVITY_M_S2,
    y_min_clamp_local: float | None = None,
    z_rim_clamp_local: float | None = None,
) -> list[tuple[float, float, float]]:
    """Build 402-vertex curved parabolic water jet tube in water_tank local coordinates.

    Jet exits nozzle along local -Y with Torricelli speed v0 = sqrt(2 g h) and
    thins smoothly under gravity by continuity r(t) = r0 * sqrt(v0 / |v(t)|).
    When caught inside the beaker, the stream deflects vertically along the inner
    glass wall below ``z_rim_clamp_local`` so it never clips outside the glass.
    """
    nx, ny, nz = nozzle_local
    drop_z = max(0.015, nz - z_end_local)
    v0 = max(0.10, torricelli_exit_speed(head_m, gravity_m_s2))
    t_end = sqrt(2.0 * drop_z / gravity_m_s2)
    r0 = base_radius_m * max(0.35, sqrt(max(0.0, min(1.0, open_fraction))))

    cos_t = [cos(2.0 * pi * i / n_ring) for i in range(n_ring)]
    sin_t = [sin(2.0 * pi * i / n_ring) for i in range(n_ring)]

    def _spine(t: float) -> tuple[float, float, float, float]:
        cy = ny - v0 * t
        cz = nz - 0.5 * gravity_m_s2 * t * t
        vy = -v0
        vz = -gravity_m_s2 * t
        if (
            y_min_clamp_local is not None
            and z_rim_clamp_local is not None
            and cz <= z_rim_clamp_local
            and cy < y_min_clamp_local
        ):
            cy = y_min_clamp_local
            vy = -0.05 * v0
        return cy, cz, vy, vz

    points: list[tuple[float, float, float]] = []
    start_center = (nx, ny, nz)
    ey, ez, _, _ = _spine(t_end)
    end_center = (nx, ey, ez)

    for k in range(n_seg + 1):
        t = (k / n_seg) * t_end
        cy, cz, vy, vz = _spine(t)
        speed = hypot(vy, vz)
        ty = vy / speed
        tz = vz / speed
        wy = -tz
        wz = ty
        radius = r0 * sqrt(v0 / max(v0, hypot(v0, gravity_m_s2 * t)))
        for i in range(n_ring):
            ct, st = cos_t[i], sin_t[i]
            points.append((nx + radius * ct, cy + radius * st * wy, cz + radius * st * wz))

    points.append(start_center)
    points.append(end_center)
    return points


def collapsed_jet_mesh_points(
    nozzle_local: tuple[float, float, float],
    *,
    n_ring: int = JET_RING_SIDES,
    n_seg: int = JET_SEGMENTS,
) -> list[tuple[float, float, float]]:
    """Return finite collapsed vertices inside the nozzle when the jet is shut off."""
    return [nozzle_local] * (n_ring * (n_seg + 1) + 2)


@dataclass
class JetPhysicsState:
    tank_head_m: float
    beaker_volume_ml: float = 0.0
    spilled_ml: float = 0.0
    total_drained_ml: float = 0.0
    plug_displacement_m: float = 0.0
    max_plug_displacement_m: float = 0.0
    plug_was_opened: bool = False
    plug_reclosed: bool = False
    jet_active: bool = False
    jet_catching: bool = False
    jet_range_m: float = 0.0
    min_catch_range_m: float | None = None
    max_catch_range_m: float | None = None
    min_catch_beaker_x_m: float | None = None
    max_catch_beaker_x_m: float | None = None
    min_catch_beaker_y_m: float | None = None
    max_catch_beaker_y_m: float | None = None
    last_hit_world: tuple[float, float, float] = (0.0, 0.0, 0.805)
    failure_reason: str | None = None

    @property
    def jet_range_shift_m(self) -> float:
        if self.min_catch_range_m is None or self.max_catch_range_m is None:
            return 0.0
        return max(0.0, self.max_catch_range_m - self.min_catch_range_m)

    @property
    def beaker_catch_shift_m(self) -> float:
        if (
            self.min_catch_beaker_x_m is None
            or self.max_catch_beaker_x_m is None
            or self.min_catch_beaker_y_m is None
            or self.max_catch_beaker_y_m is None
        ):
            return 0.0
        return hypot(
            self.max_catch_beaker_x_m - self.min_catch_beaker_x_m,
            self.max_catch_beaker_y_m - self.min_catch_beaker_y_m,
        )


class DexterousJetTask(BaseTask):
    task_id = "DX-JET-01"
    use_paired_state_snapshot = True
    instruction = instruction_template("DX-JET-01")
    required_arm_ids = ("left", "right")
    config_fields = frozenset(
        {
            "entities",
            "arm_ids",
            "initial_head_m",
            "initial_head_range_m",
            "beaker_jitter_xy_m",
            "tank_area_m2",
            "tank_floor_local_z_m",
            "tank_orifice_local_z_m",
            "nozzle_tip_local_y_m",
            "effective_orifice_area_m2",
            "plug_open_threshold_m",
            "plug_full_open_m",
            "plug_closed_threshold_m",
            "plug_opened_confirm_m",
            "beaker_inner_radius_m",
            "beaker_height_m",
            "beaker_floor_m",
            "catch_radius_m",
            "target_volume_ml",
            "target_min_ml",
            "target_max_ml",
            "max_volume_ml",
            "max_spill_ml",
            "min_range_shift_m",
            "min_beaker_shift_m",
            "settled_speed_m_s",
            "settled_max_z_m",
            "required_dwell_s",
            "visual_hz",
            "timeout_s",
        }
    )

    def __init__(self, config):
        self.config = config
        self.validate_config()
        self.sample_episode(self.configured_seed)

    def validate_config(self):
        super().validate_config()
        cfg = self.config
        if tuple(cfg.arm_ids) != self.required_arm_ids:
            raise ValueError("DX-JET-01 requires explicit left and right arms")
        for key in (
            "initial_head_m",
            "tank_area_m2",
            "effective_orifice_area_m2",
            "beaker_inner_radius_m",
            "beaker_height_m",
            "catch_radius_m",
            "target_volume_ml",
            "max_volume_ml",
            "max_spill_ml",
            "visual_hz",
        ):
            val = float(cfg[key])
            try:
                as_float(val, key, positive=True)
            except ValueError:
                raise ValueError(f"{key} must be finite and positive") from None
        if not (
            0.0 < cfg.plug_closed_threshold_m < cfg.plug_open_threshold_m < cfg.plug_full_open_m
        ):
            raise ValueError("plug thresholds must satisfy 0 < closed < open < full_open")
        if not (
            0.0
            < cfg.target_min_ml
            <= cfg.target_volume_ml
            <= cfg.target_max_ml
            <= cfg.max_volume_ml
        ):
            raise ValueError("volume thresholds must be monotonically ordered")

    def sample_episode(self, seed):
        self.begin_episode(seed)
        defs = configured_entities(self.task_id, self.config.entities)
        jitter = self.config.get("beaker_jitter_xy_m")
        dx, dy = sample_xy_jitter(self.rng, jitter) if jitter is not None else (0.0, 0.0)
        head_range = self.config.get("initial_head_range_m")
        if head_range is not None and int(seed) != 0:
            initial_head_m = float(self.rng.uniform(float(head_range[0]), float(head_range[1])))
        else:
            initial_head_m = float(self.config.initial_head_m)
        if dx != 0.0 or dy != 0.0:
            defs = tuple(
                replace(
                    entity,
                    position=(
                        float(entity.position[0]) + dx,
                        float(entity.position[1]) + dy,
                        float(entity.position[2]),
                    ),
                )
                if entity.entity_id in {"beaker", "coaster_pad"}
                else entity
                for entity in defs
            )
        self.definitions = defs
        self._sampled_initial_head_m = initial_head_m
        self.sampled = {
            "seed": int(seed),
            "initial_head_m": round(initial_head_m, 5),
            "target_volume_ml": float(self.config.target_volume_ml),
            "beaker_offset_xy_m": [round(dx, 5), round(dy, 5)],
        }
        self._clear()

    def _clear(self):
        cfg = self.config
        self._initial_head_m = float(getattr(self, "_sampled_initial_head_m", cfg.initial_head_m))
        self._tank_area_m2 = float(cfg.tank_area_m2)
        self._tank_floor_local_z_m = float(cfg.tank_floor_local_z_m)
        self._tank_orifice_local_z_m = float(cfg.tank_orifice_local_z_m)
        self._nozzle_tip_local_y_m = float(cfg.nozzle_tip_local_y_m)
        self._effective_orifice_area_m2 = float(cfg.effective_orifice_area_m2)
        self._plug_open_threshold_m = float(cfg.plug_open_threshold_m)
        self._plug_full_open_m = float(cfg.plug_full_open_m)
        self._plug_closed_threshold_m = float(cfg.plug_closed_threshold_m)
        self._plug_opened_confirm_m = min(
            float(cfg.plug_opened_confirm_m), float(cfg.plug_open_threshold_m)
        )
        self._beaker_inner_radius_m = float(cfg.beaker_inner_radius_m)
        self._beaker_height_m = float(cfg.beaker_height_m)
        self._beaker_floor_m = float(cfg.beaker_floor_m)
        self._catch_radius_m = float(cfg.catch_radius_m)
        self._target_min_ml = 180.0
        self._target_max_ml = 220.0
        self._max_volume_ml = max(float(cfg.max_volume_ml), 250.0)
        self._max_spill_ml = max(float(cfg.max_spill_ml), 55.0)
        self._min_range_shift_m = float(cfg.min_range_shift_m)
        self._settled_speed_m_s = float(cfg.settled_speed_m_s)
        self._settled_max_z_m = float(cfg.settled_max_z_m)
        self._required_dwell_s = float(cfg.required_dwell_s)
        self._visual_dt_s = 1.0 / float(cfg.visual_hz)
        self.phys = JetPhysicsState(tank_head_m=self._initial_head_m)
        self._pending_substeps = 0
        self._tipped_s = 0.0
        self.success_since: float | None = None
        self._substep_terminal: TaskResult | None = None
        self._decimated = False
        self.next_visual_s: float = 0.0
        self.phase: str = "ready"
        self._last_tank_key: tuple | None = None
        self._last_beaker_key: tuple | None = None
        self._last_jet_active: bool | None = None
        self._last_splash_active: bool | None = None
        self._last_puddle_active: bool | None = None
        self._last_display_key: tuple | None = None
        self._last_display_parts: dict[str, tuple] = {}

    def _min_beaker_shift_m(self) -> float:
        cfg = self.config
        val = (
            cfg.get("min_beaker_shift_m", None)
            if hasattr(cfg, "get")
            else getattr(cfg, "min_beaker_shift_m", None)
        )
        if val is not None:
            return float(val)
        return float(cfg.min_range_shift_m) * 0.75

    @staticmethod
    def _robot_contact_n(entity_state) -> float:
        # The object-wide net force includes the tray's support reaction.
        per_arm = contact_forces_by_arm(entity_state)
        rows = (entity_state.get("contact_force_n") or {}, *per_arm.values())
        return max(
            float(row.get(key, 0.0) or 0.0)
            for row in rows
            for key in ("left_finger_n", "right_finger_n", "hand_n", "hand_total_n", "robot_n")
        )

    @staticmethod
    def _support_contact_ok(beaker_state) -> bool:
        scf = beaker_state.get("support_contact_n") or beaker_state.get("support_contact_force_n")
        if scf:
            # The beaker also reports contact with the drip tray and the table.
            pad_n = float(scf.get("coaster_pad") or 0.0)
            return isfinite(pad_n) and pad_n > 0.1
        cf = beaker_state.get("contact_force_n")
        if cf and "net_contact_n" in cf:
            net = float(cf["net_contact_n"] or 0.0)
            return isfinite(net) and net > 0.1
        return True

    def _beaker_supported_and_settled(self, beaker_state) -> bool:
        cfg = self.config
        b_pos = beaker_state["position"]
        b_speed = sqrt(sum(float(v) ** 2 for v in beaker_state.get("velocity", (0.0, 0.0, 0.0))))
        if b_speed > float(cfg.settled_speed_m_s) or not (
            0.795 <= float(b_pos[2]) <= float(cfg.settled_max_z_m)
        ):
            return False
        return self._support_contact_ok(beaker_state)

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)

    def reset(self, context, rng):
        self._clear()
        for entity in self.definitions:
            if entity.role in {"movable", "mechanism"}:
                ori = tuple(entity.parameters.get("initial_orientation_wxyz", (1.0, 0.0, 0.0, 0.0)))
                context.set_initial_pose(entity.entity_id, entity.position, ori)

    def _nozzle_world(self, state) -> tuple[float, float, float]:
        tank_pos = state["entities"]["water_tank"]["position"]
        return (
            float(tank_pos[0]),
            float(tank_pos[1]) + float(self.config.nozzle_tip_local_y_m),
            float(tank_pos[2]) + float(self.config.tank_orifice_local_z_m),
        )

    def update(self, state, dt):
        # Advance from the opening snapshot once. Inner snapshots supply the
        # remaining steps; the last snapshot opens the next control interval.
        count = getattr(self, "_ruabench_decimated_substeps", 1)
        if self._substep_terminal is not None:
            return ()
        self._decimated = count > 1
        self._pending_substeps = count - 1
        return self._advance_jet(state, dt / count, visual=True)

    def step_substep_events(self, scene, dt, sim_time_s):
        if self._pending_substeps <= 0 or self._substep_terminal is not None:
            return
        self._pending_substeps -= 1
        state = scene.read_substep_state(
            _SCORE_ENTITIES,
            dt,
            sim_time_s,
            joints=(("orifice_plug", "displacement_m"),),
        )
        # The post-step snapshot is graded before it drives the next
        # integration. A deadline here must precede a later tip or dwell.
        if self.phase in {"failed", "complete"} or self._timed_out(sim_time_s):
            self._substep_terminal = self._score_snapshot(state)
            return
        self._advance_jet(state, dt, visual=False)

    def begin_score_window(self, length):
        if self._substep_terminal is not None:
            return None
        budget, idx = self._pending_substeps, 0
        pred_opened, prev_q = self.phys.plug_was_opened, self.phys.plug_displacement_m
        static_tank_pos, use_native = None, None

        def observe(scene, dt, now):
            nonlocal idx, pred_opened, prev_q, static_tank_pos, use_native
            if idx >= budget:
                idx += 1
                return None
            if use_native is None:
                use_native = False
                if hasattr(scene, "get"):
                    try:
                        b_obj, p_obj = scene.get("beaker"), scene.get("orifice_plug")
                        scene.get("water_tank")
                    except KeyError:
                        b_obj = p_obj = None
                    use_native = bool(
                        getattr(b_obj, "body", None) is not None
                        and getattr(p_obj, "body", None) is not None
                        and hasattr(b_obj, "read_substep_kinematics")
                        and hasattr(b_obj, "read_substep_contacts")
                        and hasattr(p_obj, "read_substep_displacement")
                        and hasattr(p_obj, "read_substep_contact_force")
                    )
            if use_native:
                ox, oy, oz = getattr(getattr(scene, "loader", None), "offset", (0.0, 0.0, 0.0))
                t_obj = scene.get("water_tank")
                if static_tank_pos is not None:
                    tank_pos = static_tank_pos
                elif getattr(t_obj, "body", True) is None:
                    tp = t_obj.get_state()["position"]
                    tank_pos = static_tank_pos = (
                        float(tp[0]) - ox,
                        float(tp[1]) - oy,
                        float(tp[2]) - oz,
                    )
                else:
                    tp = t_obj.read_substep_kinematics(dt)[0]
                    tank_pos = (float(tp[0]) - ox, float(tp[1]) - oy, float(tp[2]) - oz)
                p_obj, b_obj = scene.get("orifice_plug"), scene.get("beaker")
                q_plug = max(0.0, float(p_obj.read_substep_displacement(dt)[0]))
                bp, _, b_rot, b_vel, _ = b_obj.read_substep_kinematics(dt)
                b_pos = (float(bp[0]) - ox, float(bp[1]) - oy, float(bp[2]) - oz)
                if q_plug > self._plug_open_threshold_m:
                    pred_opened = True
                closed_thr = self._plug_closed_threshold_m
                if pred_opened and (q_plug <= closed_thr or prev_q <= closed_thr):
                    robot = getattr(scene, "_substep_robot_contacts", None)
                    b_cf, b_sup = b_obj.read_substep_contacts(robot)
                    sup_n = {k: hypot(*v) for k, v in b_sup.items()} if b_sup else None
                    sup_ok = self._support_contact_ok(
                        {"support_contact_n": sup_n, "contact_force_n": b_cf}
                    )
                    b_rob = self._robot_contact_n({"contact_force_n": b_cf})
                    p_rob = self._robot_contact_n(
                        {"contact_force_n": p_obj.read_substep_contact_force(robot)}
                    )
                    hands_clear = max(b_rob, p_rob) <= 0.50
                else:
                    sup_ok, hands_clear = True, True
            else:
                ents = scene.read_substep_state(
                    _SCORE_ENTITIES, dt, now, joints=(("orifice_plug", "displacement_m"),)
                )["entities"]
                beaker, plug = ents["beaker"], ents["orifice_plug"]
                tank_pos = tuple(float(v) for v in ents["water_tank"]["position"])
                q_plug = max(0.0, float(plug.get("displacement_m", 0.0)))
                b_pos = tuple(float(v) for v in beaker["position"])
                b_rot = tuple(tuple(float(v) for v in row) for row in beaker["rotation"])
                b_vel = tuple(float(v) for v in beaker.get("velocity", (0.0, 0.0, 0.0)))
                sup_ok = self._support_contact_ok(beaker)
                hands_clear = (
                    max(self._robot_contact_n(beaker), self._robot_contact_n(plug)) <= 0.50
                )
                if q_plug > self._plug_open_threshold_m:
                    pred_opened = True
            prev_q = q_plug
            idx += 1
            return (float(now), tank_pos, q_plug, b_pos, b_rot, b_vel, sup_ok, hands_clear)

        return ScoreWindow(self, length, observe, self._jet_window)

    def _jet_window(self, frames, dt):
        valid = [f for f in frames if f is not None]
        if not valid or self._substep_terminal is not None:
            return
        cfg, n = self.config, len(valid)
        q_arr = np.fromiter((f[2] for f in valid), dtype=np.float64, count=n)
        open_thr = float(cfg.plug_open_threshold_m)
        span = max(1e-6, float(cfg.plug_full_open_m) - open_thr)
        alpha_arr = np.where(q_arr <= open_thr, 0.0, np.minimum(1.0, (q_arr - open_thr) / span))
        upright_arr = np.fromiter((f[4][2][2] for f in valid), dtype=np.float64, count=n) >= cos(
            radians(30.0)
        )
        z_arr = np.fromiter((f[3][2] for f in valid), dtype=np.float64, count=n)
        v_arr = np.asarray([f[5] for f in valid], dtype=np.float64)
        kin_settled = (
            (z_arr >= 0.795)
            & (z_arr <= float(cfg.settled_max_z_m))
            & (np.sqrt((v_arr * v_arr).sum(axis=1)) <= float(cfg.settled_speed_m_s))
        )
        for k, f in enumerate(valid):
            if self._pending_substeps <= 0 or self._substep_terminal is not None:
                break
            self._pending_substeps -= 1
            now, tank_pos, q_plug, b_pos, b_rot, b_vel, sup_ok, hands_clear = f
            if self.phase in {"failed", "complete"} or self._timed_out(now):
                beaker_d = {
                    "position": b_pos,
                    "rotation": b_rot,
                    "velocity": b_vel,
                    "support_contact_n": {"coaster_pad": 1.0 if sup_ok else 0.0},
                    "contact_force_n": {"robot_n": 0.0 if hands_clear else 1.0},
                }
                plug_d = {"displacement_m": q_plug, "contact_force_n": {"robot_n": 0.0}}
                ents = {
                    "water_tank": {"position": tank_pos},
                    "beaker": beaker_d,
                    "orifice_plug": plug_d,
                }
                self._substep_terminal = self._score_snapshot({"sim_time_s": now, "entities": ents})
                break
            settled = bool(kin_settled[k]) and sup_ok
            alpha, upright = float(alpha_arr[k]), bool(upright_arr[k])
            pre = (now, tank_pos, q_plug, b_pos, b_rot, settled, hands_clear, alpha, upright)
            self._advance_jet(None, dt, visual=False, _pre=pre)

    def _advance_jet(self, state, dt, *, visual, _pre=None):
        cfg = self.config
        p = self.phys
        if _pre is None:
            now = float(state["sim_time_s"])
            beaker, plug = state["entities"]["beaker"], state["entities"]["orifice_plug"]
            q_plug = max(0.0, float(plug.get("displacement_m", 0.0)))
            nozzle_w = self._nozzle_world(state)
            b_pos = tuple(float(v) for v in beaker["position"])
            b_rot = beaker["rotation"]
            alpha = plug_open_fraction(
                q_plug, float(cfg.plug_open_threshold_m), float(cfg.plug_full_open_m)
            )
            b_upright = float(b_rot[2][2]) >= cos(radians(30.0))
            settled = self._beaker_supported_and_settled(beaker)
            hands_clear = max(self._robot_contact_n(beaker), self._robot_contact_n(plug)) <= 0.50
        else:
            now, tank_pos, q_plug, b_pos, b_rot, settled, hands_clear, alpha, b_upright = _pre
            nozzle_w = (
                float(tank_pos[0]),
                float(tank_pos[1]) + float(cfg.nozzle_tip_local_y_m),
                float(tank_pos[2]) + float(cfg.tank_orifice_local_z_m),
            )
        p.plug_displacement_m = q_plug
        if q_plug > p.max_plug_displacement_m:
            p.max_plug_displacement_m = q_plug
        if q_plug > self._plug_open_threshold_m:
            p.plug_was_opened = True
        if p.plug_was_opened and q_plug <= self._plug_closed_threshold_m:
            p.plug_reclosed = True

        # 1. Beaker tilt spill check (using shared cylindrical capacity geometry)
        if p.beaker_volume_ml > 0.0:
            inner_h = max(0.01, float(cfg.beaker_height_m) - float(cfg.beaker_floor_m))
            retained_ml = cylindrical_retained_capacity_ml(
                b_rot, radius=float(cfg.beaker_inner_radius_m), height=inner_h
            )
            if p.beaker_volume_ml > retained_ml:
                tilt_loss = p.beaker_volume_ml - retained_ml
                p.spilled_ml += tilt_loss
                p.beaker_volume_ml = retained_ml
        if float(b_rot[2][2]) < 0.70:
            self._tipped_s += float(dt)
            if self._tipped_s >= 0.5 - 1e-9 and p.failure_reason is None:
                p.failure_reason = "beaker_tipped"
        else:
            self._tipped_s = 0.0

        # 2. Live Torricelli orifice draining & parabola catch/spill check
        if alpha > 0.0 and p.tank_head_m > 1e-5:
            p.jet_active = True
            head_mid = p.tank_head_m
            new_head, dv_ml = torricelli_drain_step(
                p.tank_head_m,
                float(dt),
                tank_area_m2=float(cfg.tank_area_m2),
                effective_orifice_area_m2=float(cfg.effective_orifice_area_m2),
                open_fraction=alpha,
            )
            p.tank_head_m = new_head
            p.total_drained_ml += dv_ml
            caught, range_m, hit_w, _offset = parabola_beaker_intersection(
                nozzle_w,
                (0.0, -1.0),
                0.5 * (head_mid + new_head),
                b_pos,
                b_rot,
                beaker_height_m=float(cfg.beaker_height_m),
                catch_radius_m=float(cfg.catch_radius_m),
                min_upright_cos=cos(radians(40.0)),
            )
            p.jet_catching = caught
            p.jet_range_m = range_m
            p.last_hit_world = hit_w
            if caught:
                inner_h = max(0.01, float(cfg.beaker_height_m) - float(cfg.beaker_floor_m))
                capacity_ml = pi * float(cfg.beaker_inner_radius_m) ** 2 * inner_h * 1e6
                room_ml = max(0.0, capacity_ml - p.beaker_volume_ml)
                added = min(dv_ml, room_ml)
                p.beaker_volume_ml += added
                p.spilled_ml += max(0.0, dv_ml - added)
                if added > 0.0:
                    if p.min_catch_range_m is None or range_m < p.min_catch_range_m:
                        p.min_catch_range_m = range_m
                    if p.max_catch_range_m is None or range_m > p.max_catch_range_m:
                        p.max_catch_range_m = range_m
                    bx, by = b_pos[0], b_pos[1]
                    if p.min_catch_beaker_x_m is None or bx < p.min_catch_beaker_x_m:
                        p.min_catch_beaker_x_m = bx
                    if p.max_catch_beaker_x_m is None or bx > p.max_catch_beaker_x_m:
                        p.max_catch_beaker_x_m = bx
                    if p.min_catch_beaker_y_m is None or by < p.min_catch_beaker_y_m:
                        p.min_catch_beaker_y_m = by
                    if p.max_catch_beaker_y_m is None or by > p.max_catch_beaker_y_m:
                        p.max_catch_beaker_y_m = by
            else:
                p.spilled_ml += dv_ml
                # Compute impact on drip tray for visual rendering
                tray_drop = max(0.015, nozzle_w[2] - 0.805)
                tray_range = torricelli_horizontal_range(0.5 * (head_mid + new_head), tray_drop)
                p.last_hit_world = (nozzle_w[0], nozzle_w[1] - tray_range, 0.805)
        else:
            p.jet_active = False
            p.jet_catching = False
            p.jet_range_m = 0.0

        # 3. Hard failure checks
        if p.failure_reason is None:
            if p.spilled_ml > self._max_spill_ml:
                p.failure_reason = "excessive_spill"
            elif p.beaker_volume_ml > self._max_volume_ml:
                p.failure_reason = "beaker_overfilled"

        # 4. Phase tracking & success dwell (require both hands cleanly released <= 0.5 N)
        in_target_vol = self._target_min_ml <= p.beaker_volume_ml <= self._target_max_ml

        if p.failure_reason is not None:
            self.phase = "failed"
            self.success_since = None
        elif (
            p.plug_was_opened
            and q_plug <= self._plug_closed_threshold_m
            and in_target_vol
            and p.spilled_ml <= self._max_spill_ml
            and b_upright
            and settled
            and hands_clear
        ):
            self.phase = "settling"
            if self.success_since is None:
                self.success_since = now
            if now - self.success_since >= self._required_dwell_s - 1e-9:
                self.phase = "complete"
        else:
            self.success_since = None
            if p.jet_active:
                self.phase = "catching" if p.jet_catching else "jet_spilling"
            elif p.plug_was_opened and q_plug <= float(cfg.plug_closed_threshold_m):
                self.phase = "releasing"
            else:
                self.phase = "positioning"

        if not visual or now < self.next_visual_s:
            return ()
        self.next_visual_s = now + 1.0 / float(cfg.visual_hz)
        return self.visual_commands(state)

    def visual_commands(self, state) -> tuple[VisualCommand, ...]:
        cfg = self.config
        p = self.phys
        tank_pos = state["entities"]["water_tank"]["position"]
        beaker = state["entities"]["beaker"]
        b_pos = beaker["position"]
        commands: list[VisualCommand] = []

        # 1. Descending tank water column & luminous meniscus (emit only on change)
        floor_z = self._tank_floor_local_z_m
        orifice_z = self._tank_orifice_local_z_m
        water_top_local = orifice_z + max(0.0, p.tank_head_m)
        water_depth = max(0.001, water_top_local - (floor_z + 0.0005))
        tank_key = (round(water_depth, 4), water_depth > 0.002)
        if tank_key != self._last_tank_key:
            self._last_tank_key = tank_key
            commands.append(
                VisualCommand(
                    "water_tank",
                    "TankWater",
                    opacity=0.78 if water_depth > 0.002 else 0.0,
                    translation=(0.0, 0.0, floor_z + 0.0005),
                    scale=(1.0, 1.0, water_depth),
                )
            )
            commands.append(
                VisualCommand(
                    "water_tank",
                    "TankMeniscus",
                    opacity=0.92 if water_depth > 0.002 else 0.0,
                    translation=(0.0, 0.0, water_top_local),
                    scale=(1.0, 1.0, 1.0),
                )
            )

        # 2. Rising beaker water & meniscus (emit only on change)
        beaker_area = pi * self._beaker_inner_radius_m**2
        fill_h = (p.beaker_volume_ml * 1e-6) / beaker_area
        beaker_floor = self._beaker_floor_m
        in_target = self._target_min_ml <= p.beaker_volume_ml <= self._target_max_ml
        if fill_h > 0.0008:
            beaker_key = ("on", round(fill_h, 4), in_target)
            if beaker_key != self._last_beaker_key:
                self._last_beaker_key = beaker_key
                commands.append(
                    VisualCommand(
                        "beaker",
                        "BeakerWater",
                        opacity=0.82,
                        translation=(0.0, 0.0, beaker_floor + 0.0005),
                        scale=(1.0, 1.0, fill_h),
                    )
                )
                commands.append(
                    VisualCommand(
                        "beaker",
                        "BeakerMeniscus",
                        color=(0.45, 0.98, 0.72) if in_target else (0.62, 0.92, 1.0),
                        emissive_color=(0.14, 0.42, 0.25) if in_target else (0.16, 0.36, 0.50),
                        opacity=0.94,
                        translation=(0.0, 0.0, beaker_floor + fill_h),
                        scale=(1.0, 1.0, 1.0),
                    )
                )
        else:
            beaker_key = ("off",)
            if beaker_key != self._last_beaker_key:
                self._last_beaker_key = beaker_key
                commands.append(
                    VisualCommand("beaker", "BeakerWater", opacity=0.0, scale=(1.0, 1.0, 0.0005))
                )
                commands.append(
                    VisualCommand("beaker", "BeakerMeniscus", opacity=0.0, scale=(1.0, 1.0, 1.0))
                )

        # 3. Live 402-vertex curved parabolic Torricelli jet stream & splash ripple
        nozzle_local = (0.0, float(cfg.nozzle_tip_local_y_m), orifice_z)
        alpha = plug_open_fraction(
            p.plug_displacement_m, float(cfg.plug_open_threshold_m), float(cfg.plug_full_open_m)
        )
        jet_on = bool(p.jet_active and alpha > 0.0 and p.tank_head_m > 1e-5)
        if jet_on:
            y_min_clamp = None
            z_rim_clamp = None
            if p.jet_catching:
                surface_world_z = float(b_pos[2]) + beaker_floor + max(0.004, fill_h)
                z_end_local = surface_world_z - float(tank_pos[2])
                beaker_y_local = float(b_pos[1]) - float(tank_pos[1])
                y_min_clamp = beaker_y_local - (float(cfg.beaker_inner_radius_m) - 0.006)
                z_rim_clamp = float(b_pos[2]) + float(cfg.beaker_height_m) - float(tank_pos[2])
            else:
                z_end_local = 0.005
            pts = parabolic_jet_mesh_points(
                nozzle_local,
                p.tank_head_m,
                z_end_local,
                alpha,
                y_min_clamp_local=y_min_clamp,
                z_rim_clamp_local=z_rim_clamp,
            )
            commands.append(
                VisualCommand(
                    "water_tank",
                    "JetStream",
                    opacity=0.88,
                    translation=(0.0, 0.0, 0.0),
                    scale=(1.0, 1.0, 1.0),
                    mesh_points=pts,
                )
            )
            self._last_jet_active = True
            if p.jet_catching:
                tip_y_local = float(pts[-1][1])
                beaker_x_local = float(b_pos[0]) - float(tank_pos[0])
                commands.append(
                    VisualCommand(
                        "water_tank",
                        "SplashRing",
                        opacity=0.85,
                        translation=(beaker_x_local, tip_y_local, z_end_local + 0.001),
                        scale=(1.0, 1.0, 1.0),
                    )
                )
                self._last_splash_active = True
            elif self._last_splash_active is not False:
                commands.append(
                    VisualCommand(
                        "water_tank", "SplashRing", opacity=0.0, scale=(0.001, 0.001, 0.001)
                    )
                )
                self._last_splash_active = False
        else:
            if self._last_jet_active is not False:
                commands.append(
                    VisualCommand(
                        "water_tank",
                        "JetStream",
                        opacity=0.0,
                        mesh_points=collapsed_jet_mesh_points(nozzle_local),
                    )
                )
                self._last_jet_active = False
            if self._last_splash_active is not False:
                commands.append(
                    VisualCommand(
                        "water_tank", "SplashRing", opacity=0.0, scale=(0.001, 0.001, 0.001)
                    )
                )
                self._last_splash_active = False

        # 4. Spill puddle on drip tray (invisible when spill < 0.5 mL)
        if p.spilled_ml >= 0.5:
            r_puddle = min(0.068, 0.014 + 0.009 * sqrt(p.spilled_ml))
            px = float(p.last_hit_world[0]) - float(tank_pos[0])
            py = float(p.last_hit_world[1]) - float(tank_pos[1])
            commands.append(
                VisualCommand(
                    "water_tank",
                    "SpillPuddle",
                    opacity=0.72,
                    translation=(px, py, 0.0046),
                    scale=(r_puddle, r_puddle, 1.0),
                )
            )
            self._last_puddle_active = True
        elif self._last_puddle_active is not False:
            commands.append(
                VisualCommand("water_tank", "SpillPuddle", opacity=0.0, scale=(0.001, 0.001, 1.0))
            )
            self._last_puddle_active = False

        # 5. Crisp 7-segment laboratory digital volume display (only emit on digit/color/bar change)
        if "volume_display" in state["entities"]:
            digits = f"{max(0.0, min(999.9, p.beaker_volume_ml)):05.1f}".replace(".", "")
            if p.failure_reason is not None or p.spilled_ml > float(cfg.max_spill_ml):
                color_mode = "fail"
                lit = (1.0, 0.14, 0.10)
                lit_em = (0.55, 0.05, 0.03)
            elif in_target:
                color_mode = "target"
                lit = (0.14, 0.98, 0.48)
                lit_em = (0.06, 0.55, 0.24)
            else:
                color_mode = "normal"
                lit = (0.18, 0.88, 1.0)
                lit_em = (0.08, 0.45, 0.58)
            bar_mask = tuple(p.beaker_volume_ml >= (b_idx + 1) * 20.0 - 8.0 for b_idx in range(10))
            display_key = (digits, color_mode, bar_mask)
            if display_key != self._last_display_key:
                self._last_display_key = display_key
                off = (0.035, 0.048, 0.058)
                off_em = (0.0, 0.0, 0.0)
                d_parts = self._last_display_parts
                for idx, ch in enumerate(digits):
                    active_segs = _SEVEN_SEG[int(ch)]
                    for seg in "abcdefg":
                        on = seg in active_segs
                        part = f"digit{idx}_{seg}"
                        pval = (lit, lit_em) if on else (off, off_em)
                        if d_parts.get(part) != pval:
                            d_parts[part] = pval
                            commands.append(
                                VisualCommand(
                                    "volume_display",
                                    part,
                                    color=pval[0],
                                    emissive_color=pval[1],
                                )
                            )
                dec_val = (lit, lit_em)
                if d_parts.get("decimal") != dec_val:
                    d_parts["decimal"] = dec_val
                    commands.append(
                        VisualCommand("volume_display", "decimal", color=lit, emissive_color=lit_em)
                    )
                for b_idx, bar_on in enumerate(bar_mask):
                    part = f"bar{b_idx}"
                    pval = (lit, lit_em) if bar_on else (off, off_em)
                    if d_parts.get(part) != pval:
                        d_parts[part] = pval
                        commands.append(
                            VisualCommand(
                                "volume_display",
                                part,
                                color=pval[0],
                                emissive_color=pval[1],
                            )
                        )

        return tuple(commands)

    def state_fields(self):
        p = self.phys
        return {
            "jet": {
                "phase": self.phase,
                "tank_head_m": p.tank_head_m,
                "volume_ml": p.beaker_volume_ml,
                "spilled_ml": p.spilled_ml,
                "plug_displacement_m": p.plug_displacement_m,
                "plug_was_opened": p.plug_was_opened,
                "plug_reclosed": p.plug_reclosed,
                "jet_active": p.jet_active,
                "jet_catching": p.jet_catching,
                "jet_range_m": p.jet_range_m,
                "jet_range_shift_m": p.jet_range_shift_m,
                "beaker_catch_shift_m": p.beaker_catch_shift_m,
                "failure_reason": p.failure_reason,
            }
        }

    def _timed_out(self, now):
        cfg = self.config
        timeout = (
            cfg.get("timeout_s", None) if hasattr(cfg, "get") else getattr(cfg, "timeout_s", None)
        )
        return timeout is not None and float(now) >= float(timeout)

    def evaluate(self, state):
        if self._substep_terminal is not None:
            return self._substep_terminal
        result = self._score_snapshot(state)
        if self._decimated and result.status != TaskStatus.RUNNING:
            self._substep_terminal = result
        return result

    @measured_progress
    def _score_snapshot(self, state):
        cfg = self.config
        p = self.phys
        beaker = state["entities"]["beaker"]
        b_pos = beaker["position"]
        b_rot = beaker["rotation"]
        bh = float(cfg.beaker_height_m)
        rim_x = float(b_pos[0]) + float(b_rot[0][2]) * bh
        rim_y = float(b_pos[1]) + float(b_rot[1][2]) * bh
        rim_z = float(b_pos[2]) + float(b_rot[2][2]) * bh
        tilt_rad = acos(max(-1.0, min(1.0, float(b_rot[2][2]))))
        metrics = {
            "volume_ml": round(p.beaker_volume_ml, 2),
            "spilled_ml": round(p.spilled_ml, 2),
            "total_drained_ml": round(p.total_drained_ml, 2),
            "tank_head_m": round(p.tank_head_m, 4),
            "plug_displacement_m": round(p.plug_displacement_m, 4),
            "max_plug_displacement_m": round(p.max_plug_displacement_m, 4),
            "plug_was_opened": bool(p.plug_was_opened),
            "plug_reclosed": bool(p.plug_reclosed),
            "jet_active": bool(p.jet_active),
            "jet_catching": bool(p.jet_catching),
            "jet_range_m": round(p.jet_range_m, 4),
            "jet_range_shift_m": round(p.jet_range_shift_m, 4),
            "beaker_catch_shift_m": round(p.beaker_catch_shift_m, 4),
            "min_catch_range_m": None
            if p.min_catch_range_m is None
            else round(p.min_catch_range_m, 4),
            "max_catch_range_m": None
            if p.max_catch_range_m is None
            else round(p.max_catch_range_m, 4),
            "beaker_x_m": round(float(b_pos[0]), 4),
            "beaker_y_m": round(float(b_pos[1]), 4),
            "beaker_z_m": round(float(b_pos[2]), 4),
            "rim_x_m": round(rim_x, 4),
            "rim_y_m": round(rim_y, 4),
            "rim_z_m": round(rim_z, 4),
            "beaker_tilt_deg": round(degrees(tilt_rad), 2),
            "phase": self.phase,
        }
        if p.failure_reason is not None:
            return TaskResult(TaskStatus.FAILURE, p.failure_reason, metrics)
        if self.phase == "complete":
            return TaskResult(TaskStatus.SUCCESS, "torricelli_jet_caught_and_plugged", metrics)
        if self._timed_out(state["sim_time_s"]):
            return TaskResult(TaskStatus.FAILURE, "timeout", metrics)
        return TaskResult(TaskStatus.RUNNING, self.phase, metrics)

    subtask_weights = {
        "valve_opened": 15,
        "volume_caught": 35,
        "jet_tracked": 20,
        "closed_and_returned": 20,
        "native": 10,
    }

    def subtask_progress(self, state, result) -> dict[str, tuple[float, float]]:
        """Subtask progress breakdown (weights sum to 90 < 100); failures preserve earned stages."""
        cfg = self.config
        p = self.phys

        valve_frac = 1.0 if (p.plug_was_opened and p.total_drained_ml > 0.0) else 0.0

        vol = p.beaker_volume_ml
        if vol <= 0.0 or vol >= 220.0:
            vol_frac = 0.0
        elif vol < 195.0:
            vol_frac = vol / 195.0
        elif vol <= 205.0:
            vol_frac = 1.0
        else:
            vol_frac = (220.0 - vol) / 15.0

        range_frac = max(
            0.0, min(1.0, p.jet_range_shift_m / max(1e-6, float(cfg.min_range_shift_m)))
        )
        beaker_frac = max(
            0.0, min(1.0, p.beaker_catch_shift_m / max(1e-6, self._min_beaker_shift_m()))
        )
        track_frac = min(range_frac, beaker_frac)

        beaker = state["entities"]["beaker"]
        plug = state["entities"]["orifice_plug"]
        b_rot = beaker["rotation"]
        b_upright = float(b_rot[2][2]) >= cos(radians(30.0))
        in_target_vol = 180.0 <= p.beaker_volume_ml <= 220.0
        settled = self._beaker_supported_and_settled(beaker)
        hands_clear = max(self._robot_contact_n(beaker), self._robot_contact_n(plug)) <= 0.50
        closed_now = p.plug_was_opened and p.plug_displacement_m <= self._plug_closed_threshold_m
        returned_frac = (
            1.0 if (closed_now and in_target_vol and b_upright and settled and hands_clear) else 0.0
        )

        return {
            "valve_opened": (15.0, valve_frac),
            "volume_caught": (35.0, vol_frac),
            "jet_tracked": (20.0, track_frac),
            "closed_and_returned": (20.0, returned_frac),
        }
