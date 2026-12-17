"""Loose-lid tea service. Only measured poses and contacts enter the scorer."""

from dataclasses import replace
from math import acos, degrees, exp, pi, radians, sin

import numpy as np

from ruabench.core.geom import xy_distance
from ruabench.core.language import instruction_template
from ruabench.core.state import local_prim_path
from ruabench.env.scene.scene_types import VisualCommand
from ruabench.task.base import ContinuousTask, TaskResult, TaskStatus
from ruabench.task.family.reactive_control.pour_tea.dexterous import pose
from ruabench.task.family.reactive_control.pour_tea.shared import CAPACITY as CAPACITY
from ruabench.task.family.reactive_control.pour_tea.shared import CUP_RADIUS as CUP_RADIUS
from ruabench.task.family.reactive_control.pour_tea.shared import CUP_RIM as CUP_RIM
from ruabench.task.family.reactive_control.pour_tea.shared import CUPS as CUPS
from ruabench.task.family.reactive_control.pour_tea.shared import LID_SEAT as LID_SEAT
from ruabench.task.family.reactive_control.pour_tea.shared import POT_DEPTH as POT_DEPTH
from ruabench.task.family.reactive_control.pour_tea.shared import POT_RADIUS as POT_RADIUS
from ruabench.task.family.reactive_control.pour_tea.shared import SPOUT as SPOUT
from ruabench.task.family.reactive_control.pour_tea.shared import holding_handle as holding_handle
from ruabench.task.family.reactive_control.pour_tea.shared import pressing_lid as pressing_lid
from ruabench.task.family.reactive_control.pour_tea.shared import service_grip as service_grip
from ruabench.task.shared.domain.dexterous import sample_xy_jitter
from ruabench.task.shared.dwell import continuous_hold
from ruabench.task.shared.liquids import cylindrical_retained_capacity_ml, ray_enters_cylinder
from ruabench.task.shared.scoring import fraction, measured_progress
from ruabench.task.shared.scoring.score_window import ScoreWindow


class TeaTask(ContinuousTask):
    task_id = "DX-TEA-01"
    use_paired_state_snapshot = True
    instruction = instruction_template("DX-TEA-01")
    required_arm_ids = ("left", "right")
    config_fields = ContinuousTask.config_fields | {
        "flow_ml_s",
        "steep_tau_s",
        "max_strength",
        "max_strength_spread",
        "volume_spread_ml",
        "spill_tolerance_ml",
        "residue_ml",
        "tea_group_jitter_xy_m",
    }

    def sample_episode(self, seed):
        super().sample_episode(seed)
        jitter = self.config.get("tea_group_jitter_xy_m")
        if jitter is None:
            return
        dx, dy = sample_xy_jitter(self.rng, jitter)
        group_ids = {"tray", "pot", "lid", "pot_rest", *CUPS}
        updated = []
        for entity in self.definitions:
            if entity.entity_id in group_ids:
                pos = (
                    float(entity.position[0]) + dx,
                    float(entity.position[1]) + dy,
                    float(entity.position[2]),
                )
                entity = replace(entity, position=pos)
                self.origins[entity.entity_id] = pos
            updated.append(entity)
        self.definitions = tuple(updated)
        self.sampled["tea_group_offset_xy_m"] = [round(dx, 5), round(dy, 5)]

    def reset_state(self):
        self.remaining = CAPACITY
        self.volumes = [0.0] * 3
        self.qualified_volumes = [0.0] * len(CUPS)
        self.solute = [0.0] * 3
        self.spilled = self.peak_tilt = self.qualified_ml = 0.0
        self.failure = ""
        self.visits = []
        self.qualified_visits = []
        self.next_visual = 0.0
        self._pending_substeps = 0
        self._lid_displaced_s = 0.0
        self._last_cup_heights = [None, None, None]
        self._last_stream_active = None
        cfg = self.config
        self._flow_ml_s = float(cfg.flow_ml_s)
        self._steep_tau_s = float(cfg.steep_tau_s)
        self._max_strength = float(cfg.max_strength)
        self._max_strength_spread = float(cfg.max_strength_spread)
        self._volume_spread_ml = max(float(cfg.volume_spread_ml), 10.0)
        self._spill_tolerance_ml = max(float(cfg.spill_tolerance_ml), 8.0)
        self._residue_ml = max(float(cfg.residue_ml), 10.0)

    def update(self, state, dt):
        count = getattr(self, "_ruabench_decimated_substeps", 1)
        self._pending_substeps = count - 1
        return self._advance_tea(state, dt / count, visual=True)

    def step_substep_events(self, scene, dt, sim_time_s):
        if self._pending_substeps <= 0 or self.failure:
            return
        self._pending_substeps -= 1
        # Dense evaluation judges the preceding pour before the next one starts.
        self.since, complete = continuous_hold(
            self.since, sim_time_s, self._ready(), self.config.required_dwell_s
        )
        if complete:
            return
        state = scene.read_substep_state(("pot", "lid", *CUPS), dt, sim_time_s, contacts=True)
        self._advance_tea(state, dt, visual=False)

    @staticmethod
    def _cyl_capacities_ml(z_rows, radius, height):
        nz = z_rows[:, 2]
        nxy = np.hypot(z_rows[:, 0], z_rows[:, 1])
        full = pi * radius * radius * height
        out = np.zeros(len(z_rows), dtype=np.float64)
        valid = nz > 1e-8
        if not valid.any():
            return out
        slope = np.zeros(len(z_rows), dtype=np.float64)
        slope[valid] = nxy[valid] / nz[valid]
        upright = valid & (slope < 1e-10)
        out[upright] = full * 1e6
        tilted = valid & ~upright
        if tilted.any():
            s = slope[tilted]
            limit = np.clip(height / s - radius, -radius, radius)
            root = np.sqrt(np.maximum(0.0, radius * radius - limit * limit))
            area = limit * root + radius * radius * (
                np.arcsin(np.clip(limit / radius, -1.0, 1.0)) + pi / 2.0
            )
            vol = (height - radius * s) * area + s * (2.0 / 3.0) * (root**3)
            out[tilted] = np.clip(vol, 0.0, full) * 1e6
        return out

    def begin_score_window(self, length):
        if self.failure:
            return None
        budget, idx = self._pending_substeps, 0
        initial_remaining = self.remaining
        use_native = None

        def observe(scene, dt, now):
            nonlocal idx, use_native
            if idx >= budget:
                idx += 1
                return None
            if use_native is None:
                use_native = False
                if hasattr(scene, "get"):
                    try:
                        pot_obj = scene.get("pot")
                        lid_obj = scene.get("lid")
                        cup_objs = tuple(scene.get(name) for name in CUPS)
                    except KeyError:
                        pot_obj = lid_obj = None
                        cup_objs = ()
                    use_native = bool(
                        getattr(pot_obj, "body", None) is not None
                        and hasattr(pot_obj, "read_substep_kinematics")
                        and getattr(lid_obj, "body", None) is not None
                        and hasattr(lid_obj, "read_substep_kinematics")
                        and hasattr(lid_obj, "read_substep_support_contact")
                        and cup_objs
                        and all(
                            getattr(c, "body", None) is not None
                            and hasattr(c, "read_substep_kinematics")
                            for c in cup_objs
                        )
                    )
            if use_native:
                loader = getattr(scene, "loader", None)
                ox, oy, oz = getattr(loader, "offset", (0.0, 0.0, 0.0))
                pot_obj = scene.get("pot")
                lid_obj = scene.get("lid")
                pp, pot_q, pot_r, _, _ = pot_obj.read_substep_kinematics(dt)
                pot_pos = (float(pp[0]) - ox, float(pp[1]) - oy, float(pp[2]) - oz)
                lp, lid_q, _, _, _ = lid_obj.read_substep_kinematics(dt)
                lid_pos = (float(lp[0]) - ox, float(lp[1]) - oy, float(lp[2]) - oz)
                cups = []
                for name in CUPS:
                    cp, _, cr, _, _ = scene.get(name).read_substep_kinematics(dt)
                    cups.append(((float(cp[0]) - ox, float(cp[1]) - oy, float(cp[2]) - oz), cr))
                cups_t = tuple(cups)
                could_pour = (
                    initial_remaining > 0.0
                    and cylindrical_retained_capacity_ml(pot_r, radius=POT_RADIUS, height=POT_DEPTH)
                    < initial_remaining
                )
                grip_ok = False
                if could_pour:
                    robot = getattr(scene, "_substep_robot_contacts", None)
                    lid_pot_n = float(lid_obj.read_substep_support_contact("pot", robot))
                    cpairs = getattr(scene, "contact_pairs", None)
                    if lid_pot_n > 0.05 and cpairs is not None:
                        ns = getattr(loader, "namespace", None)
                        raw_pairs = cpairs.get_pairs()
                        pairs = (
                            [(local_prim_path(a, ns), local_prim_path(b, ns)) for a, b in raw_pairs]
                            if ns
                            else list(raw_pairs)
                        )
                        grip_ok = bool(
                            service_grip(
                                {
                                    "entities": {"lid": {"support_contact_n": {"pot": lid_pot_n}}},
                                    "contact_pairs": pairs,
                                }
                            )
                        )
            else:
                st = scene.read_substep_state(("pot", "lid", *CUPS), dt, now, contacts=True)
                objs = st["entities"]
                pot, lid = objs["pot"], objs["lid"]
                pot_pos = tuple(float(v) for v in pot["position"])
                pot_q = tuple(float(v) for v in pot["orientation_wxyz"])
                pot_r = tuple(tuple(float(v) for v in row) for row in pot["rotation"])
                lid_pos = tuple(float(v) for v in lid["position"])
                lid_q = tuple(float(v) for v in lid["orientation_wxyz"])
                cups_t = tuple(
                    (
                        tuple(float(v) for v in objs[name]["position"]),
                        tuple(tuple(float(v) for v in row) for row in objs[name]["rotation"]),
                    )
                    for name in CUPS
                )
                grip_ok = bool(service_grip(st))
            idx += 1
            return (float(now), pot_pos, pot_q, pot_r, lid_pos, lid_q, cups_t, grip_ok)

        return ScoreWindow(self, length, observe, self._tea_window)

    def _tea_window(self, frames, dt):
        valid = [f for f in frames if f is not None]
        if not valid or self.failure:
            return
        m = len(valid)
        now_arr = np.fromiter((f[0] for f in valid), dtype=np.float64, count=m)
        pot_pos = np.asarray([f[1] for f in valid], dtype=np.float64)
        pot_q = np.asarray([f[2] for f in valid], dtype=np.float64)
        pot_rot = np.asarray([f[3] for f in valid], dtype=np.float64)
        lid_pos = np.asarray([f[4] for f in valid], dtype=np.float64)
        lid_q = np.asarray([f[5] for f in valid], dtype=np.float64)
        angles_deg = np.degrees(np.arccos(np.clip(pot_rot[:, 2, 2], -1.0, 1.0)))
        seat_pos = np.einsum("nji,nj->ni", pot_rot, lid_pos - pot_pos)
        pw, px, py, pz = pot_q[:, 0], pot_q[:, 1], pot_q[:, 2], pot_q[:, 3]
        lw, lx, ly, lz = lid_q[:, 0], lid_q[:, 1], lid_q[:, 2], lid_q[:, 3]
        qx = pw * lx - px * lw - py * lz + pz * ly
        qy = pw * ly + px * lz - py * lw - pz * lx
        lid_displaced = (
            (np.hypot(seat_pos[:, 0], seat_pos[:, 1]) > 0.030)
            | (np.abs(seat_pos[:, 2] - LID_SEAT[2]) > 0.030)
            | (qx * qx + qy * qy > sin(radians(35.0) / 2.0) ** 2)
        )
        pot_caps = self._cyl_capacities_ml(pot_rot[:, 2, :], POT_RADIUS, POT_DEPTH)
        strength_arr = 1.0 - np.exp(-now_arr / self._steep_tau_s)
        cup_caps = None
        if any(v > 0.0 for v in self.volumes) or bool(np.any(pot_caps < self.remaining)):
            cup_z = np.asarray([[c[1][2] for c in f[6]] for f in valid], dtype=np.float64)
            cup_caps = self._cyl_capacities_ml(
                cup_z.reshape(-1, 3), CUP_RADIUS, CUP_RIM - 0.005
            ).reshape(m, len(CUPS))
        cup_full_ml = pi * CUP_RADIUS**2 * (CUP_RIM - 0.005) * 1e6
        sx, sy, sz = SPOUT
        req_dwell = self.config.required_dwell_s
        for k, f in enumerate(valid):
            if self._pending_substeps <= 0 or self.failure:
                break
            self._pending_substeps -= 1
            now = f[0]
            self.since, complete = continuous_hold(self.since, now, self._ready(), req_dwell)
            if complete:
                break
            angle = float(angles_deg[k])
            if angle > self.peak_tilt:
                self.peak_tilt = angle
            if lid_displaced[k]:
                self._lid_displaced_s += dt
                if self._lid_displaced_s >= 0.5 - 1e-9:
                    self.failure = self.failure or "lid_displaced"
            else:
                self._lid_displaced_s = 0.0
            amount = min(self._flow_ml_s * dt, max(0.0, self.remaining - float(pot_caps[k])))
            self.remaining -= amount
            if amount > 0.0:
                pot_p, pot_r, cups, grip_ok = f[1], f[3], f[6], f[7]
                outlet = (
                    pot_p[0] + pot_r[0][0] * sx + pot_r[0][1] * sy + pot_r[0][2] * sz,
                    pot_p[1] + pot_r[1][0] * sx + pot_r[1][1] * sy + pot_r[1][2] * sz,
                    pot_p[2] + pot_r[2][0] * sx + pot_r[2][1] * sy + pot_r[2][2] * sz,
                )
                cup = next(
                    (
                        i
                        for i, (c_pos, c_rot) in enumerate(cups)
                        if ray_enters_cylinder(outlet, c_pos, c_rot, radius=CUP_RADIUS, rim=CUP_RIM)
                    ),
                    None,
                )
                captured = 0.0
                if cup is not None:
                    captured = min(amount, max(0.0, cup_full_ml - self.volumes[cup]))
                    self.volumes[cup] += captured
                    self.solute[cup] += captured * float(strength_arr[k])
                    if captured > 1e-6 and (not self.visits or self.visits[-1] != cup):
                        self.visits.append(cup)
                    if captured > 0 and grip_ok:
                        self.qualified_ml += captured
                        self.qualified_volumes[cup] += captured
                        if captured > 1e-6 and (
                            not self.qualified_visits or self.qualified_visits[-1] != cup
                        ):
                            self.qualified_visits.append(cup)
                self.spilled += amount - captured
            if cup_caps is not None:
                for i in range(len(CUPS)):
                    if self.volumes[i] <= 0.0:
                        continue
                    held = float(cup_caps[k, i])
                    if held < self.volumes[i]:
                        self.spilled += self.volumes[i] - held
                        self.solute[i] *= held / self.volumes[i]
                        self.qualified_volumes[i] *= held / self.volumes[i]
                        self.volumes[i] = held
            if self.spilled > self._spill_tolerance_ml:
                self.failure = self.failure or "tea_spilled"

    def _advance_tea(self, state, dt, *, visual):
        objs = state["entities"]
        pot, lid = objs["pot"], objs["lid"]
        vessel = pose(pot)
        rot = pot["rotation"]
        angle = degrees(acos(max(-1.0, min(1.0, rot[2][2]))))
        if angle > self.peak_tilt:
            self.peak_tilt = angle
        seat = pose(lid).relative_to(vessel)
        lid_tilt_sq = seat.orientation_wxyz[1] ** 2 + seat.orientation_wxyz[2] ** 2
        if (
            xy_distance(seat.position_m, (0.0, 0.0)) > 0.030
            or abs(seat.position_m[2] - LID_SEAT[2]) > 0.030
            or lid_tilt_sq > sin(radians(35.0) / 2.0) ** 2
        ):
            self._lid_displaced_s += dt
            if self._lid_displaced_s >= 0.5 - 1e-9:
                self.failure = self.failure or "lid_displaced"
        else:
            self._lid_displaced_s = 0.0
        capacity = cylindrical_retained_capacity_ml(rot, radius=POT_RADIUS, height=POT_DEPTH)
        amount = min(self._flow_ml_s * dt, max(0.0, self.remaining - capacity))
        self.remaining -= amount
        now = state["sim_time_s"]
        strength = 1 - exp(-now / self._steep_tau_s)
        outlet = None
        cup = None
        captured = 0.0
        if amount > 0.0:
            outlet = vessel.apply(SPOUT)
            cup = next(
                (
                    i
                    for i, name in enumerate(CUPS)
                    if ray_enters_cylinder(
                        outlet,
                        objs[name]["position"],
                        objs[name]["rotation"],
                        radius=CUP_RADIUS,
                        rim=CUP_RIM,
                    )
                ),
                None,
            )
            if cup is not None:
                captured = min(
                    amount,
                    max(0.0, pi * CUP_RADIUS**2 * (CUP_RIM - 0.005) * 1e6 - self.volumes[cup]),
                )
                self.volumes[cup] += captured
                self.solute[cup] += captured * strength
                if captured > 1e-6 and (not self.visits or self.visits[-1] != cup):
                    self.visits.append(cup)
                if captured > 0 and service_grip(state):
                    self.qualified_ml += captured
                    self.qualified_volumes[cup] += captured
                    if captured > 1e-6 and (
                        not self.qualified_visits or self.qualified_visits[-1] != cup
                    ):
                        self.qualified_visits.append(cup)
            self.spilled += amount - captured
        for i, name in enumerate(CUPS):
            if self.volumes[i] <= 0.0:
                continue
            held = cylindrical_retained_capacity_ml(
                objs[name]["rotation"], radius=CUP_RADIUS, height=CUP_RIM - 0.005
            )
            if held < self.volumes[i]:
                self.spilled += self.volumes[i] - held
                self.solute[i] *= held / self.volumes[i]
                self.qualified_volumes[i] *= held / self.volumes[i]
                self.volumes[i] = held
        if self.spilled > self._spill_tolerance_ml:
            self.failure = self.failure or "tea_spilled"
        if not visual or now < self.next_visual:
            return ()
        self.next_visual = now + 0.05
        commands = []
        inv_cup_area = 1e-6 / (pi * CUP_RADIUS**2)
        for i, (name, volume) in enumerate(zip(CUPS, self.volumes)):
            height = volume * inv_cup_area
            q_h = round(height, 5)
            if self._last_cup_heights[i] != q_h:
                self._last_cup_heights[i] = q_h
                commands.append(
                    VisualCommand(
                        name,
                        "Liquid",
                        translation=(0, 0, 0.005 + height / 2),
                        scale=(1, 1, max(0.0001, height / 0.002)),
                    )
                )
        if amount > 1e-6:
            if outlet is None:
                outlet = vessel.apply(SPOUT)
            length = max(
                0.0,
                outlet[2] - (objs[CUPS[cup]]["position"][2] + CUP_RIM if cup is not None else 0.80),
            )
        else:
            length = 0.0
        if amount > 1e-6 and length > 0.002:
            inv_v = vessel.inverse()
            w, x, y, z = inv_v.orientation_wxyz
            # World-down cylinder expressed in the moving pot's frame.
            center = inv_v.apply((outlet[0], outlet[1], outlet[2] - length / 2))
            commands.append(
                VisualCommand(
                    "pot",
                    "Stream",
                    translation=center,
                    orientation_wxyz=(w, x, y, z),
                    scale=(1, 1, length / 0.002),
                )
            )
            self._last_stream_active = True
        elif self._last_stream_active is not False:
            commands.append(VisualCommand("pot", "Stream", scale=(0.0001,) * 3))
            self._last_stream_active = False
        return tuple(commands)

    def state_fields(self):
        return {
            "tea": {
                "cup_ml": list(self.volumes),
                "remaining_ml": self.remaining,
                "spill_ml": self.spilled,
                "visits": list(self.visits),
            }
        }

    subtask_weights = {
        "qualified_pour": 35,
        "qualified_cups_filled": 35,
        "qualified_repeat_pours": 20,
        "native": 10,
    }

    def subtask_progress(self, state, result):
        target_total = 0.80 * CAPACITY
        return {
            "qualified_pour": (35, fraction(sum(self.volumes), target_total)),
            "qualified_cups_filled": (35, fraction(min(self.volumes), 32.0)),
            "qualified_repeat_pours": (20, fraction(self.qualified_ml, target_total)),
        }

    def _ready(self):
        return (
            self.remaining <= self._residue_ml
            and max(self.volumes) - min(self.volumes) <= self._volume_spread_ml
            and self.qualified_ml >= 0.80 * CAPACITY
        )

    @measured_progress
    def evaluate(self, state):
        strength = [s / v if v else 0.0 for s, v in zip(self.solute, self.volumes)]
        metrics = dict(zip((f"{cup}_ml" for cup in CUPS), self.volumes))
        for i, cup in enumerate(CUPS):
            metrics[cup + "_strength"] = strength[i]
            metrics[cup + "_visits"] = self.visits.count(i)
        metrics.update(
            remaining_ml=self.remaining,
            spill_ml=self.spilled,
            peak_tilt_deg=self.peak_tilt,
            strength_spread=max(strength) - min(strength),
            qualified_ml=self.qualified_ml,
        )
        if self.failure:
            return TaskResult(TaskStatus.FAILURE, self.failure, metrics)
        return self.held_success(state, self._ready(), "three_cups_evenly_drained", metrics)
