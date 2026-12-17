"""DX-TITRATE-01: dual-arm titration — one hand on the stopcock, the other swirls the flask.

Reuses the conserved burette process from L-TITRATE-01. The receiving flask starts under the tip
but is movable: titrant only counts while the flask catches under the outlet, and mixing speeds
up when a hand holds and swirls it. Success needs the green indicator band, a closed valve, and
the flask still held upright under the tip.
"""

from dataclasses import replace
from math import cos, hypot, isfinite, radians

from ruabench.core.config import as_float
from ruabench.core.geom import xyz_distance
from ruabench.core.language import instruction_template
from ruabench.task.base import TaskStatus
from ruabench.task.family.reactive_control.titrate_solution.task import (
    WINDOW_SKIP,
    copy_model_checkpoint,
    restore_model_checkpoint,
)
from ruabench.task.family.reactive_control.titrate_solution.task import (
    Task as TitrateTask,
)
from ruabench.task.shared.domain.dexterous import held, local_axis
from ruabench.task.shared.scoring import score_details
from ruabench.task.shared.scoring.score_window import ScoreWindow

__all__ = ["Task"]


class Task(TitrateTask):
    # Subtask points out of 100; a complete success scores the full 100 instead, and the last 10
    # come only with it. Holding the flask under the tip and getting drops into it count once
    # reached; dose, mixing and the closed valve count as they stand, so an overdose takes the dose
    # points back. A spill or sustained tipping preserves the credit already earned.
    subtask_weights = {"held": 10, "dripped": 10, "dose": 30, "mixed": 20, "closed": 20}
    task_id = "DX-TITRATE-01"
    use_paired_state_snapshot = True
    instruction = instruction_template("DX-TITRATE-01")
    max_spill_ml = 3.0
    _outside_spilled_ml = 0.0
    config_fields = TitrateTask.config_fields | frozenset(
        {
            "catch_radius_m",
            "upright_cos",
            "swirl_gain",
            "idle_mixing_tau_s",
            "held_threshold_n",
            "max_swirl_rad_s",
            "violent_swirl_s",
            "max_spill_ml",
        }
    )

    def __init__(self, config):
        # Parent sample/_reset_model run inside super().__init__, so dual-arm fields must exist first.
        process = dict(config.get("process_config", {}) or {})
        self.catch_radius_m = max(float(config.get("catch_radius_m", 0.04)), 0.04)
        self.upright_cos = min(
            float(config.get("upright_cos", cos(radians(40.0)))), cos(radians(40.0))
        )
        self.swirl_gain = float(config.get("swirl_gain", 6.0))
        self.idle_mixing_tau_s = float(config.get("idle_mixing_tau_s", 3.5))
        self.held_threshold_n = float(config.get("held_threshold_n", 0.5))
        self.max_swirl_rad_s = float(config.get("max_swirl_rad_s", 6.0))
        self.violent_swirl_s = float(config.get("violent_swirl_s", 0.5))
        self.max_spill_ml = max(
            float(config.get("max_spill_ml", self.max_spill_ml)), self.max_spill_ml
        )
        self.base_mixing_tau_s = float(process.get("mixing_tau_s", 1.8))
        self._spilled = False
        self._outside_spilled_ml = 0.0
        self._tipped_since = None
        super().__init__(config)
        self.base_mixing_tau_s = float(self.process_config.mixing_tau_s)
        self.dwell_s = 0.5

    def validate_config(self):
        super().validate_config()
        for name, value in (
            ("catch_radius_m", self.catch_radius_m),
            ("swirl_gain", self.swirl_gain),
            ("idle_mixing_tau_s", self.idle_mixing_tau_s),
            ("held_threshold_n", self.held_threshold_n),
            ("max_swirl_rad_s", self.max_swirl_rad_s),
            ("violent_swirl_s", self.violent_swirl_s),
            ("max_spill_ml", self.max_spill_ml),
        ):
            try:
                as_float(value, name, positive=True)
            except ValueError:
                raise ValueError(f"{name} must be positive and finite") from None
        if not 0 < self.upright_cos <= 1:
            raise ValueError("upright_cos must lie in (0, 1]")
        if self.by_id["receiver"].role not in {"movable", "movable_container"}:
            raise ValueError("DX titration needs a movable receiving flask")

    def _reset_model(self):
        super()._reset_model()
        self._spilled = False
        self._outside_spilled_ml = 0.0
        self._held_once = False
        self._dripped_once = False
        self._violent_since = None
        self._tipped_since = None
        self._live_receiver_z = None
        self._dx_catch_cache = None
        self.process_config = replace(
            self.process_config,
            mixing_tau_s=self.base_mixing_tau_s,
            closed_angle_rad=max(float(self.process_config.closed_angle_rad), radians(5.0)),
            min_dose_fraction=0.90,
            max_dose_fraction=1.10,
            overdose_fraction=10.0,
            mixed_pending_fraction_max=0.10,
        )
        self.model.config = self.process_config

    def _visual_state_key(self):
        base = super()._visual_state_key()
        m = self.model
        live_z = (
            getattr(self, "_live_receiver_z", None) if (m.nozzle_ml > 0 or m._flights) else None
        )
        return (*base, live_z)

    def _dx_catch_params(self):
        fixture = self.by_id["burette"]
        rv = self.receiver_vessel
        key = (id(fixture), fixture.position, self.outlet_local, id(rv), self.catch_radius_m)
        cached = getattr(self, "_dx_catch_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1]
        tx = float(fixture.position[0]) + float(self.outlet_local[0])
        ty = float(fixture.position[1]) + float(self.outlet_local[1])
        tz = float(fixture.position[2]) + float(self.outlet_local[2])
        rim = float(rv["rim_m"])
        r2 = float(self.catch_radius_m) * float(self.catch_radius_m)
        val = (tx, ty, tz, rim, r2)
        self._dx_catch_cache = (key, val)
        return val

    def catching(self, state):
        """Flask mouth under the authored outlet, upright enough to collect drops."""
        tx, ty, tz, rim, r2 = self._dx_catch_params()
        # Outlet local already includes the tip; subtract half-height was done in __init__.
        flask = state["entities"]["receiver"]
        pos = flask["position"]
        axis_z = local_axis(flask, 2)
        if axis_z[2] < self.upright_cos:
            return False
        rim_z = pos[2] + axis_z[2] * rim
        if rim_z > tz:
            return False
        dx = pos[0] + axis_z[0] * rim - tx
        dy = pos[1] + axis_z[1] * rim - ty
        # Drops fall from the tip into the mouth; the 3D rim must sit below the outlet.
        return dx * dx + dy * dy < r2

    def swirl_rate(self, state):
        flask = state["entities"]["receiver"]
        omega = (
            flask.get("angular_velocity_rad_s") or flask.get("angular_velocity") or (0.0, 0.0, 0.0)
        )
        components = (float(omega[0]), float(omega[1]), float(omega[2]))
        if all(map(isfinite, components)):
            return xyz_distance(components, (0.0, 0.0, 0.0))
        return hypot(*components)

    def _record_outside_spill(self, angle, dt):
        config = self.process_config
        open_fraction = min(
            1.0,
            (angle - config.closed_angle_rad)
            / (config.full_open_angle_rad - config.closed_angle_rad),
        )
        self._outside_spilled_ml += config.max_flow_ml_s * open_fraction * dt
        if self._outside_spilled_ml > self.max_spill_ml:
            self._spilled = True

    def _titrate_substep_angle(self, angle, rpos_local, rquat, dt):
        self._live_receiver_z = float(rpos_local[2])
        closed_rad = self.process_config.closed_angle_rad
        if angle > closed_rad:
            from ruabench.env.scene.objects import rotation_matrix

            rot = rotation_matrix(rquat)
            if not self.catching(
                {"entities": {"receiver": {"position": rpos_local, "rotation": rot}}}
            ):
                self._record_outside_spill(angle, dt)
                return closed_rad
        return angle

    def update(self, state, dt):
        entities = state["entities"]
        receiver = entities["receiver"]
        self._live_receiver_z = float(receiver["position"][2])
        angle = float(entities["valve"]["angle_rad"])
        catching = self.catching(state)
        closed_rad = self.process_config.closed_angle_rad
        decimated = getattr(self, "_ruabench_decimated_substeps", 1) > 1
        if angle > closed_rad and not catching:
            if not decimated:
                self._record_outside_spill(angle, dt)
            # Gate the process on catch geometry: an open valve with no flask does not fill the model.
            valve = dict(entities["valve"])
            valve["angle_rad"] = closed_rad
            effective = {**state, "entities": {**entities, "valve": valve}}
        else:
            effective = state
        flask_held = held(receiver, threshold_n=self.held_threshold_n)
        swirl = self.swirl_rate(state) if flask_held else 0.0
        new_tau = max(0.15, self.idle_mixing_tau_s / (1.0 + self.swirl_gain * swirl))
        if abs(new_tau - self.process_config.mixing_tau_s) > 1e-9:
            self.process_config = replace(self.process_config, mixing_tau_s=new_tau)
            self.model.config = self.process_config
        return super().update(effective, dt)

    def step_substep_events(self, scene, dt, sim_time_s):
        from ruabench.task.shared.substep_guards import check_substep_min_z

        if self._terminal is not None:
            return
        minimum = self._receiver_min_z()
        if not self.receiver_lost and minimum is not None:
            self.receiver_lost = check_substep_min_z(scene, ("receiver",), minimum, dt) is not None
        receiver = scene.get("receiver")
        read_contacts = getattr(receiver, "read_substep_arm_contact_forces", None)
        if read_contacts is None or not hasattr(receiver, "read_substep_kinematics"):
            return
        # A moving flask is allowed. The actual DX criteria are a held,
        # upright catch under the tip, a closed valve and a mixed dose.
        pos, quat, rotation, _, omega = receiver.read_substep_kinematics(dt)
        if rotation is None:
            from ruabench.env.scene.objects import rotation_matrix

            rotation = rotation_matrix(quat)
        offset = getattr(scene.loader, "offset", (0.0, 0.0, 0.0))
        flask = {
            "position": tuple(v - shift for v, shift in zip(pos, offset, strict=True)),
            "rotation": rotation,
            "angular_velocity": omega,
            "arm_contact_force_n": read_contacts() or {},
        }
        state = {
            "sim_time_s": sim_time_s,
            "entities": {
                "receiver": flask,
                "valve": {"angle_rad": scene.get("valve").read_substep_hinge(dt)[0]},
            },
        }
        if not self._endpoint_ready(state):
            self.stable_since_s = None
        elif self.stable_since_s is None:
            self.stable_since_s = sim_time_s
        elif sim_time_s - self.stable_since_s >= 0.5 - 1e-9:
            self.evaluate(state)

    def begin_score_window(self, length):
        if self._terminal is not None:
            return None
        return ScoreWindow(self, length, self._read_titration_window, self._titration_window)

    def _read_titration_window(self, scene, dt, sim_time_s):
        from ruabench.task.shared.substep_guards import check_substep_min_z

        if self._terminal is not None:
            return (WINDOW_SKIP, self.receiver_lost)
        minimum = self._receiver_min_z()
        if not self.receiver_lost and minimum is not None:
            self.receiver_lost = check_substep_min_z(scene, ("receiver",), minimum, dt) is not None
        lost = self.receiver_lost
        receiver = scene.get("receiver")
        read_contacts = getattr(receiver, "read_substep_arm_contact_forces", None)
        if read_contacts is None or not hasattr(receiver, "read_substep_kinematics"):
            return (WINDOW_SKIP, lost)
        pos, quat, rotation, _, omega = receiver.read_substep_kinematics(dt)
        if rotation is None:
            from ruabench.env.scene.objects import rotation_matrix

            rotation = rotation_matrix(quat)
        offset = getattr(scene.loader, "offset", (0.0, 0.0, 0.0))
        flask = {
            "position": tuple(v - shift for v, shift in zip(pos, offset, strict=True)),
            "rotation": rotation,
            "angular_velocity": omega,
            "arm_contact_force_n": read_contacts() or {},
        }
        state = {
            "sim_time_s": sim_time_s,
            "entities": {
                "receiver": flask,
                "valve": {"angle_rad": scene.get("valve").read_substep_hinge(dt)[0]},
            },
        }
        return (
            state,
            self._endpoint_ready(state),
            lost,
            copy_model_checkpoint(self.model),
        )

    def _titration_window(self, frames, dt):
        final = copy_model_checkpoint(self.model)
        final_lost = self.receiver_lost
        try:
            for frame in frames:
                if frame[0] is WINDOW_SKIP:
                    self.receiver_lost = frame[1]
                    continue
                if self._terminal is not None:
                    break
                state, ready, lost, checkpoint = frame
                self.receiver_lost = lost
                if not ready:
                    self.stable_since_s = None
                elif self.stable_since_s is None:
                    self.stable_since_s = state["sim_time_s"]
                elif state["sim_time_s"] - self.stable_since_s >= 0.5 - 1e-9:
                    restore_model_checkpoint(self.model, checkpoint)
                    self.evaluate(state)
                    if self._terminal is not None:
                        break
        finally:
            restore_model_checkpoint(self.model, final)
            self.receiver_lost = final_lost

    def _endpoint_ready(self, state):
        """Green band, valve closed (<=5 deg), flask held upright under the tip."""
        valve = state["entities"]["valve"]
        snap = self.model.snapshot()
        eq = max(1e-9, float(snap["equivalence_ml"]))
        dose_ok = 0.90 <= float(snap["received_ml"]) / eq <= 1.10
        mixed_ok = float(snap["mixed_ml"]) / eq >= 0.90 and float(snap["residual_ml"]) / eq <= 0.10
        return (
            dose_ok
            and mixed_ok
            and valve["angle_rad"] <= self.process_config.closed_angle_rad
            and self.model.inlet_flow_ml_s == 0
            and self.catching(state)
            and held(state["entities"]["receiver"], threshold_n=self.held_threshold_n)
        )

    def steps(self, state, quality, snap, *, is_catching=None, is_held=None):
        """Which scored steps hold now."""
        flask = state["entities"]["receiver"]
        valve = state["entities"]["valve"]
        if is_held is None:
            is_held = held(flask, threshold_n=self.held_threshold_n)
        if is_catching is None:
            is_catching = self.catching(state)
        held_now = is_held and is_catching
        upright_now = local_axis(flask, 2)[2] >= self.upright_cos
        self._held_once = self._held_once or held_now
        self._dripped_once = self._dripped_once or (
            upright_now and snap["mixed_ml"] + snap["pending_ml"] > 0
        )
        eq = max(1e-9, float(snap["equivalence_ml"]))
        dose = 0.90 <= float(snap["received_ml"]) / eq <= 1.10
        mixed = (
            dose
            and float(snap["mixed_ml"]) / eq >= 0.90
            and float(snap["residual_ml"]) / eq <= 0.10
        )
        return {
            "held": self._held_once,
            "dripped": self._dripped_once,
            "dose": dose,
            "mixed": mixed,
            "closed": self._dripped_once
            and valve["angle_rad"] <= self.process_config.closed_angle_rad
            and self.model.inlet_flow_ml_s == 0,
        }

    def check_subtasks(self, state):
        now = state["sim_time_s"]
        quality = self.model.quality()
        snap = self.model.snapshot()
        flask = state["entities"]["receiver"]
        is_catching = self.catching(state)
        is_held = held(flask, threshold_n=self.held_threshold_n)
        swirl = self.swirl_rate(state)
        metrics = {
            k: snap[k]
            for k in (
                "committed_ml",
                "received_ml",
                "spilled_ml",
                "mixed_ml",
                "pending_ml",
                "line_ml",
                "equivalence_ml",
                "committed_ratio",
                "mixed_ratio",
                "residual_ml",
                "indicator_fraction",
            )
        }
        steps = self.steps(state, quality, snap, is_catching=is_catching, is_held=is_held)
        metrics.update(
            initial_receiver_ml=self.initial_receiver_ml,
            catching=float(is_catching),
            swirl_rad_s=swirl,
            spilled=float(self._spilled),
            outside_spilled_ml=float(self._outside_spilled_ml),
        )
        valve = state["entities"]["valve"]
        ready = (
            steps["dose"]
            and steps["mixed"]
            and valve["angle_rad"] <= self.process_config.closed_angle_rad
            and self.model.inlet_flow_ml_s == 0
            and is_catching
            and is_held
        )
        if not ready:
            self.stable_since_s = None
        elif self.stable_since_s is None:
            self.stable_since_s = now
        stable = 0.0 if self.stable_since_s is None else now - self.stable_since_s
        metrics["stable_closed_s"] = stable
        tipped_now = local_axis(flask, 2)[2] < self.upright_cos
        self._tipped_since = (
            (now if self._tipped_since is None else self._tipped_since) if tipped_now else None
        )
        self._zeroed = False
        self._complete = False
        if self._spilled:
            failure = "titrant_spilled"
        elif tipped_now and now - self._tipped_since >= 0.5 - 1e-9:
            failure = "receiver_tipped"
        elif now > self.timeout_s:
            failure = "titration_timeout"
        else:
            failure = ""
            self._complete = ready and stable >= 0.5 - 1e-9
        self._score_metrics = metrics
        return steps, failure

    def verify(self, state, checked):
        _, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if self._complete:
            return TaskStatus.SUCCESS, "titrated_flask_held"
        return TaskStatus.RUNNING, ""

    def calculate_score(self, subtasks, status):
        if self._zeroed:
            points = dict.fromkeys(self.subtask_weights, 0)
            return 0, score_details(self._score_metrics, subtasks, points, 0)
        return super().calculate_score(subtasks, status)

    def visual_commands_at_reset(self, state):
        receiver = state.get("entities", {}).get("receiver")
        if receiver and "position" in receiver:
            self._live_receiver_z = float(receiver["position"][2])
        return super().visual_commands_at_reset(state)

    def visual_commands(self):
        commands = super().visual_commands()
        live_z = getattr(self, "_live_receiver_z", None)
        if live_z is None:
            return commands
        dz = live_z - self.by_id["receiver"].position[2]
        if abs(dz) < 1e-6:
            return commands
        adjusted = []
        for cmd in commands:
            if (
                cmd.entity_id == "burette"
                and cmd.part_id
                and (cmd.part_id == "nozzle_bead" or cmd.part_id.startswith("droplet"))
                and cmd.translation is not None
            ):
                tx, ty, tz = cmd.translation
                adjusted.append(replace(cmd, translation=(tx, ty, tz + dz)))
            else:
                adjusted.append(cmd)
        return tuple(adjusted)
