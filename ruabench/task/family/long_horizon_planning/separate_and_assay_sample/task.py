"""One conserved extracted sample carried to a passive physical burette.

The acid/base calculation is stoichiometric.  Liquid colours are deliberately
broadened engineering cues, not a simulated phenolphthalein spectrum or pH.
No episode phase replaces, refills, or resets either process model.
"""

from dataclasses import replace
from math import dist, isfinite, sqrt

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.env.scene.scene_types import (
    BodyWrenchCommand,
    RaySpec,
    VisualCommand,
    configured_entities,
)
from ruabench.task.base import BaseTask, TaskStatus
from ruabench.task.family.reactive_control.separate_layers.base import ExtractionTask
from ruabench.task.family.reactive_control.titrate_solution.task import (
    WINDOW_RESET,
    WINDOW_SKIP,
    BuretteConfig,
    BuretteModel,
    copy_model_checkpoint,
    restore_model_checkpoint,
    titration_substep_state,
)
from ruabench.task.shared.dwell import continuous_hold, duration_reached
from ruabench.task.shared.liquids import (
    cylindrical_retained_capacity_ml as _cylindrical_retained_capacity_ml,
)
from ruabench.task.shared.scoring import WeightedSubtaskScore
from ruabench.task.shared.scoring.score_window import ScoreWindow
from ruabench.task.shared.substep_guards import check_substep_min_z


def recovered_liquid_color(source_color, sample_ml, mixed_titrant_ml, equivalence_ml):
    """Continuous engineering tint of the same recovered, coloured sample.

    Transfer and nozzle/flight inventory cannot alter this colour. Only NaOH
    already mixed into the cup dilutes the tracer and changes the endpoint cue.
    This is a visual approximation, not a literal indicator/pH spectrum.
    """
    source = tuple(float(v) for v in source_color)
    sample = max(0.0, float(sample_ml))
    mixed = max(0.0, float(mixed_titrant_ml))
    if mixed == 0.0 or sample <= 1e-12:
        return source
    dilution = min(0.15, mixed / (sample + mixed))
    diluted = tuple((1 - dilution) * v + dilution * w for v, w in zip(source, (0.90, 0.94, 0.98)))
    ratio = mixed / max(float(equivalence_ml), 1e-12)
    # Existing 95--105% success window is unchanged; only its visible palette changes.
    cyan = (0.015, 0.65, 0.85)
    excess_color = (0.82, 0.86, 0.035)
    approaching = max(0.0, min(1.0, (ratio - 0.80) / 0.15))
    approaching = approaching * approaching * (3 - 2 * approaching)
    target = tuple((1 - approaching) * v + approaching * w for v, w in zip(diluted, cyan))
    excess = max(0.0, min(1.0, (ratio - 1.05) / 0.05))
    excess = excess * excess * (3 - 2 * excess)
    return tuple((1 - excess) * v + excess * w for v, w in zip(target, excess_color))


class SampleBurette(BuretteModel):
    """Inherited gravity/drop transport; impact is routed by measured cup pose."""

    def __init__(self, config):
        self.waste_ml = 0.0
        self.collecting = False
        super().__init__(config, initial_receiver_ml=0.001)
        # This is the initial empty receiver, before the episode starts.
        self.initial_receiver_ml = 0.0
        self.equivalence_ml = 1e-12

    def _transport_drops(self, dt, amount, source_active):
        """Event-exact transport/mixing for the bounded mean-inlet substep.

        _discharge remains the original analytic update. Its mean inlet is
        distributed over this <=max_step_s interval; detachments, impacts and
        closure-tail release split the interval, with exact exponential mixing
        between events. No positive tail volume is truncated.
        """
        c = self.config
        if source_active:
            self._nozzle_stopped_since_s = None
        elif self._nozzle_stopped_since_s is None:
            self._nozzle_stopped_since_s = self.time_s
        elapsed, remaining_input, outgoing = 0.0, amount, 0.0
        q = amount / dt
        while elapsed < dt:
            now = self.time_s + elapsed
            remaining = dt - elapsed
            full_in = (
                max(0.0, c.drop_volume_ml - self.nozzle_ml) / q
                if q > 0
                else (0.0 if self.nozzle_ml >= c.drop_volume_ml else float("inf"))
            )
            earliest_arrival = min(
                (drop["arrival_time_s"] for drop in self._flights), default=float("inf")
            )
            arrival_in = max(0.0, earliest_arrival - now)
            drain_in = (
                max(0.0, self._nozzle_stopped_since_s + c.nozzle_drain_delay_s - now)
                if self.nozzle_ml > 0 and self._nozzle_stopped_since_s is not None
                else float("inf")
            )
            step = min(remaining, full_in, arrival_in, drain_in)
            full_due, arrival_due, drain_due = (
                full_in <= step,
                arrival_in <= step,
                drain_in <= step,
            )
            self._mix_pending(step)
            incoming = remaining_input if step == remaining else min(remaining_input, q * step)
            self.nozzle_ml += incoming
            remaining_input = max(0.0, remaining_input - incoming)
            elapsed = dt if step == remaining else elapsed + step
            event_time = self.time_s + elapsed
            if arrival_due:
                arrived = [
                    drop for drop in self._flights if drop["arrival_time_s"] <= earliest_arrival
                ]
                self._flights = [
                    drop for drop in self._flights if drop["arrival_time_s"] > earliest_arrival
                ]
                delivered = sum(drop["volume_ml"] for drop in arrived)
                if self.collecting:
                    self.pending_ml += delivered
                else:
                    self.waste_ml += delivered
                outgoing += delivered
            if full_due:
                volume = min(c.drop_volume_ml, self.nozzle_ml)
                self.nozzle_ml = max(0.0, self.nozzle_ml - volume)
                self._detach(event_time, volume)
            if drain_due and self.nozzle_ml > 0:
                volume, self.nozzle_ml = self.nozzle_ml, 0.0
                self._detach(event_time, volume)
            if step == 0 and not (full_due or arrival_due or drain_due):
                raise RuntimeError("drop transport event made no progress")
        # Emptying an open reservoir also starts finite-time tail drainage.
        if source_active and self.reservoir_ml <= 0:
            self._nozzle_stopped_since_s = self.time_s + dt
        self.line_ml = self.nozzle_ml + sum(drop["volume_ml"] for drop in self._flights)
        return outgoing

    @property
    def committed_ml(self):
        return self.config.initial_burette_ml - self.reservoir_ml - self.waste_ml

    def advance(self, dt, angle_rad):
        aperture = self.aperture_fraction(angle_rad)
        self.angle_rad = float(angle_rad)
        incoming = outgoing = 0.0
        remaining = float(dt)
        while remaining > 0:
            step = min(remaining, self.config.max_step_s)
            active = aperture > 0 and self.reservoir_ml > 0
            amount = self._discharge(step, aperture)
            incoming += amount
            outgoing += self._transport_drops(step, amount, active)
            self.time_s += step
            remaining = max(0.0, remaining - step)
        self.last_inlet_volume_ml, self.last_outlet_volume_ml = incoming, outgoing
        self.mean_inlet_flow_ml_s, self.mean_outlet_flow_ml_s = incoming / dt, outgoing / dt

    def quality(self):
        ratio = self.committed_ml / self.equivalence_ml
        mixed = self.mixed_ml / self.equivalence_ml
        settled = self.residual_ml < max(0.005, self.equivalence_ml * 0.01)
        return dict(
            dose_ok=0.95 <= ratio <= 1.05,
            mixed_ok=mixed >= 0.95,
            settled=settled,
            quality_ok=0.95 <= ratio <= 1.05 and mixed >= 0.95 and settled,
        )


class Task(WeightedSubtaskScore, ExtractionTask):
    task_id = "C-EXTRACT-TITRATE"
    config_fields = ExtractionTask.config_fields | frozenset(
        {
            "acid_concentration_mol_l",
            "organic_acid_concentration_mol_l",
            "process_config",
            "initial_extracted",
        }
    )
    instruction = instruction_template("C-EXTRACT-TITRATE")

    def __init__(self, config):
        self.acid_c = float(config.get("acid_concentration_mol_l", 0.005))
        self.organic_acid_c = float(config.get("organic_acid_concentration_mol_l", 0.003))
        self.definitions = configured_entities(self.task_id, config.entities)
        self.by_id = {e.entity_id: e for e in self.definitions}
        self.receiver_vessel = self.by_id["receiver"].parameters["liquid_vessel"]
        self.fixture = self.by_id["burette"]
        self.parts = {p["name"]: p for p in self.fixture.parameters["parts"]}
        outlet = self.parts["outlet"]
        self.outlet_local = [
            *outlet["position"][:2],
            outlet["position"][2] - outlet["half_size"][2],
        ]
        self.column_bottom = (
            self.parts["liquid"]["position"][2] - self.parts["liquid"]["half_size"][2]
        )
        self.receiver_destination = self.by_id["titration_pad"].position
        self.receiver_floor_world = (
            self.receiver_destination[2]
            + self.by_id["titration_pad"].parameters["half_size"][2]
            + 0.001625
        )
        pc = BuretteConfig(**dict(config.get("process_config", {})))
        self.process_config = replace(
            pc,
            receiver_section_area_m2=self.receiver_vessel["section_area_m2"],
            outlet_height_above_receiver_floor_m=self.fixture.position[2]
            + self.outlet_local[2]
            - self.receiver_floor_world,
        )
        super().__init__(config)

    def create_model(self, seed=0):
        # Preserve the source demonstration's initial pre-equilibration without
        # changing the independent extraction task or advancing process time.
        fraction = self.config.get("initial_extracted", 0.95)
        try:
            fraction = as_float(fraction, "initial_extracted", min_value=0, max_value=0.95)
        except ValueError:
            raise ValueError("initial_extracted must be finite and between 0 and 0.95") from None
        model = super().create_model(seed)
        model.extracted = float(fraction)
        return model

    def _reset_process(self, seed):
        self._sample_lost = False
        self._substep_terminal = None
        super()._reset_process(seed)
        self.titration = SampleBurette(self.process_config)
        self.aqueous_ml = self.organic_ml = self.sample_spill_ml = 0.0
        self.acid_mol = self.spilled_acid_mol = 0.0
        self.species_ml = {
            "work": {"aqueous": 40.0, "organic": 40.0, "solvent": 0.0},
            **{
                name: {"aqueous": 0.0, "organic": 0.0, "solvent": self.model.solvent_ml[name]}
                for name in ("separator", "receiver", "waste")
            },
        }
        self.max_dt_s = 0.0
        self.visual_state = None
        self.valve_events = []
        self._last_closed = {"separation_valve": True, "valve": True}
        self.friction_diagnostics = {}

    def sample(self, state, *, detect_presses=False):
        sample = super().sample(state, detect_presses=detect_presses)
        receiver = state["entities"]["receiver"]
        sample["valve_hits_receiver"] = (
            sample["valve_hits_receiver"] and receiver["rotation"][2][2] > 0.98
        )
        return sample

    def build_scene(self, builder):
        super().build_scene(builder)
        tip = tuple(self.fixture.position[i] + self.outlet_local[i] for i in range(3))
        builder.add_ray(RaySpec("titrant_outlet", tip))

    def _friction(self, state, dt):
        v = state["entities"]["valve"]
        omega, axis, rotation = float(v["angular_velocity_rad_s"]), v["axis"], v["rotation"]
        p = self.by_id["valve"].parameters
        com = p.get("center_of_mass_m", (0, 0, 0))
        lever = [sum(rotation[i][j] * com[j] for j in range(3)) for i in range(3)]
        gravity = p["mass_kg"] * 9.81 * (lever[0] * axis[1] - lever[1] * axis[0])
        torque = max(-0.008, min(0.008, -gravity - 4e-6 * omega / dt))
        if abs(omega) > 1e-4 and torque * omega > 0:
            torque = 0.0
        self.friction_diagnostics = {"torque_nm": torque, "omega_rad_s": omega}
        return BodyWrenchCommand("valve", torque_nm=tuple(torque * x for x in axis))

    def _apply_extraction_species_and_overflow(
        self, sample, work_before, old_drained, receiver_rotation
    ):
        poured = work_before - self.model.volumes["work"]
        destination = "separator" if sample["pour_hits_separator"] else "waste"
        if poured > 0:
            for species in ("aqueous", "organic", "solvent"):
                amount = poured * self.species_ml["work"][species] / max(work_before, 1e-12)
                self.species_ml["work"][species] -= amount
                self.species_ml[destination][species] += amount
        drained = self.model.last_drain_ml
        if drained > 0:
            source = self.species_ml["separator"]
            lower = self.model.last_drain_lower_ml
            solvent = self.model.last_drain_solvent_ml
            sample_drained = drained - solvent
            nominal_water = lower * (0.5 + 0.5 * self.model.settled)
            # Clamp against both actual inventories; every mL has one identity.
            aqueous = min(source["aqueous"], max(sample_drained - source["organic"], nominal_water))
            organic = min(source["organic"], max(0.0, sample_drained - aqueous))
            # Pure solvent must not manufacture acid from floating-point subtraction.
            solvent = max(0.0, drained - aqueous - organic)
            destination = "receiver" if sample["valve_hits_receiver"] else "waste"
            for species, amount in (
                ("aqueous", aqueous),
                ("organic", organic),
                ("solvent", solvent),
            ):
                source[species] -= amount
                self.species_ml[destination][species] += amount
        self.aqueous_ml = self.species_ml["receiver"]["aqueous"]
        self.organic_ml = self.species_ml["receiver"]["organic"]
        self.acid_mol = (
            self.aqueous_ml * self.acid_c + self.organic_ml * self.organic_acid_c
        ) * 1e-3
        retained = _cylindrical_retained_capacity_ml(
            receiver_rotation,
            radius=self.receiver_vessel["inner_radius_m"],
            height=self.receiver_vessel["rim_m"] - self.receiver_vessel["floor_m"],
        )
        volume = (
            self.model.volumes["receiver"] + self.titration.pending_ml + self.titration.mixed_ml
        )
        if volume > retained:
            fraction = max(0.0, min(1.0, (volume - retained) / max(volume, 1e-12)))
            lost_sample = self.model.move(
                "receiver", "waste", self.model.volumes["receiver"] * fraction
            )
            self.aqueous_ml *= 1 - fraction
            self.organic_ml *= 1 - fraction
            for species in ("aqueous", "organic", "solvent"):
                lost = self.species_ml["receiver"][species] * fraction
                self.species_ml["receiver"][species] -= lost
                self.species_ml["waste"][species] += lost
            lost_acid = self.acid_mol * fraction
            self.acid_mol -= lost_acid
            self.spilled_acid_mol += lost_acid
            self.sample_spill_ml += lost_sample
            lost_base = (self.titration.pending_ml + self.titration.mixed_ml) * fraction
            self.titration.pending_ml *= 1 - fraction
            self.titration.mixed_ml *= 1 - fraction
            self.titration.waste_ml += lost_base
        self.titration.initial_receiver_ml = self.model.volumes["receiver"]
        self.titration.equivalence_ml = max(
            1e-12, self.acid_mol / self.process_config.base_concentration_mol_l * 1e3
        )

    def step_substep_events(self, scene, dt, sim_time_s):
        if getattr(self, "_substep_terminal", None) is not None:
            return
        if not self._sample_lost:
            self._sample_lost = (
                check_substep_min_z(scene, ("work", "receiver"), 0.6, dt) is not None
            )
        if not hasattr(scene, "read_substep_state"):
            return
        if not self._sample_lost and not (
            self._sample_ready() and self.titration.quality()["quality_ok"]
        ):
            self.since = None
            return
        valves = ("separation_valve", "valve")
        state = titration_substep_state(
            scene, ("work", "receiver", "titration_pad", *valves), valves, dt, sim_time_s
        )
        if state is None:
            self.since = None
            return
        if "rays" not in state:
            state["rays"] = scene.get_ray_results(ray_ids=("titrant_outlet",))
        ready = (
            not self._sample_lost
            and self._valves_released(state)
            and self._cup_placement(state)["cup_placed"]
        )
        self.since, held = continuous_hold(
            self.since, sim_time_s, ready, self.config.required_dwell_s
        )
        if held or self._sample_lost:
            # Keep the first terminal frame, including its own placement points.
            self._substep_terminal = self.check_subtasks(state)

    def begin_score_window(self, length):
        if getattr(self, "_substep_terminal", None) is not None:
            return None
        return ScoreWindow(
            self, length, self._read_extract_titration_window, self._extraction_titration_window
        )

    def _read_extract_titration_window(self, scene, dt, sim_time_s):
        if getattr(self, "_substep_terminal", None) is not None:
            return (WINDOW_SKIP, self._sample_lost)
        if not self._sample_lost:
            self._sample_lost = (
                check_substep_min_z(scene, ("work", "receiver"), 0.6, dt) is not None
            )
        lost = self._sample_lost
        if not hasattr(scene, "read_substep_state"):
            return (WINDOW_SKIP, lost)
        if not lost and not (self._sample_ready() and self.titration.quality()["quality_ok"]):
            return (WINDOW_RESET, lost)
        valves = ("separation_valve", "valve")
        state = titration_substep_state(
            scene, ("work", "receiver", "titration_pad", *valves), valves, dt, sim_time_s
        )
        if state is None:
            return (WINDOW_RESET, lost)
        if "rays" not in state:
            read_rays = getattr(scene, "get_ray_results", None)
            if read_rays is None:
                return (WINDOW_RESET, lost)
            state["rays"] = read_rays(ray_ids=("titrant_outlet",))
        ready = (
            not lost and self._valves_released(state) and self._cup_placement(state)["cup_placed"]
        )
        return (
            state,
            lost,
            ready,
            copy_model_checkpoint(self.model, skip=("config", "last_sample")),
            copy_model_checkpoint(self.titration),
            self._sample_checkpoint(),
        )

    def _sample_checkpoint(self, *, live=False):
        # These fields live outside both process models. A spill changes
        # species rows in place. Keep the live containers only for restoration.
        return dict(
            aqueous_ml=self.aqueous_ml,
            organic_ml=self.organic_ml,
            acid_mol=self.acid_mol,
            sample_spill_ml=self.sample_spill_ml,
            species_ml=self.species_ml if live else self._species_snapshot(),
        )

    def _species_snapshot(self):
        return {vessel: row.copy() for vessel, row in self.species_ml.items()}

    def _extraction_titration_window(self, frames, dt):
        for frame in frames:
            if frame[0] is WINDOW_SKIP:
                continue
            if getattr(self, "_substep_terminal", None) is not None:
                break
            if frame[0] is WINDOW_RESET:
                self.since = None
                continue
            state, lost, ready, model_state, titration_state, sample = frame
            self.since, held = continuous_hold(
                self.since, state["sim_time_s"], ready, self.config.required_dwell_s
            )
            if not (held or lost):
                continue
            # Restore only the first terminal frame, preserving the actual
            # process state at the end of the physics window.
            final_model = copy_model_checkpoint(self.model, skip=("config", "last_sample"))
            final_titration = copy_model_checkpoint(self.titration)
            final_sample = self._sample_checkpoint(live=True)
            final_lost = self._sample_lost
            try:
                self._sample_lost = lost
                restore_model_checkpoint(self.model, model_state)
                restore_model_checkpoint(self.titration, titration_state)
                restore_model_checkpoint(self, sample)
                self._substep_terminal = self.check_subtasks(state)
            finally:
                self._sample_lost = final_lost
                restore_model_checkpoint(self.model, final_model)
                restore_model_checkpoint(self.titration, final_titration)
                restore_model_checkpoint(self, final_sample)
            break

    def step_substep_forces(self, scene, dt):
        valve = scene.get("valve")
        angle, omega, axis, rotation = valve.read_substep_hinge(dt)
        p = self.by_id["valve"].parameters
        com = p.get("center_of_mass_m", (0, 0, 0))
        lever = [sum(rotation[i][j] * com[j] for j in range(3)) for i in range(3)]
        gravity = p["mass_kg"] * 9.81 * (lever[0] * axis[1] - lever[1] * axis[0])
        torque = max(-0.008, min(0.008, -gravity - 4e-6 * omega / dt))
        if abs(omega) > 1e-4 and torque * omega > 0:
            torque = 0.0
        self.friction_diagnostics = {"torque_nm": torque, "omega_rad_s": omega}
        valve.apply_wrench((0.0, 0.0, 0.0), tuple(float(torque * x) for x in axis))
        receiver = scene.objects.get("receiver")
        rpos = rrot = None
        if receiver is not None and (
            getattr(self, "_substep_titration_active", False)
            or getattr(self, "_substep_extract_pending", 0) > 0
        ):
            rpos, _, rrot, _, _ = receiver.read_substep_kinematics(dt)
        if getattr(self, "_substep_extract_skip_first", False):
            self._substep_extract_skip_first = False
        elif getattr(self, "_substep_extract_pending", 0) > 0:
            self._substep_extract_pending -= 1
            self.max_dt_s = max(self.max_dt_s, dt)
            work_before, old_drained = self.model.volumes["work"], self.model.drained
            sub_sample = self._build_substep_extraction_sample(
                scene, dt, require_receiver_upright=True
            )
            self.model.advance(dt, sub_sample)
            if rrot is None and receiver is not None:
                _, _, rrot, _, _ = receiver.read_substep_kinematics(dt)
            if rrot is not None:
                self._apply_extraction_species_and_overflow(
                    sub_sample, work_before, old_drained, rrot
                )
        if getattr(self, "_substep_titration_active", False):
            if receiver is not None and rpos is not None:
                ox, oy, oz = getattr(scene.loader, "offset", (0.0, 0.0, 0.0))
                p_local = (rpos[0] - ox, rpos[1] - oy, rpos[2] - oz)
                tip = tuple(self.fixture.position[i] + self.outlet_local[i] for i in range(3))
                geom_ok = (
                    rrot[2][2] > 0.98
                    and dist(p_local[:2], tip[:2]) + 0.004 < self.receiver_vessel["access_radius_m"]
                    and p_local[2] + self.receiver_vessel["rim_m"] < tip[2]
                    and tip[2] - p_local[2] < 0.2
                )
                if geom_ok:
                    if hasattr(scene, "get_ray_results") and getattr(scene, "rays", None):
                        ray_hit = (
                            scene.get_ray_results(ray_ids=("titrant_outlet",))["titrant_outlet"][
                                "entity_id"
                            ]
                            == "receiver"
                        )
                    else:
                        ray_hit = getattr(self, "_substep_burette_ray_hits_receiver", False)
                    self.titration.collecting = bool(ray_hit)
                else:
                    self.titration.collecting = False
            self.titration.advance(dt, float(angle))
            sim_time = getattr(self, "_substep_sim_time_s", self.titration.time_s)
            for key in self._last_closed:
                val_angle = angle if key == "valve" else scene.get(key).read_substep_hinge(dt)[0]
                closed = abs(val_angle) <= (0.03 if key == "valve" else 0.09)
                if closed != self._last_closed[key]:
                    self.valve_events.append({"time_s": sim_time, "valve": key, "closed": closed})
                    self._last_closed[key] = closed
            self._substep_sim_time_s = sim_time + dt

    def _cup_under_burette(self, state):
        cup = state["entities"]["receiver"]
        tip = tuple(self.fixture.position[i] + self.outlet_local[i] for i in range(3))
        p = cup["position"]
        return (
            state["rays"]["titrant_outlet"]["entity_id"] == "receiver"
            and cup["rotation"][2][2] > 0.98
            and dist(p[:2], tip[:2]) + 0.004 < self.receiver_vessel["access_radius_m"]
            and p[2] + self.receiver_vessel["rim_m"] < tip[2]
            and tip[2] - p[2] < 0.2
        )

    def update(self, state, dt):
        if not isfinite(dt) or dt <= 0:
            raise ValueError("positive finite physics dt required")
        self.visual_state = state
        substeps = getattr(self, "_ruabench_decimated_substeps", 1)
        decimated = substeps > 1
        step_dt = dt / substeps if decimated else dt
        self.max_dt_s = max(self.max_dt_s, step_dt)
        work_before, old_drained = self.model.volumes["work"], self.model.drained
        sample = self.sample(state)
        self._substep_base_sample = sample
        self.model.advance(step_dt, sample)
        self._apply_extraction_species_and_overflow(
            sample, work_before, old_drained, state["entities"]["receiver"]["rotation"]
        )
        self._substep_titration_active = decimated
        if decimated:
            self._substep_extract_pending = substeps - 1
            self._substep_extract_skip_first = True
            self.titration.collecting = self._cup_under_burette(state)
            self._substep_burette_ray_hits_receiver = (
                state["rays"]["titrant_outlet"]["entity_id"] == "receiver"
            )
            self._substep_sim_time_s = state["sim_time_s"]
        else:
            self._substep_extract_pending = 0
            self._substep_extract_skip_first = False
            self.titration.collecting = self._cup_under_burette(state)
            self.titration.advance(dt, float(state["entities"]["valve"]["angle_rad"]))
            for key in self._last_closed:
                closed = abs(state["entities"][key]["angle_rad"]) <= (
                    0.03 if key == "valve" else 0.09
                )
                if closed != self._last_closed[key]:
                    self.valve_events.append(
                        {"time_s": state["sim_time_s"], "valve": key, "closed": closed}
                    )
                    self._last_closed[key] = closed
        wrench = self._friction(state, dt)
        config = self._extraction_config or self.config
        tick = int(self.model.time * config.visual_hz + 1e-8)
        if tick == self.visual_tick:
            return (wrench,)
        self.visual_tick = tick
        return (wrench, *self.visual_commands())

    def titration_snapshot(self):
        t = self.titration
        mixed_base = t.mixed_ml * self.process_config.base_concentration_mol_l * 1e-3
        return dict(
            time_s=t.time_s,
            aqueous_ml=self.aqueous_ml,
            organic_ml=self.organic_ml,
            neutral_solvent_ml=self.species_ml["receiver"]["solvent"],
            acid_mol=self.acid_mol,
            equivalence_ml=t.equivalence_ml,
            committed_ml=t.committed_ml,
            mixed_ml=t.mixed_ml,
            pending_ml=t.pending_ml,
            line_ml=t.line_ml,
            reservoir_ml=t.reservoir_ml,
            wasted_titrant_ml=t.waste_ml,
            committed_ratio=t.committed_ml / t.equivalence_ml,
            mixed_ratio=t.mixed_ml / t.equivalence_ml,
            sample_spill_ml=self.sample_spill_ml,
            acid_remaining_mol=max(0.0, self.acid_mol - mixed_base),
            excess_base_mol=max(0.0, mixed_base - self.acid_mol),
            base_volume_error_ml=self.process_config.initial_burette_ml
            - t.reservoir_ml
            - t.line_ml
            - t.pending_ml
            - t.mixed_ml
            - t.waste_ml,
            acid_equivalent_balance_error_mol=(40 * self.acid_c + 40 * self.organic_acid_c) * 1e-3
            - sum(
                (s["aqueous"] * self.acid_c + s["organic"] * self.organic_acid_c) * 1e-3
                for s in self.species_ml.values()
            ),
            aqueous_balance_error_ml=40 - sum(s["aqueous"] for s in self.species_ml.values()),
            organic_balance_error_ml=40 - sum(s["organic"] for s in self.species_ml.values()),
            neutral_solvent_balance_error_ml=self.model.initial_solvent_ml
            - sum(s["solvent"] for s in self.species_ml.values()),
            sample_species_ml=self._species_snapshot(),
            separated_display_water_difference_ml=self.species_ml["separator"]["aqueous"]
            - self.model.separator_lower_ml,
            extraction_flow_ml_s=self.model.flow,
            quality=t.quality(),
            collecting=t.collecting,
        )

    def _valves_released(self, state):
        finger = state["robot"]["finger_mid_position"]
        for key in ("separation_valve", "valve"):
            v = state["entities"][key]
            forces = v.get("contact_force_n") or {}
            if (
                abs(v["angle_rad"]) > (0.03 if key == "valve" else 0.09)
                or abs(v["angular_velocity_rad_s"]) > 0.05
                or v.get("grasped", False)
                or dist(v["handle_position"], finger) <= 0.08
                or any(
                    forces.get(k, float("inf")) > 0.1 for k in ("left_finger_n", "right_finger_n")
                )
            ):
                return False
        return True

    subtask_weights = {"C1": 15, "C2": 25, "C3": 20, "C4": 30, "C5": 10}
    evaluate = BaseTask.evaluate

    def _sample_ready(self):
        return (
            self.aqueous_ml / 40 >= 0.72
            and self.organic_ml + self.species_ml["receiver"]["solvent"] < 2
            and self.model.volumes["work"] < 1
            and self.model.flow < 1e-6
        )

    def _cup_placement(self, state):
        cup = state["entities"]["receiver"]
        cup_forces = cup.get("contact_force_n") or {}
        pad = state["entities"]["titration_pad"]
        mass = self.by_id["receiver"].parameters["mass_kg"]
        reaction = cup.get("support_contact_force_w", {}).get("titration_pad", (0, 0, 0))
        pad_up = [row[2] for row in pad["rotation"]]
        upward = sum(reaction[i] * pad_up[i] for i in range(3))
        half = self.by_id["receiver"].parameters["half_size"]
        bottom = min(
            cup["position"][2] + sum(cup["rotation"][2][i] * v for i, v in enumerate((x, y, z)))
            for x in (-half[0], half[0])
            for y in (-half[1], half[1])
            for z in (-half[2], half[2])
        )
        cup_supported = (
            (cup.get("support_contact_n") or {}).get("titration_pad", 0) > 0.4 * mass * 9.81
            and upward > 0.4 * mass * 9.81
            and abs(bottom - pad["floor_z"]) < 0.008
        )
        cup_released = not cup.get("grasped", False) and all(
            cup_forces.get(k, float("inf")) <= 0.05
            for k in ("left_finger_n", "right_finger_n", "robot_n")
        )
        relative_speed = sqrt(sum((cup["velocity"][i] - pad["velocity"][i]) ** 2 for i in range(3)))
        relative_angular_speed = sqrt(
            sum(
                (cup["angular_velocity"][i] - pad.get("angular_velocity", (0, 0, 0))[i]) ** 2
                for i in range(3)
            )
        )
        cup_ok = (
            self._cup_under_burette(state)
            and cup_supported
            and cup_released
            and relative_speed < 0.05
            and relative_angular_speed < 0.2
        )
        return dict(
            cup_placed=cup_ok,
            cup_supported=cup_supported,
            cup_released=cup_released,
            cup_upward_n=upward,
            cup_bottom_error_m=bottom - pad["floor_z"],
            cup_relative_speed_m_s=relative_speed,
            cup_relative_angular_speed_rad_s=relative_angular_speed,
        )

    def check_subtasks(self, state):
        if getattr(self, "_substep_terminal", None) is not None:
            return self._substep_terminal
        snap = self.titration_snapshot()
        cup = state["entities"]["receiver"]
        sample_ok = self._sample_ready()
        placement = self._cup_placement(state)
        cup_ok = placement["cup_placed"]
        quality = snap["quality"]
        valves_released = self._valves_released(state)
        ready = sample_ok and cup_ok and quality["quality_ok"] and valves_released
        if not ready:
            self.since = None
        elif self.since is None:
            self.since = state["sim_time_s"]
        snap.update(
            aqueous_recovery=self.aqueous_ml / 40,
            sample_ok=sample_ok,
            **placement,
            valves_released=valves_released,
            stable_s=0 if self.since is None else state["sim_time_s"] - self.since,
        )
        failure = (
            "sample_container_lost"
            if self._sample_lost
            or (cup["position"][2] < 0.6 or state["entities"]["work"]["position"][2] < 0.6)
            else ""
        )
        checks = {
            "C1": self.model.volumes["work"] < 1
            and self.model.received >= 79
            and self.model.pour_spilled_ml <= 1,
            "C2": self.aqueous_ml / 40 >= 0.72
            and self.organic_ml + self.species_ml["receiver"]["solvent"] < 2
            and self.model.flow < 1e-6,
            "C3": cup_ok,
            "C4": quality["quality_ok"],
            "C5": not failure
            and ready
            and duration_reached(snap["stable_s"], self.config.required_dwell_s),
        }
        self._score_metrics = snap
        return checks, failure

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["C5"]:
            return TaskStatus.SUCCESS, "same_sample_extracted_and_titrated"
        return TaskStatus.RUNNING, ""

    def visual_commands(self):
        if self.visual_state is None:
            return ()
        base_commands = tuple(super().visual_commands())
        recovered = next(
            c for c in base_commands if c.entity_id == "receiver" and c.part_id == "liquid"
        )
        commands = [
            c for c in base_commands if not (c.entity_id == "receiver" and c.part_id == "liquid")
        ]
        t = self.titration
        height = max(1e-6, t.burette_level_m)
        commands += [
            VisualCommand(
                "burette",
                "liquid",
                scale=(1, 1, height / 0.002),
                translation=(0, 0, self.column_bottom + height / 2),
                opacity=float(t.reservoir_ml > 1e-6),
            ),
            VisualCommand(
                "burette",
                "meniscus",
                translation=(0, 0, self.column_bottom + height),
                opacity=float(t.reservoir_ml > 0),
            ),
            VisualCommand("burette", "droplet", opacity=0),
            VisualCommand("burette", "stream", opacity=0),
        ]
        volume = self.model.volumes["receiver"] + t.pending_ml + t.mixed_ml
        rh = max(1e-5, volume * 1e-6 / self.receiver_vessel["section_area_m2"])
        color = recovered_liquid_color(
            recovered.color, self.model.volumes["receiver"], t.mixed_ml, t.equivalence_ml
        )
        commands.append(
            VisualCommand(
                "receiver",
                "liquid",
                scale=(1, 1, rh / 0.002),
                translation=(0, 0, self.receiver_vessel["floor_m"] + rh / 2),
                opacity=recovered.opacity if volume > 0.01 else 0,
                color=color,
            )
        )
        snap = t.snapshot()
        unit = self.fixture.parameters["burette_column"]["visual_unit_radius_m"]

        def sphere(name, radius, above_floor):
            if radius <= 0:
                return VisualCommand("burette", name, opacity=0)
            z = self.receiver_floor_world + above_floor - self.fixture.position[2]
            return VisualCommand(
                "burette",
                name,
                scale=(radius / unit,) * 3,
                translation=(*self.outlet_local[:2], z),
                opacity=1,
            )

        commands.append(
            sphere(
                "nozzle_bead", snap["nozzle_radius_m"], snap["nozzle_height_above_receiver_floor_m"]
            )
        )
        slots = {d["id"] % 8: d for d in snap["drops"]}
        for i in range(8):
            d = slots.get(i)
            commands.append(
                sphere(f"droplet_{i}", d["radius_m"], d["height_above_receiver_floor_m"])
                if d
                else VisualCommand("burette", f"droplet_{i}", opacity=0)
            )
        return tuple(commands)

    def state_fields(self):
        return {
            "process": {
                **self.model.observe(),
                "titration": self.titration_snapshot(),
                "valve_events": self.valve_events,
            }
        }
