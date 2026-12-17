from dataclasses import dataclass, fields, replace
from math import degrees, exp, isfinite, pi
from random import Random

import numpy as np

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.env.scene.physics.contacts import is_contact_grasped
from ruabench.env.scene.scene_types import BodyWrenchCommand, VisualCommand, configured_entities
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.background_clutter import lab_background_clutter
from ruabench.task.shared.sampling import sample_tabletop_layout
from ruabench.task.shared.scoring import (
    LedgerRule,
    fact_boolean,
    reset_scoring,
    scored_evaluation,
)
from ruabench.task.shared.scoring.score_window import ScoreWindow

__all__ = [
    "CU_MOLAR_MASS",
    "ElectrorecoveryConfig",
    "ElectrorecoveryModel",
    "FARADAY",
    "NI_MOLAR_MASS",
    "Task",
]

# Conservative, effective Cu/Ni recovery model; no simulator dependencies.
#
# This is an engineered two-liquid-region model, not a validated kinetic recipe.
# Seconds, amperes, moles and deposited grams are unscaled.  The near-cathode
# volume and exchange rate represent effective transport, not a literal Nernst
# layer. An inert counterelectrode supplies no Cu or Ni. Only visual growth is
# exaggerated; its fraction must never be used to calculate deposited mass.
#


FARADAY = 96485.33212
CU_MOLAR_MASS = 63.546
NI_MOLAR_MASS = 58.6934


@dataclass(frozen=True)
class ElectrorecoveryConfig:
    liquid_volume_l: float = 8.0
    local_volume_l: float = 0.040
    initial_cu_mol_l: float = 0.004
    initial_ni_mol_l: float = 0.15
    exchange_l_s: float = 0.00003
    current_a: float = 0.10
    max_step_s: float = 0.1
    cathode_area_cm2: float = 84.823
    # Effective partial-current laws, referenced to initial concentrations.
    cu_scale_a: float = 0.15
    cu_reference_v: float = -0.50
    cu_slope_v: float = 0.070
    ni_scale_a: float = 0.020
    ni_reference_v: float = -0.85
    ni_slope_v: float = 0.040
    h2_scale_a: float = 0.002
    h2_reference_v: float = -0.80
    h2_slope_v: float = 0.080
    surface_layer_g: float = 0.00010
    target_cu_g: float = 0.0060
    max_ni_mass_fraction: float = 0.05
    visual_full_mass_g: float = 0.0100
    # Display calibration only: no induction delay is added to deposition.
    visual_cu_color_onset_g: float = 0.0005
    visual_cu_color_full_g: float = 0.0015
    # A conservative numerical colour proxy, not a measured camera threshold.
    visible_silver_surface_fraction: float = 0.60

    def __post_init__(self):
        for field in fields(self):
            if not isfinite(getattr(self, field.name)):
                raise ValueError(f"{field.name} must be finite")
        positive = (
            "liquid_volume_l",
            "local_volume_l",
            "initial_cu_mol_l",
            "initial_ni_mol_l",
            "max_step_s",
            "cathode_area_cm2",
            "cu_scale_a",
            "cu_slope_v",
            "ni_scale_a",
            "ni_slope_v",
            "h2_scale_a",
            "h2_slope_v",
            "surface_layer_g",
            "target_cu_g",
            "visual_full_mass_g",
        )
        if any(getattr(self, name) <= 0 for name in positive):
            raise ValueError("volumes, concentrations, kinetic scales and targets must be positive")
        if self.local_volume_l >= self.liquid_volume_l:
            raise ValueError("local region must be smaller than total liquid volume")
        if self.exchange_l_s < 0 or self.current_a < 0:
            raise ValueError("exchange and current must be nonnegative")
        if not 0 <= self.visual_cu_color_onset_g < self.visual_cu_color_full_g:
            raise ValueError("visible copper colour thresholds must satisfy 0 <= onset < full")
        if not 0 <= self.max_ni_mass_fraction < 1:
            raise ValueError("max_ni_mass_fraction must lie in [0, 1)")
        if not 0 <= self.visible_silver_surface_fraction <= 1:
            raise ValueError("visible surface fraction must lie in [0, 1]")

    def copper_color_fraction(self, cu_g):
        """An illustrative grey-to-copper material blend, not an assay."""
        return max(
            0.0,
            min(
                1.0,
                (cu_g - self.visual_cu_color_onset_g)
                / (self.visual_cu_color_full_g - self.visual_cu_color_onset_g),
            ),
        )


class ElectrorecoveryModel:
    """Call step with the actual circuit state; quality does not latch failure.

    observe(): renderer inputs only; NEVER expose as policy structured state.
    snapshot(): evaluator truth, separate from policy observations.
    diagnostics(): conservation and hidden equivalent cathode potential.
    """

    def __init__(self, config=None):
        self.config = config or ElectrorecoveryConfig()
        c = self.config
        self.time_s = 0.0
        self.cu_local_mol = c.initial_cu_mol_l * c.local_volume_l
        self.cu_bulk_mol = c.initial_cu_mol_l * (c.liquid_volume_l - c.local_volume_l)
        self.ni_solution_mol = c.initial_ni_mol_l * c.liquid_volume_l
        self.cu_deposit_mol = self.ni_deposit_mol = self.h2_mol = 0.0
        self.charge_c = 0.0
        self.surface_ni_mass_fraction = 0.0
        self.current_a = self.cu_current_a = self.ni_current_a = self.h2_current_a = 0.0
        self.potential_v = None
        self.enabled = False

    def _exchange(self, dt):
        c = self.config
        total = self.cu_local_mol + self.cu_bulk_mol
        equilibrium = total * c.local_volume_l / c.liquid_volume_l
        rate = c.exchange_l_s * (1 / c.local_volume_l + 1 / (c.liquid_volume_l - c.local_volume_l))
        local = equilibrium + (self.cu_local_mol - equilibrium) * exp(-rate * dt)
        self.cu_local_mol = local
        self.cu_bulk_mol = total - local

    def _currents(self, potential, dt):
        c = self.config
        cu_ratio = self.cu_local_mol / (c.local_volume_l * c.initial_cu_mol_l)
        ni_ratio = self.ni_solution_mol / (c.liquid_volume_l * c.initial_ni_mol_l)
        cu = c.cu_scale_a * cu_ratio * exp(min(100, (c.cu_reference_v - potential) / c.cu_slope_v))
        ni = c.ni_scale_a * ni_ratio * exp(min(100, (c.ni_reference_v - potential) / c.ni_slope_v))
        h2 = c.h2_scale_a * exp(min(100, (c.h2_reference_v - potential) / c.h2_slope_v))
        # Cannot consume more than exists in this integration step.
        return (
            min(cu, self.cu_local_mol * 2 * FARADAY / dt),
            min(ni, self.ni_solution_mol * 2 * FARADAY / dt),
            h2,
        )

    def _set_currents(self, dt, current):
        if current > 0:
            c = self.config
            cu_coeff = c.cu_scale_a * (self.cu_local_mol / (c.local_volume_l * c.initial_cu_mol_l))
            ni_coeff = c.ni_scale_a * (
                self.ni_solution_mol / (c.liquid_volume_l * c.initial_ni_mol_l)
            )
            h2_scale = c.h2_scale_a
            cu_ref, cu_inv = c.cu_reference_v, 1.0 / c.cu_slope_v
            ni_ref, ni_inv = c.ni_reference_v, 1.0 / c.ni_slope_v
            h2_ref, h2_inv = c.h2_reference_v, 1.0 / c.h2_slope_v
            cu_cap = self.cu_local_mol * 2 * FARADAY / dt
            ni_cap = self.ni_solution_mol * 2 * FARADAY / dt

            def _total(pot):
                cu_e = (cu_ref - pot) * cu_inv
                ni_e = (ni_ref - pot) * ni_inv
                h2_e = (h2_ref - pot) * h2_inv
                cu_v = cu_coeff * exp(100.0 if cu_e > 100.0 else cu_e)
                if cu_v > cu_cap:
                    cu_v = cu_cap
                ni_v = ni_coeff * exp(100.0 if ni_e > 100.0 else ni_e)
                if ni_v > ni_cap:
                    ni_v = ni_cap
                return cu_v + ni_v + h2_scale * exp(100.0 if h2_e > 100.0 else h2_e)

            prev = self.potential_v
            if prev is not None and -4.9 < prev < 4.9:
                lo, hi = max(-5.0, prev - 0.02), min(5.0, prev + 0.02)
                if not (_total(lo) >= current >= _total(hi)):
                    lo, hi = -5.0, 5.0
            else:
                lo, hi = -5.0, 5.0
            while hi - lo > 1e-13:
                mid = (lo + hi) * 0.5
                if _total(mid) > current:
                    lo = mid
                else:
                    hi = mid
            self.potential_v = (lo + hi) * 0.5
            cu, ni, h2 = self._currents(self.potential_v, dt)
            self.cu_current_a, self.ni_current_a, self.h2_current_a = cu, ni, h2
        else:
            self.potential_v = None
            self.cu_current_a = self.ni_current_a = self.h2_current_a = 0.0

    def _substep(self, dt, current):
        self._exchange(dt / 2)
        self._set_currents(dt, current)
        if current > 0:
            cu, ni, h2 = self.cu_current_a, self.ni_current_a, self.h2_current_a
            cu_mol, ni_mol = cu * dt / (2 * FARADAY), ni * dt / (2 * FARADAY)
            self.cu_local_mol -= cu_mol
            self.ni_solution_mol -= ni_mol
            self.cu_deposit_mol += cu_mol
            self.ni_deposit_mol += ni_mol
            self.h2_mol += h2 * dt / (2 * FARADAY)
            self.charge_c += current * dt
            deposited = cu_mol * CU_MOLAR_MASS + ni_mol * NI_MOLAR_MASS
            if deposited > 0:
                fraction = ni_mol * NI_MOLAR_MASS / deposited
                retain = exp(-deposited / self.config.surface_layer_g)
                self.surface_ni_mass_fraction = (
                    retain * self.surface_ni_mass_fraction + (1 - retain) * fraction
                )
        self._exchange(dt / 2)
        self.time_s += dt

    def step(self, dt_s, *, enabled, current_a=None):
        current = self.config.current_a if current_a is None else current_a
        if not isfinite(dt_s) or dt_s < 0 or not isfinite(current) or current < 0:
            raise ValueError("time step and current must be finite and nonnegative")
        if current > 10:
            raise ValueError("effective model supports 0–10 A")
        self.enabled = bool(enabled)
        self.current_a = current if self.enabled else 0.0
        if self.current_a == 0 or dt_s == 0:
            self._set_currents(self.config.max_step_s, self.current_a)
        remaining = dt_s
        while remaining > 1e-12:
            dt = min(remaining, self.config.max_step_s)
            self._substep(dt, self.current_a)
            remaining -= dt
        return self.observe()

    def snapshot(self):
        cu_g = self.cu_deposit_mol * CU_MOLAR_MASS
        ni_g = self.ni_deposit_mol * NI_MOLAR_MASS
        total = cu_g + ni_g
        return {
            "time_s": self.time_s,
            "enabled": self.enabled,
            "current_a": self.current_a,
            "cu_g": cu_g,
            "ni_g": ni_g,
            "deposit_g": total,
            "ni_mass_fraction": ni_g / total if total else 0.0,
            "surface_ni_mass_fraction": self.surface_ni_mass_fraction,
            "cu_local_mol": self.cu_local_mol,
            "cu_bulk_mol": self.cu_bulk_mol,
            "ni_solution_mol": self.ni_solution_mol,
            "h2_mol": self.h2_mol,
            "charge_c": self.charge_c,
            "physical_thickness_um": (cu_g / 8.96 + ni_g / 8.908)
            / self.config.cathode_area_cm2
            * 1e4,
        }

    def observe(self):
        """Renderer-only state, NEVER policy structured observations.

        surface fraction is a material-renderer input, not display text. Silver
        appearance is illustrative; its calibration is not a measured CuNi
        colour/composition relation. Growth is explicitly exaggerated.
        """
        state = self.snapshot()
        return {
            "time_s": self.time_s,
            "output_on": self.enabled,
            "current_a": self.current_a,
            "visual_growth_fraction": min(1.0, state["deposit_g"] / self.config.visual_full_mass_g),
            "copper_color_fraction": self.config.copper_color_fraction(state["cu_g"]),
            "surface_silver_fraction": self.surface_ni_mass_fraction,
            "hydrogen_rate_mol_s": self.h2_current_a / (2 * FARADAY),
        }

    def quality(self):
        state = self.snapshot()
        amount_ok = state["cu_g"] >= self.config.target_cu_g
        purity_ok = state["ni_mass_fraction"] <= self.config.max_ni_mass_fraction
        return {
            "amount_ok": amount_ok,
            "purity_ok": purity_ok,
            "quality_ok": amount_ok and purity_ok,
        }

    def diagnostics(self):
        c = self.config
        return {
            "equivalent_potential_v": self.potential_v,
            "cu_current_a": self.cu_current_a,
            "ni_current_a": self.ni_current_a,
            "h2_current_a": self.h2_current_a,
            "current_balance_a": self.cu_current_a
            + self.ni_current_a
            + self.h2_current_a
            - self.current_a,
            "cu_balance_mol": self.cu_local_mol
            + self.cu_bulk_mol
            + self.cu_deposit_mol
            - c.initial_cu_mol_l * c.liquid_volume_l,
            "ni_balance_mol": self.ni_solution_mol
            + self.ni_deposit_mol
            - c.initial_ni_mol_l * c.liquid_volume_l,
            "charge_balance_c": 2
            * FARADAY
            * (self.cu_deposit_mol + self.ni_deposit_mol + self.h2_mol)
            - self.charge_c,
        }


# Physical knife-switch adapter for the effective Cu/Ni recovery prototype.
#
# Process state is evaluator/renderer truth, never a policy observation.  The
# illustrative surface patches are not calibrated optical measurements.  Only
# the observed hinge angle changes circuit state; policy commands cannot do so.
#


def _score_facts(task, state):
    facts = {}
    facts["circuit_opened_once"] = any(event.get("closed") is False for event in task.switch_events)
    quality = task.model.quality()
    facts["native_amount_ok"] = bool(quality["amount_ok"])
    facts["native_quality_ok"] = bool(quality["quality_ok"])
    facts["native_released_open"] = not task.circuit_closed and task._released_open(state)
    return facts


def _score_fractions(facts, missing):
    controlled = fact_boolean(facts, "circuit_opened_once", missing)
    amount = fact_boolean(facts, "native_amount_ok", missing)
    quality = fact_boolean(facts, "native_quality_ok", missing)
    return {
        "r1": float(controlled),
        "r2": float(controlled and amount),
        "r3": float(quality),
        "r4": float(fact_boolean(facts, "native_released_open", missing)),
    }


class Task(BaseTask):
    task_id = "R-ELECTRORECOVERY-01"
    ledger_rule = LedgerRule(
        weights={"r1": 15, "r2": 30, "r3": 25, "r4": 20, "native": 10},
        modes={"r1": "historical", "r2": "current", "r3": "current", "r4": "current"},
        read=_score_facts,
        fractions=_score_fractions,
    )
    instruction = instruction_template("R-ELECTRORECOVERY-01")
    config_fields = frozenset(
        {
            "entities",
            "timeout_s",
            "required_dwell_s",
            "visual_hz",
            "process_config",
            "open_threshold_rad",
            "reclose_threshold_rad",
            "open_angle_rad",
            "switch_upper_angle_rad",
            "max_open_drift_rad",
            "max_open_speed_rad_s",
            "release_contact_n",
            "hinge_friction_nm",
            "hinge_inertia_kg_m2",
            "apparatus_layout",
        }
    )

    def __init__(self, config):
        self.config = config
        self.timeout_s = float(config.get("timeout_s", 600.0))
        self.dwell_s = float(config.get("required_dwell_s", 2.0))
        self.visual_hz = float(config.get("visual_hz", 25.0))
        self.open_threshold_rad = float(config.get("open_threshold_rad", 0.20))
        self.reclose_threshold_rad = float(config.get("reclose_threshold_rad", 0.10))
        self.open_angle_rad = float(config.get("open_angle_rad", pi / 2))
        self.switch_upper_angle_rad = float(config.get("switch_upper_angle_rad", 110 * pi / 180))
        self.max_open_drift_rad = float(config.get("max_open_drift_rad", pi / 180))
        self.max_open_speed_rad_s = float(config.get("max_open_speed_rad_s", 0.05))
        self.release_contact_n = float(config.get("release_contact_n", 0.1))
        self.hinge_friction_nm = float(config.get("hinge_friction_nm", 0.12))
        self.hinge_inertia_kg_m2 = float(config.get("hinge_inertia_kg_m2", 0.0011))
        self.model_config = ElectrorecoveryConfig(**dict(config.get("process_config", {})))
        self.validate_config()
        self.sample_episode(self.configured_seed)
        self.switch_parameters = next(
            e.parameters for e in self.definitions if e.entity_id == "knife_switch"
        )
        self.hinge_mass_kg = float(self.switch_parameters["mass_kg"])
        self.hinge_com_m = tuple(self.switch_parameters["center_of_mass_m"])
        if not isfinite(self.hinge_mass_kg) or self.hinge_mass_kg <= 0:
            raise ValueError("knife-switch moving mass must be positive and finite")
        if len(self.hinge_com_m) != 3 or not all(isfinite(v) for v in self.hinge_com_m):
            raise ValueError("knife-switch COM must have three finite coordinates")
        self.instruction = (
            f"Recover at least {self.model_config.target_cu_g:g} g of newly deposited copper "
            f"with cumulative nickel mass fraction at most {self.model_config.max_ni_mass_fraction:g}. "
            f"Open the knife switch to at least {degrees(self.open_angle_rad):g} degrees, release it "
            "and keep it open and stable "
            f"for {self.dwell_s:g} seconds within {self.timeout_s:g} seconds. Pausing and "
            "restarting are allowed. Growth and silver patches are illustrative, not assays. "
            "The current display rounds to 0.01 A; a nonzero current below 0.005 A may read 0.00."
        )
        self._reset_state()

    def validate_config(self):
        super().validate_config()
        for name in (
            "timeout_s",
            "dwell_s",
            "visual_hz",
            "open_threshold_rad",
            "open_angle_rad",
            "max_open_speed_rad_s",
            "release_contact_n",
            "hinge_inertia_kg_m2",
        ):
            try:
                as_float(getattr(self, name), name, positive=True)
            except ValueError:
                raise ValueError(f"{name} must be positive and finite") from None
        if not isfinite(self.reclose_threshold_rad) or not (
            0 <= self.reclose_threshold_rad < self.open_threshold_rad < self.open_angle_rad
        ):
            raise ValueError("knife-switch thresholds must satisfy 0 <= reclose < open < target")
        if not pi / 2 <= self.open_angle_rad < self.switch_upper_angle_rad < pi:
            raise ValueError(
                "switch target must be at least 90 degrees within its mechanical travel"
            )
        if not isfinite(self.max_open_drift_rad) or self.max_open_drift_rad <= 0:
            raise ValueError("open drift limit must be positive and finite")
        if self.dwell_s >= self.timeout_s or self.visual_hz > 500:
            raise ValueError("dwell must fit the episode and visual_hz must be at most 500")
        if not isfinite(self.hinge_friction_nm) or self.hinge_friction_nm < 0:
            raise ValueError("hinge friction must be finite and nonnegative")
        if not 0 <= self.model_config.current_a <= 9.99:
            raise ValueError("three-digit current display supports 0–9.99 A")
        ids = {e["entity_id"] for e in self.config.entities}
        if not {"knife_switch", "cathode", "dc_supply"} <= ids:
            raise ValueError(
                "electrorecovery requires knife_switch, cathode and dc_supply entities"
            )

    @reset_scoring
    def sample_episode(self, seed):
        self.begin_episode(seed)
        self.definitions = configured_entities(self.task_id, self.config.entities)
        self.definitions = tuple(
            replace(
                entity,
                parameters={
                    **entity.parameters,
                    "angle_limits_rad": [0.0, self.switch_upper_angle_rad],
                },
            )
            if entity.entity_id == "knife_switch"
            else entity
            for entity in self.definitions
        )
        self._occupied_xy_m = ()
        self.sampled = {"seed": seed, "apparatus_offsets_xy_m": {}}
        layout = self.config.get("apparatus_layout")
        if layout is None:
            return

        rng = Random(f"{seed}:{self.task_id}:apparatus")
        side = rng.choice(tuple(layout))
        self.definitions, offsets, self._occupied_xy_m = sample_tabletop_layout(
            self.definitions, layout[side], rng
        )
        self.sampled.update(apparatus_side=side, apparatus_offsets_xy_m=offsets)

    def background_clutter_spec(self):
        return lab_background_clutter(super().background_clutter_spec(), self._occupied_xy_m)

    def _reset_state(self):
        self.model = ElectrorecoveryModel(self.model_config)
        self.circuit_closed = True
        self.off_since_s = None
        self.stable_since_s = None
        self.stable_angle_bounds = None
        self.visual_tick = -1
        self._emitted_visuals = {}
        self.switch_events = []
        self._remaining_updates = 0
        self.max_physics_dt_s = 0.0
        self.friction_diagnostics = {}
        self.friction_positive_work_j = 0.0
        self._pre_update_friction_work_j = 0.0
        self._reset_work_on_substep = False
        self._terminal = None

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)

    @reset_scoring
    def reset(self, context, rng):
        # Override this runtime instance, preserving the referenced asset and all colliders.
        from pxr import UsdPhysics

        switch = context.get("knife_switch")
        joint = UsdPhysics.RevoluteJoint(
            switch.sim.stage.GetPrimAtPath(switch.prim_path + "/hinge")
        )
        if not joint:
            raise ValueError("electrorecovery knife-switch hinge is missing")
        joint.GetUpperLimitAttr().Set(degrees(self.switch_upper_angle_rad))
        drive = UsdPhysics.DriveAPI(joint.GetPrim(), "angular")
        if drive.GetStiffnessAttr().Get() != 0:
            raise ValueError("knife switch must remain passive")
        self._reset_state()

    def update(self, state, dt):
        if not isfinite(dt) or dt <= 0:
            raise ValueError("physics dt must be positive and finite")
        self._pre_update_friction_work_j = self.friction_positive_work_j
        self._reset_work_on_substep = True
        wrench = self._hinge_friction(state, dt)
        # In a decimated window the full snapshot supplies the first pre-step
        # angle. Each interior post-step sample supplies the next pre-step angle.
        steps = getattr(self, "_ruabench_decimated_substeps", 1)
        self._remaining_updates = steps - 1
        self._advance_circuit(state["entities"]["knife_switch"]["angle_rad"], dt / steps)
        tick = int(self.model.time_s * self.visual_hz + 1e-8)
        if tick == self.visual_tick:
            return (wrench,)
        self.visual_tick = tick
        emitted = getattr(self, "_emitted_visuals", None)
        if emitted is None:
            emitted = self._emitted_visuals = {}
        changed = []
        for command in self.visual_commands():
            key = (command.entity_id, command.part_id)
            if emitted.get(key) != command:
                emitted[key] = command
                changed.append(command)
        return (wrench, *changed)

    def _advance_circuit(self, angle, dt):
        angle = float(angle)
        if not isfinite(angle):
            raise ValueError("knife-switch angle must be finite")
        closed = self.circuit_closed
        if angle >= self.open_threshold_rad:
            closed = False
        elif angle <= self.reclose_threshold_rad:
            closed = True
        if closed != self.circuit_closed:
            self.switch_events.append(
                {
                    "sample_time_s": self.model.time_s,
                    "angle_rad": angle,
                    "closed": closed,
                    # Pre-step geometry can lag a threshold crossing by one step.
                    "crossing_time_uncertainty_s": dt,
                }
            )
            self.off_since_s = None if closed else self.model.time_s
            self.stable_since_s = None
        self.circuit_closed = closed
        self.max_physics_dt_s = max(self.max_physics_dt_s, dt)
        self.model.step(dt, enabled=closed)

    def step_substep_events(self, scene, dt, sim_time_s):
        # The last post-step observation is evaluated by the regular snapshot.
        if not self._remaining_updates or self._terminal is not None:
            return
        self._remaining_updates -= 1
        angle, speed, _, _ = scene.get("knife_switch").read_substep_hinge(dt)
        if not self.circuit_closed or self.model.time_s >= self.timeout_s - 1e-9:
            state = scene.read_substep_state(("knife_switch",), dt, sim_time_s)
            switch = state["entities"]["knife_switch"]
            switch["angle_rad"] = angle
            switch["angular_velocity_rad_s"] = speed
            # Observe release before changing the circuit. A terminal event
            # must settle against this sample even if the hand returns later.
            self._observe_release(state, intermediate=True)
            if self._terminal is not None:
                self.evaluate(state)
                return
        self._advance_circuit(angle, dt)

    def begin_score_window(self, length):
        if self._terminal is not None:
            return None
        budget = self._remaining_updates
        idx = 0
        pred_closed = self.circuit_closed
        pred_time = self.model.time_s

        def observe(scene, dt, now):
            nonlocal idx, pred_closed, pred_time
            if idx >= budget:
                idx += 1
                return None
            switch = scene.get("knife_switch")
            angle, speed, _, _ = switch.read_substep_hinge(dt)
            angle = float(angle)
            speed = float(speed)
            grasped = False
            finger_forces = None
            if not pred_closed or pred_time >= self.timeout_s - 1e-7:
                if hasattr(switch, "read_substep_contact_force"):
                    robot = getattr(scene, "_substep_robot_contacts", None)
                    contact = switch.read_substep_contact_force(robot)
                    grasped = bool(is_contact_grasped(contact))
                else:
                    sub = scene.read_substep_state(("knife_switch",), dt, now)
                    sw = sub["entities"]["knife_switch"]
                    contact = sw.get("contact_force_n")
                    grasped = bool(sw.get("grasped", False))
                if contact is not None:
                    finger_forces = tuple(
                        (
                            k,
                            float(v)
                            if isinstance(v, (int, float, np.integer, np.floating))
                            and not isinstance(v, (bool, np.bool_))
                            else v,
                        )
                        for k in ("left_finger_n", "right_finger_n")
                        if k in contact
                        for v in (contact[k],)
                    )
            if isfinite(angle):
                if angle >= self.open_threshold_rad:
                    pred_closed = False
                elif angle <= self.reclose_threshold_rad:
                    pred_closed = True
            pred_time += dt
            idx += 1
            return (float(now), angle, speed, grasped, finger_forces)

        return ScoreWindow(self, length, observe, self._electro_window)

    def _electro_window(self, frames, dt):
        valid = [f for f in frames if f is not None]
        if not valid or self._terminal is not None:
            return
        angles = np.fromiter((f[1] for f in valid), dtype=np.float64, count=len(valid))
        speeds = np.fromiter((f[2] for f in valid), dtype=np.float64, count=len(valid))
        open_ok = (
            (angles >= pi / 2)
            & (angles >= self.open_angle_rad)
            & (np.abs(speeds) < self.max_open_speed_rad_s)
        )
        for idx, (sim_time_s, angle, speed, grasped, finger_forces) in enumerate(valid):
            if not self._remaining_updates or self._terminal is not None:
                break
            self._remaining_updates -= 1
            if not self.circuit_closed or self.model.time_s >= self.timeout_s - 1e-9:
                if open_ok[idx] or self.model.time_s >= self.timeout_s - 1e-9:
                    contact = None if finger_forces is None else dict(finger_forces)
                    state = {
                        "sim_time_s": sim_time_s,
                        "entities": {
                            "knife_switch": {
                                "angle_rad": angle,
                                "angular_velocity_rad_s": speed,
                                "grasped": grasped,
                                "contact_force_n": contact,
                            }
                        },
                    }
                    self._observe_release(state, intermediate=True)
                    if self._terminal is not None:
                        self.evaluate(state)
                        break
                else:
                    self.stable_since_s = None
                    self.stable_angle_bounds = None
            self._advance_circuit(angle, dt)

    def _hinge_friction(self, state, dt):
        """Bounded static-friction approximation, with no preferred angle.

        The fixed pivot carries the reaction. Existing joint damping is not
        applied again. Above the numerical static-speed epsilon the friction
        never does positive work; tiny static-regime work is explicitly logged.
        """
        switch = state["entities"]["knife_switch"]
        rotation, axis = switch["rotation"], switch["axis"]
        omega = float(switch["angular_velocity_rad_s"])
        values = [omega, *axis, *(v for row in rotation for v in row)]
        if not all(isfinite(v) for v in values):
            raise ValueError("hinge wrench needs finite world rotation, axis and angular velocity")
        if abs(sum(v * v for v in axis) - 1) > 1e-6:
            raise ValueError("hinge world axis must be normalized")
        lever = [sum(rotation[i][j] * self.hinge_com_m[j] for j in range(3)) for i in range(3)]
        gravity = self.hinge_mass_kg * 9.81 * (lever[0] * axis[1] - lever[1] * axis[0])
        limit = self.hinge_friction_nm
        magnitude = max(-limit, min(limit, -gravity - self.hinge_inertia_kg_m2 * omega / dt))
        static_epsilon = 1e-4
        if abs(omega) > static_epsilon and magnitude * omega > 0:
            magnitude = 0.0
        power = magnitude * omega
        self.friction_positive_work_j += max(0.0, power) * dt
        self.friction_diagnostics = {
            "gravity_torque_nm": gravity,
            "friction_torque_nm": magnitude,
            "angular_velocity_rad_s": omega,
            "power_w": power,
            "positive_work_j": self.friction_positive_work_j,
            "static_speed_epsilon_rad_s": static_epsilon,
            "limit_nm": limit,
            "physics_dt_s": dt,
        }
        return BodyWrenchCommand("knife_switch", torque_nm=tuple(magnitude * v for v in axis))

    def step_substep_forces(self, scene, dt):
        switch = scene.get("knife_switch")
        _, omega, axis, rotation = switch.read_substep_hinge(dt)
        lever = [sum(rotation[i][j] * self.hinge_com_m[j] for j in range(3)) for i in range(3)]
        gravity = self.hinge_mass_kg * 9.81 * (lever[0] * axis[1] - lever[1] * axis[0])
        limit = self.hinge_friction_nm
        magnitude = max(-limit, min(limit, -gravity - self.hinge_inertia_kg_m2 * omega / dt))
        static_epsilon = 1e-4
        if abs(omega) > static_epsilon and magnitude * omega > 0:
            magnitude = 0.0
        if getattr(self, "_reset_work_on_substep", False):
            self.friction_positive_work_j = getattr(
                self, "_pre_update_friction_work_j", self.friction_positive_work_j
            )
            self._reset_work_on_substep = False
        power = magnitude * omega
        self.friction_positive_work_j += max(0.0, power) * dt
        self.friction_diagnostics = {
            "gravity_torque_nm": gravity,
            "friction_torque_nm": magnitude,
            "angular_velocity_rad_s": omega,
            "power_w": power,
            "positive_work_j": self.friction_positive_work_j,
            "static_speed_epsilon_rad_s": static_epsilon,
            "limit_nm": limit,
            "physics_dt_s": dt,
        }
        switch.apply_wrench((0.0, 0.0, 0.0), tuple(float(magnitude * v) for v in axis))

    def _released_open(self, state):
        switch = state["entities"]["knife_switch"]
        force = switch.get("contact_force_n")
        if force is None:
            return False
        required = ("left_finger_n", "right_finger_n")
        if any(name not in force or not isfinite(force[name]) for name in required):
            return False
        return (
            switch["angle_rad"] >= pi / 2
            and switch["angle_rad"] >= self.open_angle_rad
            and abs(switch["angular_velocity_rad_s"]) < self.max_open_speed_rad_s
            and not switch.get("grasped", False)
            and all(0 <= force[name] <= self.release_contact_n for name in required)
        )

    @scored_evaluation
    def evaluate(self, state):
        if self._terminal is not None:
            return self._terminal
        return self._observe_release(state, intermediate=False)

    def _observe_release(self, state, *, intermediate):
        now = self.model.time_s
        geometry_ready = not self.circuit_closed and self._released_open(state)
        angle = float(state["entities"]["knife_switch"]["angle_rad"])
        if not geometry_ready:
            self.stable_since_s = None
            self.stable_angle_bounds = None
        elif self.stable_since_s is None:
            self.stable_since_s = now
            self.stable_angle_bounds = (angle, angle)
        else:
            lo, hi = self.stable_angle_bounds
            self.stable_angle_bounds = (min(lo, angle), max(hi, angle))
            if (
                self.stable_angle_bounds[1] - self.stable_angle_bounds[0]
                > self.max_open_drift_rad + 1e-12
            ):
                self.stable_since_s = now
                self.stable_angle_bounds = (angle, angle)
        stable_s = 0.0 if self.stable_since_s is None else now - self.stable_since_s
        off_s = 0.0 if self.off_since_s is None else now - self.off_since_s
        held = geometry_ready and min(stable_s, off_s) >= self.dwell_s - 1e-9
        if intermediate and not held and now < self.timeout_s - 1e-9:
            return None
        truth = self.model.snapshot()
        metrics = {
            "cu_g": truth["cu_g"],
            "ni_g": truth["ni_g"],
            "ni_mass_fraction": truth["ni_mass_fraction"],
            "stable_open_s": stable_s,
            "switch_angle_rad": angle,
            "open_angle_drift_rad": (
                0.0
                if self.stable_angle_bounds is None
                else self.stable_angle_bounds[1] - self.stable_angle_bounds[0]
            ),
            "circuit_off_s": off_s,
            "max_crossing_time_uncertainty_s": self.max_physics_dt_s,
        }
        if held and self.model.quality()["quality_ok"] and now <= self.timeout_s + 1e-9:
            self._terminal = TaskResult(TaskStatus.SUCCESS, "recovered_and_released_open", metrics)
        elif now >= self.timeout_s - 1e-9:
            reason = (
                "electrorecovery_quality_at_horizon"
                if not self.model.quality()["quality_ok"]
                else "electrorecovery_switch_not_released_at_horizon"
            )
            self._terminal = TaskResult(TaskStatus.FAILURE, reason, metrics)
        return self._terminal or TaskResult(TaskStatus.RUNNING, metrics=metrics)

    def state_fields(self):
        """Evaluator/diagnostic data; world.public_observation does not expose it."""
        return {
            "process": {
                **self.model.snapshot(),
                "diagnostics": self.model.diagnostics(),
                "circuit_closed": self.circuit_closed,
                "off_since_s": self.off_since_s,
                "stable_since_s": self.stable_since_s,
                "switch_events": [dict(event) for event in self.switch_events],
                "max_crossing_time_uncertainty_s": self.max_physics_dt_s,
                "hinge_friction": dict(self.friction_diagnostics),
            }
        }

    def visual_commands_at_reset(self, _state):
        """Project the reset model before the renderer captures its first frame."""
        commands = self.visual_commands()
        self._emitted_visuals = {
            (command.entity_id, command.part_id): command for command in commands
        }
        return commands

    def visual_commands(self):
        """Match the authoring state_visuals mapping without importing scripts.

        Growth fraction varies continuously; patch activation is quantized over
        the 32 authored patches. The supply has all 21 authored segments; its
        decimal point is fixed and its value is actual current rounded to 0.01 A.
        """
        visual = self.model.observe()
        growth = visual["visual_growth_fraction"]
        silver = visual["surface_silver_fraction"]
        color_fraction = visual["copper_color_fraction"]
        grey, copper = (0.72, 0.75, 0.77), (0.67, 0.11, 0.065)
        surface_color = tuple(a + (b - a) * color_fraction for a, b in zip(grey, copper))
        radius = 0.5 + 0.5 * growth
        commands = [
            VisualCommand("cathode", "core", opacity=float(growth == 0)),
            VisualCommand(
                "cathode",
                "copper_shell",
                opacity=float(growth > 0),
                color=surface_color,
                scale=(radius, radius, 1.0),
            ),
        ]
        active_patches = round(silver * 32)
        for i in range(32):
            if i < active_patches:
                commands.append(
                    VisualCommand(
                        "cathode",
                        f"nickel_{i:02d}",
                        opacity=1.0,
                        scale=(radius, radius, 1.0),
                    )
                )
            else:
                commands.append(VisualCommand("cathode", f"nickel_{i:02d}", opacity=0.0))
        segments = (
            "abcdef",
            "bc",
            "abdeg",
            "abcdg",
            "bcfg",
            "acdfg",
            "acdefg",
            "abc",
            "abcdefg",
            "abcdfg",
        )
        current_digits = f"{int(self.model.current_a * 100 + 0.5):03d}"
        for i, number in enumerate(current_digits):
            for segment in "abcdefg":
                commands.append(
                    VisualCommand(
                        "dc_supply",
                        f"digit_{i}_{segment}",
                        opacity=float(segment in segments[int(number)]),
                    )
                )
        return tuple(commands)
