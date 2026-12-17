"""Finite-energy water distillation for the fixed-receiver lamp-snuff task.

This reduced engineering model starts with 600 mL of preheated dilute salt
water.  It is not a warm-up demonstration or a calibrated laboratory still.
One gram of water is approximated as one mL; the very small boiling-point
elevation of 0.6 g NaCl in 600 mL water is neglected.  Salt never volatilizes.

Heat enters a finite hot support, transfers to a well-mixed boiler, and pays
water's latent heat.  Vapor condenses into a finite liquid hold-up, which
drains into the fixed receiver.  After snuffing there is no heat input: only
the support's heat *above the boiling point* can still drive boiling.  The
boiler's large sensible heat below that point is not a source of free vapor.
The head and sensor temperatures are lagged observations, not purity/goal
indicators.  Their negligible heat capacities are outside the energy ledger.
"""

from dataclasses import dataclass, fields
from math import ceil, exp, isfinite

import numpy as np


@dataclass(frozen=True)
class DistillationParameters:
    ambient_temp_c: float = 24.0
    boiling_temp_c: float = 100.0
    initial_water_ml: float = 600.0
    salt_g: float = 0.6
    initial_liquid_temp_c: float = 100.0
    initial_support_temp_c: float | None = None
    initial_vapour_ml: float = 0.0
    initial_condensate_ml: float = 0.0
    initial_receiver_ml: float = 0.0
    burner_power_w: float = 90.0
    water_heat_capacity_j_g_k: float = 4.18
    latent_heat_j_g: float = 2257.0
    boiler_glass_heat_capacity_j_k: float = 45.0
    support_heat_capacity_j_k: float = 35.0
    support_to_liquid_w_k: float = 3.0
    support_ambient_loss_w_k: float = 0.35
    liquid_ambient_loss_w_k: float = 0.12
    vapor_condensation_tau_s: float = 1.5
    drain_tau_s: float = 2.0
    head_response_tau_s: float = 4.0
    sensor_response_tau_s: float = 1.0
    coolant_water_ml: float = 1000.0
    coolant_initial_temp_c: float = 20.0
    snuff_dwell_s: float = 0.3
    minimum_boiler_ml: float = 20.0
    settled_pending_ml: float = 0.01
    settled_flow_ml_s: float = 0.001
    integration_max_step_s: float = 0.01

    def validate(self):
        for entry in fields(self):
            value = getattr(self, entry.name)
            if value is not None and (
                (
                    not isinstance(value, (int, float, np.integer, np.floating))
                    or isinstance(value, (bool, np.bool_))
                )
                or not isfinite(value)
            ):
                raise ValueError(f"{entry.name} must be a finite number")
        nonnegative = (
            "salt_g",
            "initial_vapour_ml",
            "initial_condensate_ml",
            "initial_receiver_ml",
            "support_ambient_loss_w_k",
            "liquid_ambient_loss_w_k",
        )
        for key in nonnegative:
            if getattr(self, key) < 0:
                raise ValueError(f"{key} must be nonnegative")
        positive = (
            "initial_water_ml",
            "burner_power_w",
            "water_heat_capacity_j_g_k",
            "latent_heat_j_g",
            "boiler_glass_heat_capacity_j_k",
            "support_heat_capacity_j_k",
            "support_to_liquid_w_k",
            "vapor_condensation_tau_s",
            "drain_tau_s",
            "head_response_tau_s",
            "sensor_response_tau_s",
            "snuff_dwell_s",
            "minimum_boiler_ml",
            "coolant_water_ml",
            "settled_pending_ml",
            "settled_flow_ml_s",
            "integration_max_step_s",
        )
        for key in positive:
            if getattr(self, key) <= 0:
                raise ValueError(f"{key} must be positive")
        if self.boiling_temp_c <= self.ambient_temp_c:
            raise ValueError("boiling temperature must exceed ambient")
        if not self.ambient_temp_c <= self.initial_liquid_temp_c <= self.boiling_temp_c:
            raise ValueError("initial boiler temperature outside liquid range")
        if self.initial_water_ml <= self.minimum_boiler_ml:
            raise ValueError("initial boiler must exceed the minimum retained water")
        if (
            self.initial_support_temp_c is not None
            and self.initial_support_temp_c < self.ambient_temp_c
        ):
            raise ValueError("initial support cannot be below ambient")
        if self.coolant_initial_temp_c >= self.ambient_temp_c:
            raise ValueError(
                "the finite coolant reservoir must start below modeled condensate temperature"
            )
        if self.integration_max_step_s > 0.02:
            raise ValueError("maximum internal step must be <= 0.02 seconds")


class DistillationShutdownModel:
    """Stateful scalar process; only actual cap coverage can snuff the flame.

    ``covered`` means geometrically seated/covering, supplied by the native task
    adapter.  It is not a distance-to-tool or an instruction-start trigger.
    Once continuously covered for ``snuff_dwell_s``, extinction latches.  This
    task does not include relighting.  Ordinary robot/observation time is real
    process time: there is no hidden time multiplier.
    """

    def __init__(self, params=None, **overrides):
        if isinstance(params, DistillationParameters):
            values = {f.name: getattr(params, f.name) for f in fields(params)}
        else:
            values = dict(params or {})
        values.update(overrides)
        self.params = DistillationParameters(**values)
        self.params.validate()
        p = self.params
        self.time_s = 0.0
        self.boiler_ml = p.initial_water_ml
        self.vapour_ml = p.initial_vapour_ml
        self.condensate_ml = p.initial_condensate_ml
        self.receiver_ml = p.initial_receiver_ml
        self.salt_g = p.salt_g
        self.initial_total_water_ml = (
            self.boiler_ml + self.vapour_ml + self.condensate_ml + self.receiver_ml
        )
        self.liquid_energy_j = self._liquid_capacity() * (
            p.initial_liquid_temp_c - p.ambient_temp_c
        )
        # Preheated steady support temperature for the initial lit-burner state.
        initial_hot = p.initial_support_temp_c
        if initial_hot is None:
            initial_hot = (
                p.burner_power_w
                + p.support_to_liquid_w_k * p.initial_liquid_temp_c
                + p.support_ambient_loss_w_k * p.ambient_temp_c
            ) / (p.support_to_liquid_w_k + p.support_ambient_loss_w_k)
        self.support_energy_j = p.support_heat_capacity_j_k * (initial_hot - p.ambient_temp_c)
        self.head_temp_c = p.initial_liquid_temp_c
        self.sensor_temp_c = p.initial_liquid_temp_c
        self.covered_s = 0.0
        self.flame_on = True
        self.extinguished_s = None
        self.input_energy_j = 0.0
        self.ambient_loss_j = 0.0
        self.condenser_heat_rejected_j = 0.0
        self.boiling_rate_ml_s = 0.0
        self.condensing_rate_ml_s = 0.0
        self.flow_ml_s = 0.0
        self.total_evaporated_ml = 0.0
        self.failure = ""
        self.initial_energy_j = self.total_energy_j

    def _liquid_capacity(self):
        p = self.params
        return self.boiler_ml * p.water_heat_capacity_j_g_k + p.boiler_glass_heat_capacity_j_k

    @property
    def liquid_temp_c(self):
        return self.params.ambient_temp_c + self.liquid_energy_j / self._liquid_capacity()

    @property
    def support_temp_c(self):
        p = self.params
        return p.ambient_temp_c + self.support_energy_j / p.support_heat_capacity_j_k

    @property
    def _vapour_enthalpy_j_g(self):
        p = self.params
        return p.latent_heat_j_g + p.water_heat_capacity_j_g_k * (
            p.boiling_temp_c - p.ambient_temp_c
        )

    @property
    def total_energy_j(self):
        return (
            self.liquid_energy_j
            + self.support_energy_j
            + self.vapour_ml * self._vapour_enthalpy_j_g
        )

    @property
    def mass_error_ml(self):
        return (
            self.boiler_ml
            + self.vapour_ml
            + self.condensate_ml
            + self.receiver_ml
            - self.initial_total_water_ml
        )

    @property
    def energy_error_j(self):
        return (
            self.total_energy_j
            + self.ambient_loss_j
            + self.condenser_heat_rejected_j
            - self.initial_energy_j
            - self.input_energy_j
        )

    @property
    def pipe_ml(self):
        return self.vapour_ml + self.condensate_ml

    @property
    def pending_ml_upper_bound(self):
        """Conservative future distillate bound *after* the flame is off.

        This intentionally does not count 600 g of near-boiling water's energy
        relative to room temperature as evaporation energy.  Once below the
        boiling point, that sensible energy is not available for boiling.
        """
        p = self.params
        hot_surplus = p.support_heat_capacity_j_k * max(0.0, self.support_temp_c - p.boiling_temp_c)
        boiler_surplus = max(
            0.0,
            self.liquid_energy_j - self._liquid_capacity() * (p.boiling_temp_c - p.ambient_temp_c),
        )
        return self.pipe_ml + (hot_surplus + boiler_surplus) / p.latent_heat_j_g

    @property
    def settled(self):
        p = self.params
        return (
            not self.flame_on
            and self.pending_ml_upper_bound <= p.settled_pending_ml
            and self.flow_ml_s <= p.settled_flow_ml_s
            and self.boiling_rate_ml_s <= p.settled_flow_ml_s
        )

    @property
    def temperature_c(self):
        return round(self.sensor_temp_c, 1)

    def advance(self, dt, covered=False):
        if (
            (
                not isinstance(dt, (int, float, np.integer, np.floating))
                or isinstance(dt, (bool, np.bool_))
            )
            or not isfinite(dt)
            or dt <= 0
        ):
            raise ValueError("dt must be positive and finite")
        if not isinstance(covered, bool):
            raise ValueError("covered must be bool from the physical cap predicate")
        count = max(1, ceil(dt / self.params.integration_max_step_s - 1e-12))
        step = dt / count
        for _ in range(count):
            self._step(step, covered)
        return self.observe()

    def _step(self, dt, covered):
        p = self.params
        self.time_s += dt
        if self.flame_on:
            self.covered_s = self.covered_s + dt if covered else 0.0
            if self.covered_s + 1e-12 >= p.snuff_dwell_s:
                self.flame_on = False
                self.extinguished_s = self.time_s

        # Equal/opposite heat between finite support and liquid; losses go to
        # the ambient ledger.  Small substeps make the explicit update stable.
        hot, liquid = self.support_temp_c, self.liquid_temp_c
        heat_input = (p.burner_power_w if self.flame_on else 0.0) * dt
        heat_transfer = p.support_to_liquid_w_k * (hot - liquid) * dt
        hot_loss = p.support_ambient_loss_w_k * (hot - p.ambient_temp_c) * dt
        liquid_loss = p.liquid_ambient_loss_w_k * (liquid - p.ambient_temp_c) * dt
        self.support_energy_j += heat_input - heat_transfer - hot_loss
        self.liquid_energy_j += heat_transfer - liquid_loss
        self.input_energy_j += heat_input
        self.ambient_loss_j += hot_loss + liquid_loss

        capacity = self._liquid_capacity()
        boiling_energy = capacity * (p.boiling_temp_c - p.ambient_temp_c)
        excess = max(0.0, self.liquid_energy_j - boiling_energy)
        evaporated = min(self.boiler_ml, excess / p.latent_heat_j_g)
        if evaporated:
            self.boiler_ml -= evaporated
            self.vapour_ml += evaporated
            # Escaping mass carries both latent heat and sensible enthalpy.
            self.liquid_energy_j -= evaporated * self._vapour_enthalpy_j_g
            self.total_evaporated_ml += evaporated
        self.boiling_rate_ml_s = evaporated / dt

        # The condenser removes the vapor's sensible+latent heat into cooling
        # water, yielding room-temperature liquid in a separate hold-up pool.
        condensed = self.vapour_ml * (1.0 - exp(-dt / p.vapor_condensation_tau_s))
        self.vapour_ml -= condensed
        self.condensate_ml += condensed
        self.condenser_heat_rejected_j += condensed * self._vapour_enthalpy_j_g
        drained = self.condensate_ml * (1.0 - exp(-dt / p.drain_tau_s))
        self.condensate_ml -= drained
        self.receiver_ml += drained
        self.condensing_rate_ml_s = condensed / dt
        self.flow_ml_s = drained / dt

        # Reduced observation dynamics: steam keeps the head near the boiler
        # temperature; after vapor clears, head/sensor relax toward room air.
        steam_present = evaporated > 1e-12 or self.vapour_ml > 1e-5
        head_target = self.liquid_temp_c if steam_present else p.ambient_temp_c
        self.head_temp_c += (head_target - self.head_temp_c) * (
            1.0 - exp(-dt / p.head_response_tau_s)
        )
        self.sensor_temp_c += (self.head_temp_c - self.sensor_temp_c) * (
            1.0 - exp(-dt / p.sensor_response_tau_s)
        )
        if self.boiler_ml < p.minimum_boiler_ml:
            self.failure = self.failure or "insufficient_boiler_residue"
        coolant_temp = p.coolant_initial_temp_c + self.condenser_heat_rejected_j / (
            p.coolant_water_ml * p.water_heat_capacity_j_g_k
        )
        if coolant_temp >= p.ambient_temp_c:
            self.failure = self.failure or "cooling_reservoir_warmed"
        if min(self.boiler_ml, self.vapour_ml, self.condensate_ml, self.receiver_ml) < -1e-10:
            self.failure = self.failure or "negative_inventory"

    def observe(self):
        return {
            "time_s": self.time_s,
            "receiver_ml": self.receiver_ml,
            "boiler_ml": self.boiler_ml,
            "boiler_water_ml": self.boiler_ml,
            "vapour_ml": self.vapour_ml,
            "condensate_ml": self.condensate_ml,
            "pipe_ml": self.pipe_ml,
            "boiling_rate_ml_s": self.boiling_rate_ml_s,
            "condensing_rate_ml_s": self.condensing_rate_ml_s,
            "flow_ml_s": self.flow_ml_s,
            "liquid_temp_c": self.liquid_temp_c,
            "support_temp_c": self.support_temp_c,
            "head_temp_c": self.head_temp_c,
            "temperature_c": self.temperature_c,
            "thermometer_c": self.temperature_c,
            "flame_on": self.flame_on,
            "extinguished_s": self.extinguished_s,
            "extinguish_cover_s": self.covered_s,
            "settled": self.settled,
            "pending_ml_upper_bound": self.pending_ml_upper_bound,
            "mass_error_ml": self.mass_error_ml,
            "energy_error_j": self.energy_error_j,
            "salt_g": self.salt_g,
            "salt_in_receiver_g": 0.0,
            "total_evaporated_ml": self.total_evaporated_ml,
            "input_energy_j": self.input_energy_j,
            "ambient_loss_j": self.ambient_loss_j,
            "condenser_heat_rejected_j": self.condenser_heat_rejected_j,
            # Finite recirculating reservoir diagnostic. The baseline's short
            # run rejects only a few kJ, warming 1 L by about 1–2 K. Condensate
            # is modeled at ambient, valid while this reservoir remains colder
            # than ambient. This is not an indefinitely regulated chiller.
            "coolant_temp_c": self.params.coolant_initial_temp_c
            + self.condenser_heat_rejected_j
            / (self.params.coolant_water_ml * self.params.water_heat_capacity_j_g_k),
            "failure": self.failure,
        }
