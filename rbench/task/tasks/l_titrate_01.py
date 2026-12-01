from dataclasses import dataclass, fields, replace
from math import ceil, dist, exp, expm1, isfinite, pi, sin, sqrt
from random import Random

from rbench.env.scene.scene_types import BodyWrenchCommand, VisualCommand, configured_entities
from rbench.motion.types import Pose
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.language import instruction_template
from rbench.task.shared.sampling import sample_group_offsets
from rbench.task.shared.subtask_score import WeightedSubtaskScore

__all__ = ["BuretteConfig", "BuretteModel", "Task"]

# Conserved fixed-burette titration with delayed transport and mixing.
#
# The valve angle is a measured physical input.  There is no dispense command,
# hidden target-volume controller, or literal pH calculation in this module.
# The deliberately broadened indicator coordinate is an engineering display of
# mixed base equivalents, not a validated bromothymol-blue equilibrium curve.
# Snapshot and quality fields are evaluator/renderer truth, not public policy
# observations.
#


def _ellipse_inside_clearance(x, y, major, minor):
    """Distance from an interior point to an ellipse boundary (metres).

    Axes satisfy major >= minor > 0. Outside/boundary points return zero.
    The nearest point is found with the ellipse Lagrange multiplier equation;
    the axis case is handled separately because its root can be singular.
    """
    x, y = abs(x), abs(y)
    if minor <= 0 or (x / major) ** 2 + (y / minor) ** 2 >= 1:
        return 0.0
    if major - minor <= 1e-12 * major:
        return max(0.0, major - sqrt(x * x + y * y))
    a2, b2 = major * major, minor * minor
    if y == 0:
        if major * x < a2 - b2:
            return minor * sqrt(max(0.0, 1 - x * x / (a2 - b2)))
        return major - x
    # Solve in u = lambda + minor**2, avoiding cancellation at the pole.
    low, high = 0.0, b2
    for _ in range(96):
        u = (low + high) / 2
        value = (major * x / (a2 - b2 + u)) ** 2 + (minor * y / u) ** 2
        if value > 1:
            low = u
        else:
            high = u
    u = (low + high) / 2
    closest_x, closest_y = a2 * x / (a2 - b2 + u), b2 * y / u
    return sqrt((closest_x - x) ** 2 + (closest_y - y) ** 2)


@dataclass(frozen=True)
class BuretteConfig:
    initial_burette_ml: float = 40.0
    column_inner_radius_m: float = 0.009
    column_height_m: float = 0.26
    head_offset_m: float = 0.02
    max_flow_ml_s: float = 0.16
    closed_angle_rad: float = 0.03
    full_open_angle_rad: float = pi / 2
    # Small solver excursions are accepted; another half turn is invalid.
    angle_tolerance_rad: float = 0.03
    outlet_delay_tau_s: float = 0.12
    mixing_tau_s: float = 1.8
    acid_concentration_mol_l: float = 0.005
    base_concentration_mol_l: float = 0.1
    receiver_section_area_m2: float = 0.0036381705986923705
    receiver_capacity_ml: float = 200.0
    min_dose_fraction: float = 0.95
    max_dose_fraction: float = 1.05
    mixed_pending_fraction_max: float = 0.01
    overdose_fraction: float = 1.10
    overdose_settled_fraction: float = 0.005
    max_step_s: float = 0.02
    # Zero retains the original continuous two-compartment transport exactly.
    drop_volume_ml: float = 0.0
    nozzle_drain_delay_s: float = 0.12
    outlet_height_above_receiver_floor_m: float = 0.1215

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not isfinite(value)
            ):
                raise ValueError(f"{field.name} must be a finite number")
        nonnegative = {"head_offset_m", "closed_angle_rad", "angle_tolerance_rad", "drop_volume_ml"}
        for field in fields(self):
            value = getattr(self, field.name)
            if value < 0 or (field.name not in nonnegative and value == 0):
                raise ValueError(
                    f"{field.name} must be {'nonnegative' if field.name in nonnegative else 'positive'}"
                )
        if not 0 <= self.closed_angle_rad < self.full_open_angle_rad <= pi / 2:
            raise ValueError("valve aperture must span a positive part of one quarter turn")
        if self.angle_tolerance_rad > 0.05:
            raise ValueError("valve solver tolerance must not exceed 0.05 radians")
        if not 0 < self.min_dose_fraction < 1 < self.max_dose_fraction < self.overdose_fraction:
            raise ValueError("dose bounds must straddle equivalence below the overdose guard")
        if not 0 < self.overdose_settled_fraction <= self.mixed_pending_fraction_max < 1:
            raise ValueError("residual fractions must satisfy 0 < overdose <= success < 1")
        if self.initial_burette_ml > self.column_capacity_ml + 1e-10:
            raise ValueError("initial burette volume exceeds the cylindrical column capacity")

    @property
    def column_section_area_m2(self):
        return pi * self.column_inner_radius_m**2

    @property
    def column_capacity_ml(self):
        return self.column_section_area_m2 * self.column_height_m * 1e6

    @property
    def acid_to_base_concentration_ratio(self):
        return self.acid_concentration_mol_l / self.base_concentration_mol_l


class BuretteModel:
    """Step the actual angle; each liquid compartment continues after closure.

    Reservoir discharge is integrated analytically for constant angle and a
    cylindrical gravity head. With drop_volume_ml=0, the original two-stage
    continuous transport is retained. With positive drop_volume_ml, the mean
    discharge grows nozzle drops and event-timed ballistic parcels; only impact
    adds unmixed receiver liquid. Neither mode discards residual liquid on
    closure, overdose, or query.
    """

    def __init__(self, config=None, initial_receiver_ml=60.0):
        self.config = BuretteConfig() if config is None else config
        if not isinstance(self.config, BuretteConfig):
            raise TypeError("config must be BuretteConfig")
        if (
            isinstance(initial_receiver_ml, bool)
            or not isinstance(initial_receiver_ml, (int, float))
            or not isfinite(initial_receiver_ml)
            or initial_receiver_ml <= 0
        ):
            raise ValueError("initial receiver volume must be positive and finite")
        if initial_receiver_ml + self.config.initial_burette_ml > self.config.receiver_capacity_ml:
            raise ValueError("receiver must contain the initial sample and all available titrant")
        if self.config.drop_volume_ml > 0:
            maximum_radius = self._drop_radius(
                min(self.config.drop_volume_ml, self.config.initial_burette_ml)
            )
            if self.config.outlet_height_above_receiver_floor_m <= (
                (initial_receiver_ml + self.config.initial_burette_ml)
                * 1e-6
                / self.config.receiver_section_area_m2
                + 2 * maximum_radius
            ):
                raise ValueError("drop sphere must clear the receiving liquid below the outlet")
        self.initial_receiver_ml = float(initial_receiver_ml)
        self.equivalence_ml = (
            self.initial_receiver_ml * self.config.acid_to_base_concentration_ratio
        )
        self.time_s = 0.0
        self.reservoir_ml = self.config.initial_burette_ml
        self.line_ml = self.pending_ml = self.mixed_ml = self.spilled_ml = 0.0
        self.receiver_accepts = True
        self.angle_rad = 0.0
        self.overdose_latched = False
        self.overdose_since_s = None
        self.last_inlet_volume_ml = self.last_outlet_volume_ml = 0.0
        self.mean_inlet_flow_ml_s = self.mean_outlet_flow_ml_s = 0.0
        self.nozzle_ml = 0.0
        self._flights = []
        self._next_drop_id = 0
        self._nozzle_stopped_since_s = None

    @property
    def committed_ml(self):
        """Retained titrant plus transport still awaiting a receiving decision."""
        return self.config.initial_burette_ml - self.reservoir_ml - self.spilled_ml

    @property
    def received_ml(self):
        return self.pending_ml + self.mixed_ml

    @property
    def residual_ml(self):
        return self.line_ml + self.pending_ml

    @property
    def receiver_ml(self):
        return self.initial_receiver_ml + self.pending_ml + self.mixed_ml

    @property
    def burette_level_m(self):
        return self.reservoir_ml * 1e-6 / self.config.column_section_area_m2

    @property
    def receiver_level_m(self):
        return self.receiver_ml * 1e-6 / self.config.receiver_section_area_m2

    def _validate_angle(self, angle_rad):
        c = self.config
        if (
            isinstance(angle_rad, bool)
            or not isinstance(angle_rad, (int, float))
            or not isfinite(angle_rad)
            or not -c.angle_tolerance_rad
            <= angle_rad
            <= c.full_open_angle_rad + c.angle_tolerance_rad
        ):
            raise ValueError("measured valve angle must lie within the configured quarter turn")

    def aperture_fraction(self, angle_rad):
        """An explicitly calibrated port-overlap approximation, not valve CAD."""
        self._validate_angle(angle_rad)
        c = self.config
        if angle_rad <= c.closed_angle_rad:
            return 0.0
        opening = min(
            1.0, (angle_rad - c.closed_angle_rad) / (c.full_open_angle_rad - c.closed_angle_rad)
        )
        return sin(opening * pi / 2) ** 2

    @property
    def inlet_flow_ml_s(self):
        if self.reservoir_ml <= 0:
            return 0.0
        c = self.config
        reference_head = c.initial_burette_ml * 1e-6 / c.column_section_area_m2 + c.head_offset_m
        return (
            c.max_flow_ml_s
            * self.aperture_fraction(self.angle_rad)
            * sqrt((self.burette_level_m + c.head_offset_m) / reference_head)
        )

    @property
    def outlet_flow_ml_s(self):
        if self.config.drop_volume_ml > 0:
            # Impacts are discrete; report the last advance's mean receiving
            # rate, not a fictitious continuously draining line.
            return self.mean_outlet_flow_ml_s
        # A valve can be sealed while the short outlet still drains.
        return self.line_ml / self.config.outlet_delay_tau_s

    @property
    def indicator_fraction(self):
        """Monotonic broadened yellow/green/blue display, NEVER a real pH."""
        return self.indicator_for_ratio(self.mixed_ml / self.equivalence_ml)

    @staticmethod
    def indicator_for_ratio(ratio):
        if not isfinite(ratio) or ratio < 0:
            raise ValueError("mixed-equivalent ratio must be finite and nonnegative")
        nodes = ((0.8, 0.0), (0.95, 0.35), (1.0, 0.5), (1.05, 0.65), (1.10, 1.0))
        if ratio <= nodes[0][0]:
            return 0.0
        for (left, low), (right, high) in zip(nodes, nodes[1:]):
            if ratio < right:
                return low + (high - low) * (ratio - left) / (right - left)
        return 1.0

    def _discharge(self, dt, aperture):
        if aperture == 0 or self.reservoir_ml <= 0:
            return 0.0
        c = self.config
        alpha = 1e-6 / c.column_section_area_m2  # metres of liquid head per mL
        reference_head = alpha * c.initial_burette_ml + c.head_offset_m
        coefficient = c.max_flow_ml_s * aperture / sqrt(reference_head)
        old_root = sqrt(alpha * self.reservoir_ml + c.head_offset_m)
        new_root = old_root - 0.5 * alpha * coefficient * dt
        if new_root <= sqrt(c.head_offset_m):
            amount = self.reservoir_ml
            self.reservoir_ml = 0.0
            return amount
        # Difference-of-squares form avoids cancellation of nearly equal heads.
        amount = min(
            self.reservoir_ml, max(0.0, (old_root - new_root) * (old_root + new_root) / alpha)
        )
        self.reservoir_ml = max(0.0, self.reservoir_ml - amount)
        return amount

    def _transport(self, dt, amount):
        old_line, old_pending = self.line_ml, self.pending_ml
        a = 1 / self.config.outlet_delay_tau_s
        b = 1 / self.config.mixing_tau_s
        ea, eb = exp(-a * dt), exp(-b * dt)
        q = amount / dt
        line = old_line * ea - q * expm1(-a * dt) / a
        if abs(a - b) <= 1e-8 * max(a, b):
            coupling = dt * exp(-0.5 * (a + b) * dt)
        else:
            coupling = (eb - ea) / (a - b)
        pending_input = -q * expm1(-b * dt) / b + (a * old_line - q) * coupling
        delivered = max(0.0, old_line + amount - line)
        if not self.receiver_accepts:
            self.spilled_ml += delivered
        pending = old_pending * eb + (pending_input if self.receiver_accepts else 0.0)
        # Floating roundoff must not create negative liquid or make the sum
        # exceed all liquid already removed from the reservoir.
        committed = self.committed_ml
        self.line_ml = max(0.0, min(committed, line))
        self.pending_ml = max(0.0, min(committed - self.line_ml, pending))
        self.mixed_ml = max(0.0, committed - self.line_ml - self.pending_ml)
        return max(0.0, old_line + amount - self.line_ml)

    def _mix_pending(self, dt):
        old = self.pending_ml
        self.pending_ml = old * exp(-dt / self.config.mixing_tau_s)
        self.mixed_ml += old - self.pending_ml

    @staticmethod
    def _drop_radius(volume_ml):
        return (3 * volume_ml * 1e-6 / (4 * pi)) ** (1 / 3) if volume_ml > 0 else 0.0

    def _detach(self, time_s, amount):
        """Drop sphere first touches the surface, then coalesces as one parcel.

        The receiving surface is frozen at detachment for this short flight;
        each 25-uL impact raises the default cup by about 7 micrometres. This
        is an explicit small-surface-rise approximation, not a fluid solver.
        """
        if amount <= 0:
            return
        radius = self._drop_radius(amount)
        height = self.config.outlet_height_above_receiver_floor_m - radius
        surface = self.receiver_level_m
        target = surface + radius
        flight_s = sqrt(2 * (height - target) / 9.81)
        self._flights.append(
            {
                "id": self._next_drop_id,
                "volume_ml": amount,
                "detach_time_s": time_s,
                "arrival_time_s": time_s + flight_s,
                "start_height_m": height,
                "target_height_m": target,
                "radius_m": radius,
                "flight_s": flight_s,
                "receiver_surface_at_detach_m": surface,
            }
        )
        self._next_drop_id += 1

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
                if self.receiver_accepts:
                    self.pending_ml += delivered
                else:
                    self.spilled_ml += delivered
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

    def advance(self, dt, angle_rad, *, receiver_accepts=True):
        """Advance seconds using measured angle; no evaluator state is changed by queries."""
        if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive and finite")
        if not isinstance(receiver_accepts, bool):
            raise TypeError("receiver_accepts must be a bool")
        self.receiver_accepts = receiver_accepts
        aperture = self.aperture_fraction(angle_rad)
        self.angle_rad = float(angle_rad)
        remaining = float(dt)
        incoming = outgoing = 0.0
        while remaining > 0:
            substep = min(remaining, self.config.max_step_s)
            source_active = aperture > 0 and self.reservoir_ml > 0
            amount = self._discharge(substep, aperture)
            incoming += amount
            if self.config.drop_volume_ml > 0:
                outgoing += self._transport_drops(substep, amount, source_active)
            else:
                outgoing += self._transport(substep, amount)
            self.time_s += substep
            remaining = max(0.0, remaining - substep)
            if self.received_ml / self.equivalence_ml > self.config.overdose_fraction:
                if not self.overdose_latched:
                    self.overdose_since_s = self.time_s
                self.overdose_latched = True
        self.last_inlet_volume_ml, self.last_outlet_volume_ml = incoming, outgoing
        self.mean_inlet_flow_ml_s, self.mean_outlet_flow_ml_s = incoming / dt, outgoing / dt

    def quality(self):
        """Chemical/transport predicates only; the task owns mechanical dwell/horizon."""
        c = self.config
        ratio = self.received_ml / self.equivalence_ml
        mixed_ratio = self.mixed_ml / self.equivalence_ml
        residual_fraction = self.residual_ml / self.equivalence_ml
        dose_ok = c.min_dose_fraction <= ratio <= c.max_dose_fraction
        mixed_ok = mixed_ratio >= c.min_dose_fraction
        settled = residual_fraction <= c.mixed_pending_fraction_max
        return {
            "dose_ok": dose_ok,
            "mixed_ok": mixed_ok,
            "settled": settled,
            "quality_ok": dose_ok and mixed_ok and settled and not self.overdose_latched,
            "overdose_latched": self.overdose_latched,
            "overdose_ready": self.overdose_latched
            and (
                mixed_ratio >= c.overdose_fraction
                or residual_fraction <= c.overdose_settled_fraction
            ),
        }

    def snapshot(self):
        """Evaluator/renderer state. The environment must keep this out of public observation."""
        c = self.config
        initial_acid = self.initial_receiver_ml * c.acid_concentration_mol_l * 1e-3
        mixed_base = self.mixed_ml * c.base_concentration_mol_l * 1e-3
        neutralized = min(initial_acid, mixed_base)
        acid_remaining, excess_base = initial_acid - neutralized, mixed_base - neutralized
        base_elsewhere = (
            (self.reservoir_ml + self.line_ml + self.pending_ml + self.spilled_ml)
            * c.base_concentration_mol_l
            * 1e-3
        )
        initial_base = c.initial_burette_ml * c.base_concentration_mol_l * 1e-3
        state = {
            "time_s": self.time_s,
            "angle_rad": self.angle_rad,
            "initial_receiver_ml": self.initial_receiver_ml,
            "reservoir_ml": self.reservoir_ml,
            "line_ml": self.line_ml,
            "pending_ml": self.pending_ml,
            "mixed_ml": self.mixed_ml,
            "received_ml": self.received_ml,
            "spilled_ml": self.spilled_ml,
            "receiver_accepts": self.receiver_accepts,
            "committed_ml": self.committed_ml,
            "receiver_ml": self.receiver_ml,
            "equivalence_ml": self.equivalence_ml,
            "committed_ratio": self.committed_ml / self.equivalence_ml,
            "mixed_ratio": self.mixed_ml / self.equivalence_ml,
            "residual_ml": self.residual_ml,
            "residual_fraction": self.residual_ml / self.equivalence_ml,
            "inlet_flow_ml_s": self.inlet_flow_ml_s,
            "outlet_flow_ml_s": self.outlet_flow_ml_s,
            "mean_inlet_flow_ml_s": self.mean_inlet_flow_ml_s,
            "mean_outlet_flow_ml_s": self.mean_outlet_flow_ml_s,
            "burette_level_m": self.burette_level_m,
            "receiver_level_m": self.receiver_level_m,
            "indicator_fraction": self.indicator_fraction,
            "plume_fraction": min(1.0, self.pending_ml / (0.10 * self.equivalence_ml)),
            "overdose_latched": self.overdose_latched,
            "overdose_since_s": self.overdose_since_s,
            "initial_acid_equivalents_mol": initial_acid,
            "neutralized_equivalents_mol": neutralized,
            "remaining_acid_equivalents_mol": acid_remaining,
            "excess_mixed_base_equivalents_mol": excess_base,
            "titrant_volume_balance_error_ml": c.initial_burette_ml
            - (
                self.reservoir_ml + self.line_ml + self.pending_ml + self.mixed_ml + self.spilled_ml
            ),
            "liquid_volume_balance_error_ml": c.initial_burette_ml
            + self.initial_receiver_ml
            - (self.reservoir_ml + self.line_ml + self.receiver_ml + self.spilled_ml),
            "acid_equivalent_balance_error_mol": initial_acid - acid_remaining - neutralized,
            "base_equivalent_balance_error_mol": initial_base
            - base_elsewhere
            - excess_base
            - neutralized,
        }
        if c.drop_volume_ml > 0:
            state.update(
                transport_mode="discrete_drops",
                nozzle_ml=self.nozzle_ml,
                flight_ml=sum(drop["volume_ml"] for drop in self._flights),
                nozzle_height_above_receiver_floor_m=c.outlet_height_above_receiver_floor_m
                - self._drop_radius(self.nozzle_ml),
                nozzle_radius_m=self._drop_radius(self.nozzle_ml),
                drops=[
                    {
                        **drop,
                        "height_above_receiver_floor_m": max(
                            drop["target_height_m"],
                            drop["start_height_m"]
                            - 0.5 * 9.81 * (self.time_s - drop["detach_time_s"]) ** 2,
                        ),
                    }
                    for drop in self._flights
                ],
            )
        return state


# L-TITRATE-01: titrate by physically turning a fixed burette's passive stopcock.
#
# The task supplies no valve command. Actual joint samples drive the conserved
# process; renderer/evaluator truth is kept out of the public observation. The
# indicator is an explicitly broadened engineering display, not calculated pH.
#


class Task(WeightedSubtaskScore, BaseTask):
    task_id = "L-TITRATE-01"
    instruction = instruction_template("L-TITRATE-01")
    config_fields = frozenset(
        {
            "entities",
            "timeout_s",
            "required_dwell_s",
            "visual_hz",
            "process_config",
            "receiver_initial_ml_range",
            "assembly_offsets_m",
            "max_closed_speed_rad_s",
            "release_contact_n",
            "release_distance_m",
            "valve_friction_nm",
            "valve_inertia_kg_m2",
        }
    )

    def __init__(self, config):
        self.config = config
        self.timeout_s = float(config.get("timeout_s", 240.0))
        self.dwell_s = float(config.get("required_dwell_s", 0.5))
        self.visual_hz = float(config.get("visual_hz", 25.0))
        self.max_closed_speed = float(config.get("max_closed_speed_rad_s", 0.05))
        self.release_contact_n = float(config.get("release_contact_n", 0.1))
        self.release_distance_m = float(config.get("release_distance_m", 0.08))
        self.valve_friction_nm = float(config.get("valve_friction_nm", 0.008))
        self.valve_inertia = float(config.get("valve_inertia_kg_m2", 0.000004))
        self.initial_range = tuple(config.get("receiver_initial_ml_range", (75.0, 125.0)))
        self.definitions = configured_entities(self.task_id, config.entities)
        self.by_id = {e.entity_id: e for e in self.definitions}
        if not {"burette", "valve", "receiver"} <= self.by_id.keys():
            raise ValueError("fixed titration requires burette, valve and receiver")
        self.valve_parameters = self.by_id["valve"].parameters
        self.receiver_vessel = self.by_id["receiver"].parameters["liquid_vessel"]
        self.fixture_parts = {p["name"]: p for p in self.by_id["burette"].parameters["parts"]}
        self.column_bottom = (
            self.fixture_parts["liquid"]["position"][2]
            - self.fixture_parts["liquid"]["half_size"][2]
        )
        self.outlet_local = tuple(
            self.fixture_parts["outlet"]["position"][i]
            - (self.fixture_parts["outlet"]["half_size"][2] if i == 2 else 0)
            for i in range(3)
        )
        self.process_config = BuretteConfig(**dict(config.get("process_config", {})))
        self.process_config = replace(
            self.process_config,
            receiver_section_area_m2=float(self.receiver_vessel["section_area_m2"]),
        )
        if self.process_config.drop_volume_ml > 0:
            self.process_config = replace(
                self.process_config,
                outlet_height_above_receiver_floor_m=(
                    self.by_id["burette"].position[2]
                    + self.outlet_local[2]
                    - self.by_id["receiver"].position[2]
                    - self.receiver_vessel["floor_m"]
                ),
            )
        self.validate_config()
        self.instruction = self.instructions[0]
        self.sample_episode(self.configured_seed)

    def validate_config(self):
        super().validate_config()
        values = (
            self.timeout_s,
            self.dwell_s,
            self.visual_hz,
            self.max_closed_speed,
            self.release_contact_n,
            self.release_distance_m,
            self.valve_inertia,
        )
        if not all(isfinite(v) and v > 0 for v in values):
            raise ValueError("timing, release and inertia settings must be positive and finite")
        if self.dwell_s >= self.timeout_s or self.visual_hz > 500:
            raise ValueError("dwell must fit the horizon and visual_hz must not exceed 500")
        if not isfinite(self.valve_friction_nm) or self.valve_friction_nm < 0:
            raise ValueError("valve friction must be finite and nonnegative")
        if (
            len(self.initial_range) != 2
            or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v) and v > 0
                for v in self.initial_range
            )
            or self.initial_range[0] > self.initial_range[1]
        ):
            raise ValueError("initial receiver range requires two ordered positive volumes")
        for volume in self.initial_range:
            BuretteModel(self.process_config, initial_receiver_ml=volume)
        largest_equivalence = (
            max(self.initial_range) * self.process_config.acid_to_base_concentration_ratio
        )
        if (
            self.process_config.initial_burette_ml
            < self.process_config.min_dose_fraction * largest_equivalence
        ):
            raise ValueError(
                "available titrant cannot reach the success dose for every sampled volume"
            )
        if self.by_id["valve"].role != "mechanism":
            raise ValueError("the stopcock must be a native physical mechanism")
        if self.valve_parameters.get("joint_stiffness", 0) != 0:
            raise ValueError("the stopcock must not use a target-position spring")
        mass = self.valve_parameters["mass_kg"]
        com = self.valve_parameters.get("center_of_mass_m", (0, 0, 0))
        if not isfinite(mass) or mass <= 0 or len(com) != 3 or not all(isfinite(v) for v in com):
            raise ValueError("stopcock mass and center of mass must be finite")
        if (
            abs(self.process_config.head_offset_m - (self.column_bottom - self.outlet_local[2]))
            > 1e-6
        ):
            raise ValueError("configured hydraulic head offset must match the authored outlet")
        if (
            abs(
                self.process_config.column_height_m
                - 2 * self.fixture_parts["glass"]["half_size"][2]
            )
            > 1e-6
        ):
            raise ValueError("configured column height must match the authored glass")
        # The source beaker is one authored glass mesh, not separate wall parts.
        # Its v2 compound bounds are not a reliable description of its open rim.
        # Require the v3 geometry-derived containment descriptors explicitly.
        if not {"rim_m", "outer_height_m"} <= self.receiver_vessel.keys():
            raise ValueError(
                "receiver liquid_vessel requires rim_m and outer_height_m; "
                "legacy v2 receivers must migrate to a geometry-described v3 asset"
            )
        floor = self.receiver_vessel["floor_m"]
        rim = self.receiver_vessel["rim_m"]
        outer_height = self.receiver_vessel["outer_height_m"]
        # rim/floor are local coordinates; outer_height is a bounding-box span.
        # Some source meshes start a few nanometres above the authoring origin.
        bbox_base = self.receiver_vessel.get("source_geometry", {}).get("bbox_z_min_m", 0)
        if not all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v)
            for v in (floor, rim, outer_height, bbox_base)
        ) or not (0 <= floor < rim and bbox_base <= floor and rim - bbox_base <= outer_height):
            raise ValueError(
                "receiver requires finite 0 <= floor_m < rim_m <= bbox_base + outer_height_m"
            )
        max_height = (max(self.initial_range) + self.process_config.initial_burette_ml) / (
            self.process_config.receiver_section_area_m2 * 1e6
        )
        if floor + max_height >= rim:
            raise ValueError("selected receiver cannot contain the available liquid")
        fixture, receiver = (self.by_id[name] for name in ("burette", "receiver"))
        poses = []
        for entity in (fixture, receiver):
            pose = Pose(
                tuple(entity.position),
                tuple(entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
            )
            up = Pose((0, 0, 0), pose.orientation_wxyz).apply((0, 0, 1))
            if dist(up, (0, 0, 1)) > 1e-6:
                raise ValueError("fixed burette and receiver must remain upright")
            poses.append(pose)
        outlet_radius = self.fixture_parts["outlet"]["half_size"][0]
        access_radius = self.receiver_vessel["access_radius_m"]
        if not all(
            type(value) in (int, float) and isfinite(value) and value > 0
            for value in (outlet_radius, access_radius)
        ):
            raise ValueError("outlet and receiver access radii must be positive and finite")
        tip = poses[0].apply(self.outlet_local)
        if dist(tip[:2], receiver.position[:2]) + outlet_radius >= access_radius:
            raise ValueError("the full burette outlet must lie over the receiver opening")
        if tip[2] <= receiver.position[2] + floor + max_height:
            raise ValueError("the burette outlet must remain above the maximum receiver surface")
        if self.process_config.drop_volume_ml > 0:
            column = fixture.parameters.get("burette_column", {})
            expected = {
                "inner_radius_m": self.process_config.column_inner_radius_m,
                "column_height_m": self.process_config.column_height_m,
                "bottom_m": self.column_bottom,
                "initial_ml": self.process_config.initial_burette_ml,
            }
            for key, value in expected.items():
                actual = column.get(key)
                if (
                    type(actual) not in (int, float)
                    or not isfinite(actual)
                    or abs(actual - value) > 1e-9
                ):
                    raise ValueError(f"discrete-drop column {key} must match actual apparatus")
            unit_radius = column.get("visual_unit_radius_m")
            if (
                type(unit_radius) not in (int, float)
                or not isfinite(unit_radius)
                or unit_radius <= 0
            ):
                raise ValueError("discrete-drop apparatus needs a positive visual unit radius")
            required_parts = {"nozzle_bead", "meniscus", *(f"droplet_{i}" for i in range(8))}
            if not required_parts <= self.fixture_parts.keys():
                raise ValueError(
                    "discrete-drop apparatus needs bead, meniscus and eight flight slots"
                )
            for name in required_parts:
                part = self.fixture_parts[name]
                if part.get("collision", True):
                    raise ValueError("drop and meniscus displays must not alter collisions")
                if name != "meniscus" and any(
                    abs(v - unit_radius) > 1e-9 for v in part["half_size"]
                ):
                    raise ValueError("drop visual unit sphere must match authored dimensions")
            min_surface = min(self.initial_range) / (
                self.process_config.receiver_section_area_m2 * 1e6
            )
            max_flight = sqrt(
                2 * (self.process_config.outlet_height_above_receiver_floor_m - min_surface) / 9.81
            )
            # Bound both full drops and partial tails from rapid reopen cycles.
            if (
                ceil(
                    self.process_config.max_flow_ml_s
                    / self.process_config.drop_volume_ml
                    * max_flight
                )
                + ceil(max_flight / self.process_config.nozzle_drain_delay_s)
                + 2
                > 8
            ):
                raise ValueError("configured drop rate exceeds the eight visible flight slots")

    def _reset_model(self):
        self.model = BuretteModel(self.process_config, initial_receiver_ml=self.initial_receiver_ml)
        self.stable_since_s = None
        self._terminal = None
        self.visual_tick = -1
        self.max_dt_s = 0.0
        self.friction_diagnostics = {}
        self.positive_friction_work_j = 0.0
        self.valve_events = []
        self._was_closed = True
        self.receiver_lost = False

    def background_clutter_spec(self):
        """Keep the actual sampled fixture and its approach clear anywhere on the table."""
        from omegaconf import OmegaConf

        from rbench.task.shared.background_clutter import entity_bounds

        spec = super().background_clutter_spec()
        if spec is None:
            return None
        spec = (
            OmegaConf.to_container(spec, resolve=True) if OmegaConf.is_config(spec) else dict(spec)
        )
        bounds = [entity_bounds(self.by_id[name]) for name in ("burette", "valve", "receiver")]
        low = [min(box[0][i] for box in bounds) - 0.10 for i in range(2)]
        high = [max(box[1][i] for box in bounds) + 0.10 for i in range(2)]
        return {**spec, "reserved_xy_m": [*spec["reserved_xy_m"], [low, high]]}

    def expert_step(self, step, state):
        if step.get("skill") != "turn_handle" or step.get("target_id") != "valve":
            return super().expert_step(step, state)
        from rbench.env.scene.scene_types import configured_entities
        from rbench.task.shared.sampling import rotate_assembly_expert_step

        original = next(
            e
            for e in configured_entities(self.task_id, self.config.entities)
            if e.entity_id == "valve"
        )
        placed = next(e for e in self.definitions if e.entity_id == "valve")
        return rotate_assembly_expert_step(step, original, placed)

    def sample_episode(self, seed):
        self.begin_episode(seed)
        self.episode_seed = int(seed)
        self.definitions, offsets = sample_group_offsets(
            configured_entities(self.task_id, self.config.entities),
            self.config.get("assembly_offsets_m", ()),
            Random(f"{seed}:{self.task_id}:apparatus"),
        )
        self.by_id = {entity.entity_id: entity for entity in self.definitions}
        self.initial_receiver_ml = self.rng.uniform(*self.initial_range)
        self.sampled = {
            "apparatus_offsets_xy_m": offsets,
            "initial_receiver_ml": self.initial_receiver_ml,
            "initial_volume_range_ml": list(self.initial_range),
            "concentration_ratio": self.process_config.acid_to_base_concentration_ratio,
        }
        self._reset_model()

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)

    def reset(self, context, rng):
        self._reset_model()

    def _friction(self, state, dt):
        valve = state["entities"]["valve"]
        omega = float(valve["angular_velocity_rad_s"])
        axis, rotation = valve["axis"], valve["rotation"]
        if not all(isfinite(v) for v in (omega, *axis, *(v for row in rotation for v in row))):
            raise ValueError("stopcock friction needs finite measured rotation/axis/speed")
        if abs(sum(v * v for v in axis) - 1) > 1e-6:
            raise ValueError("stopcock axis must be normalized")
        com = self.valve_parameters.get("center_of_mass_m", (0, 0, 0))
        lever = [sum(rotation[i][j] * com[j] for j in range(3)) for i in range(3)]
        gravity = (
            self.valve_parameters["mass_kg"] * 9.81 * (lever[0] * axis[1] - lever[1] * axis[0])
        )
        limit = self.valve_friction_nm
        torque = max(-limit, min(limit, -gravity - self.valve_inertia * omega / dt))
        if abs(omega) > 1e-4 and torque * omega > 0:
            torque = 0.0
        self.positive_friction_work_j += max(0.0, torque * omega) * dt
        self.friction_diagnostics = {
            "torque_nm": torque,
            "gravity_torque_nm": gravity,
            "power_w": torque * omega,
            "positive_work_j": self.positive_friction_work_j,
            "limit_nm": limit,
        }
        return BodyWrenchCommand("valve", torque_nm=tuple(torque * v for v in axis))

    def update(self, state, dt):
        if not isfinite(dt) or dt <= 0:
            raise ValueError("physics step must be positive and finite")
        wrench = self._friction(state, dt)
        angle = float(state["entities"]["valve"]["angle_rad"])
        geometry = self.receiver_geometry(state)
        self.receiver_lost |= not geometry["liquid_retained"]
        self.model.advance(
            dt, angle, receiver_accepts=geometry["accepts"] and not self.receiver_lost
        )
        self.max_dt_s = max(self.max_dt_s, dt)
        closed = angle <= self.process_config.closed_angle_rad
        if closed != self._was_closed:
            self.valve_events.append(
                {"time_s": self.model.time_s, "closed": closed, "angle_rad": angle}
            )
            self._was_closed = closed
        tick = int(self.model.time_s * self.visual_hz + 1e-8)
        if tick == self.visual_tick:
            return (wrench,)
        self.visual_tick = tick
        return (wrench, *self.visual_commands())

    def receiver_geometry(self, state):
        """Gate receipt using measured poses, never authored receiver coordinates.

        The circular mouth projects to an ellipse on the horizontal plane.
        This is a vertical-flow capture approximation, not particle collision
        or an occlusion test. Transport retains the nominal ballistic timing.
        Missing poses fail closed. A tipped/lost vessel cannot recover its
        original acid sample merely by returning to the starting position.
        """
        receiver = state["entities"].get("receiver", {})
        fixture = state["entities"].get("burette", {})
        invalid = {
            "accepts": False,
            "liquid_retained": False,
            "stable": False,
            "outlet_offset_m": None,
            "projected_clearance_m": None,
            "projected_minor_radius_m": None,
            "opening_below_outlet": False,
        }
        if any(
            "position" not in obj or "orientation_wxyz" not in obj for obj in (receiver, fixture)
        ):
            return invalid
        values = (
            *receiver["position"],
            *receiver["orientation_wxyz"],
            *fixture["position"],
            *fixture["orientation_wxyz"],
        )
        if not all(isfinite(v) for v in values):
            return invalid
        if any(
            abs(sum(v * v for v in obj["orientation_wxyz"]) - 1) > 1e-3
            for obj in (receiver, fixture)
        ):
            return invalid
        cup_pose = Pose(tuple(receiver["position"]), tuple(receiver["orientation_wxyz"]))
        source_pose = Pose(tuple(fixture["position"]), tuple(fixture["orientation_wxyz"]))
        tip = source_pose.apply(self.outlet_local)
        rim = cup_pose.apply((0, 0, self.receiver_vessel["rim_m"]))
        up = cup_pose.apply((0, 0, 1))
        normal = tuple(up[i] - receiver["position"][i] for i in range(3))
        upright = max(-1.0, min(1.0, normal[2]))
        radius = self.receiver_vessel["access_radius_m"]
        offset = dist(tip[:2], rim[:2])
        outlet_radius = self.fixture_parts["outlet"]["half_size"][0]
        # Conservative free-surface clearance at the low rim of a tilted cup.
        tilt_sin = sqrt(max(0.0, 1 - upright * upright))
        retained = (
            upright > 0
            and (
                self.receiver_vessel["rim_m"]
                - self.receiver_vessel["floor_m"]
                - self.model.receiver_level_m
            )
            * upright
            > radius * tilt_sin
        )
        table = self.by_id.get("table_support")
        if table is not None:
            table_top = table.position[2] + table.parameters["half_size"][2]
            retained = retained and receiver["position"][2] >= table_top - 0.01
        # Orthographic projection of a circular opening: major radius R,
        # minor radius R*cos(tilt), centred on the live rim (not the body origin).
        dx, dy = tip[0] - rim[0], tip[1] - rim[1]
        horizontal_normal = sqrt(normal[0] ** 2 + normal[1] ** 2)
        if horizontal_normal > 1e-12:
            minor_x, minor_y = normal[0] / horizontal_normal, normal[1] / horizontal_normal
            x, y = -minor_y * dx + minor_x * dy, minor_x * dx + minor_y * dy
        else:
            x, y = dx, dy
        clearance = _ellipse_inside_clearance(x, y, radius, radius * max(0.0, upright))
        below = False
        if upright > 1e-12:
            # Full vertical outlet footprint must enter below the tip, including
            # the high side of the tilted aperture over that footprint.
            entry_z = rim[2] - (normal[0] * dx + normal[1] * dy) / upright
            below = tip[2] > entry_z + outlet_radius * horizontal_normal / upright
        accepts = retained and clearance > outlet_radius and below
        velocity = receiver.get("velocity")
        angular_velocity = receiver.get("angular_velocity")
        stable = (
            velocity is not None
            and angular_velocity is not None
            and all(isfinite(v) and abs(v) < 0.03 for v in velocity)
            and all(isfinite(v) and abs(v) < 0.1 for v in angular_velocity)
            and not receiver.get("grasped", False)
        )
        return {
            "accepts": bool(accepts),
            "liquid_retained": bool(retained),
            "stable": bool(stable),
            "outlet_offset_m": offset,
            "projected_clearance_m": clearance,
            "projected_minor_radius_m": radius * max(0.0, upright),
            "opening_below_outlet": bool(below),
        }

    def _released_closed(self, state):
        valve = state["entities"]["valve"]
        forces = valve.get("contact_force_n") or {}
        handle = valve.get("handle_position")
        finger = state.get("robot", {}).get("finger_mid_position")
        required = ("left_finger_n", "right_finger_n")
        return (
            handle is not None
            and finger is not None
            and all(
                k in forces and isfinite(forces[k]) and 0 <= forces[k] <= self.release_contact_n
                for k in required
            )
            and valve["angle_rad"] <= self.process_config.closed_angle_rad
            and abs(valve["angular_velocity_rad_s"]) < self.max_closed_speed
            and not valve.get("grasped", False)
            and dist(handle, finger) > self.release_distance_m
            and self.model.inlet_flow_ml_s == 0
        )

    subtask_weights = {"T1": 25, "T2": 35, "T3": 20, "T4": 10, "T5": 10}

    def evaluate(self, state):
        if self._terminal is not None:
            return self._terminal
        result = super().evaluate(state)
        if result.status != TaskStatus.RUNNING:
            self._terminal = result
        return result

    def check_subtasks(self, state):
        # The world computes step * dt; the process accumulates dt and can drift
        # across an exact deadline. Use the world's clock for dwell and horizon.
        now = state["sim_time_s"]
        # Subtracting a reset offset can round the final step to either side of the deadline.
        time_epsilon_s = 1e-9
        quality = self.model.quality()
        geometry = self.receiver_geometry(state)
        self.receiver_lost |= not geometry["liquid_retained"]
        closed = self._released_closed(state)
        ready = (
            quality["quality_ok"]
            and closed
            and geometry["accepts"]
            and geometry["stable"]
            and not self.receiver_lost
        )
        if not ready:
            self.stable_since_s = None
        elif self.stable_since_s is None:
            self.stable_since_s = now
        stable = 0.0 if self.stable_since_s is None else now - self.stable_since_s
        snap = self.model.snapshot()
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
        metrics.update(
            initial_receiver_ml=self.initial_receiver_ml,
            stable_closed_s=stable,
            max_physics_dt_s=self.max_dt_s,
            receiver_accepts=geometry["accepts"],
            receiver_stable=geometry["stable"],
            receiver_outlet_offset_m=geometry["outlet_offset_m"],
        )
        failure = ""
        complete = False
        if self.receiver_lost:
            failure = "titration_receiver_lost"
        elif quality["overdose_ready"]:
            failure = "titration_overdose_after_mixing"
        elif now > self.timeout_s + time_epsilon_s:
            failure = "titration_timeout"
        elif ready and stable >= self.dwell_s - time_epsilon_s:
            complete = True
        elif now >= self.timeout_s - time_epsilon_s:
            failure = (
                "titration_quality_at_horizon"
                if not quality["quality_ok"]
                else "stopcock_not_released_at_horizon"
            )
        checks = {
            # Settle placement points only at the native terminal step.
            "T1": (complete or bool(failure))
            and geometry["accepts"]
            and geometry["liquid_retained"]
            and not self.receiver_lost,
            "T2": quality["dose_ok"] and not quality["overdose_latched"],
            "T3": quality["mixed_ok"] and quality["settled"],
            "T4": geometry["stable"] and closed,
            "T5": complete,
        }
        self._score_metrics = metrics
        return checks, failure

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["T5"]:
            return TaskStatus.SUCCESS, "titrated_closed_released"
        return TaskStatus.RUNNING, ""

    def visual_commands(self):
        snap = self.model.snapshot()
        height = max(0.000001, snap["burette_level_m"])
        receiver_height = snap["receiver_level_m"]
        receiver_floor = self.receiver_vessel["floor_m"]
        # All these parts are noncollision process displays. No geometry command
        # changes the passive stopcock, grasp frame or physical collision shape.
        commands = [
            VisualCommand(
                "burette",
                "liquid",
                scale=(1, 1, height / 0.002),
                translation=(0, 0, self.column_bottom + height / 2),
                opacity=float(snap["reservoir_ml"] > 1e-6),
            ),
            VisualCommand(
                "receiver",
                "liquid",
                scale=(1, 1, receiver_height / 0.002),
                translation=(0, 0, receiver_floor + receiver_height / 2),
                color=(snap["indicator_fraction"], snap["plume_fraction"], 0),
                opacity=0.65,
            ),
        ]
        if self.process_config.drop_volume_ml > 0:
            unit_radius = self.by_id["burette"].parameters["burette_column"]["visual_unit_radius_m"]
            commands += [
                VisualCommand(
                    "burette",
                    "meniscus",
                    translation=(0, 0, self.column_bottom + height),
                    opacity=float(snap["reservoir_ml"] > 0),
                ),
                VisualCommand("burette", "droplet", opacity=0),
                VisualCommand("burette", "stream", opacity=0),
            ]

            def sphere(name, radius, above_floor):
                if radius <= 0:
                    return VisualCommand("burette", name, opacity=0)
                scale = radius / unit_radius
                z = (
                    self.by_id["receiver"].position[2]
                    + receiver_floor
                    + above_floor
                    - self.by_id["burette"].position[2]
                )
                return VisualCommand(
                    "burette",
                    name,
                    scale=(scale, scale, scale),
                    translation=(self.outlet_local[0], self.outlet_local[1], z),
                    opacity=1,
                )

            commands.append(
                sphere(
                    "nozzle_bead",
                    snap["nozzle_radius_m"],
                    snap["nozzle_height_above_receiver_floor_m"],
                )
            )
            slots = {}
            for drop in snap["drops"]:
                index = drop["id"] % 8
                if index in slots:
                    raise ValueError("simultaneous drops cannot share a visual slot")
                slots[index] = drop
            for index in range(8):
                drop = slots.get(index)
                commands.append(
                    sphere(
                        f"droplet_{index}", drop["radius_m"], drop["height_above_receiver_floor_m"]
                    )
                    if drop
                    else VisualCommand("burette", f"droplet_{index}", opacity=0)
                )
            return tuple(commands)
        # A small diagnostic drop representation follows the delivered volume.
        # It is not a fluid/contact simulation or an additional dose source.
        drop_phase = ((snap["pending_ml"] + snap["mixed_ml"]) / 0.025) % 1.0
        outlet_world_z = self.by_id["burette"].position[2] + self.outlet_local[2]
        surface_world_z = self.by_id["receiver"].position[2] + receiver_floor + receiver_height
        drop_z = (
            self.outlet_local[2]
            - 0.003
            - drop_phase * max(0.003, outlet_world_z - surface_world_z - 0.006)
        )
        commands.extend(
            (
                VisualCommand(
                    "burette",
                    "droplet",
                    translation=(self.outlet_local[0], self.outlet_local[1], drop_z),
                    opacity=0.85 if snap["outlet_flow_ml_s"] > 1e-6 else 0,
                ),
                VisualCommand("burette", "stream", opacity=0),
            )
        )
        return tuple(commands)

    def state_fields(self):
        return {
            "process": {
                **self.model.snapshot(),
                "quality": self.model.quality(),
                "stable_since_s": self.stable_since_s,
                "valve_events": list(self.valve_events),
                "friction": dict(self.friction_diagnostics),
            }
        }

    def expert_condition(self, name, state, context, condition):
        """Calibration expert predicates, not a public observation channel."""
        if name == "burette_dose_fraction":
            target = float(condition.get("fraction", 0.5))
            return self.model.snapshot()["committed_ratio"] >= target
        if name == "burette_indicator":
            target = float(condition.get("fraction", 0.5))
            return self.model.indicator_fraction >= target
        if name == "burette_settled":
            return self.model.inlet_flow_ml_s == 0 and self.model.quality()["settled"]
        if name == "burette_elapsed":
            return self.model.time_s >= float(condition["time_s"])
        if name == "burette_closed_released":
            return self._released_closed(state)
        return super().expert_condition(name, state, context, condition)


# L-TITRATE-01 uses a fixed burette controlled by physical stopcock contact.
#
# The former handheld-pipette task is preserved in the pre-revision Git history.
#
