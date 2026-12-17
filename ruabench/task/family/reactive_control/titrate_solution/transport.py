"""Fixed-burette discharge, titrant transport, and process snapshots."""


def discharge(self, dt, aperture, *, sqrt):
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
    amount = min(self.reservoir_ml, max(0.0, (old_root - new_root) * (old_root + new_root) / alpha))
    self.reservoir_ml = max(0.0, self.reservoir_ml - amount)
    return amount


def transport(self, dt, amount, *, exp, expm1):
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


def detach(self, time_s, amount, *, sqrt):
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


def transport_drops(self, dt, amount, source_active):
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
            arrived = [drop for drop in self._flights if drop["arrival_time_s"] <= earliest_arrival]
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


def advance_titration(self, dt, angle_rad, *, receiver_accepts, isfinite):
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


def titration_snapshot(self):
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
        "plume_fraction": self.plume_fraction,
        "overdose_latched": self.overdose_latched,
        "overdose_since_s": self.overdose_since_s,
        "initial_acid_equivalents_mol": initial_acid,
        "neutralized_equivalents_mol": neutralized,
        "remaining_acid_equivalents_mol": acid_remaining,
        "excess_mixed_base_equivalents_mol": excess_base,
        "titrant_volume_balance_error_ml": c.initial_burette_ml
        - (self.reservoir_ml + self.line_ml + self.pending_ml + self.mixed_ml + self.spilled_ml),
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
