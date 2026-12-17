"""Continuous pickling/rinsing/thermal oxidation surrogate (CPU only).

API contract is frozen first; implementation follows in this isolated module.
32 named samples per segment are 4 axial bins x 8 circumferential bins.
The production adapter supplies an 80x32 matrix of actual world-point inside
weights. Scalar length-80 inputs are explicitly a CPU prefix-wetting shorthand.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import ceil, exp, expm1, isfinite, pi, sqrt
from types import MappingProxyType

from ruabench.task.family.long_horizon_planning.burn_iron.base import (
    DEFAULT_CONFIG as _IRON_DEFAULTS,
)
from ruabench.task.family.long_horizon_planning.burn_iron.base import (
    validate_iron_oxygen_config as _iron_config,
)

SEGMENT_COUNT = 80
AXIAL_SAMPLES = 4
CIRCUMFERENTIAL_SAMPLES = 8
PATCH_COUNT = AXIAL_SAMPLES * CIRCUMFERENTIAL_SAMPLES
NO_WETTING = tuple((0.0,) * PATCH_COUNT for _ in range(SEGMENT_COUNT))
FULL_WETTING = tuple((1.0,) * PATCH_COUNT for _ in range(SEGMENT_COUNT))
_ZERO_WEIGHTS = (0.0,) * (SEGMENT_COUNT * PATCH_COUNT)
_ONE_WEIGHTS = (1.0,) * (SEGMENT_COUNT * PATCH_COUNT)
PATCH_LAYOUT = tuple(
    {
        "index": i * CIRCUMFERENTIAL_SAMPLES + j,
        "axial_index": i,
        "circumferential_index": j,
        "t": (i + 0.5) / AXIAL_SAMPLES,
        "angle_rad": 2 * pi * (j + 0.5) / CIRCUMFERENTIAL_SAMPLES,
        "area_weight": 1 / PATCH_COUNT,
    }
    for i in range(AXIAL_SAMPLES)
    for j in range(CIRCUMFERENTIAL_SAMPLES)
)


def patch_layout():
    """Return fresh named patch descriptors; t runs segment start->end."""
    return tuple(dict(p) for p in PATCH_LAYOUT)


PROCESS_DEFAULTS = {
    "geometric_wire_mass_g": 10.54,
    "wire_radius_m": 0.0013,
    "initial_old_rust_iron_g": 0.03,
    "old_rust_iron_mass_fraction": 2 * 55.845 / (2 * 55.845 + 3 * 15.999),
    "initial_rust_thickness_m": 0.00004,
    "acid_bath_volume_ml": 5538.3,
    "acid_concentration_mol_l": 0.5,
    "rinse_bath_volume_ml": 680.0,
    "rust_dissolution_s_inv": 0.20,
    "new_oxide_dissolution_s_inv": 0.15,
    "metal_radial_corrosion_s_inv": 0.02,
    "rust_minimum_reactivity": 0.15,
    "wet_minimum_reactivity": 0.05,
    "film_capacity_g": 0.060,
    "film_retained_after_drain_g": 0.012,
    "film_exchange_time_s": 0.25,
    "film_drain_time_s": 1.2,
    "air_evaporation_g_s": 0.00015,
    "water_specific_heat_j_g_k": 4.18,
    "water_latent_heat_j_g": 2256.0,
    "water_boiling_temperature_k": 373.15,
    "bath_heat_transfer_w_k": 4.0,
    "maximum_preparation_rust_fraction": 0.05,
    "maximum_preparation_chloride_mol": 1e-6,
}


def _configuration(config):
    if config is not None and not isinstance(config, Mapping):
        raise ValueError("configuration must be a mapping")
    supplied = {} if config is None else dict(config)
    unknown = supplied.keys() - _IRON_DEFAULTS.keys() - PROCESS_DEFAULTS.keys()
    if unknown:
        raise ValueError(f"unknown pickling/oxidation parameters: {sorted(unknown)}")
    base = dict(
        _iron_config(
            {"jar_volume_l": 2.53, **{k: v for k, v in supplied.items() if k in _IRON_DEFAULTS}}
        )
    )
    extra = {**PROCESS_DEFAULTS, **{k: v for k, v in supplied.items() if k in PROCESS_DEFAULTS}}
    for k, v in extra.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v) or v <= 0:
            raise ValueError(f"{k} must be positive and finite")
    for k in (
        "rust_minimum_reactivity",
        "wet_minimum_reactivity",
        "maximum_preparation_rust_fraction",
        "old_rust_iron_mass_fraction",
    ):
        if extra[k] > 1:
            raise ValueError(f"{k} must not exceed one")
    if extra["film_retained_after_drain_g"] >= extra["film_capacity_g"]:
        raise ValueError("retained film must be smaller than immersion film capacity")
    if extra["initial_rust_thickness_m"] >= extra["wire_radius_m"] / 10:
        raise ValueError("initial rust layer must be thin compared with the wire radius")
    return MappingProxyType({**base, **extra})


def _weights(values, name):
    if values is NO_WETTING:
        return _ZERO_WEIGHTS
    if values is FULL_WETTING:
        return _ONE_WEIGHTS
    if not isinstance(values, Sequence) or len(values) != SEGMENT_COUNT:
        raise ValueError(f"{name} must contain {SEGMENT_COUNT} segments")
    rows = []
    for value in values:
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            if len(value) != PATCH_COUNT:
                raise ValueError(f"{name}: each row needs {PATCH_COUNT} named patches")
            row = tuple(value)
        else:
            # CPU convenience only: fixed local prefix; never the geometric
            # production default. End-patch uncertainty is at most 1/32 area.
            if isinstance(value, bool):
                value = float(value)
            if not isinstance(value, (float, int)) or not isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name}: scalar wetting fraction must lie in [0,1]")
            row = tuple(
                max(0.0, min(1.0, float(value) * PATCH_COUNT - i)) for i in range(PATCH_COUNT)
            )
        if any(not isinstance(x, (float, int)) or not isfinite(x) or not 0 <= x <= 1 for x in row):
            raise ValueError(f"{name}: patch weights must lie in [0,1]")
        rows.append(tuple(float(x) for x in row))
    return tuple(x for row in rows for x in row)


@dataclass(frozen=True, slots=True)
class _Cell:
    metal: float
    rust: float
    jar_oxide: float = 0.0
    air_oxide: float = 0.0
    water: float = 0.0
    acid_h: float = 0.0
    chloride: float = 0.0


class PickleIronOxygenProcess:
    """Conserved 80x32 named-patch chemical and finite thermal process.

    HCl is a calibrated dilute acid bath, not validated corrosion kinetics.
    Old Fe2O3 is represented by Fe inventory + an initial thin island coating;
    'rust_coverage' is an equivalent remaining-old-rust mass fraction, not a
    measured literal surface coverage. The .02/s exposed-substrate coefficient
    is an explicitly accelerated engineering calibration (~13um/s effective
    bare radial retreat), not a measured 0.5M HCl corrosion rate.
    reaction-created Fe3O4 has a distinct inventory. Acid attack begins on the
    gradually exposed substrate, including before the segment is fully clean.
    Dissolved iron is never returned. Effective 1 g metallic Fe corresponds to
    the authored ~10.54 g geometry; the 4 J/K fixture/sample heat capacity is
    deliberately held fixed as in task83. Fluid inertia, detailed pH/speciation,
    HCl volatility, hydrogen ignition and measured corrosion rates are omitted.
    """

    patch_layout = staticmethod(patch_layout)

    def __init__(self, config=None):
        self.config = _configuration(config)
        c = self.config
        self.initial_metal_iron_g = c["initial_iron_mass_g"]
        self.initial_old_rust_iron_g = c["initial_old_rust_iron_g"]
        self._metal0 = self.initial_metal_iron_g / (SEGMENT_COUNT * PATCH_COUNT)
        self._rust0 = self.initial_old_rust_iron_g / (SEGMENT_COUNT * PATCH_COUNT)
        self._cap = c["film_capacity_g"] / (SEGMENT_COUNT * PATCH_COUNT)
        self._retained = c["film_retained_after_drain_g"] / (SEGMENT_COUNT * PATCH_COUNT)
        first = _Cell(self._metal0, self._rust0)
        self._groups = [(first, tuple(range(SEGMENT_COUNT * PATCH_COUNT)), 0.0, 0.0)]
        self._last_masks = None
        self._section_topology = {}
        self._metal_section_fe = [self.initial_metal_iron_g / (SEGMENT_COUNT * AXIAL_SAMPLES)] * (
            SEGMENT_COUNT * AXIAL_SAMPLES
        )
        self._solid_section_fe = list(self._metal_section_fe)
        self.time_s = 0.0
        self.sample_temperature_k = c["initial_sample_temperature_k"]
        self.gauze_temperature_k = c["initial_gauze_temperature_k"]
        self._sample_energy_j = c["sample_heat_capacity_j_k"] * (
            self.sample_temperature_k - c["ambient_temperature_k"]
        )
        self._initial_energy_j = self._sample_energy_j + c["gauze_heat_capacity_j_k"] * (
            self.gauze_temperature_k - c["ambient_temperature_k"]
        )
        self.acid_bath_water_g = c["acid_bath_volume_ml"]
        self.rinse_bath_water_g = c["rinse_bath_volume_ml"]
        self.acid_bath_h_mol = c["acid_concentration_mol_l"] * c["acid_bath_volume_ml"] * 1e-3
        self.initial_acid_h_mol = self.acid_bath_h_mol
        self.acid_bath_chloride_mol = self.acid_bath_h_mol
        self.rinse_bath_h_mol = self.rinse_bath_chloride_mol = 0.0
        self.drained_water_g = self.evaporated_water_g = self.reaction_water_produced_g = 0.0
        self.drained_h_mol = self.drained_chloride_mol = self.acid_h_consumed_mol = 0.0
        self.dissolved_old_rust_iron_g = self.dissolved_metal_iron_g = (
            self.dissolved_new_oxide_iron_g
        ) = 0.0
        self.jar_reacted_iron_g = self.outside_reacted_iron_g = 0.0
        self.hydrogen_generated_mol = 0.0
        self.jar_gas_capacity_mol = c["jar_volume_l"] / c["gas_molar_volume_l_mol"]
        self.initial_jar_oxygen_mol = self.jar_gas_capacity_mol * c["initial_oxygen_fraction"]
        self.initial_jar_inert_mol = self.jar_gas_capacity_mol - self.initial_jar_oxygen_mol
        self.jar_oxygen_mol = self.initial_jar_oxygen_mol
        self.jar_inert_mol = self.initial_jar_inert_mol
        self.jar_oxygen_exchange_mol = self.jar_inert_exchange_mol = 0.0
        self.jar_oxygen_consumed_mol = self.ambient_oxygen_consumed_mol = 0.0
        self.flame_energy_j = self.reaction_energy_j = self.environment_heat_loss_j = 0.0
        self.bath_heat_loss_j = self.liquid_sensible_out_j = self.vapor_enthalpy_out_j = 0.0
        self.latent_evaporation_energy_j = self.vapor_sensible_out_j = 0.0
        self.reaction_rate_g_s = self.reaction_heat_w = self.sample_heat_loss_w = 0.0
        self.sustained_reaction_s = self.max_sustained_reaction_s = 0.0
        self.success = self.current_reaction_success = self.preparation_qualified_once = False
        self.in_flame = self.in_jar = self.lid_open = self.on_gauze = False
        self._water_total = 0.0
        self._segment_cache = None

    def _regroup(self, acid, rinse):
        signature = (acid, rinse)
        if signature == self._last_masks:
            return
        if any(a + r > 1 + 1e-12 for a, r in zip(acid, rinse)):
            raise ValueError("one physical patch cannot simultaneously be in acid and rinse baths")
        by = {}
        for cell, indices, _, _ in self._groups:
            for index in indices:
                by.setdefault((cell, acid[index], rinse[index]), []).append(index)
        self._groups = [(cell, tuple(indices), a, r) for (cell, a, r), indices in by.items()]
        self._last_masks = signature

    def _remove_from_sections(self, indices, metal_loss, solid_loss):
        if metal_loss == 0 and solid_loss == 0:
            return
        topology = self._section_topology.get(indices)
        if topology is None:
            counts = {}
            for index in indices:
                section = index // CIRCUMFERENTIAL_SAMPLES
                counts[section] = counts.get(section, 0) + 1
            topology = tuple(counts.items())
            self._section_topology[indices] = topology
        for section, count in topology:
            self._metal_section_fe[section] = max(
                0.0, self._metal_section_fe[section] - metal_loss * count
            )
            self._solid_section_fe[section] = max(
                0.0, self._solid_section_fe[section] - solid_loss * count
            )

    def step(
        self,
        dt,
        *,
        acid_fractions,
        rinse_fractions,
        in_flame: bool,
        in_jar: bool,
        lid_open: bool,
        on_gauze: bool,
    ):
        if isinstance(dt, bool) or not isinstance(dt, (float, int)) or not isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and nonnegative")
        if any(not isinstance(x, bool) for x in (in_flame, in_jar, lid_open, on_gauze)):
            raise ValueError("thermal/geometric contact flags must be bool")
        if dt == 0:
            return self.observe(include_segments=False)
        acid, rinse = (
            _weights(acid_fractions, "acid_fractions"),
            _weights(rinse_fractions, "rinse_fractions"),
        )
        self._regroup(acid, rinse)
        self.in_flame, self.in_jar, self.lid_open, self.on_gauze = (
            in_flame,
            in_jar,
            lid_open,
            on_gauze,
        )
        if dt:
            count = ceil(dt / self.config["max_integration_step_s"])
            h = dt / count
            for _ in range(count):
                self._advance(h)
            self._segment_cache = None
        return self.observe(include_segments=False)

    def _advance(self, h):
        c = self.config
        ta = c["ambient_temperature_k"]
        temperature = self.sample_temperature_k
        previous_fluid_enthalpy_out = self.liquid_sensible_out_j + self.vapor_enthalpy_out_j
        cp = c["water_specific_heat_j_g_k"]
        n = SEGMENT_COUNT * PATCH_COUNT
        groups = []
        total_water = 0.0
        air_evaporated = 0.0
        immersed = 0.0
        for old, indices, a, r in self._groups:
            count = len(indices)
            water, acid, chloride = old.water, old.acid_h, old.chloride
            if a == 0 and r == 0 and water == 0:
                groups.append((old, indices, a, r))
                continue
            for kind, exposure in (("acid", a), ("rinse", r)):
                if exposure <= 0:
                    continue
                bw = getattr(self, kind + "_bath_water_g")
                bh = getattr(self, kind + "_bath_h_mol")
                bc = getattr(self, kind + "_bath_chloride_mol")
                fraction = -expm1(-h / c["film_exchange_time_s"]) * exposure
                incoming = min(self._cap * fraction, bw / count)
                out = water * fraction
                hin = incoming * bh / max(bw, 1e-30)
                cin = incoming * bc / max(bw, 1e-30)
                hout, cout = acid * fraction, chloride * fraction
                setattr(self, kind + "_bath_water_g", bw + (out - incoming) * count)
                setattr(self, kind + "_bath_h_mol", bh + (hout - hin) * count)
                setattr(self, kind + "_bath_chloride_mol", bc + (cout - cin) * count)
                self.liquid_sensible_out_j += out * cp * (temperature - ta) * count
                self._sample_energy_j -= out * cp * (temperature - ta) * count
                water += incoming - out
                acid += hin - hout
                chloride += cin - cout
            wet = a + r
            immersed += wet * count / n
            if wet < 1:
                drained = (
                    max(0.0, water - self._retained)
                    * (-expm1(-h / c["film_drain_time_s"]))
                    * (1 - wet)
                )
                fraction = drained / water if water > 0 else 0.0
                self.drained_water_g += drained * count
                self.drained_h_mol += acid * fraction * count
                self.drained_chloride_mol += chloride * fraction * count
                self.liquid_sensible_out_j += drained * cp * (temperature - ta) * count
                self._sample_energy_j -= drained * cp * (temperature - ta) * count
                water -= drained
                acid *= 1 - fraction
                chloride *= 1 - fraction
                evap = min(water, c["air_evaporation_g_s"] * h / n * (1 - wet))
                water -= evap
                air_evaporated += evap * count
            # Bath acid can continuously reach exposed metal. Outside a bath,
            # the finite retained acidic film is the only source of H+.
            bath_h = self.acid_bath_h_mol
            strength_bath = (bath_h / max(self.acid_bath_water_g, 1e-30)) / (
                c["acid_concentration_mol_l"] * 1e-3
            )
            strength_film = (
                (acid / max(water, 1e-30)) / (c["acid_concentration_mol_l"] * 1e-3)
                if water > 0
                else 0.0
            )
            strength = max(
                0.0,
                a * strength_bath
                + (1 - a) * min(1.0, strength_film) * min(1.0, water / max(self._retained, 1e-30)),
            )
            rust = old.rust * exp(-c["rust_dissolution_s_inv"] * strength * h)
            drust = old.rust - rust
            coverage = 0.5 * (old.rust + rust) / self._rust0
            dmetal = min(
                old.metal,
                c["metal_radial_corrosion_s_inv"]
                * self._metal0
                * sqrt(max(0.0, old.metal / self._metal0))
                * max(0.0, 1 - coverage)
                * strength
                * h,
            )
            oxide = old.jar_oxide + old.air_oxide
            doxide = oxide * (-expm1(-c["new_oxide_dissolution_s_inv"] * strength * h))
            needed = (3 * drust + 2 * dmetal + (8 / 3) * doxide) / c["iron_molar_mass_g_mol"]
            available = (self.acid_bath_h_mol / count) if a > 0 else acid
            scale = min(1.0, available / needed) if needed > 0 else 1.0
            drust *= scale
            dmetal *= scale
            doxide *= scale
            needed *= scale
            if a > 0:
                self.acid_bath_h_mol = max(0.0, self.acid_bath_h_mol - needed * count)
            else:
                acid = max(0.0, acid - needed)
            self.acid_h_consumed_mol += needed * count
            self.dissolved_old_rust_iron_g += drust * count
            self.dissolved_metal_iron_g += dmetal * count
            self.dissolved_new_oxide_iron_g += doxide * count
            self.hydrogen_generated_mol += dmetal / c["iron_molar_mass_g_mol"] * count
            self._remove_from_sections(indices, dmetal, dmetal + doxide)
            generated = (1.5 * drust + (4 / 3) * doxide) / c["iron_molar_mass_g_mol"] * 18.01528
            self.reaction_water_produced_g += generated * count
            if a > 0:
                self.acid_bath_water_g += generated * count
            else:
                water += generated
            ratio = doxide / oxide if oxide > 0 else 0.0
            cell = _Cell(
                old.metal - dmetal,
                old.rust - drust,
                old.jar_oxide * (1 - ratio),
                old.air_oxide * (1 - ratio),
                water,
                acid,
                chloride,
            )
            total_water += water * count
            groups.append((cell, indices, a, r))
        # Evaporating mass carries both latent heat and liquid/vapour sensible
        # enthalpy relative to ambient; it cannot disappear with an unchanged T.
        self.evaporated_water_g += air_evaporated
        air_enthalpy = air_evaporated * (c["water_latent_heat_j_g"] + cp * (temperature - ta))
        self.latent_evaporation_energy_j += air_evaporated * c["water_latent_heat_j_g"]
        self.vapor_sensible_out_j += air_evaporated * cp * (temperature - ta)
        self.vapor_enthalpy_out_j += air_enthalpy
        self._sample_energy_j -= air_enthalpy
        self._water_total = total_water
        temperature = ta + self._sample_energy_j / (
            c["sample_heat_capacity_j_k"] + total_water * cp
        )
        self.sample_temperature_k = max(1.0, temperature)
        if self.lid_open:
            mix = -expm1(-c["open_exchange_rate_s_inv"] * h)
            od = (
                self.jar_gas_capacity_mol * c["ambient_oxygen_fraction"] - self.jar_oxygen_mol
            ) * mix
            ind = (
                self.jar_gas_capacity_mol * (1 - c["ambient_oxygen_fraction"]) - self.jar_inert_mol
            ) * mix
            self.jar_oxygen_mol += od
            self.jar_inert_mol += ind
            self.jar_oxygen_exchange_mol += od
            self.jar_inert_exchange_mol += ind
        oxygen = self.oxygen_fraction if self.in_jar else c["ambient_oxygen_fraction"]
        exponent = (
            c["activation_energy_j_mol"]
            / c["gas_constant_j_mol_k"]
            * (1 / c["activation_reference_temperature_k"] - 1 / self.sample_temperature_k)
        )
        activation = 1 / (1 + exp(-max(-700.0, min(700.0, exponent))))
        proposed = []
        total_reaction = 0.0
        for cell, indices, a, r in groups:
            rust_coverage = max(0.0, min(1.0, cell.rust / self._rust0))
            exposed = c["rust_minimum_reactivity"] + (1 - c["rust_minimum_reactivity"]) * (
                1 - rust_coverage
            )
            wet_fraction = min(1.0, cell.water / max(self._retained, 1e-30))
            wet_factor = 1 - (1 - c["wet_minimum_reactivity"]) * wet_fraction
            rate = (
                c["reaction_rate_limit_g_s"]
                / n
                * activation
                * oxygen ** c["oxygen_rate_exponent"]
                * (max(0.0, cell.metal / self._metal0)) ** (2 / 3)
                * exposed
                * wet_factor
            )
            amount = min(cell.metal, rate * h)
            proposed.append(amount)
            total_reaction += amount * len(indices)
        stoich = c["oxygen_mol_per_iron_mol"] / c["iron_molar_mass_g_mol"]
        gas_scale = (
            min(1.0, self.jar_oxygen_mol / (total_reaction * stoich))
            if self.in_jar and total_reaction > 0
            else 1.0
        )
        updated = []
        total_reaction *= gas_scale
        for (cell, indices, a, r), amount in zip(groups, proposed):
            amount *= gas_scale
            self._remove_from_sections(indices, amount, 0.0)
            updated.append(
                (
                    _Cell(
                        cell.metal - amount,
                        cell.rust,
                        cell.jar_oxide + (amount if self.in_jar else 0),
                        cell.air_oxide + (0 if self.in_jar else amount),
                        cell.water,
                        cell.acid_h,
                        cell.chloride,
                    ),
                    indices,
                    a,
                    r,
                )
            )
        self._groups = updated
        if self.in_jar:
            self.jar_oxygen_mol = max(0.0, self.jar_oxygen_mol - total_reaction * stoich)
            self.jar_oxygen_consumed_mol += total_reaction * stoich
            self.jar_reacted_iron_g += total_reaction
        else:
            self.ambient_oxygen_consumed_mol += total_reaction * stoich
            self.outside_reacted_iron_g += total_reaction
        self.reaction_rate_g_s = total_reaction / h
        reaction = (
            self.reaction_rate_g_s * c["reaction_heat_j_g"] * c["retained_reaction_heat_fraction"]
        )
        loss = c["sample_linear_loss_w_k"] * (self.sample_temperature_k - ta) + c[
            "sample_radiation_w_k4"
        ] * (self.sample_temperature_k**4 - ta**4)
        contact = (
            c["gauze_contact_w_k"] * (self.sample_temperature_k - self.gauze_temperature_k)
            if self.on_gauze
            else 0.0
        )
        gauze_loss = c["gauze_air_loss_w_k"] * (self.gauze_temperature_k - ta)
        bath = c["bath_heat_transfer_w_k"] * immersed * (self.sample_temperature_k - ta)
        flame = c["flame_power_w"] if self.in_flame else 0.0
        self._sample_energy_j += (flame + reaction - loss - contact - bath) * h
        self.gauze_temperature_k += (contact - gauze_loss) * h / c["gauze_heat_capacity_j_k"]
        self.flame_energy_j += flame * h
        self.reaction_energy_j += reaction * h
        self.environment_heat_loss_j += (loss + gauze_loss) * h
        self.bath_heat_loss_j += bath * h
        # Finite-energy boiling. The removed water's sensible enthalpy is also
        # removed; reducing film mass alone must not manufacture stored heat.
        capacity = c["sample_heat_capacity_j_k"] + total_water * cp
        excess = self._sample_energy_j - capacity * (c["water_boiling_temperature_k"] - ta)
        boiling = min(total_water, max(0.0, excess) / c["water_latent_heat_j_g"])
        if boiling > 0:
            fraction = boiling / total_water
            self._groups = [
                (
                    _Cell(
                        x.metal,
                        x.rust,
                        x.jar_oxide,
                        x.air_oxide,
                        x.water * (1 - fraction),
                        x.acid_h,
                        x.chloride,
                    ),
                    ii,
                    a,
                    r,
                )
                for x, ii, a, r in self._groups
            ]
            enthalpy = boiling * (
                c["water_latent_heat_j_g"] + cp * (c["water_boiling_temperature_k"] - ta)
            )
            self._sample_energy_j -= enthalpy
            self.evaporated_water_g += boiling
            self.latent_evaporation_energy_j += boiling * c["water_latent_heat_j_g"]
            self.vapor_sensible_out_j += boiling * cp * (c["water_boiling_temperature_k"] - ta)
            self.vapor_enthalpy_out_j += enthalpy
            total_water -= boiling
        self._water_total = total_water
        self.sample_temperature_k = ta + self._sample_energy_j / (
            c["sample_heat_capacity_j_k"] + total_water * cp
        )
        self.reaction_heat_w = reaction
        self.film_enthalpy_loss_w = (
            self.liquid_sensible_out_j + self.vapor_enthalpy_out_j - previous_fluid_enthalpy_out
        ) / h
        self.sample_heat_loss_w = loss + contact + bath + self.film_enthalpy_loss_w
        sustaining = (
            self.in_jar
            and not self.in_flame
            and self.reaction_rate_g_s >= c["visible_reaction_rate_g_s"]
            and reaction >= max(0.0, self.sample_heat_loss_w)
        )
        self.sustained_reaction_s = self.sustained_reaction_s + h if sustaining else 0.0
        self.max_sustained_reaction_s = max(
            self.max_sustained_reaction_s, self.sustained_reaction_s
        )
        # Current self-sustaining duration, not a historical maximum; conversion
        # keeps the original initial metallic-Fe denominator after acid loss.
        self.current_reaction_success = bool(
            sustaining
            and self.sustained_reaction_s >= c["required_sustained_reaction_s"]
            and self.jar_reacted_iron_g / self.initial_metal_iron_g
            >= c["required_jar_conversion_fraction"]
        )
        self.success = self.success or self.current_reaction_success
        self.time_s += h
        if self.preparation_quality_ok:
            self.preparation_qualified_once = True

    @property
    def iron_remaining_g(self):
        return self._sum("metal")

    @property
    def oxygen_fraction(self):
        total = self.jar_oxygen_mol + self.jar_inert_mol
        return self.jar_oxygen_mol / total if total > 0 else 0.0

    def _sum(self, name):
        return sum(getattr(cell, name) * len(indices) for cell, indices, _, _ in self._groups)

    @property
    def preparation_quality_ok(self):
        return (
            self._sum("rust") / self.initial_old_rust_iron_g
            <= self.config["maximum_preparation_rust_fraction"]
            and self._sum("chloride") <= self.config["maximum_preparation_chloride_mol"]
        )

    def solid_radius_ratios(self):
        """80 current equivalent solid radii / initial radius, without visuals.

        Read only the 320 axial solid-Fe entries. Each cylinder uses its mean
        retained-solid cross section, matching observe()['segments']'s
        solid_radius_m proxy; local minimum sections remain separate integrity
        diagnostics. Oxidation retains this solid radius (swelling omitted).
        Safe to call before geometric wetting at every physics step: no patch
        expansion, segment-cache refresh or material-state mutation occurs.
        """
        initial_segment = self.initial_metal_iron_g / SEGMENT_COUNT
        solid = self._solid_section_fe
        return tuple(
            sqrt(
                max(0.0, (solid[i] + solid[i + 1] + solid[i + 2] + solid[i + 3]) / initial_segment)
            )
            for i in range(0, SEGMENT_COUNT * AXIAL_SAMPLES, AXIAL_SAMPLES)
        )

    def observe(self, *, include_segments=True):
        c = self.config
        metal = self._sum("metal")
        rust = self._sum("rust")
        new_jar = self._sum("jar_oxide")
        new_air = self._sum("air_oxide")
        water = self._sum("water")
        acid = self._sum("acid_h")
        chloride = self._sum("chloride")
        stored = (
            self._sample_energy_j
            + c["gauze_heat_capacity_j_k"] * (self.gauze_temperature_k - c["ambient_temperature_k"])
            - self._initial_energy_j
        )
        acid_loss = (
            self.dissolved_old_rust_iron_g
            + self.dissolved_metal_iron_g
            + self.dissolved_new_oxide_iron_g
        )
        state = {
            "time_s": self.time_s,
            "sample_temperature_k": self.sample_temperature_k,
            "sample_temperature_c": self.sample_temperature_k - 273.15,
            "gauze_temperature_k": self.gauze_temperature_k,
            "initial_effective_metal_iron_g": self.initial_metal_iron_g,
            "geometric_wire_mass_g": c["geometric_wire_mass_g"],
            "effective_to_geometric_mass_ratio": self.initial_metal_iron_g
            / c["geometric_wire_mass_g"],
            "iron_remaining_g": metal,
            "metal_iron_remaining_g": metal,
            "initial_old_rust_iron_g": self.initial_old_rust_iron_g,
            "old_rust_iron_remaining_g": rust,
            "old_rust_remaining_fraction": rust / self.initial_old_rust_iron_g,
            "old_rust_acid_dissolved_iron_g": self.dissolved_old_rust_iron_g,
            "metal_acid_dissolved_iron_g": self.dissolved_metal_iron_g,
            "new_oxide_acid_dissolved_iron_g": self.dissolved_new_oxide_iron_g,
            "acid_dissolved_iron_g": acid_loss,
            "new_oxide_iron_g": new_jar + new_air,
            "oxide_product_g": (new_jar + new_air)
            * (1 + (4 / 3) * 15.999 / c["iron_molar_mass_g_mol"]),
            "new_oxide_jar_iron_g": new_jar,
            "new_oxide_outside_iron_g": new_air,
            "jar_reacted_iron_g": self.jar_reacted_iron_g,
            "outside_reacted_iron_g": self.outside_reacted_iron_g,
            "oxidized_iron_g": self.jar_reacted_iron_g + self.outside_reacted_iron_g,
            "conversion_fraction": (self.jar_reacted_iron_g + self.outside_reacted_iron_g)
            / self.initial_metal_iron_g,
            "jar_conversion_fraction": self.jar_reacted_iron_g / self.initial_metal_iron_g,
            "film_water_g": water,
            "film_acid_h_mol": acid,
            "film_chloride_mol": chloride,
            "drained_water_g": self.drained_water_g,
            "evaporated_water_g": self.evaporated_water_g,
            "reaction_water_produced_g": self.reaction_water_produced_g,
            "acid_h_consumed_mol": self.acid_h_consumed_mol,
            "hydrogen_generated_mol": self.hydrogen_generated_mol,
            "acid_bath_h_mol": self.acid_bath_h_mol,
            "rinse_bath_h_mol": self.rinse_bath_h_mol,
            "drained_h_mol": self.drained_h_mol,
            "acid_bath_water_g": self.acid_bath_water_g,
            "rinse_bath_water_g": self.rinse_bath_water_g,
            "preparation_quality_ok": self.preparation_quality_ok,
            "preparation_qualified_once": self.preparation_qualified_once,
            "jar_oxygen_mol": self.jar_oxygen_mol,
            "jar_inert_mol": self.jar_inert_mol,
            "oxygen_fraction": self.oxygen_fraction,
            "jar_oxygen_consumed_mol": self.jar_oxygen_consumed_mol,
            "ambient_oxygen_consumed_mol": self.ambient_oxygen_consumed_mol,
            "jar_oxygen_exchange_mol": self.jar_oxygen_exchange_mol,
            "jar_inert_exchange_mol": self.jar_inert_exchange_mol,
            "reaction_rate_g_s": self.reaction_rate_g_s,
            "reaction_heat_w": self.reaction_heat_w,
            "sample_heat_loss_w": self.sample_heat_loss_w,
            "film_enthalpy_loss_w": getattr(self, "film_enthalpy_loss_w", 0.0),
            "sustained_reaction_s": self.sustained_reaction_s,
            "max_sustained_reaction_s": self.max_sustained_reaction_s,
            "success": self.success,
            "current_reaction_success": self.current_reaction_success,
            "flame_energy_j": self.flame_energy_j,
            "reaction_energy_j": self.reaction_energy_j,
            "environment_heat_loss_j": self.environment_heat_loss_j,
            "bath_heat_loss_j": self.bath_heat_loss_j,
            "liquid_sensible_out_j": self.liquid_sensible_out_j,
            "vapor_enthalpy_out_j": self.vapor_enthalpy_out_j,
            "latent_evaporation_energy_j": self.latent_evaporation_energy_j,
            "vapor_sensible_out_j": self.vapor_sensible_out_j,
            "stored_energy_j": stored,
            "iron_balance_error_g": self.initial_metal_iron_g
            + self.initial_old_rust_iron_g
            - metal
            - rust
            - new_jar
            - new_air
            - acid_loss,
            "old_rust_balance_error_g": self.initial_old_rust_iron_g
            - rust
            - self.dissolved_old_rust_iron_g,
            "metal_origin_balance_error_g": self.initial_metal_iron_g
            - metal
            - new_jar
            - new_air
            - self.dissolved_metal_iron_g
            - self.dissolved_new_oxide_iron_g,
            "water_balance_error_g": c["acid_bath_volume_ml"]
            + c["rinse_bath_volume_ml"]
            + self.reaction_water_produced_g
            - self.acid_bath_water_g
            - self.rinse_bath_water_g
            - water
            - self.drained_water_g
            - self.evaporated_water_g,
            "acid_h_balance_error_mol": self.initial_acid_h_mol
            - self.acid_bath_h_mol
            - self.rinse_bath_h_mol
            - acid
            - self.drained_h_mol
            - self.acid_h_consumed_mol,
            "chloride_balance_error_mol": self.initial_acid_h_mol
            - self.acid_bath_chloride_mol
            - self.rinse_bath_chloride_mol
            - chloride
            - self.drained_chloride_mol,
            "oxygen_balance_error_mol": self.initial_jar_oxygen_mol
            + self.jar_oxygen_exchange_mol
            - self.jar_oxygen_consumed_mol
            - self.jar_oxygen_mol,
            "inert_balance_error_mol": self.initial_jar_inert_mol
            + self.jar_inert_exchange_mol
            - self.jar_inert_mol,
            "energy_balance_error_j": self.flame_energy_j
            + self.reaction_energy_j
            - self.environment_heat_loss_j
            - self.bath_heat_loss_j
            - self.liquid_sensible_out_j
            - self.vapor_enthalpy_out_j
            - stored,
            "glow_fraction": max(0.0, min(1.0, (self.sample_temperature_k - 750) / 350)),
            "spark_intensity": min(1.0, self.reaction_rate_g_s / 0.03)
            if self.in_jar and not self.in_flame
            else 0.0,
            "minimum_cross_section_ratio": min(self._metal_section_fe)
            / (self.initial_metal_iron_g / (SEGMENT_COUNT * AXIAL_SAMPLES)),
            "minimum_solid_cross_section_ratio": min(self._solid_section_fe)
            / (self.initial_metal_iron_g / (SEGMENT_COUNT * AXIAL_SAMPLES)),
            "acid_wire_severed": min(self._solid_section_fe)
            / (self.initial_metal_iron_g / (SEGMENT_COUNT * AXIAL_SAMPLES))
            <= 1e-8,
            "solid_section_balance_error_g": sum(self._solid_section_fe)
            - metal
            - new_jar
            - new_air,
        }
        if not include_segments:
            return state
        if self._segment_cache is None:
            segments = [
                {
                    "metal_iron_g": 0.0,
                    "old_rust_iron_g": 0.0,
                    "new_oxide_iron_g": 0.0,
                    "water_g": 0.0,
                    "acid_h_mol": 0.0,
                    "chloride_mol": 0.0,
                    "sections": [0.0] * AXIAL_SAMPLES,
                    "solid_sections": [0.0] * AXIAL_SAMPLES,
                }
                for _ in range(SEGMENT_COUNT)
            ]
            for cell, indices, _, _ in self._groups:
                for index in indices:
                    seg = segments[index // PATCH_COUNT]
                    for k, v in [
                        ("metal_iron_g", cell.metal),
                        ("old_rust_iron_g", cell.rust),
                        ("new_oxide_iron_g", cell.jar_oxide + cell.air_oxide),
                        ("water_g", cell.water),
                        ("acid_h_mol", cell.acid_h),
                        ("chloride_mol", cell.chloride),
                    ]:
                        seg[k] += v
                    seg["sections"][(index % PATCH_COUNT) // CIRCUMFERENTIAL_SAMPLES] += cell.metal
                    seg["solid_sections"][(index % PATCH_COUNT) // CIRCUMFERENTIAL_SAMPLES] += (
                        cell.metal + cell.jar_oxide + cell.air_oxide
                    )
            for seg in segments:
                fraction = seg["metal_iron_g"] / (self.initial_metal_iron_g / SEGMENT_COUNT)
                seg["initial_metal_iron_g"] = self.initial_metal_iron_g / SEGMENT_COUNT
                seg["initial_old_rust_iron_g"] = self.initial_old_rust_iron_g / SEGMENT_COUNT
                seg["acid_dissolved_metal_origin_iron_g"] = max(
                    0.0, seg["initial_metal_iron_g"] - seg["metal_iron_g"] - seg["new_oxide_iron_g"]
                )
                seg["acid_dissolved_old_rust_iron_g"] = max(
                    0.0, seg["initial_old_rust_iron_g"] - seg["old_rust_iron_g"]
                )
                seg["acid_dissolved_iron_g"] = (
                    seg["acid_dissolved_metal_origin_iron_g"]
                    + seg["acid_dissolved_old_rust_iron_g"]
                )
                seg["cross_section_ratio"] = fraction
                seg["radius_m"] = c["wire_radius_m"] * sqrt(max(0.0, fraction))
                seg["metal_core_radius_m"] = seg["radius_m"]
                seg["axial_cross_section_ratios"] = [
                    mass / (self.initial_metal_iron_g / (SEGMENT_COUNT * AXIAL_SAMPLES))
                    for mass in seg["sections"]
                ]
                seg["axial_radii_m"] = [
                    c["wire_radius_m"] * sqrt(max(0.0, area))
                    for area in seg["axial_cross_section_ratios"]
                ]
                seg["minimum_axial_section_ratio"] = min(seg["axial_cross_section_ratios"])
                seg["minimum_radius_m"] = min(seg["axial_radii_m"])
                # Structural/visual retained-Fe geometry includes new oxide;
                # oxidation does not make solid matter disappear. This proxy
                # explicitly omits oxide swelling/density changes.
                seg["retained_solid_iron_g"] = seg["metal_iron_g"] + seg["new_oxide_iron_g"]
                seg["retained_solid_cross_section_ratio"] = (
                    seg["retained_solid_iron_g"] / seg["initial_metal_iron_g"]
                )
                seg["solid_radius_m"] = c["wire_radius_m"] * sqrt(
                    max(0.0, seg["retained_solid_cross_section_ratio"])
                )
                seg["axial_solid_cross_section_ratios"] = [
                    mass / (self.initial_metal_iron_g / (SEGMENT_COUNT * AXIAL_SAMPLES))
                    for mass in seg["solid_sections"]
                ]
                seg["minimum_axial_solid_section_ratio"] = min(
                    seg["axial_solid_cross_section_ratios"]
                )
                seg["acid_severed"] = seg["minimum_axial_solid_section_ratio"] <= 1e-8
                seg["old_rust_remaining_fraction"] = min(
                    1.0, seg["old_rust_iron_g"] / (self.initial_old_rust_iron_g / SEGMENT_COUNT)
                )
                seg["equivalent_rust_coverage"] = seg["old_rust_remaining_fraction"]
                seg["rust_coverage"] = seg[
                    "equivalent_rust_coverage"
                ]  # compatibility: phenomenological equivalent, not measured area
                seg["metal_core_exhausted"] = seg["minimum_axial_section_ratio"] <= 1e-8
                seg["severed"] = seg["acid_severed"]
            self._segment_cache = segments
        state["segments"] = [
            {k: list(v) if isinstance(v, list) else v for k, v in s.items()}
            for s in self._segment_cache
        ]
        state["minimum_cross_section_ratio"] = min(
            s["minimum_axial_section_ratio"] for s in self._segment_cache
        )
        state["metal_core_exhausted_locally"] = any(
            s["metal_core_exhausted"] for s in self._segment_cache
        )
        state["wire_severed"] = any(s["acid_severed"] for s in self._segment_cache)
        state["minimum_solid_cross_section_ratio"] = min(
            s["minimum_axial_solid_section_ratio"] for s in self._segment_cache
        )
        state["acid_wire_severed"] = any(s["acid_severed"] for s in self._segment_cache)
        return state

    def snapshot_patches(self, segment_index=None):
        """Explicit detailed audit, never constructed by the 500Hz step path."""
        if segment_index is not None and (
            isinstance(segment_index, bool)
            or not isinstance(segment_index, int)
            or not 0 <= segment_index < SEGMENT_COUNT
        ):
            raise ValueError("segment_index must be None or an integer from 0 to 79")
        values = []
        for cell, indices, a, r in self._groups:
            for index in indices:
                segment = index // PATCH_COUNT
                if segment_index is not None and segment != segment_index:
                    continue
                values.append(
                    {
                        "segment_index": segment,
                        **PATCH_LAYOUT[index % PATCH_COUNT],
                        "initial_metal_iron_g": self._metal0,
                        "metal_iron_g": cell.metal,
                        "initial_old_rust_iron_g": self._rust0,
                        "old_rust_iron_g": cell.rust,
                        "new_jar_oxide_iron_g": cell.jar_oxide,
                        "new_outside_oxide_iron_g": cell.air_oxide,
                        "water_g": cell.water,
                        "acid_h_mol": cell.acid_h,
                        "chloride_mol": cell.chloride,
                        "acid_weight": a,
                        "rinse_weight": r,
                    }
                )
        return sorted(values, key=lambda x: (x["segment_index"], x["index"]))
