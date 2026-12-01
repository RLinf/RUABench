# AUTO-GENERATED FROM FROZEN _advance; inspect generator and array field constants.
from math import exp, expm1, sqrt

from numba import njit

SEGMENT_COUNT = 80
PATCH_COUNT = 32


@njit(cache=True, fastmath=False)
def _weighted_sum(cells, counts, column):
    value = 0.0
    for g in range(cells.shape[0]):
        value += cells[g, column] * counts[g]
    return value


@njit(cache=True, fastmath=False)
def _remove_sections(
    group,
    metal_loss,
    solid_loss,
    starts,
    section_ids,
    section_counts,
    metal_sections,
    solid_sections,
):
    if metal_loss == 0 and solid_loss == 0:
        return
    for p in range(starts[group], starts[group + 1]):
        section = section_ids[p]
        count = section_counts[p]
        metal_sections[section] = max(0.0, metal_sections[section] - metal_loss * count)
        solid_sections[section] = max(0.0, solid_sections[section] - solid_loss * count)


INITIAL_RUST = 28
MAX_RUST = 16
MAX_CHLORIDE = 15
OXYGEN = 34
INERT = 31


@njit(cache=True, fastmath=False)
def _kernel(
    h,
    c,
    s,
    cells,
    chem,
    proposed,
    counts,
    acid_weights,
    rinse_weights,
    starts,
    section_ids,
    section_counts,
    metal_sections,
    solid_sections,
):
    c = c
    ta = c[5]
    temperature = s[51]
    previous_fluid_enthalpy_out = s[38] + s[55]
    cp = c[35]
    n = SEGMENT_COUNT * PATCH_COUNT
    total_water = 0.0
    air_evaporated = 0.0
    immersed = 0.0
    for g in range(cells.shape[0]):
        indices = g
        a = acid_weights[g]
        r = rinse_weights[g]
        count = counts[g]
        water, acid, chloride = (cells[g, 4], cells[g, 5], cells[g, 6])
        if a == 0 and r == 0 and (water == 0):
            for column in range(7):
                chem[g, column] = cells[g, column]
            continue
        for kind, exposure in (("acid", a), ("rinse", r)):
            if exposure <= 0:
                continue
            bw = s[8 if kind == "acid" else 49]
            bh = s[7 if kind == "acid" else 48]
            bc = s[6 if kind == "acid" else 47]
            fraction = -expm1(-h / c[8]) * exposure
            incoming = min(s[0] * fraction, bw / count)
            out = water * fraction
            hin = incoming * bh / max(bw, 1e-30)
            cin = incoming * bc / max(bw, 1e-30)
            hout, cout = (acid * fraction, chloride * fraction)
            s[8 if kind == "acid" else 49] = bw + (out - incoming) * count
            s[7 if kind == "acid" else 48] = bh + (hout - hin) * count
            s[6 if kind == "acid" else 47] = bc + (cout - cin) * count
            s[38] += out * cp * (temperature - ta) * count
            s[4] -= out * cp * (temperature - ta) * count
            water += incoming - out
            acid += hin - hout
            chloride += cin - cout
        wet = a + r
        immersed += wet * count / n
        if wet < 1:
            drained = max(0.0, water - s[2]) * -expm1(-h / c[7]) * (1 - wet)
            fraction = drained / water if water > 0 else 0.0
            s[18] += drained * count
            s[17] += acid * fraction * count
            s[16] += chloride * fraction * count
            s[38] += drained * cp * (temperature - ta) * count
            s[4] -= drained * cp * (temperature - ta) * count
            water -= drained
            acid *= 1 - fraction
            chloride *= 1 - fraction
            evap = min(water, c[3] * h / n * (1 - wet))
            water -= evap
            air_evaporated += evap * count
        bath_h = s[7]
        strength_bath = bath_h / max(s[8], 1e-30) / (c[0] * 0.001)
        strength_film = acid / max(water, 1e-30) / (c[0] * 0.001) if water > 0 else 0.0
        strength = max(
            0.0,
            a * strength_bath
            + (1 - a) * min(1.0, strength_film) * min(1.0, water / max(s[2], 1e-30)),
        )
        rust = cells[g, 1] * exp(-c[27] * strength * h)
        drust = cells[g, 1] - rust
        coverage = 0.5 * (cells[g, 1] + rust) / s[3]
        dmetal = min(
            cells[g, 0],
            c[17]
            * s[1]
            * sqrt(max(0.0, cells[g, 0] / s[1]))
            * max(0.0, 1 - coverage)
            * strength
            * h,
        )
        oxide = cells[g, 2] + cells[g, 3]
        doxide = oxide * -expm1(-c[18] * strength * h)
        needed = (3 * drust + 2 * dmetal + 8 / 3 * doxide) / c[14]
        available = s[7] / count if a > 0 else acid
        scale = min(1.0, available / needed) if needed > 0 else 1.0
        drust *= scale
        dmetal *= scale
        doxide *= scale
        needed *= scale
        if a > 0:
            s[7] = max(0.0, s[7] - needed * count)
        else:
            acid = max(0.0, acid - needed)
        s[9] += needed * count
        s[15] += drust * count
        s[13] += dmetal * count
        s[14] += doxide * count
        s[24] += dmetal / c[14] * count
        _remove_sections(
            indices,
            dmetal,
            dmetal + doxide,
            starts,
            section_ids,
            section_counts,
            metal_sections,
            solid_sections,
        )
        generated = (1.5 * drust + 4 / 3 * doxide) / c[14] * 18.01528
        s[46] += generated * count
        if a > 0:
            s[8] += generated * count
        else:
            water += generated
        ratio = doxide / oxide if oxide > 0 else 0.0
        chem[g, 0] = cells[g, 0] - dmetal
        chem[g, 1] = cells[g, 1] - drust
        chem[g, 2] = cells[g, 2] * (1 - ratio)
        chem[g, 3] = cells[g, 3] * (1 - ratio)
        chem[g, 4] = water
        chem[g, 5] = acid
        chem[g, 6] = chloride
        total_water += water * count
        None
    s[20] += air_evaporated
    air_enthalpy = air_evaporated * (c[34] + cp * (temperature - ta))
    s[36] += air_evaporated * c[34]
    s[56] += air_evaporated * cp * (temperature - ta)
    s[55] += air_enthalpy
    s[4] -= air_enthalpy
    s[5] = total_water
    temperature = ta + s[4] / (c[29] + total_water * cp)
    s[51] = max(1.0, temperature)
    if s[37]:
        mix = -expm1(-c[19] * h)
        od = (s[29] * c[4] - s[34]) * mix
        ind = (s[29] * (1 - c[4]) - s[31]) * mix
        s[34] += od
        s[31] += ind
        s[33] += od
        s[30] += ind
    oxygen = (
        (s[OXYGEN] / (s[OXYGEN] + s[INERT]) if s[OXYGEN] + s[INERT] > 0 else 0.0) if s[26] else c[4]
    )
    exponent = c[1] / c[10] * (1 / c[2] - 1 / s[51])
    activation = 1 / (1 + exp(-max(-700.0, min(700.0, exponent))))
    total_reaction = 0.0
    for g in range(cells.shape[0]):
        indices = g
        a = acid_weights[g]
        r = rinse_weights[g]
        rust_coverage = max(0.0, min(1.0, chem[g, 1] / s[3]))
        exposed = c[28] + (1 - c[28]) * (1 - rust_coverage)
        wet_fraction = min(1.0, chem[g, 4] / max(s[2], 1e-30))
        wet_factor = 1 - (1 - c[36]) * wet_fraction
        rate = (
            c[23]
            / n
            * activation
            * oxygen ** c[21]
            * max(0.0, chem[g, 0] / s[1]) ** (2 / 3)
            * exposed
            * wet_factor
        )
        amount = min(chem[g, 0], rate * h)
        proposed[g] = amount
        total_reaction += amount * counts[g]
    stoich = c[20] / c[14]
    gas_scale = min(1.0, s[34] / (total_reaction * stoich)) if s[26] and total_reaction > 0 else 1.0
    total_reaction *= gas_scale
    for g in range(cells.shape[0]):
        indices = g
        a = acid_weights[g]
        r = rinse_weights[g]
        amount = proposed[g]
        amount *= gas_scale
        _remove_sections(
            indices,
            amount,
            0.0,
            starts,
            section_ids,
            section_counts,
            metal_sections,
            solid_sections,
        )
        cells[g, 0] = chem[g, 0] - amount
        cells[g, 1] = chem[g, 1]
        cells[g, 2] = chem[g, 2] + (amount if s[26] else 0)
        cells[g, 3] = chem[g, 3] + (0 if s[26] else amount)
        cells[g, 4] = chem[g, 4]
        cells[g, 5] = chem[g, 5]
        cells[g, 6] = chem[g, 6]
    if s[26]:
        s[34] = max(0.0, s[34] - total_reaction * stoich)
        s[32] += total_reaction * stoich
        s[35] += total_reaction
    else:
        s[10] += total_reaction * stoich
        s[41] += total_reaction
    s[45] = total_reaction / h
    reaction = s[45] * c[22] * c[26]
    loss = c[30] * (s[51] - ta) + c[31] * (s[51] ** 4 - ta**4)
    contact = c[12] * (s[51] - s[23]) if s[40] else 0.0
    gauze_loss = c[11] * (s[23] - ta)
    bath = c[6] * immersed * (s[51] - ta)
    flame = c[9] if s[25] else 0.0
    s[4] += (flame + reaction - loss - contact - bath) * h
    s[23] += (contact - gauze_loss) * h / c[13]
    s[22] += flame * h
    s[43] += reaction * h
    s[19] += (loss + gauze_loss) * h
    s[11] += bath * h
    capacity = c[29] + total_water * cp
    excess = s[4] - capacity * (c[33] - ta)
    boiling = min(total_water, max(0.0, excess) / c[34])
    if boiling > 0:
        fraction = boiling / total_water
        for g in range(cells.shape[0]):
            cells[g, 4] *= 1 - fraction
        enthalpy = boiling * (c[34] + cp * (c[33] - ta))
        s[4] -= enthalpy
        s[20] += boiling
        s[36] += boiling * c[34]
        s[56] += boiling * cp * (c[33] - ta)
        s[55] += enthalpy
        total_water -= boiling
    s[5] = total_water
    s[51] = ta + s[4] / (c[29] + total_water * cp)
    s[44] = reaction
    s[21] = (s[38] + s[55] - previous_fluid_enthalpy_out) / h
    s[50] = loss + contact + bath + s[21]
    sustaining = s[26] and (not s[25]) and (s[45] >= c[32]) and (reaction >= max(0.0, s[50]))
    s[53] = s[53] + h if sustaining else 0.0
    s[39] = max(s[39], s[53])
    s[12] = bool(sustaining and s[53] >= c[25] and (s[35] / s[27] >= c[24]))
    s[52] = s[52] or s[12]
    s[54] += h
    if (
        _weighted_sum(cells, counts, 1) / s[INITIAL_RUST] <= c[MAX_RUST]
        and _weighted_sum(cells, counts, 6) <= c[MAX_CHLORIDE]
    ):
        s[42] = True


SOURCE_AST_SHA256 = "c388e23f31e97542632794bb53cc91cec32008e69ee12080353ab6e6a140dadd"
STATE_NAMES = [
    "_cap",
    "_metal0",
    "_retained",
    "_rust0",
    "_sample_energy_j",
    "_water_total",
    "acid_bath_chloride_mol",
    "acid_bath_h_mol",
    "acid_bath_water_g",
    "acid_h_consumed_mol",
    "ambient_oxygen_consumed_mol",
    "bath_heat_loss_j",
    "current_reaction_success",
    "dissolved_metal_iron_g",
    "dissolved_new_oxide_iron_g",
    "dissolved_old_rust_iron_g",
    "drained_chloride_mol",
    "drained_h_mol",
    "drained_water_g",
    "environment_heat_loss_j",
    "evaporated_water_g",
    "film_enthalpy_loss_w",
    "flame_energy_j",
    "gauze_temperature_k",
    "hydrogen_generated_mol",
    "in_flame",
    "in_jar",
    "initial_metal_iron_g",
    "initial_old_rust_iron_g",
    "jar_gas_capacity_mol",
    "jar_inert_exchange_mol",
    "jar_inert_mol",
    "jar_oxygen_consumed_mol",
    "jar_oxygen_exchange_mol",
    "jar_oxygen_mol",
    "jar_reacted_iron_g",
    "latent_evaporation_energy_j",
    "lid_open",
    "liquid_sensible_out_j",
    "max_sustained_reaction_s",
    "on_gauze",
    "outside_reacted_iron_g",
    "preparation_qualified_once",
    "reaction_energy_j",
    "reaction_heat_w",
    "reaction_rate_g_s",
    "reaction_water_produced_g",
    "rinse_bath_chloride_mol",
    "rinse_bath_h_mol",
    "rinse_bath_water_g",
    "sample_heat_loss_w",
    "sample_temperature_k",
    "success",
    "sustained_reaction_s",
    "time_s",
    "vapor_enthalpy_out_j",
    "vapor_sensible_out_j",
]
CONFIG_NAMES = [
    "acid_concentration_mol_l",
    "activation_energy_j_mol",
    "activation_reference_temperature_k",
    "air_evaporation_g_s",
    "ambient_oxygen_fraction",
    "ambient_temperature_k",
    "bath_heat_transfer_w_k",
    "film_drain_time_s",
    "film_exchange_time_s",
    "flame_power_w",
    "gas_constant_j_mol_k",
    "gauze_air_loss_w_k",
    "gauze_contact_w_k",
    "gauze_heat_capacity_j_k",
    "iron_molar_mass_g_mol",
    "maximum_preparation_chloride_mol",
    "maximum_preparation_rust_fraction",
    "metal_radial_corrosion_s_inv",
    "new_oxide_dissolution_s_inv",
    "open_exchange_rate_s_inv",
    "oxygen_mol_per_iron_mol",
    "oxygen_rate_exponent",
    "reaction_heat_j_g",
    "reaction_rate_limit_g_s",
    "required_jar_conversion_fraction",
    "required_sustained_reaction_s",
    "retained_reaction_heat_fraction",
    "rust_dissolution_s_inv",
    "rust_minimum_reactivity",
    "sample_heat_capacity_j_k",
    "sample_linear_loss_w_k",
    "sample_radiation_w_k4",
    "visible_reaction_rate_g_s",
    "water_boiling_temperature_k",
    "water_latent_heat_j_g",
    "water_specific_heat_j_g_k",
    "wet_minimum_reactivity",
]
CELL_FIELDS = ["metal", "rust", "jar_oxide", "air_oxide", "water", "acid_h", "chloride"]
GENERATED_AST_SHA256 = "7dea003dc524de2693061980d8a6aa67041c5a6ded2b574c8209f375f72aaa82"
