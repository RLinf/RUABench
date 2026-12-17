import math as math
from collections.abc import Mapping
from dataclasses import dataclass as dataclass
from dataclasses import replace
from math import ceil, cos, exp, expm1, isfinite, pi, sin, sqrt
from random import Random
from types import MappingProxyType

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.config import as_float
from ruabench.env.scene.scene_types import VisualCommand, configured_entities
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.background_clutter import lab_background_clutter
from ruabench.task.shared.sampling import episode_random as episode_random
from ruabench.task.shared.sampling import place_group, sample_tabletop_layout

from .sparks import (
    PADDING,
    Event,
    IronSparkDisplay,
    Obstacle,
    box_hit,
    cylinder_hit,
    prepare_sweep,
    rotation,
    swept_hit,
)

__all__ = [
    "DEFAULT_CONFIG",
    "Event",
    "IronOxygenProcess",
    "IronOxygenTask",
    "IronSparkDisplay",
    "Obstacle",
    "PADDING",
    "box_hit",
    "cylinder_hit",
    "prepare_sweep",
    "rotation",
    "swept_hit",
    "world_points",
]


# Finite-inventory, lumped iron oxidation benchmark process (CPU/stdlib only).
#
# This is an engineered timing surrogate, NOT measured iron-wire kinetics. The
# sample node includes the heated fixture; the gauze is a separate finite thermal
# node. O2 and inert gas share a well-mixed effective jar volume. Open-jar exchange
# relaxes each inventory toward ambient air; consumption can lower total pressure.
# Closing the lid stops exchange, never restores gas. Gas temperature/pressure
# flow, molten droplets, oxide diffusion and changing contact geometry are omitted.
#
# Fe + 2/3 O2 -> 1/3 Fe3O4 supplies the inventory bookkeeping. The smooth bounded
# Arrhenius/oxygen rate is phenomenological. The task adapter must derive contacts
# from the transformed coil geometry, not the handle or a prescribed action route.
#


DEFAULT_CONFIG = {
    "ambient_temperature_k": 293.15,
    "initial_sample_temperature_k": 293.15,
    "initial_gauze_temperature_k": 293.15,
    "sample_heat_capacity_j_k": 4.0,
    "gauze_heat_capacity_j_k": 20.0,
    "flame_power_w": 65.0,
    "sample_linear_loss_w_k": 0.03,
    "sample_radiation_w_k4": 1.5e-11,
    "gauze_contact_w_k": 0.01,
    "gauze_air_loss_w_k": 0.08,
    "jar_volume_l": 1.5,
    "gas_molar_volume_l_mol": 24.0,
    "initial_oxygen_fraction": 0.95,
    "ambient_oxygen_fraction": 0.21,
    "open_exchange_rate_s_inv": 0.025,
    "initial_iron_mass_g": 1.0,
    "iron_molar_mass_g_mol": 55.845,
    "oxygen_mol_per_iron_mol": 2.0 / 3.0,
    "reaction_heat_j_g": 7400.0,
    "retained_reaction_heat_fraction": 0.7,
    "reaction_rate_limit_g_s": 0.08,
    "activation_energy_j_mol": 110000.0,
    "activation_reference_temperature_k": 800.0,
    "gas_constant_j_mol_k": 8.314462618,
    "oxygen_rate_exponent": 3.0,
    "visible_reaction_rate_g_s": 0.005,
    "required_sustained_reaction_s": 5.0,
    "required_jar_conversion_fraction": 0.15,
    "max_integration_step_s": 0.01,
}


def validate_iron_oxygen_config(config):
    if config is not None and not isinstance(config, Mapping):
        raise ValueError("iron-oxygen config must be a mapping")
    values = dict(DEFAULT_CONFIG)
    supplied = {} if config is None else dict(config)
    unknown = supplied.keys() - values.keys()
    if unknown:
        raise ValueError(f"unknown iron-oxygen parameters: {sorted(unknown)}")
    values.update(supplied)
    for key, value in values.items():
        if isinstance(value, bool):
            raise ValueError(f"{key} must be numeric, not bool")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{key} must be a finite number") from error
        try:
            values[key] = as_float(number, key, non_negative=True)
        except ValueError:
            raise ValueError(f"{key} must be finite and nonnegative") from None
    positive = (
        "ambient_temperature_k",
        "initial_sample_temperature_k",
        "initial_gauze_temperature_k",
        "sample_heat_capacity_j_k",
        "gauze_heat_capacity_j_k",
        "jar_volume_l",
        "gas_molar_volume_l_mol",
        "initial_iron_mass_g",
        "iron_molar_mass_g_mol",
        "oxygen_mol_per_iron_mol",
        "activation_reference_temperature_k",
        "gas_constant_j_mol_k",
        "oxygen_rate_exponent",
        "visible_reaction_rate_g_s",
        "required_sustained_reaction_s",
        "max_integration_step_s",
    )
    for key in positive:
        if values[key] <= 0:
            raise ValueError(f"{key} must be positive")
    for key in (
        "initial_oxygen_fraction",
        "ambient_oxygen_fraction",
        "retained_reaction_heat_fraction",
        "required_jar_conversion_fraction",
    ):
        if values[key] > 1:
            raise ValueError(f"{key} must lie in [0, 1]")
    if values["required_jar_conversion_fraction"] <= 0:
        raise ValueError("required_jar_conversion_fraction must be positive")
    if values["max_integration_step_s"] > 0.05:
        raise ValueError("max_integration_step_s must be <= 0.05")
    return MappingProxyType(values)


class IronOxygenProcess:
    """Stateful physical surrogate; reheating/recapping never reset any inventory."""

    def __init__(self, config: Mapping | None = None):
        self.config = validate_iron_oxygen_config(config)
        c = self.config
        self.time_s = 0.0
        self.sample_temperature_k = c["initial_sample_temperature_k"]
        self.gauze_temperature_k = c["initial_gauze_temperature_k"]
        self.iron_remaining_g = c["initial_iron_mass_g"]
        self.jar_gas_capacity_mol = c["jar_volume_l"] / c["gas_molar_volume_l_mol"]
        self.jar_oxygen_mol = self.jar_gas_capacity_mol * c["initial_oxygen_fraction"]
        self.jar_inert_mol = self.jar_gas_capacity_mol - self.jar_oxygen_mol
        self.initial_jar_oxygen_mol = self.jar_oxygen_mol
        self.initial_jar_inert_mol = self.jar_inert_mol
        self.jar_oxygen_exchange_mol = 0.0
        self.jar_inert_exchange_mol = 0.0
        self.jar_oxygen_consumed_mol = 0.0
        self.ambient_oxygen_consumed_mol = 0.0
        self.jar_reacted_iron_g = 0.0
        self.outside_reacted_iron_g = 0.0
        self.sustained_reaction_s = 0.0
        self.max_sustained_reaction_s = 0.0
        self.success = False
        self.reaction_rate_g_s = 0.0
        self.reaction_heat_w = 0.0
        self.sample_heat_loss_w = 0.0
        self.flame_energy_j = 0.0
        self.reaction_energy_j = 0.0
        self.environment_heat_loss_j = 0.0
        self.in_flame = self.in_jar = self.lid_open = self.on_gauze = False

    @property
    def oxygen_fraction(self):
        total = self.jar_oxygen_mol + self.jar_inert_mol
        return self.jar_oxygen_mol / total if total > 0 else 0.0

    def step(self, dt, *, in_flame: bool, in_jar: bool, lid_open: bool, on_gauze: bool):
        """Advance actual elapsed seconds under held geometric contact conditions.

        Simultaneous flame/jar contact is permitted but cannot accrue success.
        dt=0 is a no-op; a negative/nonfinite dt is rejected. Internal substeps
        bound integration error independently of caller/physics frame duration.
        """
        if isinstance(dt, bool) or not isinstance(dt, (int, float)) or not isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and nonnegative")
        if any(not isinstance(flag, bool) for flag in (in_flame, in_jar, lid_open, on_gauze)):
            raise ValueError("contact inputs must be booleans")
        if dt == 0:
            return self.observe()
        self.in_flame, self.in_jar = in_flame, in_jar
        self.lid_open, self.on_gauze = lid_open, on_gauze
        steps = ceil(dt / self.config["max_integration_step_s"])
        h = dt / steps
        for _ in range(steps):
            self._advance(h)
        return self.observe()

    def _advance(self, h):
        c = self.config
        ambient = c["ambient_temperature_k"]
        if self.lid_open:
            mix = -expm1(-c["open_exchange_rate_s_inv"] * h)
            oxygen_delta = (
                self.jar_gas_capacity_mol * c["ambient_oxygen_fraction"] - self.jar_oxygen_mol
            ) * mix
            inert_delta = (
                self.jar_gas_capacity_mol * (1 - c["ambient_oxygen_fraction"]) - self.jar_inert_mol
            ) * mix
            self.jar_oxygen_mol += oxygen_delta
            self.jar_inert_mol += inert_delta
            self.jar_oxygen_exchange_mol += oxygen_delta
            self.jar_inert_exchange_mol += inert_delta
        oxygen = self.oxygen_fraction if self.in_jar else c["ambient_oxygen_fraction"]
        # Logistic transform of an Arrhenius factor bounds the high-T rate.
        exponent = (
            c["activation_energy_j_mol"]
            / c["gas_constant_j_mol_k"]
            * (1 / c["activation_reference_temperature_k"] - 1 / self.sample_temperature_k)
        )
        activation = 1 / (1 + exp(-max(-700.0, min(700.0, exponent))))
        rate = (
            c["reaction_rate_limit_g_s"]
            * activation
            * oxygen ** c["oxygen_rate_exponent"]
            * (self.iron_remaining_g / c["initial_iron_mass_g"]) ** (2 / 3)
        )
        mass = min(self.iron_remaining_g, rate * h)
        stoichiometry = c["oxygen_mol_per_iron_mol"] / c["iron_molar_mass_g_mol"]
        if self.in_jar:
            mass = min(mass, self.jar_oxygen_mol / stoichiometry)
            consumed = mass * stoichiometry
            self.jar_oxygen_mol = max(0.0, self.jar_oxygen_mol - consumed)
            self.jar_oxygen_consumed_mol += consumed
            self.jar_reacted_iron_g += mass
        else:
            self.ambient_oxygen_consumed_mol += mass * stoichiometry
            self.outside_reacted_iron_g += mass
        self.iron_remaining_g = max(0.0, self.iron_remaining_g - mass)
        self.reaction_rate_g_s = mass / h
        reaction_power = (
            self.reaction_rate_g_s * c["reaction_heat_j_g"] * c["retained_reaction_heat_fraction"]
        )
        sample_loss = c["sample_linear_loss_w_k"] * (self.sample_temperature_k - ambient) + c[
            "sample_radiation_w_k4"
        ] * (self.sample_temperature_k**4 - ambient**4)
        contact = (
            c["gauze_contact_w_k"] * (self.sample_temperature_k - self.gauze_temperature_k)
            if self.on_gauze
            else 0.0
        )
        gauze_loss = c["gauze_air_loss_w_k"] * (self.gauze_temperature_k - ambient)
        flame = c["flame_power_w"] if self.in_flame else 0.0
        self.sample_temperature_k += (
            (flame + reaction_power - sample_loss - contact) * h / c["sample_heat_capacity_j_k"]
        )
        self.gauze_temperature_k += (contact - gauze_loss) * h / c["gauze_heat_capacity_j_k"]
        self.flame_energy_j += flame * h
        self.reaction_energy_j += reaction_power * h
        self.environment_heat_loss_j += (sample_loss + gauze_loss) * h
        self.reaction_heat_w = reaction_power
        self.sample_heat_loss_w = sample_loss + contact
        # Persistent actual reaction with enough heat to offset losses; hot glow
        # or a single spark is not sufficient. Only conversion IN the jar counts.
        sustaining = (
            self.in_jar
            and not self.in_flame
            and self.reaction_rate_g_s >= c["visible_reaction_rate_g_s"]
            and reaction_power >= max(0.0, sample_loss + contact)
        )
        self.sustained_reaction_s = self.sustained_reaction_s + h if sustaining else 0.0
        self.max_sustained_reaction_s = max(
            self.max_sustained_reaction_s, self.sustained_reaction_s
        )
        if (
            sustaining
            and self.sustained_reaction_s >= c["required_sustained_reaction_s"]
            and self.jar_reacted_iron_g / c["initial_iron_mass_g"]
            >= c["required_jar_conversion_fraction"]
        ):
            self.success = True
        self.time_s += h

    def observe(self):
        c = self.config
        converted = self.jar_reacted_iron_g + self.outside_reacted_iron_g
        stored_energy = (self.sample_temperature_k - c["initial_sample_temperature_k"]) * c[
            "sample_heat_capacity_j_k"
        ] + (self.gauze_temperature_k - c["initial_gauze_temperature_k"]) * c[
            "gauze_heat_capacity_j_k"
        ]
        return {
            "time_s": self.time_s,
            "sample_temperature_k": self.sample_temperature_k,
            "sample_temperature_c": self.sample_temperature_k - 273.15,
            "gauze_temperature_k": self.gauze_temperature_k,
            "iron_remaining_g": self.iron_remaining_g,
            "oxidized_iron_g": converted,
            "oxide_product_g": converted
            + 31.998 * (self.jar_oxygen_consumed_mol + self.ambient_oxygen_consumed_mol),
            "conversion_fraction": converted / c["initial_iron_mass_g"],
            "jar_reacted_iron_g": self.jar_reacted_iron_g,
            "jar_conversion_fraction": self.jar_reacted_iron_g / c["initial_iron_mass_g"],
            "outside_reacted_iron_g": self.outside_reacted_iron_g,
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
            "sustained_reaction_s": self.sustained_reaction_s,
            "max_sustained_reaction_s": self.max_sustained_reaction_s,
            "success": self.success,
            "glow_fraction": max(0.0, min(1.0, (self.sample_temperature_k - 750.0) / 350.0)),
            "spark_intensity": min(1.0, self.reaction_rate_g_s / 0.03)
            if self.in_jar and not self.in_flame
            else 0.0,
            "iron_balance_error_g": c["initial_iron_mass_g"] - self.iron_remaining_g - converted,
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
            - stored_energy,
        }


# Iron oxidation driven by measured coil, cover and support poses.
#
# Only the evaluator/process uses chemical truth; task public observations remain
# the standard RGB, robot state and clock. See the process module for approximations.
#


_COIL_POINT = np.array([[0.122, 0.0, 0.014]], dtype=float)
_COIL_CONTAINMENT_CORNERS = np.array(
    [
        [0.121 + sx * 0.0185, sy * 0.012, 0.014 + sz * 0.012]
        for sx in (-1, 1)
        for sy in (-1, 1)
        for sz in (-1, 1)
    ],
    dtype=float,
)
_LAMP_HOT_POINT = np.array([[0.0, 0.0, 0.133]], dtype=float)
_EYE3 = np.eye(3, dtype=float)


def world_points(points, body):
    rot = body.get("rotation")
    return np.asarray(points) @ (_EYE3 if rot is None else np.asarray(rot).T) + np.asarray(
        body["position"]
    )


class IronOxygenTask(BaseTask):
    task_id = "R-IRON-OXYGEN-01"
    instruction = (
        "Find the iron-wire holder in the cabinet, heat its coil over the alcohol lamp, "
        "then sustain the iron reaction inside the oxygen jar away from the lamp."
    )
    _instruction_template = (
        "Find the iron-wire holder inside the opaque two-drawer cabinet. Heat its coil "
        "over the alcohol lamp until visibly red hot, then make the iron burn inside "
        "the oxygen jar away from the lamp. Success requires at least {conversion_percent:g}% of the initial "
        "reactive iron to oxidize inside the jar and {sustained_seconds:g} continuous seconds of "
        "self-sustained reaction. The covered jar starts oxygen-rich; opening it "
        "dilutes its gas toward air. The coil cools after leaving the flame. You can "
        "rest the holder on the ceramic-center wire gauze to free the hand for the lid. "
        "Reheating and reclosing are allowed but do not restore iron or oxygen. "
        "There is no required number or order of drawer openings."
    )

    def _describe_instruction(self):
        """Describe the same configured thresholds used by the evaluator."""
        return self._instruction_template.format(
            conversion_percent=100 * self.model.config["required_jar_conversion_fraction"],
            sustained_seconds=self.model.config["required_sustained_reaction_s"],
        )

    config_fields = frozenset(
        {
            "entities",
            "model",
            "drawer_ids",
            "fixture_slots_m",
            "apparatus_layout",
            "visual_hz",
            "spark_density",
            "timeout_s",
            "required_dwell_s",
        }
    )

    def __init__(self, config):
        self.config = config
        self.sample_episode(self.configured_seed)

    def _reset_process(self):
        c = self.config.get("model", {})
        self.model = IronOxygenProcess(
            OmegaConf.to_container(c, resolve=True) if OmegaConf.is_config(c) else c
        )
        self.instruction = self._describe_instruction()
        self.latest = self.model.observe()
        self.visual_tick = -1
        self._emitted_capture_visuals = {}
        self.flags = {}
        fixture = next(
            (e for e in getattr(self, "definitions", ()) if e.entity_id == "fixture"), None
        )
        self.spark_display = (
            IronSparkDisplay(
                self.definitions,
                rng=self.rng,
                density=self.config.get("spark_density", "base"),
                min_visible_rate=self.model.config["visible_reaction_rate_g_s"],
            )
            if fixture is not None and fixture.parameters.get("spark_optical_revision", 0) >= 3
            else None
        )

    def sample_episode(self, seed):
        self.begin_episode(seed)
        slot = self.rng.randrange(len(self.config.fixture_slots_m))
        self.definitions = tuple(
            replace(e, position=tuple(self.config.fixture_slots_m[slot]))
            if e.entity_id == "fixture"
            else e
            for e in configured_entities(self.task_id, self.config.entities)
        )
        # Internal scene provenance only, not passed to public_observation.
        self.sampled = {"seed": seed, "fixture_slot": slot}
        self._apparatus_occupied = ()
        if (layout := self.config.get("apparatus_layout")) is not None:
            self._sample_apparatus(seed, OmegaConf.to_container(layout, resolve=True))
        self._reset_process()

    def _sample_apparatus(self, seed, layout):
        rng = Random(f"{seed}:{self.task_id}:apparatus")
        right = rng.choice((False, True))
        cabinet, reaction, oxygen = (layout[name] for name in ("cabinet", "reaction", "oxygen"))
        entities = {e.entity_id: e for e in self.definitions}
        if right:
            # Turn the cabinet and the loaded fixture about the lower drawer anchor.
            anchor = entities[cabinet["anchor"]].position
            entities.update(place_group(entities, cabinet["entities"], *anchor[:2], 180))
            cabinet["y_m"] = [-v for v in reversed(cabinet["y_m"])]
            cabinet["sweep_xy_m"] = [-v for v in cabinet["sweep_xy_m"]]
            lo, hi = cabinet["bounds_xy_m"]
            cabinet["bounds_xy_m"] = [
                [2 * anchor[i] - hi[i] for i in range(2)],
                [2 * anchor[i] - lo[i] for i in range(2)],
            ]
            # Mirror reaction positions while keeping each asset's original yaw.
            for name in reaction["entities"]:
                entity = entities[name]
                x, y, z = entity.position
                entities[name] = replace(entity, position=(x, -y, z))
            for lo, hi in (reaction["bounds_xy_m"], *reaction["parts_xy_m"]):
                lo[1], hi[1] = -hi[1], -lo[1]
            for group in (reaction, oxygen):
                group["y_m"] = [-v for v in reversed(group["y_m"])]

        self.definitions, offsets, self._apparatus_occupied = sample_tabletop_layout(
            tuple(entities.values()), (cabinet, reaction, oxygen), rng
        )
        self.sampled.update(
            cabinet_side="right" if right else "left",
            apparatus_offsets_xy_m=offsets,
            apparatus_occupied_xy_m=self._apparatus_occupied,
        )

    def background_clutter_spec(self):
        spec = super().background_clutter_spec()
        if self._apparatus_occupied:
            return lab_background_clutter(spec, self._apparatus_occupied)
        return spec

    def validate_config(self):
        super().validate_config()
        if len(self.config.drawer_ids) != len(self.config.fixture_slots_m):
            raise ValueError("each drawer requires a fixture slot")
        if self.config.visual_hz <= 0 or 500 % self.config.visual_hz:
            raise ValueError("visual rate must divide physics frequency")
        ids = {e.entity_id for e in self.definitions}
        if (
            not {"fixture", "lamp", "jar", "lid", "stand", "lid_pad", *self.config.drawer_ids}
            <= ids
        ):
            raise ValueError("missing apparatus")

    def build_scene(self, builder):
        for e in self.definitions:
            builder.add(e)

    def reset(self, context, rng):
        self._reset_process()
        for e in self.definitions:
            if e.role in {"mechanism", "movable"}:
                context.set_initial_pose(
                    e.entity_id,
                    e.position,
                    e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )

    def geometric_conditions(self, state):
        e = state["entities"]
        fixture, jar, lid, lamp = e["fixture"], e["jar"], e["lid"], e["lamp"]
        # Pure-scalar 3x3 exact geometry for coil-in-jar, coil-in-flame, and lid seal.
        fr = fixture.get("rotation")
        if fr is None:
            f00 = f11 = f22 = 1.0
            f01 = f02 = f10 = f12 = f20 = f21 = 0.0
        else:
            r0, r1, r2 = fr[0], fr[1], fr[2]
            f00, f01, f02 = r0[0], r0[1], r0[2]
            f10, f11, f12 = r1[0], r1[1], r1[2]
            f20, f21, f22 = r2[0], r2[1], r2[2]
        fp = fixture["position"]
        fpx, fpy, fpz = fp[0], fp[1], fp[2]
        jr = jar.get("rotation")
        if jr is None:
            j00 = j11 = j22 = 1.0
            j01 = j02 = j10 = j12 = j20 = j21 = 0.0
        else:
            r0, r1, r2 = jr[0], jr[1], jr[2]
            j00, j01, j02 = r0[0], r0[1], r0[2]
            j10, j11, j12 = r1[0], r1[1], r1[2]
            j20, j21, j22 = r2[0], r2[1], r2[2]
        jp = jar["position"]
        jpx, jpy, jpz = jp[0], jp[1], jp[2]
        # Transform coil containment center (0.121, 0, 0.014) and half-extents (0.0185, 0.012, 0.012).
        ccx = fpx + f00 * 0.121 + f02 * 0.014 - jpx
        ccy = fpy + f10 * 0.121 + f12 * 0.014 - jpy
        ccz = fpz + f20 * 0.121 + f22 * 0.014 - jpz
        lcx = j00 * ccx + j10 * ccy + j20 * ccz
        lcy = j01 * ccx + j11 * ccy + j21 * ccz
        lcz = j02 * ccx + j12 * ccy + j22 * ccz
        # Quick sphere broad-phase before testing all 8 corners (coil corner half-diag ~ 0.0251 m).
        in_jar = False
        if lcx * lcx + lcy * lcy < 0.090 * 0.090 and -0.005 < lcz < 0.270:
            # Local frame axes of fixture in jar frame: M = J^T @ F
            ax0 = (j00 * f00 + j10 * f10 + j20 * f20) * 0.0185
            ax1 = (j01 * f00 + j11 * f10 + j21 * f20) * 0.0185
            ax2 = (j02 * f00 + j12 * f10 + j22 * f20) * 0.0185
            ay0 = (j00 * f01 + j10 * f11 + j20 * f21) * 0.012
            ay1 = (j01 * f01 + j11 * f11 + j21 * f21) * 0.012
            ay2 = (j02 * f01 + j12 * f11 + j22 * f21) * 0.012
            az0 = (j00 * f02 + j10 * f12 + j20 * f22) * 0.012
            az1 = (j01 * f02 + j11 * f12 + j21 * f22) * 0.012
            az2 = (j02 * f02 + j12 * f12 + j22 * f22) * 0.012
            ez = abs(ax2) + abs(ay2) + abs(az2)
            if lcz - ez > 0.024 and lcz + ez < 0.239:
                in_jar = True
                r2_lim = 0.060 * 0.060
                for sx in (-1.0, 1.0):
                    bx0, bx1 = lcx + sx * ax0, lcy + sx * ax1
                    for sy in (-1.0, 1.0):
                        by0, by1 = bx0 + sy * ay0, bx1 + sy * ay1
                        for sz in (-1.0, 1.0):
                            px = by0 + sz * az0
                            py = by1 + sz * az1
                            if px * px + py * py >= r2_lim:
                                in_jar = False
                                break
                        if not in_jar:
                            break
                    if not in_jar:
                        break
        # Coil heating center (0.122, 0.0, 0.014) vs lamp hot point (0.0, 0.0, 0.133).
        cwx = fpx + f00 * 0.122 + f02 * 0.014
        cwy = fpy + f10 * 0.122 + f12 * 0.014
        cwz = fpz + f20 * 0.122 + f22 * 0.014
        lp = lamp["position"]
        lr = lamp.get("rotation")
        if lr is None:
            hx, hy, hz = lp[0], lp[1], lp[2] + 0.133
        else:
            hx = lp[0] + lr[0][2] * 0.133
            hy = lp[1] + lr[1][2] * 0.133
            hz = lp[2] + lr[2][2] * 0.133
        dx = cwx - hx
        dy = cwy - hy
        in_flame = dx * dx + dy * dy < 0.018 * 0.018 and abs(cwz - hz) < 0.022
        lid_open = self.lid_is_open(jar, lid)
        # Weak effective conduction via resting handle/rod, not direct coil-chip contact.
        on_gauze = bool(fixture.get("support_contact_n", {}).get("stand", 0) > 0.02)
        return dict(in_flame=in_flame, in_jar=in_jar, lid_open=lid_open, on_gauze=on_gauze)

    @staticmethod
    def lid_is_open(jar, lid, jar_id="jar"):
        jr = jar.get("rotation")
        if jr is None:
            jr = _EYE3
        (j00, j01, j02), (j10, j11, j12), (j20, j21, j22) = jr
        jpx, jpy, jpz = jar["position"]
        seated = lid.get("support_contact_n", {}).get(jar_id, 0) > 0.02
        if not seated:
            lid_open = True
        else:
            lid_p = lid["position"]
            ldx, ldy, ldz = lid_p[0] - jpx, lid_p[1] - jpy, lid_p[2] - jpz
            cap0 = j00 * ldx + j10 * ldy + j20 * ldz
            cap1 = j01 * ldx + j11 * ldy + j21 * ldz
            if cap0 * cap0 + cap1 * cap1 > 0.008 * 0.008:
                lid_open = True
            else:
                cap2 = j02 * ldx + j12 * ldy + j22 * ldz
                lid_r = lid.get("rotation")
                if lid_r is None:
                    lz0, lz1, lz2 = 0.0, 0.0, 1.0
                else:
                    lz0, lz1, lz2 = lid_r[0][2], lid_r[1][2], lid_r[2][2]
                alignment = lz0 * j02 + lz1 * j12 + lz2 * j22
                if alignment < 0.9998:
                    lid_open = True
                else:
                    n0 = j00 * lz0 + j10 * lz1 + j20 * lz2
                    n1 = j01 * lz0 + j11 * lz1 + j21 * lz2
                    n2 = j02 * lz0 + j12 * lz1 + j22 * lz2
                    nz = n2 if n2 > 1e-9 else 1e-9
                    center_gap = cap2 - 0.240 + (n0 * cap0 + n1 * cap1) / nz
                    rim_gap = abs(center_gap) + 0.061 * sqrt(n0 * n0 + n1 * n1) / nz
                    lid_open = rim_gap > 0.0015
        return lid_open

    def update(self, state, dt):
        self.flags = self.geometric_conditions(state)
        self.latest = self.model.step(dt, **self.flags)
        if self.spark_display is not None:
            # Integrate at physics frequency. Neither the camera clock nor the
            # evaluator controls births. Current state supplies real birth pose.
            self.spark_display.advance(state, dt, self.latest["reaction_rate_g_s"])
            return ()
        tick = int(state["sim_time_s"] * self.config.visual_hz)
        if tick == self.visual_tick:
            return ()
        self.visual_tick = tick
        glow = self.latest["glow_fraction"]
        burned = self.latest["conversion_fraction"]
        cold = np.array([0.42, 0.45, 0.48]) * (1 - 0.8 * burned)
        hot = np.array([0.65 + 0.25 * glow, 0.015 + 0.06 * glow, 0.004])
        color = tuple(cold * (1 - glow) + hot * glow)
        commands = [
            VisualCommand(
                "fixture",
                "coil_visual",
                color=color,
                emissive_color=(1.5 * glow, 0.03 * glow**2, 0.002 * glow**2),
            )
        ]
        spec = next(e for e in self.definitions if e.entity_id == "fixture")
        intensity = self.latest["spark_intensity"]
        for i, name in enumerate(spec.parameters.get("spark_parts", ())):
            phase = (state["sim_time_s"] * 3.1 + i / 12) % 1
            angle = i * 2 * pi / 12
            commands.append(
                VisualCommand(
                    "fixture",
                    name,
                    opacity=float(intensity > 0.08 and phase < 0.65),
                    translation=(
                        0.122 + 0.03 * phase * cos(angle),
                        0.03 * phase * sin(angle),
                        0.014 + 0.025 * phase,
                    ),
                    emissive_color=(30 * intensity, 12 * intensity, 2 * intensity),
                )
            )
        return tuple(commands)

    def visual_commands_at_capture(self, state):
        """Read-only projection at the actual post-step camera pose/time."""
        if self.spark_display is None:
            return ()  # retain historical v2 rendering semantics for old configs
        glow = self.latest["glow_fraction"]
        burned = self.latest["conversion_fraction"]
        cold = np.array([0.42, 0.45, 0.48]) * (1 - 0.8 * burned)
        hot = np.array([0.65 + 0.25 * glow, 0.015 + 0.06 * glow, 0.004])
        coil = VisualCommand(
            "fixture",
            "coil_visual",
            color=tuple(cold * (1 - glow) + hot * glow),
            emissive_color=(1.5 * glow, 0.03 * glow**2, 0.002 * glow**2),
        )
        return self._capture_sparks(coil, self.spark_display.project(state))

    def _capture_sparks(self, coil, visible):
        commands = [coil]
        for name in self.spark_display.names:
            commands.append(
                VisualCommand(
                    "fixture",
                    name,
                    **visible.get(name, {"opacity": 0.0, "emissive_color": (0.0, 0.0, 0.0)}),
                )
            )
        emitted = getattr(self, "_emitted_capture_visuals", None)
        if emitted is None:
            emitted = self._emitted_capture_visuals = {}
        changed = []
        for command in commands:
            key = (command.entity_id, command.part_id)
            if emitted.get(key) != command:
                emitted[key] = command
                changed.append(command)
        return tuple(changed)

    def state_fields(self):
        fields = {"process": {**self.latest, **self.flags}}
        if self.spark_display is not None:
            fields["optical_events"] = {
                "birth_count": self.spark_display.born_count,
                "active_count_before_capture_projection": len(self.spark_display.events),
                "max_live": self.spark_display.max_live,
                "deaths": dict(self.spark_display.death_counts),
                "density_multiplier": self.spark_display.multiplier,
                "frequency_cap_hz": self.spark_display.cap,
                "scope": "noncolliding optical proxy; not physical fragment count",
            }
        return fields

    def _reaction_metrics(self):
        return {
            k: self.latest[k]
            for k in (
                "jar_conversion_fraction",
                "sustained_reaction_s",
                "sample_temperature_k",
                "oxygen_fraction",
            )
        }

    def _reaction_outcome(self, state):
        if self.latest["success"]:
            return TaskStatus.SUCCESS, "sustained_iron_oxidation"
        if state["entities"]["fixture"]["position"][2] < 0.65:
            return TaskStatus.FAILURE, "sample_dropped"
        if state["sim_time_s"] >= self.config.timeout_s:
            return TaskStatus.FAILURE, "reaction_target_not_reached"
        return TaskStatus.RUNNING, ""

    def evaluate(self, state):
        status, reason = self._reaction_outcome(state)
        return TaskResult(status, reason, self._reaction_metrics())


# Compatibility names retained for the original task module.
_config = validate_iron_oxygen_config
