import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from itertools import product
from math import atan2, ceil, cos, exp, expm1, isfinite, pi, sin, sqrt
from random import Random
from types import MappingProxyType

import numpy as np
from omegaconf import OmegaConf

from rbench.env.scene.scene_types import VisualCommand, configured_entities
from rbench.motion.types import Pose
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.background_clutter import lab_background_clutter
from rbench.task.shared.sampling import episode_random, place_group, sample_tabletop_layout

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

# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).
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


def _config(config):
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
        if not isfinite(number) or number < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
        values[key] = number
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
        self.config = _config(config)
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


# Task-specific noncolliding hot-particle display, not a combustion solver.
#
# World-born trajectories use actual coil surface triangles. Real apparatus clips
# optical footprints; there is no success, in-jar, or infinite-mouth-plane gate.
# The capture projection is read-only. Physics updates own events and deaths.
#


PADDING = 5e-6


def rotation(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def box_hit(a, b, half):
    lo, hi = 0.0, 1.0
    for p, d, h in zip(a, b - a, half):
        if abs(d) < 1e-14:
            if abs(p) > h:
                return False
        else:
            u, v = sorted(((-h - p) / d, (h - p) / d))
            lo, hi = max(lo, u), min(hi, v)
            if lo > hi:
                return False
    return True


def cylinder_hit(a, b, radius, half_height):
    d = b - a
    lo, hi = 0.0, 1.0
    if abs(d[2]) < 1e-14:
        if abs(a[2]) > half_height:
            return False
    else:
        u, v = sorted(((-half_height - a[2]) / d[2], (half_height - a[2]) / d[2]))
        lo, hi = max(lo, u), min(hi, v)
    aa, bb = float(d[:2] @ d[:2]), float(2 * a[:2] @ d[:2])
    cc = float(a[:2] @ a[:2] - radius * radius)
    if aa < 1e-20:
        if cc > 0:
            return False
    else:
        disc = bb * bb - 4 * aa * cc
        if disc < 0:
            return False
        u, v = sorted(((-bb - math.sqrt(disc)) / (2 * aa), (-bb + math.sqrt(disc)) / (2 * aa)))
        lo, hi = max(lo, u), min(hi, v)
    return lo <= hi


@dataclass
class Obstacle:
    name: str
    center: np.ndarray
    rotation: np.ndarray
    half: np.ndarray
    shape: str = "box"


def swept_hit(a, b, radius, previous, current):
    """Conservative whole-segment clipping including moving boundary sweep."""
    turn = math.acos(
        float(np.clip((np.trace(previous.rotation.T @ current.rotation) - 1) / 2, -1, 1))
    )
    margin = (
        radius
        + PADDING
        + float(np.linalg.norm(current.center - previous.center))
        + float(np.linalg.norm(current.half)) * turn
    )
    if np.any(
        np.minimum(a, b) > current.center + np.abs(current.rotation) @ current.half + margin
    ) or np.any(
        np.maximum(a, b) < current.center - np.abs(current.rotation) @ current.half - margin
    ):
        return False
    pa = current.rotation.T @ (a - current.center)
    pb = current.rotation.T @ (b - current.center)
    if current.shape == "cylinder":
        return cylinder_hit(pa, pb, max(current.half[:2]) + margin, current.half[2] + margin)
    if current.shape == "sphere":
        # A box around the real sphere is an explicit conservative optical clip.
        return box_hit(pa, pb, current.half + margin)
    return box_hit(pa, pb, current.half + margin)


def prepare_sweep(old, new):
    """Batch broad-phase bounds once per real state interval, shared by events."""
    items = list(new.values())
    if not items:
        return items, np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    previous = [old.get(ob.name, ob) for ob in items]
    centers = np.asarray([ob.center for ob in items])
    old_centers = np.asarray([ob.center for ob in previous])
    rotations = np.asarray([ob.rotation for ob in items])
    old_rotations = np.asarray([ob.rotation for ob in previous])
    halves = np.asarray([ob.half for ob in items])
    traces = np.einsum("nij,nij->n", old_rotations, rotations)
    angles = np.arccos(np.clip((traces - 1) / 2, -1, 1))
    padding = (
        PADDING
        + np.linalg.norm(centers - old_centers, axis=1)
        + np.linalg.norm(halves, axis=1) * angles
    )
    extents = np.einsum("nij,nj->ni", np.abs(rotations), halves) + padding[:, None]
    return items, centers - extents, centers + extents, padding


@dataclass
class Event:
    slot: int
    birth: float
    origin: np.ndarray
    velocity: np.ndarray
    lifetime: float
    amplitude: float
    radius: float
    dead: bool = False
    reason: str = ""

    def position(self, t):
        age = max(0.0, t - self.birth)
        return self.origin + self.velocity * age + np.array([0.0, 0.0, -4.905 * age * age])


class IronSparkDisplay:
    """Finite pool with per-physics integration and pure capture-time projection."""

    def __init__(self, definitions, seed=0, density="base", min_visible_rate=0.005, *, rng=None):
        if density not in ("base", "dense"):
            raise ValueError("spark_density must be base or dense")
        if (
            isinstance(min_visible_rate, bool)
            or not math.isfinite(min_visible_rate)
            or min_visible_rate <= 0
        ):
            raise ValueError("min_visible_rate must be finite and positive")
        self.min_visible_rate = float(min_visible_rate)
        self.multiplier, self.cap = (1200.0, 36.0) if density == "base" else (2400.0, 72.0)
        self.definitions = tuple(definitions)
        fixture = next(e for e in definitions if e.entity_id == "fixture")
        params = fixture.parameters
        self.names = list(params.get("spark_parts", []))
        self.triangles = np.asarray(params.get("spark_surface_triangles_m", []), dtype=float)
        if self.names and self.triangles.size == 0:
            raise ValueError("Stateful spark display requires fixture optical revision 3")
        if self.triangles.size:
            area = np.linalg.norm(
                np.cross(
                    self.triangles[:, 1] - self.triangles[:, 0],
                    self.triangles[:, 2] - self.triangles[:, 0],
                ),
                axis=1,
            )
            self.probability = area / area.sum()
        parts = {p["name"]: p for p in params.get("parts", [])}
        self.radii = [
            float(np.linalg.norm(parts[n]["half_size"]))
            if parts[n].get("shape") == "cylinder"
            else float(max(parts[n]["half_size"]))
            for n in self.names
        ]
        self.rng = episode_random(seed) if rng is None else rng
        self.threshold = float(self.rng.uniform(0.7, 1.3))
        self.budget = 0.0
        self.events = []
        self.last_time = None
        self.last_obstacles = {}
        self.cursor = 0
        self.born_count = 0
        self.death_counts = {}
        self.max_live = 0
        self.templates = []
        for e in definitions:
            p = e.parameters
            groups = [("parts", False), ("moving_parts", False), ("fixed_parts", True)]
            for group, fixed in groups:
                for part in p.get(group, []):
                    name = part["name"]
                    if not part.get("collision", True):
                        continue
                    # Optical emission begins on the source surface. The coil's
                    # own footprint overlap is not a physical fragment contact.
                    if e.entity_id == "fixture" and name not in ("handle", "rod"):
                        continue
                    self.templates.append(
                        (
                            e.entity_id,
                            fixed,
                            name,
                            np.asarray(part["position"], float),
                            rotation(part.get("orientation_wxyz", [1, 0, 0, 0])),
                            np.asarray(part["half_size"], float),
                            part.get("shape", "box"),
                        )
                    )

    def obstacles(self, state):
        out = {}
        for entity, fixed, name, local, orient, half, shape in self.templates:
            body = state["entities"][entity]
            r = np.asarray(body.get("rotation", np.eye(3)))
            p = np.asarray(body["position"], float)
            if fixed:
                p = p - float(body.get("displacement_m", 0)) * np.asarray(
                    body.get("axis", [0, 0, 0])
                )
            key = entity + ":" + name
            out[key] = Obstacle(key, p + r @ local, r @ orient, half, shape)
        # Actual workcell slab bounds. This task-specific plane is not a jar lid.
        out["table"] = Obstacle(
            "table", np.array([0.0, 0.0, 0.78]), np.eye(3), np.array([0.4, 1.75, 0.02])
        )
        return out

    def hit_reason(self, event, t0, t1, old, new, sweep=None):
        begin, end = max(event.birth, t0), min(t1, event.birth + event.lifetime)
        if end < begin:
            return None
        items, lower, upper, padding = prepare_sweep(old, new) if sweep is None else sweep
        # <=2ms gravity chords: maximum parabola/chord deviation <5 micrometres.
        times = np.linspace(begin, end, max(1, math.ceil((end - begin) / 0.002)) + 1)
        for a_time, b_time in zip(times[:-1], times[1:]):
            a, b = event.position(a_time), event.position(b_time)
            candidates = np.flatnonzero(
                np.all(np.minimum(a, b) <= upper + event.radius, axis=1)
                & np.all(np.maximum(a, b) >= lower - event.radius, axis=1)
            )
            for index in candidates:
                ob = items[index]
                margin = event.radius + padding[index]
                pa, pb = ob.rotation.T @ (a - ob.center), ob.rotation.T @ (b - ob.center)
                hit = (
                    cylinder_hit(pa, pb, max(ob.half[:2]) + margin, ob.half[2] + margin)
                    if ob.shape == "cylinder"
                    else box_hit(pa, pb, ob.half + margin)
                )
                if hit:
                    return ob.name
        return None

    def advance(self, state, dt, rate):
        if not isfinite(dt) or dt <= 0:
            raise ValueError("Display requires a finite positive physics dt")
        # The caller supplies a real pose at each physics step. Swept optical
        # collision checks subdivide the interval into at most 2 ms chords.
        t = float(state["sim_time_s"])
        if self.last_time is not None and t < self.last_time:
            raise ValueError("Spark clock moved backwards")
        active = [e for e in self.events if not e.dead]
        # Weak oxidation is not a visible shower of hot fragments. Fade optical
        # emission in between one and two times the configured visible reaction
        # rate; retain the original emission law above that interval. This does
        # not alter chemistry, thermal glow, or use location/success as a gate.
        strength = min(1.0, max(0.0, float(rate) / self.min_visible_rate - 1.0))
        visibility = strength * strength * (3.0 - 2.0 * strength)
        if visibility == 0:
            self.budget = 0.0  # invisible oxidation cannot save up a later burst
        increment = min(self.cap, self.multiplier * max(0.0, float(rate))) * visibility * dt
        needs_birth = bool(self.names) and self.budget + increment >= self.threshold
        obs = self.obstacles(state) if active or needs_birth else {}
        sweep = prepare_sweep(self.last_obstacles, obs) if active else None
        for e in active:
            reason = self.hit_reason(
                e,
                self.last_time if self.last_time is not None else t,
                t,
                self.last_obstacles,
                obs,
                sweep,
            )
            if reason or t >= e.birth + e.lifetime:
                e.dead = True
                e.reason = reason or "lifetime"
                self.death_counts[e.reason] = self.death_counts.get(e.reason, 0) + 1
        self.events = [e for e in self.events if not e.dead]
        self.last_time, self.last_obstacles = t, obs
        if not self.names:
            return
        self.budget += increment
        while self.budget >= self.threshold:
            self.budget -= self.threshold
            self.threshold = float(self.rng.uniform(0.7, 1.3))
            used = {e.slot for e in self.events}
            free = [
                (self.cursor + i) % len(self.names)
                for i in range(len(self.names))
                if (self.cursor + i) % len(self.names) not in used
            ]
            if not free:
                raise RuntimeError(
                    "Spark optical pool capacity exceeded; refusing live-slot overwrite"
                )
            slot = free[0]
            self.cursor = (slot + 1) % len(self.names)
            tri = self.triangles[
                self.rng.choices(range(len(self.triangles)), weights=self.probability, k=1)[0]
            ]
            u, v = self.rng.random(), self.rng.random()
            u = math.sqrt(u)
            local = (1 - u) * tri[0] + u * (1 - v) * tri[1] + u * v * tri[2]
            pose = state["entities"]["fixture"]
            origin = (
                np.asarray(pose["position"]) + np.asarray(pose.get("rotation", np.eye(3))) @ local
            )
            angle = self.rng.uniform(0, 2 * math.pi)
            speed, vz, life = (
                self.rng.uniform(0.06, 0.16),
                self.rng.uniform(-0.12, 0.04),
                self.rng.uniform(0.14, 0.18),
            )
            amplitude = 6 * min(max(0.0, float(rate)) / 0.02, 1.5) ** 0.25
            self.events.append(
                Event(
                    slot,
                    t,
                    origin,
                    np.array([speed * math.cos(angle), speed * math.sin(angle), vz]),
                    life,
                    amplitude,
                    self.radii[slot],
                )
            )
            self.born_count += 1
        self.max_live = max(self.max_live, len(self.events))

    def project(self, state):
        """Idempotent; does not change events, random state, chemistry or deaths."""
        t = float(state["sim_time_s"])
        pose = state["entities"]["fixture"]
        r = np.asarray(pose.get("rotation", np.eye(3)))
        p = np.asarray(pose["position"])
        obs = self.obstacles(state) if self.events else {}
        sweep = prepare_sweep(self.last_obstacles, obs) if self.events else None
        output = {}
        for e in self.events:
            age = t - e.birth
            if e.dead or age < 0 or age >= e.lifetime:
                continue
            if self.hit_reason(
                e,
                self.last_time if self.last_time is not None else t,
                t,
                self.last_obstacles,
                obs,
                sweep,
            ):
                continue
            amp = 4 * e.amplitude * math.exp(-age / 0.11) * min(1.0, (e.lifetime - age) / 0.02)
            output[self.names[e.slot]] = {
                "translation": tuple(r.T @ (e.position(t) - p)),
                "opacity": 0.85,
                "color": (1.0, 0.70, 0.35),
                "emissive_color": (amp, 0.70 * amp, 0.35 * amp),
            }
        return output


# Iron oxidation driven by measured coil, cover and support poses.
#
# The bundled expert is privileged and is not a claim of RGB search performance.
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
        seated = lid.get("support_contact_n", {}).get("jar", 0) > 0.02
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
        # Weak effective conduction via resting handle/rod, not direct coil-chip contact.
        on_gauze = bool(fixture.get("support_contact_n", {}).get("stand", 0) > 0.02)
        return dict(in_flame=in_flame, in_jar=in_jar, lid_open=lid_open, on_gauze=on_gauze)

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
        commands = [
            VisualCommand(
                "fixture",
                "coil_visual",
                color=tuple(cold * (1 - glow) + hot * glow),
                emissive_color=(1.5 * glow, 0.03 * glow**2, 0.002 * glow**2),
            )
        ]
        visible = self.spark_display.project(state)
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

    def evaluate(self, state):
        metrics = {
            k: self.latest[k]
            for k in (
                "jar_conversion_fraction",
                "sustained_reaction_s",
                "sample_temperature_k",
                "oxygen_fraction",
            )
        }
        if self.latest["success"]:
            return TaskResult(TaskStatus.SUCCESS, "sustained_iron_oxidation", metrics)
        if state["entities"]["fixture"]["position"][2] < 0.65:
            return TaskResult(TaskStatus.FAILURE, "sample_dropped", metrics)
        if state["sim_time_s"] >= self.config.timeout_s:
            return TaskResult(TaskStatus.FAILURE, "reaction_target_not_reached", metrics)
        return TaskResult(TaskStatus.RUNNING, metrics=metrics)

    def expert_step(self, step, state):
        if step.get("skill") != "handle" or step.get("target_id") not in self.config.drawer_ids:
            return super().expert_step(step, state)
        axis = state["entities"][step["target_id"]]["axis"]
        # The handle recipe is calibrated for a +Y opening axis.
        half_turn = (atan2(axis[1], axis[0]) - pi / 2) / 2
        rotation = Pose((0, 0, 0), (cos(half_turn), 0, 0, sin(half_turn)))
        settings = dict(step.get("settings") or {})
        if (offset := settings.get("grasp_offset_xy_m")) is not None:
            settings["grasp_offset_xy_m"] = rotation.apply((*offset, 0))[:2]
        if (orientation := settings.get("grasp_orientation_wxyz")) is not None:
            settings["grasp_orientation_wxyz"] = rotation.compose(
                Pose((0, 0, 0), tuple(orientation))
            ).orientation_wxyz
        return {**step, "settings": settings}

    def expert_observe(self, state, context):
        # Privileged visibility proxy for mechanical calibration, NOT RGB recognition.
        memory = context.setdefault("iron_drawers", {})
        sample = state["entities"]["fixture"]
        definitions = {e.entity_id: e for e in self.definitions}
        for name in self.config.drawer_ids:
            drawer = state["entities"][name]
            if drawer["displacement_m"] > 0.22:
                delta = (
                    np.asarray(sample["position"]) - np.asarray(drawer["position"])
                ) @ np.asarray(drawer["rotation"])
                params = definitions[name].parameters
                half = params["half_size"]
                floor = float(params["support_height_m"])
                memory[name] = bool(
                    abs(delta[0]) < float(half[0])
                    and abs(delta[1]) < float(half[1])
                    and -0.003 <= delta[2] - floor <= 0.02
                )

    def expert_targets(self, selector, state, completed, context):
        if selector == "extract_iron":
            from copy import deepcopy

            key = "extract_iron"
            if key in completed:
                return [], True
            fixture = state["entities"]["fixture"]
            if not fixture.get("grasped", False):
                return [], False
            cached = context.get("iron_extraction_record")
            if cached is not None:
                return [deepcopy(cached)], False
            definitions = {e.entity_id: e for e in self.definitions}
            memory = context.get("iron_drawers", {})
            candidates = []
            for name in self.config.drawer_ids:
                drawer = state["entities"][name]
                delta = (
                    np.asarray(fixture["position"]) - np.asarray(drawer["position"])
                ) @ np.asarray(drawer["rotation"])
                params = definitions[name].parameters
                floor = float(params["support_height_m"])
                half = params["half_size"]
                if (
                    memory.get(name) is True
                    and drawer["displacement_m"] > 0.22
                    and abs(delta[0]) < float(half[0])
                    and abs(delta[1]) < float(half[1])
                    and -0.003 <= delta[2] - floor <= 0.02
                ):
                    candidates.append(name)
            # Memory alone cannot select a layer; require unique live containment
            # near its floor, including Z, after the successful search and grasp.
            if len(candidates) != 1:
                return [], False
            name = candidates[0]
            drawer = state["entities"][name]
            params = definitions[name].parameters
            front = next(p for p in params["moving_parts"] if p["name"] == "front")
            front_points = [
                np.asarray(front["position"]) + np.asarray(sign) * front["half_size"]
                for sign in product((-1, 1), repeat=3)
            ]
            front_top = float(world_points(front_points, drawer)[:, 2].max())
            fp = definitions["fixture"].parameters
            corners = np.asarray(
                list(product(*zip(fp["bounding_box_min_m"], fp["bounding_box_max_m"])))
            )
            rotated = corners @ np.asarray(fixture["rotation"]).T
            start = np.asarray(fixture["position"], dtype=float)
            lift = start.copy()
            lift[2] = max(start[2], front_top + 0.014 - float(rotated[:, 2].min()))
            axis = np.asarray(drawer["rotation"]) @ np.asarray(params["axis"])
            axis = axis / np.linalg.norm(axis)
            outward = lift + 0.12 * axis
            high = outward.copy()
            high[2] = max(1.3, outward[2] + 0.10)
            record = {
                "key": key,
                "support_id": name,
                "lift_position": lift.tolist(),
                "out_position": outward.tolist(),
                "high_position": high.tolist(),
                "orientation_wxyz": list(fixture["orientation_wxyz"]),
            }
            # Bind absolute snapshots once. Live target_id + offset would move the
            # destination again as the fixture moves and never finish reliably.
            context["iron_extraction_record"] = deepcopy(record)
            return [record], False
        if selector == "find_iron" or selector.startswith("find_iron_"):
            memory = context.get("iron_drawers", {})
            if any(memory.values()):
                return [], True
            candidates = (
                list(self.config.drawer_ids)
                if selector == "find_iron"
                else [selector.removeprefix("find_iron_")]
            )
            if any(n not in self.config.drawer_ids for n in candidates):
                raise ValueError("unknown drawer search selector")
            records = []
            for name in candidates:
                if name in memory:
                    continue
                # Snapshot the real handle, not a hard-coded lower-layer pose.
                # Align outside the handle before a contact-free straight entry.
                drawer = state["entities"][name]
                axis = np.asarray(drawer["axis"], dtype=float)
                axis = axis / np.linalg.norm(axis)
                angle = atan2(axis[1], axis[0])
                c, s, h = cos(angle / 2), sin(angle / 2), sqrt(0.5)
                orientation = [s * h, c * h, s * h, -c * h]
                finger = np.asarray(drawer["handle_position"], dtype=float) + 0.045 * axis
                finger[2] += 0.001
                hand = finger + (0.100 + 0.0584) * axis
                records.append(
                    dict(
                        key=name,
                        drawer_id=name,
                        prealign_hand_goal={
                            "position_m": hand.tolist(),
                            "orientation_wxyz": orientation,
                        },
                        insert_finger_position=finger.tolist(),
                    )
                )
            return records, not records
        return super().expert_targets(selector, state, completed, context)

    def expert_condition(self, name, state, context, condition):
        if name == "iron_supported":
            obj = state["entities"][condition["object_id"]]
            force = obj.get("contact_force_n") or {}
            return bool(
                obj.get("support_contact_n", {}).get(condition["target_id"], 0) > 0.05
                and not obj.get("grasped", False)
                and max(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) < 0.1
                and np.linalg.norm(obj["velocity"]) < 0.02
            )
        if name == "iron_inspected":
            return condition["drawer_id"] in context.get("iron_drawers", {})
        if name == "iron_hot":
            return self.latest["sample_temperature_k"] >= condition.get("temperature_k", 900)
        if name == "iron_success":
            return self.latest["success"]
        return super().expert_condition(name, state, context, condition)
