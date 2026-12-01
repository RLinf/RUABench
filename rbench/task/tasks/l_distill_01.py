from math import exp, hypot, isclose, isfinite, sqrt

import numpy as np

from rbench.env.scene.scene_types import RaySpec, VisualCommand
from rbench.task.shared.liquids import (
    cylindrical_retained_capacity_ml as cylindrical_retained_capacity_ml,
)
from rbench.task.shared.liquids import ray_enters_cup as ray_enters_cup
from rbench.task.shared.liquids import ray_enters_cylinder as ray_enters_cylinder
from rbench.task.shared.liquids import retained_capacity_ml as retained_capacity_ml
from rbench.task.shared.process import ProcessTask as ProcessTask

__all__ = [
    "BOILING_K",
    "DistillationThermometer",
    "ENTHALPY_J_MOL",
    "GAS_CONSTANT",
    "LaboratoryModel",
    "LaboratoryTask",
    "MOLAR_VOLUME_ML",
    "Task",
    "bubble_equilibrium",
    "thermometer_colour",
]

# Reduced ideal-mixture batch fractionation and a physical head thermometer.
#
# Four ideal equilibrium enrichments approximate a short fractionating column.
# This is not a calibrated column: reflux, hold-up and energy balance are omitted.
# Vapour pressure uses constant-enthalpy Clausius--Clapeyron, anchored at normal
# boiling points, with NIST WebBook data for hexane / heptane / octane.
# The thermometer measures the last equilibrium temperature, never purity.
#


# NIST Chemistry WebBook, CAS 110-54-3, 142-82-5 and 111-65-9 (phase changes).
BOILING_K = np.array([341.9, 371.6, 398.8])
ENTHALPY_J_MOL = np.array([28850.0, 31770.0, 34410.0])
# Room-temperature liquid densities: NIST STAR materials 178/177; Sigma 412236.
MOLAR_VOLUME_ML = np.array([86.1754 / 0.6603, 100.2019 / 0.68376, 114.2285 / 0.703])
GAS_CONSTANT = 8.314462618


def thermometer_colour(reading_c):
    """False-colour instrument scale, driven only by its displayed measurement.

    This is not liquid colour, fraction identity or a product-quality indicator.
    """
    anchors = ((65.0, (0.08, 0.28, 0.95)), (98.0, (0.08, 0.85, 0.65)), (125.0, (1.0, 0.28, 0.04)))
    value = max(65.0, min(125.0, float(reading_c)))
    left, right = (anchors[0], anchors[1]) if value <= 98 else (anchors[1], anchors[2])
    fraction = (value - left[0]) / (right[0] - left[0])
    return tuple(a + fraction * (b - a) for a, b in zip(left[1], right[1], strict=True))


_INV_BOILING_K = (1.0 / 341.9, 1.0 / 371.6, 1.0 / 398.8)
_ENTHALPY_OVER_R = (28850.0 / GAS_CONSTANT, 31770.0 / GAS_CONSTANT, 34410.0 / GAS_CONSTANT)


def bubble_equilibrium(mole_fractions):
    """Return the 1-atm bubble point and equilibrium vapour mole fractions."""
    x0 = float(mole_fractions[0])
    x1 = float(mole_fractions[1])
    x2 = float(mole_fractions[2])
    ib0, ib1, ib2 = _INV_BOILING_K
    er0, er1, er2 = _ENTHALPY_OVER_R
    low, high = 341.9, 398.8
    p0 = p1 = p2 = 1.0
    temperature = low
    for _ in range(28):
        temperature = 0.5 * (low + high)
        inv_t = 1.0 / temperature
        p0 = exp(er0 * (ib0 - inv_t))
        p1 = exp(er1 * (ib1 - inv_t))
        p2 = exp(er2 * (ib2 - inv_t))
        if x0 * p0 + x1 * p1 + x2 * p2 > 1.0:
            high = temperature
        else:
            low = temperature
    v0, v1, v2 = x0 * p0, x1 * p1, x2 * p2
    total = v0 + v1 + v2
    return temperature, np.array((v0 / total, v1 / total, v2 / total))


class DistillationThermometer:
    """Quasi-steady equilibrium sampled at 10 Hz; 1 s sensor response."""

    def __init__(self, boiler_ml):
        self.until_equilibrium = 0.0
        self.fraction = np.zeros(3)
        self.update_equilibrium(boiler_ml)
        self.sensor_c = self.head_c

    def update_equilibrium(self, boiler_ml):
        moles = boiler_ml / MOLAR_VOLUME_ML
        composition = moles / moles.sum()
        for _ in range(4):
            temperature, composition = bubble_equilibrium(composition)
        volume = composition * MOLAR_VOLUME_ML
        self.fraction = volume / volume.sum()
        self.head_c = float(temperature - 273.15)

    def advance(self, dt, boiler_ml):
        self.until_equilibrium -= dt
        if self.until_equilibrium <= 1e-9 and boiler_ml.sum() > 1e-7:
            self.update_equilibrium(boiler_ml)
            self.until_equilibrium = 0.1
        self.sensor_c += (self.head_c - self.sensor_c) * (1 - exp(-dt))
        return self.fraction

    @property
    def reading_c(self):
        return round(self.sensor_c, 1)


# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).


class LaboratoryModel:
    def __init__(self, kind, rate=1.0, distillation_model="legacy"):
        if kind != "distill" or not isfinite(rate) or rate <= 0:
            raise ValueError("invalid laboratory kind/rate")
        self.kind, self.rate, self.time = kind, rate, 0.0
        self.failure = ""
        self.dissolved = self.uniformity = self.stir_distance = self.dose = 0.0
        self.shutter_opened = False
        self.boiler = np.array([6.0, 35.0, 35.0])
        if distillation_model not in {"legacy", "ideal_column_v1"}:
            raise ValueError("invalid distillation model")
        self.thermometer = (
            DistillationThermometer(self.boiler)
            if distillation_model == "ideal_column_v1"
            else None
        )
        self.collected = np.zeros(3)
        self.fraction = np.zeros(3)
        self.volumes = dict(source=76.0, work=0.0, heads=0.0, waste=0.0)
        self.balance_error = self.flow = 0.0
        self.last_sample = {}

    def move(self, src, dst, amount):
        amount = min(max(0.0, amount), self.volumes[src])
        self.volumes[src] -= amount
        self.volumes[dst] += amount
        return amount

    def advance(self, dt, sample):
        if not isfinite(dt) or dt <= 0 or not isclose(sample["time"], self.time, abs_tol=1e-6):
            raise ValueError("laboratory samples require positive dt and monotonic time")
        self.time += dt
        self.last_sample = sample
        if self.failure:
            return
        self.flow = 0.0
        if self.boiler.sum() > 1e-7:
            if self.thermometer is not None:
                self.fraction = self.thermometer.advance(dt, self.boiler)
            else:
                weights = self.boiler * np.array([15.0, 3.0, 0.1])
                self.fraction = weights / weights.sum()
            amount = min(0.7 * self.rate * dt, self.boiler.sum())
            removed = np.minimum(self.boiler, self.fraction * amount)
            self.boiler -= removed
            receiver = sample["distill_receiver"]
            destination = {"work": "work", "waste": "heads"}.get(receiver, "waste")
            self.move("source", destination, float(removed.sum()))
            if receiver == "work":
                self.collected += removed
            self.flow = float(removed.sum()) / dt
        for vessel, reservoir in (("work", "work"), ("waste", "heads")):
            before = self.volumes[reservoir]
            capacity = sample["distill_capacities_ml"][vessel]
            lost = self.move(reservoir, "waste", max(0.0, before - capacity))
            if vessel == "work" and before > 0:
                self.collected *= 1 - lost / before
        self.balance_error = max(
            self.balance_error,
            abs(sum(self.volumes.values()) - 76),
        )
        if self.balance_error > 1e-7 or min(self.volumes.values()) < -1e-8:
            self.failure = "mass_balance_invalid"
        if sample["object_lost"]:
            self.failure = "object_lost"

    def ready(self, sample):
        if self.failure or not sample["delivered"]:
            return False
        return (
            self.collected[1] >= 10 and self.collected[1] / max(self.collected.sum(), 1e-9) > 0.80
        )

    def observe(self):
        result = dict(
            kind=self.kind,
            time_s=self.time,
            physics_revision=3,
            dissolved=self.dissolved,
            uniformity=self.uniformity,
            stir_distance_m=self.stir_distance,
            dose_s=self.dose,
            cure_fraction=1 - exp(-0.1 * self.dose),
            shutter_opened=self.shutter_opened,
            volumes_ml=dict(self.volumes),
            boiler_ml=self.boiler.tolist(),
            collected_ml=self.collected.tolist(),
            distill_fraction=self.fraction.tolist(),
            desired_distillate_ml=float(self.collected[1]),
            product_purity=float(self.collected[1] / max(self.collected.sum(), 1e-12)),
            mass_balance_error_ml=self.balance_error,
            flow_rate_ml_s=self.flow,
            geometry=dict(self.last_sample),
            failure=self.failure,
        )
        if self.thermometer is not None:
            result.update(
                physics_revision=4,
                distillation_model="ideal_column_v1",
                thermometer_c=self.thermometer.reading_c,
                head_temperature_c=self.thermometer.head_c,
            )
        return result


class LaboratoryTask(ProcessTask):
    def __init__(self, config):
        super().__init__(config)
        self._cache_lab_config()

    def _cache_lab_config(self):
        self._lab_work_id = str(self.config.work_ids[0])
        self._lab_dest_id = str(self.config.destination_ids[0])
        self._lab_heads_id = str(self.config.heads_id)
        self._lab_flow_origin = tuple(float(v) for v in self.config.flow_origin_m)
        self._lab_thermometer_id = self.config.get("thermometer_id")
        self._lab_entities_by_id = {e.entity_id: e.parameters for e in self.definitions}
        self._lab_vessels = {
            eid: params.get("liquid_vessel", {}) for eid, params in self._lab_entities_by_id.items()
        }
        self._lab_liquid_base_h = {}
        for eid in (self._lab_work_id, self._lab_heads_id):
            params = self._lab_entities_by_id.get(eid, {})
            vessel = self._lab_vessels.get(eid, {})
            liquid_part = next(
                (p for p in params.get("parts", ()) if p.get("name") == "liquid"), None
            )
            self._lab_liquid_base_h[eid] = (
                2.0 * float(liquid_part["half_size"][2]) if vessel and liquid_part else 0.002
            )
        apparatus_params = self._lab_entities_by_id.get("apparatus", {})
        self._lab_boiler_display = dict(apparatus_params.get("boiler_display", {}))
        self._lab_thermometer_params = (
            dict(self._lab_entities_by_id.get(self._lab_thermometer_id, {}))
            if self._lab_thermometer_id
            else {}
        )

    def _reset_process(self, seed):
        super()._reset_process(seed)
        self._emitted_visuals = {}

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self._cache_lab_config()

    def vessel_geometry(self, entity_id):
        cached = getattr(self, "_lab_vessels", None)
        if cached is not None and entity_id in cached:
            return cached[entity_id]
        if entity_id in getattr(self, "_declared_vessels", {}):
            return self._declared_vessels[entity_id]
        entity = next(e for e in self.config.entities if e["entity_id"] == entity_id)
        return entity["parameters"].get("liquid_vessel", {})

    config_fields = frozenset(
        (
            "beam_origin_m",
            "beam_direction",
            "button_ids",
            "destination_ids",
            "distillation_model",
            "entities",
            "flow_origin_m",
            "heads_id",
            "lid_id",
            "mixing_volume",
            "parking_id",
            "pickup_jitter_m",
            "process_kind",
            "process_rate",
            "reaction_center_m",
            "rod_tip_local_m",
            "shutter_id",
            "required_dwell_s",
            "source_ids",
            "timeout_s",
            "thermometer_id",
            "variant",
            "visual_hz",
            "work_ids",
        )
    )

    def create_model(self, seed=0):
        return LaboratoryModel(
            self.config.process_kind,
            self.config.process_rate,
            self.config.get("distillation_model", "legacy"),
        )

    def validate_config(self):
        super().validate_config()
        ids = {e["entity_id"] for e in self.config.entities}
        if self.config.variant != 1 or len(self.config.work_ids) != 1:
            raise ValueError("laboratory requires a single work object")
        if self.config.process_kind == "distill" and self.config.heads_id not in ids:
            raise ValueError("distill requires a movable heads receiver")
        if self.config.get("distillation_model", "legacy") == "ideal_column_v1":
            if self.config.get("thermometer_id") not in ids:
                raise ValueError("column distillation requires a visible thermometer")
        RaySpec("distill", self.config.flow_origin_m)

    def reset(self, context, rng):
        super().reset(context, rng)

    def build_scene(self, builder):
        super().build_scene(builder)
        if self.config.process_kind == "distill":
            builder.add_ray(RaySpec("distill", self.config.flow_origin_m))

    def sample(self, state, *, detect_presses=False):
        entities = state["entities"]
        work_id = getattr(self, "_lab_work_id", self.config.work_ids[0])
        dest_id = getattr(self, "_lab_dest_id", self.config.destination_ids[0])
        heads_id = getattr(self, "_lab_heads_id", self.config.heads_id)
        flow_origin = getattr(self, "_lab_flow_origin", self.config.flow_origin_m)
        work = entities[work_id]
        p = work["position"]
        destination = entities[dest_id]
        dp = destination["position"]
        wv = work["velocity"]
        delivered = (
            hypot(p[0] - dp[0], p[1] - dp[1]) < 0.027
            and abs(p[2] - 0.02 - destination["floor_z"]) < 0.025
            and not work["grasped"]
            and sqrt(wv[0] * wv[0] + wv[1] * wv[1] + wv[2] * wv[2]) < 0.05
        )
        heads = entities[heads_id]
        sample = dict(
            time=state["sim_time_s"],
            delivered=delivered,
            object_lost=(p[2] < 0.6 or heads["position"][2] < 0.6),
        )
        ray = state["rays"]["distill"]
        receiver = ""
        capacities = {}
        ray_entity = ray["entity_id"]
        ray_part = ray["part_id"]
        for name, label, obj in ((work_id, "work", work), (heads_id, "waste", heads)):
            vessel = self.vessel_geometry(name)
            cylindrical = vessel.get("shape") == "cylinder"
            capacities[label] = (
                cylindrical_retained_capacity_ml(
                    obj["rotation"],
                    radius=vessel["inner_radius_m"],
                    height=vessel["rim_m"] - vessel["floor_m"],
                )
                if cylindrical
                else retained_capacity_ml(obj["rotation"])
            )
            if ray_entity == name and ray_part == ("collision_floor" if cylindrical else "floor"):
                enters = (
                    ray_enters_cylinder(
                        flow_origin,
                        obj["position"],
                        obj["rotation"],
                        radius=vessel["inner_radius_m"],
                        rim=vessel["rim_m"],
                    )
                    if cylindrical
                    else ray_enters_cup(flow_origin, obj["position"], obj["rotation"])
                )
                if enters:
                    receiver = label
        sample.update(
            distill_receiver=receiver,
            distill_capacities_ml=capacities,
            outlet=list(flow_origin),
            outlet_end=ray["position"],
            ray=dict(ray),
        )
        return sample

    def _diff_visual_commands(self, commands):
        emitted = getattr(self, "_emitted_visuals", None)
        if emitted is None:
            emitted = self._emitted_visuals = {}
        changed = []
        for cmd in commands:
            key = (
                cmd.entity_id,
                cmd.part_id,
                cmd.scale is not None,
                cmd.translation is not None,
                cmd.orientation_wxyz is not None,
                cmd.color is not None,
                cmd.opacity is not None,
            )
            if emitted.get(key) != cmd:
                emitted[key] = cmd
                changed.append(cmd)
        return tuple(changed)

    def visual_commands_at_reset(self, state):
        if self.visual_tick >= 0:
            return ()
        self._visual_state = state
        return self._diff_visual_commands(self.visual_commands())

    def update(self, state, dt):
        self._visual_state = state
        commands = super().update(state, dt)
        if not commands:
            return ()
        return self._diff_visual_commands(commands)

    def visual_commands(self):
        m = self.model
        commands = []
        work_id = getattr(self, "_lab_work_id", self.config.work_ids[0])
        heads_id = getattr(self, "_lab_heads_id", self.config.heads_id)
        if m.thermometer is not None:
            thermometer_id = getattr(self, "_lab_thermometer_id", self.config.get("thermometer_id"))
            t_params = getattr(self, "_lab_thermometer_params", None)
            if not t_params:
                instrument = next(
                    e for e in self.config.entities if e["entity_id"] == thermometer_id
                )
                t_params = instrument["parameters"]
            colour_scale = t_params.get("temperature_colour_scale", False)
            reading = m.thermometer.reading_c
            digit_colour = (0.15, 0.95, 0.45)
            if colour_scale:
                digit_colour = tuple(round(c, 2) for c in thermometer_colour(reading))
                face = t_params["temperature_marker_face_m"]
                y = -0.102 + max(0.0, min(1.0, (reading - 65) / 60)) * 0.204
                for name, x in (
                    ("temperature_marker_outline", face + 0.004),
                    ("temperature_marker", face + 0.005),
                ):
                    commands.append(VisualCommand(thermometer_id, name, translation=(x, y, 0.094)))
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
            digits = f"{reading:05.1f}".replace(".", "")
            for digit, number in enumerate(digits):
                lit = segments[int(number)]
                for segment in "abcdefg":
                    commands.append(
                        VisualCommand(
                            thermometer_id,
                            f"digit{digit}_{segment}",
                            color=digit_colour if segment in lit else (0.035, 0.05, 0.04),
                        )
                    )
        base_heights = getattr(self, "_lab_liquid_base_h", {})
        for name, reservoir in ((work_id, "work"), (heads_id, "heads")):
            vessel = self.vessel_geometry(name)
            height = max(
                0.0001, m.volumes[reservoir] * 1e-6 / vessel.get("section_area_m2", 0.048**2)
            )
            base_height = base_heights.get(name)
            if base_height is None:
                liquid_part = next(
                    (
                        p
                        for e in self.config.entities
                        if e["entity_id"] == name
                        for p in e["parameters"].get("parts", ())
                        if p["name"] == "liquid"
                    ),
                    None,
                )
                base_height = 2 * liquid_part["half_size"][2] if vessel and liquid_part else 0.002
            commands.append(
                VisualCommand(
                    name,
                    "liquid",
                    scale=(1, 1, height / base_height),
                    translation=(0, 0, vessel.get("floor_m", -0.014) + height / 2),
                    opacity=0.65
                    if m.volumes[reservoir] > 0.01
                    and self._visual_state["entities"][name]["rotation"][2][2] >= 0.99
                    else 0,
                )
            )
        if m.last_sample:
            display = getattr(self, "_lab_boiler_display", None)
            if display is None:
                apparatus = next(e for e in self.config.entities if e["entity_id"] == "apparatus")
                display = apparatus["parameters"].get("boiler_display", {})
            floor = display.get("floor_m", (0.27, 0.24, 0.804))
            boiler_height = max(
                0.0001, m.volumes["source"] * 1e-6 / display.get("area_m2", 0.04**2)
            )
            commands.append(
                VisualCommand(
                    "apparatus",
                    "liquid",
                    scale=(1, 1, boiler_height / display.get("liquid_full_height_m", 0.05)),
                    translation=(*floor[:2], floor[2] + boiler_height / 2),
                    opacity=0.65 if m.volumes["source"] > 0.01 else 0,
                )
            )
            start = getattr(self, "_lab_flow_origin", self.config.flow_origin_m)
            end = m.last_sample["outlet_end"]
            length = max(0.002, start[2] - end[2])
            commands.append(
                VisualCommand(
                    "flow_display",
                    "stream",
                    scale=(1, 1, length / 0.02),
                    translation=(
                        0.5 * (start[0] + end[0]),
                        0.5 * (start[1] + end[1]),
                        0.5 * (start[2] + end[2]),
                    ),
                    opacity=0.4 if m.flow > 1e-8 else 0,
                )
            )
        if m.thermometer is not None:
            # All three hydrocarbons are colourless. Fraction decisions use the
            # head thermometer; colour must not disclose the hidden composition.
            commands.extend(
                VisualCommand(entity, "liquid", color=(0.88, 0.92, 0.95))
                for entity in (work_id, heads_id, "apparatus")
            )
            commands.append(VisualCommand("flow_display", "stream", color=(0.88, 0.92, 0.95)))
        return tuple(commands)

    def video_labels(self, state):
        s = state["process"]
        details = f"desired={s['desired_distillate_ml']:.2f}mL purity={s['product_purity']:.1%} heads={s['volumes_ml']['heads']:.2f}mL"
        return (
            f"{self.task_id} t={state['sim_time_s']:.2f}s | {details}",
            "Measured geometry drives reduced process models; not CFD or chemical calibration",
        )


class Task(LaboratoryTask):
    _language_enabled = False  # Receiver-exchange behaviour keeps its own instruction.
    task_id = "L-DISTILL-01"
    instruction = "Replace the heads receiver with the product receiver during the useful fraction, then remove the product before tails contaminate it."

    def __new__(cls, config):
        if config.get("distillation_shutdown", False):
            from rbench.task.tasks.distillation_shutdown import DistillationShutdownTask

            return DistillationShutdownTask(config)
        return super().__new__(cls)

    def __init__(self, config):
        super().__init__(config)
        if config.get("distillation_model") == "ideal_column_v1":
            self.instruction += (
                " For this hexane/heptane/octane charge, use the visible head thermometer:"
                " start exchanging receivers at 90 C, and start removing the product at"
                " 104 C. These are action-start temperatures; receiver exchange takes"
                " time. Return the product cup upright to its original support. The"
                " delivered product must contain at least 10 mL heptane at more than"
                " 80% volume fraction. All fractions are colourless; their colour is"
                " not a composition signal. This recipe applies to the configured"
                " reduced column model, not an arbitrary real laboratory mixture."
            )
