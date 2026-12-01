from math import acos, cos, exp, hypot, isclose, isfinite, pi, sqrt
from random import Random

from rbench.env.scene.objects import RigidPoint
from rbench.env.scene.scene_types import RaySpec, VisualCommand
from rbench.task.base import BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.liquids import (
    cylindrical_retained_capacity_ml as cylindrical_retained_capacity_ml,
)
from rbench.task.shared.liquids import ray_enters_cup, ray_enters_cylinder
from rbench.task.shared.liquids import retained_capacity_ml as retained_capacity_ml
from rbench.task.shared.process import ProcessTask as ProcessTask
from rbench.task.shared.sampling import sample_group_offsets
from rbench.task.shared.subtask_score import WeightedSubtaskScore

__all__ = [
    "ExtractionModel",
    "ExtractionTask",
    "RECIPE_CONDITIONS",
    "REFINEMENT_DESIGNS",
    "Task",
    "is_refinement_valve",
    "profile_level",
    "receiver_display_fraction",
    "receiver_internal_height",
    "recipe_condition",
    "refinement_instruction",
]

# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).


def work_liquid_visual_command(entity_id, volume_ml, rotation, vessel, color=None):
    """A visual-only, volume-preserving cavity fill, including finite-drain transients."""
    from rbench.task.tasks.extraction_liquid_geometry import liquid_mesh_points

    points = liquid_mesh_points(
        volume_ml,
        rotation,
        radius=vessel["inner_radius_m"],
        floor=vessel["floor_m"],
        rim=vessel["rim_m"],
        triangle_slots=vessel["liquid_mesh_triangle_slots"],
        profile=vessel.get("visual_profile_m"),
        as_array=True,
    )
    return VisualCommand(
        entity_id,
        "liquid",
        scale=(1, 1, 1),
        translation=(0, 0, 0),
        orientation_wxyz=(1, 0, 0, 0),
        mesh_points=points,
        opacity=0.65 if volume_ml > 0.01 else 0,
        color=color,
    )


class ExtractionModel:
    def __init__(self, kind="extract", rate=1.0, initial_extracted=0.0, initial_solvent_ml=0.0):
        if kind != "extract" or not isfinite(rate) or rate <= 0:
            raise ValueError("invalid extraction process")
        if not isfinite(initial_extracted) or not 0 <= initial_extracted <= 0.95:
            raise ValueError("initial extracted fraction must be in [0, 0.95]")
        if not isfinite(initial_solvent_ml) or not 0 <= initial_solvent_ml <= 5:
            raise ValueError("initial separator solvent must be between 0 and 5 mL")
        self.initial_solvent_ml = float(initial_solvent_ml)
        self.initial_volume_ml = 80.0 + self.initial_solvent_ml
        self.kind, self.rate, self.time, self.failure = kind, rate, 0.0, ""
        self.volumes = dict(work=80.0, separator=self.initial_solvent_ml, receiver=0.0, waste=0.0)
        # Neutral precharge belongs to the upper solvent phase, never to recovered sample.
        self.solvent_ml = dict(work=0.0, separator=self.initial_solvent_ml, receiver=0.0, waste=0.0)
        self.lower_drained_ml = 0.0
        self.last_drain_lower_ml = self.last_drain_solvent_ml = self.last_drain_ml = 0.0
        self.extracted = initial_extracted
        self.settled = self.shake_distance = 0.0
        self.received = self.drained = self.target = self.impurity = self.balance_error = (
            self.flow
        ) = 0.0
        self.pour_spilled_ml = 0.0
        self.last_sample = {}
        self.flow_start, self.flow_end = (0, 0, 0), (0, 0, 0)

    def move(self, source, target, amount, *, solvent_ml=None):
        amount = min(max(0.0, amount), self.volumes[source])
        if solvent_ml is None:
            solvent_ml = amount * self.solvent_ml[source] / max(self.volumes[source], 1e-12)
        solvent_ml = min(amount, self.solvent_ml[source], max(0.0, solvent_ml))
        self.solvent_ml[source] -= solvent_ml
        self.solvent_ml[target] += solvent_ml
        self.volumes[source] -= amount
        self.volumes[target] += amount
        return amount

    @property
    def separator_lower_ml(self):
        return max(0.0, min(self.volumes["separator"], 0.5 * self.received - self.lower_drained_ml))

    def advance(self, dt, sample):
        if not isfinite(dt) or dt <= 0 or not isclose(sample["time"], self.time, abs_tol=1e-6):
            raise ValueError("extraction requires monotonic physical samples")
        self.time += dt
        self.last_sample = sample
        self.last_drain_lower_ml = self.last_drain_solvent_ml = self.last_drain_ml = 0.0
        if self.failure:
            return
        speed = (
            min(sample["work_speed"], 0.4)
            if sample["work_lifted"] and sample["upright"] > 0.85 and self.volumes["work"] > 0
            else 0.0
        )
        self.shake_distance += speed * dt
        self.extracted += (0.95 - self.extracted) * (1 - exp(-2.5 * speed * self.rate * dt))
        tilt = acos(max(-1, min(1, sample["upright"])))
        self.flow = 0.0
        amount = self.move(
            "work",
            "separator" if sample["pour_hits_separator"] else "waste",
            min(
                max(0.0, tilt - 0.75) * 20 * dt,
                max(0.0, self.volumes["work"] - sample["retained_capacity_ml"]),
            ),
        )
        if sample["pour_hits_separator"]:
            self.received += amount
        else:
            self.pour_spilled_ml += amount
        if amount > 0:
            self.settled *= exp(-amount / 8)
            self.flow = amount / dt
            self.flow_start, self.flow_end = sample["lip"], sample["pour_end"]
        # Neutral precharge alone must not earn settling time for the later sample.
        if self.volumes["separator"] > self.solvent_ml["separator"]:
            self.settled += (1 - self.settled) * (1 - exp(-0.18 * self.rate * dt))
        flow = max(0.0, min(1.0, sample["valve"] / 0.035)) * 3
        amount = min(flow * dt, self.volumes["separator"])
        lower_inventory = self.separator_lower_ml
        lower = min(amount, lower_inventory)
        upper_inventory = self.volumes["separator"] - lower_inventory
        neutral = (amount - lower) * self.solvent_ml["separator"] / max(upper_inventory, 1e-12)
        amount = self.move(
            "separator",
            "receiver" if sample["valve_hits_receiver"] else "waste",
            amount,
            solvent_ml=neutral,
        )
        self.lower_drained_ml += lower
        self.last_drain_ml = amount
        self.last_drain_lower_ml, self.last_drain_solvent_ml = lower, min(amount - lower, neutral)
        self.drained += amount
        if amount and sample["valve_hits_receiver"]:
            purity = 0.5 + 0.5 * self.settled
            self.target += lower / 40 * self.extracted * purity
            self.impurity += amount - lower * purity
            self.flow = amount / dt
            self.flow_start, self.flow_end = sample["outlet"], sample["outlet_end"]
        self.balance_error = max(
            self.balance_error, abs(sum(self.volumes.values()) - self.initial_volume_ml)
        )
        if self.balance_error > 1e-7 or min(self.volumes.values()) < -1e-8:
            self.failure = "mass_balance_invalid"

    def ready(self, sample):
        return (
            self.target > 0.72
            and self.impurity < 2
            and sample["valve"] < 0.002
            and self.volumes["work"] < 1
        )

    def observe(self):
        lower = self.separator_lower_ml
        return dict(
            kind=self.kind,
            time_s=self.time,
            volumes_ml=dict(self.volumes),
            initial_separator_solvent_ml=self.initial_solvent_ml,
            neutral_solvent_ml=dict(self.solvent_ml),
            extracted=self.extracted,
            settled=self.settled,
            target_recovered=self.target,
            impurity_ml=self.impurity,
            shake_distance_m=self.shake_distance,
            separator_lower_ml=lower,
            separator_received_ml=self.received,
            pour_spilled_ml=self.pour_spilled_ml,
            separator_drained_ml=self.drained,
            flow_rate_ml_s=self.flow,
            mass_balance_error_ml=self.balance_error,
            geometry=dict(self.last_sample),
            failure=self.failure,
        )


# Read-only mechanical and displayed-level predicates for the extraction recipe.
#
# The standard sequence runner owns waypoint order and dwell timing. These
# predicates expose measured geometry and the liquid-display channel; they do not
# read extraction quality, recovery or impurity to end an operation. This remains
# a privileged reference expert, not an image-based policy.
#


REFINEMENT_DESIGNS = ("capsule", "oval_blade", "t_handle", "short_lever", "clipped_disk")
RECIPE_CONDITIONS = frozenset(("extraction_pour_tilted", "extraction_receiver_level"))


def is_refinement_valve(entity):
    """Recognize the new family designs independently of their version number."""
    if entity.get("asset_id") != "template/hinge":
        return False
    path = str(entity.get("parameters", {}).get("usd_path", "")).replace("\\", "/")
    marker = "/separation_stopcock/variants/"
    if marker not in path:
        return False
    variant = path.split(marker, 1)[1].split("/", 1)[0]
    return any(variant.startswith(design + "_") for design in REFINEMENT_DESIGNS)


def _number(value, name):
    if type(value) not in (int, float) or not isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def receiver_internal_height(task):
    """Return the receiving vessel's usable height in its local geometry frame."""
    entity = next(e for e in task.config.entities if e["entity_id"] == task.config.receiver_id)
    parameters = entity["parameters"]
    vessel = parameters["liquid_vessel"]
    rim = vessel.get("rim_m", 2 * parameters["half_size"][2])
    height = _number(rim, "receiver rim") - _number(vessel["floor_m"], "receiver floor")
    if height <= 0:
        raise ValueError("receiver must have positive internal height")
    return height


def receiver_display_fraction(task):
    """Read the same liquid height supplied to the receiver's display cylinder."""
    command = next(
        (
            c
            for c in task.visual_commands()
            if c.entity_id == task.config.receiver_id and c.part_id == "liquid"
        ),
        None,
    )
    if command is None or command.scale is None:
        raise ValueError("receiver liquid display must expose its height")
    height = _number(command.scale[2], "receiver display scale") * 0.002
    if height < 0:
        raise ValueError("receiver display height must be nonnegative")
    # Empty display meshes retain a small nonzero geometric thickness; their
    # hidden state must not become a false visible-level cue.
    if command.opacity == 0:
        return 0.0
    return height / receiver_internal_height(task)


def recipe_condition(task, name, state, condition):
    """Evaluate named recipe predicates; the caller delegates unknown names."""
    if name == "extraction_pour_tilted":
        object_id = condition.get("object_id", task.config.work_ids[0])
        tilt = _number(condition.get("tilt_rad", 1.72), "pour tilt")
        tolerance = _number(condition.get("upright_tolerance", 0.02), "upright tolerance")
        if not 0 < tilt < pi or not 0 <= tolerance < 1:
            raise ValueError("pour tilt and upright tolerance are outside their ranges")
        upright = _number(state["entities"][object_id]["rotation"][2][2], "measured upright")
        return upright <= cos(tilt) + tolerance
    if name == "extraction_receiver_level":
        fraction = _number(condition["min_fraction"], "receiver level fraction")
        if not 0 < fraction <= 1:
            raise ValueError("receiver level fraction must be in (0, 1]")
        return receiver_display_fraction(task) >= fraction
    raise ValueError(f"Unknown extraction recipe condition: {name}")


def refinement_instruction(receiver_fraction, *, premixed=False):
    """State the displayed-level cue and measured reference closing duration."""
    preparation = (
        "The sample is already mixed and extracted, but not yet separated. "
        "Keep the cup upright during transfer; no shaking is needed. "
        if premixed
        else "Keep the open cup upright at least 15 cm above the worktop and make "
        "12 slow horizontal loops about 5 cm wide and 4 cm deep. "
    )
    return (
        preparation
        + "Pour over the funnel, holding the cup at about 99 degrees for six seconds once tilted. "
        "Return it upright to check for remaining liquid, then place it on its mat. "
        "Wait at least 20 seconds after replacing the cup and check for a clear "
        "purple lower layer and cyan upper layer. Open the quarter-turn valve "
        "and keep hold of the handle. Begin closing when the purple liquid reaches "
        f"about {receiver_fraction:.0%} of the receiver's internal height from its inner floor "
        "(nominally 21 mL, roughly a quarter of the cup). The reference closing motion "
        "takes about 9 seconds, during which liquid keeps flowing. Keep holding "
        "until the valve is closed and flow stops, with some purple liquid remaining. "
        "Closing too early loses recovery; closing too late collects the cyan layer."
    )


def profile_level(profile, volume_ml):
    """Height and radius from exact piecewise conical-frustum volume."""
    remaining = max(0.0, volume_ml) * 1e-6
    for (z0, r0), (z1, r1) in zip(profile, profile[1:]):
        height = z1 - z0
        full = pi * height * (r0 * r0 + r0 * r1 + r1 * r1) / 3
        if remaining > full:
            remaining -= full
            continue
        lo, hi = 0.0, height
        for _ in range(24):
            h = (lo + hi) / 2
            r = r0 + (r1 - r0) * h / height
            volume = pi * h * (r0 * r0 + r0 * r + r * r) / 3
            if volume < remaining:
                lo = h
            else:
                hi = h
        h = (lo + hi) / 2
        return z0 + h, r0 + (r1 - r0) * h / height
    return tuple(profile[-1])


class ExtractionTask(ProcessTask):
    def background_clutter_spec(self):
        from copy import deepcopy

        from omegaconf import OmegaConf

        from rbench.task.shared.background_clutter import entity_bounds

        spec = super().background_clutter_spec()
        if spec is None:
            return None
        spec = (
            OmegaConf.to_container(spec, resolve=True)
            if OmegaConf.is_config(spec)
            else deepcopy(spec)
        )
        reserved = list(spec["reserved_xy_m"])
        for entity in self.definitions:
            if entity.entity_id in {"apparatus", "separator", "valve", "receiver", "home", "work"}:
                lo, hi = entity_bounds(entity)
                # Leave room for fingers and sample pickup around the sampled assembly.
                reserved.append([(lo[:2] - 0.06).tolist(), (hi[:2] + 0.06).tolist()])
        return {**spec, "reserved_xy_m": reserved}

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

    def reset(self, context, rng):
        self._reset_process(getattr(self, "episode_seed", 0))
        dx, dy = self.config.pickup_jitter_m
        for name, entity in context.entity_specs.items():
            orientation = tuple(entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
            if entity.role == "movable":
                x, y, z = entity.position
                context.set_initial_pose(
                    name, (x + rng.uniform(-dx, dx), y + rng.uniform(-dy, dy), z), orientation
                )
            elif entity.role == "mechanism":
                context.set_initial_pose(name, entity.position, orientation)

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.definitions, offsets = sample_group_offsets(
            self.definitions,
            self.config.get("assembly_offsets_m", ()),
            Random(f"{seed}:{self.task_id}:apparatus"),
        )
        self.sampled["apparatus_offsets_xy_m"] = offsets
        self._sampled_outlet = self._calculate_outlet_world()

    def outlet_world(self):
        if hasattr(self, "_sampled_outlet"):
            return self._sampled_outlet
        return self._calculate_outlet_world()

    def _calculate_outlet_world(self):
        # The outlet must move with the separator, including its liquid ray and visuals.
        name = self.config.separator_id
        from rbench.env.scene.scene_types import configured_entities
        from rbench.task.shared.sampling import entity_pose

        original = next(
            e
            for e in configured_entities(self.task_id, self.config.entities)
            if e.entity_id == name
        )
        placed = next(e for e in self.definitions if e.entity_id == name)
        local = entity_pose(original).inverse().apply(tuple(self.config.outlet_m))
        return entity_pose(placed).apply(local)

    def expert_target(self, name, state, context, step):
        if name == "pour_lips":
            return self.current_lips()
        return super().expert_target(name, state, context, step)

    config_fields = frozenset(
        (
            "button_ids",
            "destination_ids",
            "entities",
            "lid_id",
            "outlet_m",
            "parking_id",
            "pickup_jitter_m",
            "assembly_offsets_m",
            "process_kind",
            "process_rate",
            "initial_extracted",
            "initial_separator_solvent_ml",
            "receiver_id",
            "required_dwell_s",
            "separator_id",
            "source_ids",
            "timeout_s",
            "valve_id",
            "variant",
            "visual_hz",
            "work_ids",
        )
    )

    def create_model(self, seed=0):
        return ExtractionModel(
            self.config.process_kind,
            self.config.process_rate,
            initial_extracted=self.config.get("initial_extracted", 0.0),
            initial_solvent_ml=self.config.get("initial_separator_solvent_ml", 0.0),
        )

    def validate_config(self):
        super().validate_config()
        if len(self.config.work_ids) != 1 or not {
            self.config.separator_id,
            self.config.receiver_id,
            self.config.valve_id,
        } <= {e["entity_id"] for e in self.config.entities}:
            raise ValueError("extraction requires sample, separator, receiver and valve")
        RigidPoint(self.config.outlet_m)

    lips = ((0.026, 0, 0.028), (-0.026, 0, 0.028), (0, 0.026, 0.028), (0, -0.026, 0.028))

    def current_lips(self):
        return self.vessel_geometry(self.config.work_ids[0]).get(
            "pour_lips_m",
            self.lips,
        )

    def build_scene(self, builder):
        super().build_scene(builder)
        for i, lip in enumerate(self.current_lips()):
            builder.add_ray(
                RaySpec(
                    f"lip{i}",
                    lip,
                    origin_entity=self.config.work_ids[0],
                    exclude_entities=self.config.work_ids,
                )
            )
        builder.add_ray(RaySpec("outlet", self.outlet_world()))

    def separator_aperture(self):
        """Use the top of the cavity profile, never the widest belly radius."""
        if not hasattr(self, "_separator_aperture"):
            vessel = self.vessel_geometry(self.config.separator_id)
            profile = vessel.get("profile_m", ())
            if profile:
                rim, radius = max(profile, key=lambda p: p[0])
                aperture = dict(shape="circle", rim_m=float(rim), radius_m=float(radius))
            else:
                params = next(
                    e["parameters"]
                    for e in self.config.entities
                    if e["entity_id"] == self.config.separator_id
                )
                aperture = dict(params.get("pour_aperture", {}))
            self._separator_aperture = aperture
        return self._separator_aperture

    def pour_enters_separator(self, state, lip):
        """A descending pour must cross the measured inlet from above.

        This is a vertical centreline approximation, not a particle simulation.
        Ray identity remains a separate occlusion/hit requirement in sample().
        """
        from rbench.motion.types import Pose

        obj = state["entities"].get(self.config.separator_id, {})
        if not all(k in obj for k in ("position", "orientation_wxyz")):
            return False
        if not all(isfinite(v) for v in (*lip, *obj["position"], *obj["orientation_wxyz"])):
            return False
        if abs(sum(v * v for v in obj["orientation_wxyz"]) - 1) > 1e-3:
            return False
        pose = Pose(tuple(obj["position"]), tuple(obj["orientation_wxyz"]))
        axes = [pose.apply(tuple(int(i == j) for i in range(3))) for j in range(3)]
        rotation = [[axes[j][i] - obj["position"][i] for j in range(3)] for i in range(3)]
        aperture = self.separator_aperture()
        if aperture.get("shape") == "circle":
            return bool(
                ray_enters_cylinder(
                    lip,
                    obj["position"],
                    rotation,
                    radius=aperture["radius_m"],
                    rim=aperture["rim_m"],
                )
            )
        if aperture.get("shape") == "box":
            return bool(
                ray_enters_cup(
                    lip,
                    obj["position"],
                    rotation,
                    half=(*aperture["inner_half_xy_m"], aperture["rim_m"] / 2),
                    bottom=0,
                )
            )
        return False

    def sample(self, state, *, detect_presses=False):
        c = self.config
        obj = state["entities"][c.work_ids[0]]
        vessel = self.vessel_geometry(c.work_ids[0])
        lips = [RigidPoint(p).position(obj) for p in self.current_lips()]
        i = min(range(4), key=lambda i: lips[i][2])
        ray, outlet = state["rays"][f"lip{i}"], state["rays"]["outlet"]
        valve = state["entities"][c.valve_id]
        enters = self.pour_enters_separator(state, lips[i])
        return dict(
            time=state["sim_time_s"],
            upright=obj["rotation"][2][2],
            work_speed=hypot(*obj["link_velocity"][:2]),
            work_lifted=obj["position"][2] > 0.95,
            lip=lips[i],
            pour_hits_separator=(ray["entity_id"] == c.separator_id and enters),
            pour_ray_hits_separator=ray["entity_id"] == c.separator_id,
            pour_enters_opening=enters,
            retained_capacity_ml=cylindrical_retained_capacity_ml(
                obj["rotation"],
                radius=vessel["inner_radius_m"],
                height=vessel["rim_m"] - vessel["floor_m"],
            )
            if vessel.get("shape") == "cylinder"
            else retained_capacity_ml(obj["rotation"]),
            pour_end=ray["position"],
            # Preserve the existing process opening/flow law for a quarter-turn tap.
            valve=self._valve_opening(valve),
            valve_hits_receiver=outlet["entity_id"] == c.receiver_id,
            outlet=list(self.outlet_world()),
            outlet_end=outlet["position"],
        )

    @staticmethod
    def _valve_opening(valve):
        if "angle_rad" in valve:
            return max(0.0, min(1.0, -valve["angle_rad"] / (pi / 2))) * 0.035
        return valve["displacement_m"]

    def update(self, state, dt):
        self.visual_state = state
        return super().update(state, dt)

    def evaluate(self, state):
        if state["entities"][self.config.work_ids[0]]["position"][2] < 0.6:
            return TaskResult(TaskStatus.FAILURE, "object_lost")
        return super().evaluate(state)

    def visual_commands_at_reset(self, state):
        if self.visual_tick >= 0:
            return ()
        self.visual_state = state
        return self.visual_commands()

    def visual_commands(self):
        c, m = self.config, self.model
        lower = m.separator_lower_ml
        separator = self.vessel_geometry(c.separator_id)
        refined = separator.get("visual_model") == "separation_column"
        lower_color, upper_color = (0.44, 0.12, 0.62), (0.08, 0.60, 0.66)
        work_color = (0.34, 0.39, 0.28)
        clear_precharge = m.received <= 0.01 and m.solvent_ml["separator"] > 0.01
        clear_color = (0.92, 0.96, 1.0)
        clear_receiver = m.volumes["receiver"] - m.solvent_ml["receiver"] <= 0.01
        clear_drain = m.last_drain_ml > 0 and m.last_drain_ml - m.last_drain_solvent_ml <= 1e-9
        commands = []
        for name, part, volume, area, bottom in (
            (c.work_ids[0], "liquid", m.volumes["work"], 0.048**2, -0.014),
            (c.separator_id, "liquid", lower, 0.05**2, 0.003),
            (
                c.separator_id,
                "upper",
                m.volumes["separator"] - lower,
                0.05**2,
                0.003 + lower / (0.05**2 * 1e6),
            ),
            (c.receiver_id, "liquid", m.volumes["receiver"], 0.084**2, 0.003),
        ):
            if refined and name == c.separator_id:
                continue
            vessel = self.vessel_geometry(name)
            if name == c.work_ids[0] and vessel.get("visual_model") == "gravity_clipped_cylinder":
                commands.append(
                    work_liquid_visual_command(
                        name,
                        volume,
                        self.visual_state["entities"][name]["rotation"],
                        vessel,
                        work_color if refined else None,
                    )
                )
                continue
            if vessel:
                area = vessel["section_area_m2"]
                bottom = vessel["floor_m"]
            physical_height = volume / (area * 1e6)
            height = max(0.0001, physical_height)
            opacity = 0.65 if volume > 0.01 else 0
            if (
                name == c.work_ids[0]
                and self.visual_state["entities"][name]["rotation"][2][2] < 0.99
            ):
                opacity = 0
            color = (work_color if name == c.work_ids[0] else lower_color) if refined else None
            if name == c.receiver_id:
                # The display mesh is never thinner than 0.1 mm. Attenuate its
                # opacity below that thickness so a trace of liquid cannot
                # suddenly look like a full-strength visible layer.
                fraction = min(1.0, max(0.0, physical_height) / height)
                opacity = (0.04 if clear_receiver else 0.65) * fraction
                if clear_receiver:
                    color = clear_color
                if color is not None:
                    # science_process.mdl retains tinted transmission even at
                    # zero reflection weight. A sub-resolution layer must also
                    # approach neutral transmission as its volume approaches zero.
                    color = tuple(1.0 - (1.0 - channel) * fraction for channel in color)
            commands.append(
                VisualCommand(
                    name,
                    part,
                    scale=(1, 1, height / 0.002),
                    translation=(0, 0, bottom + height / 2),
                    opacity=opacity,
                    color=color,
                )
            )
        if refined:
            profile = separator["profile_m"]
            top, top_radius = profile_level(profile, m.volumes["separator"])
            interface, interface_radius = profile_level(profile, lower)
            h, radius = separator["height_m"], separator["radius_m"]
            commands.extend(
                (
                    VisualCommand(
                        c.separator_id,
                        "liquid",
                        scale=(1, 1, 1),
                        translation=(0, 0, 0),
                        # Clear precharge is shown by its real meniscus. The phase shader
                        # remains unfilled/untinted until coloured sample enters.
                        color=(0, 0, 1) if clear_precharge else (interface / h, top / h, m.settled),
                        opacity=0.7 if m.volumes["separator"] > 0.01 else 0,
                    ),
                    VisualCommand(
                        c.separator_id,
                        "liquid_surface",
                        scale=((top_radius - 0.0003) / radius,) * 2 + (1,),
                        translation=(0, 0, top + 0.0002),
                        color=(0.92, 0.96, 1.0)
                        if clear_precharge
                        else (
                            upper_color if m.volumes["separator"] - lower > 0.01 else lower_color
                        ),
                        opacity=(0.04 if clear_precharge else 0.65)
                        if m.volumes["separator"] > 0.01
                        else 0,
                    ),
                    VisualCommand(
                        c.separator_id,
                        "phase_surface",
                        scale=((interface_radius - 0.0003) / radius,) * 2 + (1,),
                        translation=(0, 0, interface + 0.0002),
                        color=lower_color,
                        opacity=0.65 * m.settled
                        if lower > 0.01 and m.volumes["separator"] - lower > 0.01
                        else 0,
                    ),
                )
            )
        for part, color in (("liquid", (0.1, 0.55, 0.9)), ("upper", (0.95, 0.65, 0.1))):
            if refined:
                break
            commands.append(
                VisualCommand(
                    c.separator_id,
                    part,
                    color=tuple(
                        a * (1 - m.settled) + b * m.settled
                        for a, b in zip((0.5, 0.65, 0.55), color, strict=True)
                    ),
                )
            )
        length = max(0.002, m.flow_start[2] - m.flow_end[2])
        commands.append(
            VisualCommand(
                "flow_display",
                "stream",
                scale=(1, 1, length / 0.02),
                translation=tuple(
                    (a + b) / 2 for a, b in zip(m.flow_start, m.flow_end, strict=True)
                ),
                opacity=0.4 if m.flow > 1.5 else 0,
                color=clear_color
                if clear_drain
                else ((lower_color if m.drained > 0 else work_color) if refined else None),
            )
        )
        return tuple(commands)

    def video_labels(self, state):
        p = state["process"]
        return (
            f"{self.task_id} t={state['sim_time_s']:.2f}s | extracted={p['extracted']:.3f} settled={p['settled']:.3f}",
            f"work={p['volumes_ml']['work']:.2f}mL separator={p['volumes_ml']['separator']:.2f}mL receiver={p['volumes_ml']['receiver']:.2f}mL waste={p['volumes_ml']['waste']:.2f}mL",
            f"target={p['target_recovered']:.3f} impurity={p['impurity_ml']:.3f}mL valve={p['geometry'].get('valve', 0):.4f}m",
        )


class Task(WeightedSubtaskScore, ExtractionTask):
    task_id = "L-EXTRACT-01"
    instruction = "Grasp and shake the two-phase sample, pour it into the separator, let it settle, then open and close the valve to collect the lower phase."
    # Publish process fields only after evaluation settles spills from the measured pose.
    evaluate_before_state_fields = True

    def reset(self, context, rng):
        super().reset(context, rng)
        # Pickup jitter belongs to the source sample, not the receiving assembly.
        receiver = context.entity_specs[self.config.receiver_id]
        context.set_initial_pose(
            self.config.receiver_id,
            receiver.position,
            tuple(receiver.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
        )

    def receiver_geometry(self, state):
        """Measured opening and retention; a ray's object label alone is insufficient."""
        from rbench.motion.types import Pose
        from rbench.task.shared.sampling import entity_pose

        invalid = dict(accepts=False, stable=False, capacity_ml=0.0, outlet=None)
        cup = state["entities"].get(self.config.receiver_id, {})
        separator = state["entities"].get(self.config.separator_id, {})
        for obj in (cup, separator):
            if not all(key in obj for key in ("position", "orientation_wxyz")):
                return invalid
            values = (*obj["position"], *obj["orientation_wxyz"])
            if not all(isfinite(v) for v in values):
                return invalid
            if abs(sum(v * v for v in obj["orientation_wxyz"]) - 1) > 1e-3:
                return invalid
        cup_pose = Pose(tuple(cup["position"]), tuple(cup["orientation_wxyz"]))
        # Derive the rotation from the same measured quaternion as the mouth.
        axes = [cup_pose.apply(tuple(int(i == j) for i in range(3))) for j in range(3)]
        rotation = [[axes[j][i] - cup["position"][i] for j in range(3)] for i in range(3)]
        definition = next(e for e in self.definitions if e.entity_id == self.config.separator_id)
        local = entity_pose(definition).inverse().apply(tuple(self.outlet_world()))
        outlet = Pose(tuple(separator["position"]), tuple(separator["orientation_wxyz"])).apply(
            local
        )
        params = getattr(self, "_receiver_parameters", None)
        if params is None:
            params = next(
                e["parameters"]
                for e in self.config.entities
                if e["entity_id"] == self.config.receiver_id
            )
            self._receiver_parameters = params
        vessel = self.vessel_geometry(self.config.receiver_id)
        rim = vessel.get("rim_m", 2 * params["half_size"][2])
        if vessel.get("shape") == "box":
            half = (*vessel["inner_half_xy_m"], (rim - vessel["floor_m"]) / 2)
            accepts = ray_enters_cup(
                outlet, cup["position"], rotation, half=half, bottom=vessel["floor_m"]
            )
            capacity = retained_capacity_ml(rotation, half=half)
        else:
            radius = vessel["access_radius_m"]
            accepts = ray_enters_cylinder(outlet, cup["position"], rotation, radius=radius, rim=rim)
            capacity = cylindrical_retained_capacity_ml(
                rotation,
                radius=sqrt(vessel["section_area_m2"] / pi),
                height=rim - vessel["floor_m"],
            )
        stable = not cup.get("grasped", True) and all(
            key in cup
            and len(cup[key]) == 3
            and all(isfinite(v) and abs(v) < limit for v in cup[key])
            for key, limit in (("velocity", 0.03), ("angular_velocity", 0.1))
        )
        return dict(accepts=bool(accepts), stable=bool(stable), capacity_ml=capacity, outlet=outlet)

    def sample(self, state, *, detect_presses=False):
        sample = super().sample(state, detect_presses=detect_presses)
        geometry = self.receiver_geometry(state)
        sample["valve_hits_receiver"] = sample["valve_hits_receiver"] and geometry["accepts"]
        if geometry["outlet"] is not None:
            sample["outlet"] = list(geometry["outlet"])
        return sample

    def _spill_receiver(self, state):
        # Collected target and impurity are contents, not irreversible achievements.
        # Spill the excess of a well-mixed receiver and preserve liquid mass.
        geometry = self.receiver_geometry(state)
        m = self.model
        before = m.volumes["receiver"]
        spilled = m.move("receiver", "waste", max(0.0, before - geometry["capacity_ml"]))
        if before > 0 and spilled > 0:
            fraction = max(0.0, 1 - spilled / before)
            m.target *= fraction
            m.impurity *= fraction
        return geometry

    def update(self, state, dt):
        self._spill_receiver(state)
        commands = super().update(state, dt)
        before = self.model.volumes["receiver"]
        self._spill_receiver(state)
        if commands and self.model.volumes["receiver"] < before:
            return self.visual_commands()
        return commands

    subtask_weights = {"E1": 20, "E2": 50, "E3": 20, "E4": 10}
    evaluate = BaseTask.evaluate

    def check_subtasks(self, state):
        source_lost = state["entities"][self.config.work_ids[0]]["position"][2] < 0.6
        geometry = self.receiver_geometry(state) if source_lost else self._spill_receiver(state)
        cup = state["entities"].get(self.config.receiver_id, {})
        if not source_lost and cup.get("position", (0, 0, 0))[2] < 0.6:
            self.model.failure = "extraction_receiver_lost"
        sample = self._completion_sample(state)
        m = self.model
        checks = {
            "E1": m.volumes["work"] < 1 and m.received >= 79 and m.pour_spilled_ml <= 1,
            "E2": m.target > 0.72 and m.impurity < 2,
            "E3": geometry["accepts"]
            and geometry["stable"]
            and m.volumes["work"] < 1
            and sample["valve"] < 0.002,
            "E4": False,
        }
        failure = "object_lost" if source_lost else m.failure
        ready = (
            geometry["accepts"]
            and geometry["stable"]
            and m.ready(sample)
            and (self.config.variant != 3 or sample["cleared"])
        )
        if not source_lost:
            if not ready:
                self.since = None
            elif not failure and self.since is None:
                self.since = state["sim_time_s"]
            checks["E4"] = (
                not failure
                and ready
                and self.since is not None
                and state["sim_time_s"] - self.since >= self.config.required_dwell_s - 1e-8
            )
        self._score_metrics = {
            "process_time_s": m.time,
            "target_recovered": m.target,
            "impurity_ml": m.impurity,
            "receiver_accepts": geometry["accepts"],
            "receiver_stable": geometry["stable"],
        }
        return checks, failure

    def _subtask_points(self, subtasks):
        points = super()._subtask_points(subtasks)
        # Keep the native strict recovery predicate unchanged. Progress is
        # continuous below its threshold, floored to integer points.
        target = self._score_metrics["target_recovered"]
        impurity = self._score_metrics["impurity_ml"]
        points["E2"] = int(50 * max(0.0, min(target / 0.72, 1.0))) if impurity < 2 else 0
        return points

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["E4"]:
            return TaskStatus.SUCCESS, "process_complete"
        return TaskStatus.RUNNING, ""

    @property
    def _language_enabled(self):
        return self.config.get("initial_extracted", 0.0) == 0.95

    def __init__(self, config):
        super().__init__(config)
        premixed = config.get("initial_extracted", 0.0) == 0.95
        if premixed:
            self.instruction = self.instructions[0]
            return
        entities = {e["entity_id"]: e for e in config.entities}
        valve = entities.get(config.valve_id, {})
        valve_parameters = valve.get("parameters", {})
        if is_refinement_valve(valve):
            receiver = entities[config.receiver_id]["parameters"]
            fraction = (
                21e-6
                / receiver["liquid_vessel"]["section_area_m2"]
                / receiver_internal_height(self)
            )
            self.instruction = refinement_instruction(fraction, premixed=False)
            return
        if (
            valve.get("asset_id") != "template/hinge"
            or "/separation_stopcock/" not in str(valve_parameters.get("usd_path", ""))
            or "/v2/" not in str(valve_parameters.get("usd_path", ""))
        ):
            return
        receiver = entities[config.receiver_id]["parameters"]
        vessel = receiver["liquid_vessel"]
        internal_height = 2 * receiver["half_size"][2] - vessel["floor_m"]
        fraction = 21e-6 / vessel["section_area_m2"] / internal_height
        self.instruction = (
            "Keep the open cup upright at least 15 cm above the worktop and make "
            "12 slow horizontal loops about 5 cm wide and 4 cm deep. Pour over the "
            "funnel, holding the cup at about 99 degrees for six seconds once tilted. "
            "Return it upright to check for remaining liquid, then place it on its mat. "
            "Wait at least 20 seconds after replacing the cup and check for a clear "
            "purple lower layer and cyan upper layer. Open the quarter-turn valve "
            "and keep hold of the handle. Begin closing when the purple liquid reaches "
            f"about {fraction:.0%} of the receiver's internal height from its inner floor "
            "(nominally 21 mL, roughly a quarter of the cup). Closing takes about "
            "9.5 seconds, during which liquid keeps flowing. Finish with the valve "
            "closed, flow stopped and some purple liquid still in the funnel. "
            "Closing too early loses recovery; closing too late collects the cyan layer."
        )

    def _completion_sample(self, state):
        if self.config.variant == 3:
            return super()._completion_sample(state)
        valve = state["entities"][self.config.valve_id]
        return {"valve": self._valve_opening(valve)}

    def expert_condition(self, name, state, context, condition):
        if name in RECIPE_CONDITIONS:
            return recipe_condition(self, name, state, condition)
        return super().expert_condition(name, state, context, condition)
