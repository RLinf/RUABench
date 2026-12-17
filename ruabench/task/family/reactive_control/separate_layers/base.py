"""Extraction vessel models, recipe predicates, and shared task base."""

from functools import lru_cache
from math import acos, exp, hypot, isclose, isfinite, pi
from random import Random

from ruabench.core.config import as_float
from ruabench.core.types import Pose
from ruabench.env.scene.objects import RigidPoint
from ruabench.env.scene.scene_types import RaySpec, VisualCommand
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.liquids import (
    cylindrical_retained_capacity_ml as cylindrical_retained_capacity_ml,
)
from ruabench.task.shared.liquids import ray_enters_cup, ray_enters_cylinder
from ruabench.task.shared.liquids import retained_capacity_ml as retained_capacity_ml
from ruabench.task.shared.process import ProcessTask as ProcessTask
from ruabench.task.shared.sampling import sample_group_offsets


@lru_cache(maxsize=16)
def measured_rotation(pose):
    """Preserve the pose transform used for aperture tests across repeated measurements."""
    axes = [pose.apply(axis) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    return tuple(tuple(axes[j][i] - pose.position_m[i] for j in range(3)) for i in range(3))


@lru_cache(maxsize=16)
def measured_outlet(authored_pose, outlet, separator_pose):
    return separator_pose.apply(authored_pose.inverse().apply(outlet))


_WORK_LIQUID_CMD_CACHE: dict = {}
_WORK_LIQUID_CMD_CACHE_MAX = 64


def work_liquid_visual_command(entity_id, volume_ml, rotation, vessel, color=None):
    """A visual-only, volume-preserving cavity fill, including finite-drain transients."""
    from ruabench.task.shared.domain.extraction_liquid_geometry import liquid_mesh_points

    rot_key = (
        round(float(rotation[2][0]), 6),
        round(float(rotation[2][1]), 6),
        round(float(rotation[2][2]), 6),
    )
    profile = vessel.get("visual_profile_m")
    profile_key = (
        tuple((float(row[0]), float(row[1])) for row in profile) if profile is not None else None
    )
    cache_key = (
        entity_id,
        round(float(volume_ml), 5),
        rot_key,
        vessel["inner_radius_m"],
        vessel["floor_m"],
        vessel["rim_m"],
        vessel["liquid_mesh_triangle_slots"],
        profile_key,
        color,
    )
    cached = _WORK_LIQUID_CMD_CACHE.get(cache_key)
    if cached is not None:
        return cached

    points = liquid_mesh_points(
        volume_ml,
        rotation,
        radius=vessel["inner_radius_m"],
        floor=vessel["floor_m"],
        rim=vessel["rim_m"],
        triangle_slots=vessel["liquid_mesh_triangle_slots"],
        profile=profile,
        as_array=True,
    )
    cmd = VisualCommand(
        entity_id,
        "liquid",
        scale=(1, 1, 1),
        translation=(0, 0, 0),
        orientation_wxyz=(1, 0, 0, 0),
        mesh_points=points,
        opacity=0.65 if volume_ml > 0.01 else 0,
        color=color,
    )
    if len(_WORK_LIQUID_CMD_CACHE) >= _WORK_LIQUID_CMD_CACHE_MAX:
        _WORK_LIQUID_CMD_CACHE.clear()
    _WORK_LIQUID_CMD_CACHE[cache_key] = cmd
    return cmd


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


# Valve refinement helpers and receiver geometry utilities.


REFINEMENT_DESIGNS = ("capsule", "oval_blade", "t_handle", "short_lever", "clipped_disk")
RECIPE_CONDITIONS = frozenset(("extraction_pour_tilted", "extraction_receiver_level"))


def is_refinement_valve(entity):
    """Recognize the new family designs independently of their version number."""
    if entity.get("asset_id") != "template/hinge":
        return False
    path = str(entity.get("parameters", {}).get("usd_path", "")).replace("\\", "/")
    marker = "/separation_stopcock/"
    if marker not in path:
        return False
    variant = path.split(marker, 1)[1].split("/", 1)[0]
    return any(variant.startswith(design + "_") for design in REFINEMENT_DESIGNS)


def _number(value, name):
    try:
        as_float(value, name)
    except ValueError:
        raise ValueError(f"{name} must be finite") from None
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
    _extraction_config = None
    _work_lip_points = None

    def __init__(self, config):
        super().__init__(config)
        if self._sample_config is not config:
            resolved = self._sample_config
            resolved.separator_id = config.separator_id
            resolved.receiver_id = config.receiver_id
            resolved.valve_id = config.valve_id
            resolved.visual_hz = config.visual_hz
            self._extraction_config = resolved
            if self._extraction_config.work_ids:
                self._work_lip_points = tuple(RigidPoint(tuple(lip)) for lip in self.current_lips())

    def background_clutter_spec(self):
        from copy import deepcopy

        from omegaconf import OmegaConf

        from ruabench.task.shared.background_clutter import entity_bounds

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
        from ruabench.env.scene.scene_types import configured_entities
        from ruabench.task.shared.sampling import entity_pose

        original = next(
            e
            for e in configured_entities(self.task_id, self.config.entities)
            if e.entity_id == name
        )
        placed = next(e for e in self.definitions if e.entity_id == name)
        local = entity_pose(original).inverse().apply(tuple(self.config.outlet_m))
        return entity_pose(placed).apply(local)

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
        config = self._extraction_config or self.config
        return self.vessel_geometry(config.work_ids[0]).get(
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
        config = self._extraction_config or self.config
        obj = state["entities"].get(config.separator_id, {})
        if not all(k in obj for k in ("position", "orientation_wxyz")):
            return False
        if not all(isfinite(v) for v in (*lip, *obj["position"], *obj["orientation_wxyz"])):
            return False
        if abs(sum(v * v for v in obj["orientation_wxyz"]) - 1) > 1e-3:
            return False
        rotation = measured_rotation(Pose(tuple(obj["position"]), tuple(obj["orientation_wxyz"])))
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
        c = self._extraction_config or self.config
        work_id = c.work_ids[0]
        obj = state["entities"][work_id]
        vessel = self.vessel_geometry(work_id)
        lip_points = self._work_lip_points
        if lip_points is None:
            lip_points = (RigidPoint(p) for p in self.current_lips())
        lips = [point.position(obj) for point in lip_points]
        i = min(range(4), key=lambda i: lips[i][2])
        ray, outlet = state["rays"][f"lip{i}"], state["rays"]["outlet"]
        valve = state["entities"][c.valve_id]
        enters = self.pour_enters_separator(state, lips[i])
        ray_hits_separator = ray["entity_id"] == c.separator_id
        return dict(
            time=state["sim_time_s"],
            upright=obj["rotation"][2][2],
            work_speed=hypot(*obj["link_velocity"][:2]),
            work_lifted=obj["position"][2] > 0.95,
            lip=lips[i],
            pour_hits_separator=(ray_hits_separator and enters),
            pour_ray_hits_separator=ray_hits_separator,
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

    def _reset_process(self, seed):
        super()._reset_process(seed)
        self._substep_extract_pending = 0
        self._substep_extract_skip_first = False
        self._substep_base_sample = None

    @staticmethod
    def _read_substep_entity_local(scene, entity_id, dt, ox, oy, oz):
        obj = scene.get(entity_id)
        if getattr(obj, "body", None) is not None and hasattr(obj, "read_substep_kinematics"):
            wpos, quat, rot, lin, _ = obj.read_substep_kinematics(dt)
            pos = (wpos[0] - ox, wpos[1] - oy, wpos[2] - oz)
            return wpos, pos, quat, rot, lin
        spec = obj.spec
        wpos = tuple(spec.position)
        pos = (wpos[0] - ox, wpos[1] - oy, wpos[2] - oz)
        quat = tuple(spec.parameters.get("initial_orientation_wxyz", (1.0, 0.0, 0.0, 0.0)))
        rot = measured_rotation(Pose(pos, quat))
        return wpos, pos, quat, rot, (0.0, 0.0, 0.0)

    def _read_substep_valve_opening(self, scene, dt):
        c = self._extraction_config or self.config
        valve_obj = scene.get(c.valve_id)
        if getattr(valve_obj, "rotational", False) or hasattr(valve_obj, "read_substep_hinge"):
            angle = float(valve_obj.read_substep_hinge(dt)[0])
            return max(0.0, min(1.0, -angle / (pi / 2))) * 0.035
        if hasattr(valve_obj, "read_substep_displacement"):
            return float(valve_obj.read_substep_displacement(dt)[0])
        return 0.0

    def _build_substep_extraction_sample(
        self, scene, dt, *, receiver_geom=None, require_receiver_upright=False
    ):
        c = self._extraction_config or self.config
        work_id = c.work_ids[0]
        ox, oy, oz = getattr(scene.loader, "offset", (0.0, 0.0, 0.0))
        base = self._substep_base_sample or self.model.last_sample or {}
        wpos, pos, _, wrot, wlin = self._read_substep_entity_local(scene, work_id, dt, ox, oy, oz)
        vessel = self.vessel_geometry(work_id)
        retained_work = (
            cylindrical_retained_capacity_ml(
                wrot,
                radius=vessel["inner_radius_m"],
                height=vessel["rim_m"] - vessel["floor_m"],
            )
            if vessel.get("shape") == "cylinder"
            else retained_capacity_ml(wrot)
        )
        upright = wrot[2][2]
        tilt = acos(max(-1.0, min(1.0, upright)))
        pouring = tilt > 0.75 and self.model.volumes["work"] > retained_work
        lip_pos = base.get("lip", [0.0, 0.0, 0.0])
        pour_end = base.get("pour_end", [0.0, 0.0, 0.0])
        pour_ray_hits = False
        pour_enters = False
        if pouring:
            work_stub = {"position": pos, "rotation": wrot}
            lip_points = self._work_lip_points or tuple(RigidPoint(p) for p in self.current_lips())
            lips = [point.position(work_stub) for point in lip_points]
            i = min(range(len(lips)), key=lambda idx: lips[idx][2])
            lip_pos = lips[i]
            _, spos, squat, _, _ = self._read_substep_entity_local(
                scene, c.separator_id, dt, ox, oy, oz
            )
            pour_enters = self.pour_enters_separator(
                {"entities": {c.separator_id: {"position": spos, "orientation_wxyz": squat}}},
                lip_pos,
            )
            if hasattr(scene, "get_ray_results") and getattr(scene, "rays", None):
                ray_id = f"lip{i}"
                ray = scene.get_ray_results(
                    {work_id: {"position": wpos, "rotation": wrot}}, ray_ids=(ray_id,)
                ).get(ray_id)
                if ray is not None:
                    pour_end = ray["position"]
                    pour_ray_hits = ray["entity_id"] == c.separator_id
            else:
                pour_ray_hits = bool(base.get("pour_ray_hits_separator", False))
                pour_end = base.get("pour_end", pour_end)

        valve = self._read_substep_valve_opening(scene, dt)
        outlet_pos = (
            list(receiver_geom["outlet"])
            if receiver_geom is not None and receiver_geom.get("outlet") is not None
            else list(self.outlet_world())
        )
        outlet_end = base.get("outlet_end", outlet_pos)
        valve_hits_receiver = False
        if valve > 0 and self.model.volumes["separator"] > 0:
            geom_accepts = True
            if receiver_geom is not None:
                geom_accepts = bool(receiver_geom["accepts"])
            elif require_receiver_upright:
                _, _, _, rrot, _ = self._read_substep_entity_local(
                    scene, c.receiver_id, dt, ox, oy, oz
                )
                geom_accepts = rrot[2][2] > 0.98
            if geom_accepts:
                if hasattr(scene, "get_ray_results") and getattr(scene, "rays", None):
                    ray = scene.get_ray_results(ray_ids=("outlet",)).get("outlet")
                    if ray is not None:
                        outlet_end = ray["position"]
                        valve_hits_receiver = ray["entity_id"] == c.receiver_id
                else:
                    valve_hits_receiver = bool(base.get("valve_hits_receiver", False))

        return dict(
            time=self.model.time,
            upright=upright,
            work_speed=hypot(wlin[0], wlin[1]),
            work_lifted=pos[2] > 0.95,
            lip=lip_pos,
            pour_hits_separator=(pour_ray_hits and pour_enters),
            pour_ray_hits_separator=pour_ray_hits,
            pour_enters_opening=pour_enters,
            retained_capacity_ml=retained_work,
            pour_end=pour_end,
            valve=valve,
            valve_hits_receiver=valve_hits_receiver,
            outlet=outlet_pos,
            outlet_end=outlet_end,
        )

    def update(self, state, dt):
        return self._advance_extraction(state, dt)

    def _advance_extraction(self, state, dt, sample=None):
        self.visual_state = state
        if sample is None:
            sample = self.sample(state, detect_presses=True)
        self.model.advance(dt, sample)
        config = self._extraction_config or self.config
        tick = int(self.model.time * config.visual_hz + 1e-8)
        if tick == self.visual_tick:
            return ()
        self.visual_tick = tick
        return self.visual_commands()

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
        c, m = self._extraction_config or self.config, self.model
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
