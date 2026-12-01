from copy import deepcopy
from dataclasses import replace
from functools import cached_property
from math import cos, isfinite, pi, sin, sqrt

from omegaconf import OmegaConf, read_write

from rbench.env.scene.scene_types import RaySpec, VisualCommand
from rbench.task.language import instruction_template
from rbench.task.shared.liquids import LiquidModel as LiquidModel
from rbench.task.shared.liquids import LiquidTask as LiquidTask
from rbench.task.shared.liquids import _copy_sample, cylindrical_retained_capacity_ml
from rbench.task.shared.placement import (
    collision_geometry,
    delivery_metrics,
    hand_contact_force,
    measure_robot_contacts,
    placement_checks,
    placement_ready,
)
from rbench.task.shared.process import ProcessTask
from rbench.task.shared.subscores import score_subtasks

__all__ = ["Task", "WaterDispenserModel", "WaterDispenserTask"]

# Physically controlled fill-and-deliver process for a drinking-water dispenser.
#
# The valve opens on a measured start-button event and closes on a measured stop
# event. A short, finite draining tail is integrated analytically. This is a
# volume model; it does not simulate pressure, a free water surface, or CFD.
#


class WaterDispenserModel(LiquidModel):
    def __init__(
        self,
        rate=1.0,
        seed=0,
        *,
        flow_ml_s=1.2,
        supply_ml=36.0,
        target_ml=25.0,
        minimum_ml=22.0,
        maximum_ml=26.0,
        overflow_ml=30.0,
        stop_tail_s=0.5,
    ):
        super().__init__("fill", rate=rate, seed=seed)
        values = (flow_ml_s, supply_ml, target_ml, minimum_ml, maximum_ml, overflow_ml, stop_tail_s)
        if any(type(v) not in (int, float) or not isfinite(v) or v <= 0 for v in values):
            raise ValueError("dispenser quantities must be positive finite numbers")
        if not minimum_ml <= target_ml <= maximum_ml < overflow_ml <= supply_ml:
            raise ValueError("dispenser requires min <= target <= max < overflow <= supply")
        self.nominal_flow = flow_ml_s * rate
        self.supply = supply_ml
        self.minimum, self.maximum, self.overflow = minimum_ml, maximum_ml, overflow_ml
        self.stop_tail_s = stop_tail_s / rate
        self.targets = [float(target_ml)]
        self.on = False
        self.started = self.valid_stop = False
        self.start_count = self.stop_count = 0

    def _receives_stream(self, obj):
        return obj["upright"] > 0.94

    def _record_spill(self, *, missed, lost):
        if lost > 1e-8:
            self.failure = self.failure or "spilled"

    def advance(self, dt, sample):
        if not isfinite(dt) or dt <= 0:
            raise ValueError("liquid dt must be positive")
        if self.failure:
            return
        self.time += dt
        self.last_sample = _copy_sample(sample)
        for button in sample.get("presses", ()):
            if button not in (0, 1):
                raise ValueError("dispenser accepts start/stop button indexes 0 and 1")
            self.presses += 1
            if button == 0:
                # Opening is instantaneous in this reduced model. Closing has
                # a finite draining tail, independent of repeated stop presses.
                self.on = self.started = True
                self.valid_stop = False
                self.start_count += 1
                self.flow = self.nominal_flow if self.total_out < self.supply else 0.0
            else:
                if self.started and self.on:
                    self.valid_stop = True
                    self.stop_count += 1
                self.on = False

        if self.on:
            amount = self.nominal_flow * dt
            flow = self.nominal_flow
        else:
            slope = self.nominal_flow / self.stop_tail_s
            duration = min(dt, self.flow / slope)
            flow = max(0.0, self.flow - slope * dt)
            if flow < 1e-10:
                flow = 0.0
            # Integrate only the positive portion, including steps that cross
            # zero. No residual liquid is discarded at a display threshold.
            amount = self.flow * duration - 0.5 * slope * duration**2
        amount = min(max(0.0, amount), max(0.0, self.supply - self.total_out))
        self.total_out += amount
        self.flow = 0.0 if self.total_out >= self.supply - 1e-10 else flow

        obj, item = sample["items"][0], self.items[0]
        missed = 0.0
        if sample["receiver"] == 0 and self._receives_stream(obj):
            kept = min(amount, max(0.0, self.overflow - item["volume"]))
            item["volume"] += kept
            self.spill += amount - kept
            if item["volume"] >= self.overflow - 1e-8:
                self.failure = "overflow"
        else:
            self.spill += amount
            missed = amount
        lost = max(0.0, item["volume"] - obj["capacity_ml"])
        item["volume"] -= lost
        self.spill += lost
        self._record_spill(missed=missed, lost=lost)
        if item["volume"] + max(0.0, self.supply - self.total_out) < self.minimum - 1e-8:
            self.failure = self.failure or "insufficient_supply"
        if obj["p"][2] < 0.65:
            self.failure = "object_lost"

    def ready(self, sample):
        if self.failure:
            return False
        obj = sample["items"][0]
        if not obj["delivered"]:
            return False
        if not self.minimum <= self.items[0]["volume"] <= self.maximum:
            self.failure = "incorrect_fill"
        elif obj["upright"] < 0.94:
            self.failure = "spilled"
        return not self.failure and self.valid_stop and not self.on and self.flow == 0.0

    def observe(self):
        return dict(
            super().observe(),
            supply_remaining_ml=max(0.0, self.supply - self.total_out),
            started=self.started,
            valid_stop=self.valid_stop,
            start_count=self.start_count,
            stop_count=self.stop_count,
            stop_tail_s=self.stop_tail_s,
        )


class MeasuredWaterDispenserModel(WaterDispenserModel):
    # Numerical tolerance in mL, not a perceptible allowance for spilled water.
    volume_epsilon_ml = 1e-6

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cup_spill_ml = 0.0
        self.missed_stream_ml = 0.0

    def _receives_stream(self, obj):
        # The measured sampler checks the mouth and the floor. Tilt still
        # affects the amount the cup can retain.
        return True

    def _record_spill(self, *, missed, lost):
        self.missed_stream_ml += missed
        self.cup_spill_ml += lost
        if self.cup_spill_ml > self.volume_epsilon_ml:
            self.failure = self.failure or "spilled"

    def ready(self, sample):
        if self.failure:
            return False
        obj = sample["items"][0]
        if not obj["delivered"]:
            return False
        # A temporary placement is not an irreversible submission. Actual loss,
        # overflow and exhausted supply are diagnosed by advance(), not by a
        # single frame touching the delivery tray before filling is finished.
        volume = self.items[0]["volume"]
        return (
            self.minimum - self.volume_epsilon_ml <= volume <= self.maximum + self.volume_epsilon_ml
            and volume <= obj["capacity_ml"] + self.volume_epsilon_ml
            and self.valid_stop
            and not self.on
            and self.flow == 0.0
        )

    def observe(self):
        return dict(
            super().observe(),
            cup_spill_ml=self.cup_spill_ml,
            missed_stream_ml=self.missed_stream_ml,
        )


class WaterDispenserTask(LiquidTask):
    """Opt-in adapter keeps historical continuous-fill configurations usable."""

    config_fields = LiquidTask.config_fields | {"water_dispenser"}
    dispenser_model = WaterDispenserModel
    _measured_delivery = False

    def __init__(self, config):
        super().__init__(config)
        if self._measured_delivery and self.config.get("water_dispenser") is not None:
            self.definitions = measure_robot_contacts(self.definitions, self.config.work_ids)

    def sample_episode(self, seed):
        super().sample_episode(seed)
        if self._measured_delivery and self.config.get("water_dispenser") is not None:
            self.definitions = measure_robot_contacts(self.definitions, self.config.work_ids)

    @cached_property
    def _delivery_scoring(self):
        scoring = self.config.get("delivery_scoring")
        # NumPy probes ListConfig's array protocols via expensive missing-key
        # exceptions. Compile immutable asset calibration once, not each tick.
        return OmegaConf.to_container(scoring, resolve=True) if scoring is not None else None

    @cached_property
    def _delivery_geometry(self):
        return {
            e["entity_id"]: collision_geometry(e["parameters"])
            for e in self.config.entities
            if e["entity_id"] in self.config.work_ids
        }

    def create_model(self, seed=0):
        if self.config.get("water_dispenser") is None:
            return super().create_model(seed)
        return self.dispenser_model(self.config.process_rate, seed, **self.config.water_dispenser)

    def validate_config(self):
        super().validate_config()
        if self.config.get("water_dispenser") is not None:
            if self.config.process_kind != "fill" or len(self.config.work_ids) != 1:
                raise ValueError("water dispenser requires one fill cup")
            if len(self.config.button_ids) != 2 or len(set(self.config.button_ids)) != 2:
                raise ValueError("water dispenser requires distinct physical start/stop buttons")
            entities = {e["entity_id"]: e for e in self.config.entities}
            if any(entities[name]["role"] != "mechanism" for name in self.config.button_ids):
                raise ValueError("water dispenser buttons must be physical mechanisms")
            if self.config.station_id not in entities:
                raise ValueError("water dispenser requires a declared filling platform")
            scoring = self.config.get("delivery_scoring")
            if scoring is not None:
                required = {"receiver_half_size_m", "receiver_floor_m"}
                if not required <= set(scoring) or set(scoring) - required - {"receiver_sections"}:
                    raise ValueError("delivery_scoring requires measured receiver bounds and floor")
                if (
                    len(scoring.receiver_half_size_m) != 2
                    or any(not isfinite(v) or v <= 0 for v in scoring.receiver_half_size_m)
                    or not isfinite(scoring.receiver_floor_m)
                ):
                    raise ValueError("invalid delivery_scoring geometry")
                if "receiver_sections" in scoring:
                    sections = scoring.receiver_sections
                    if not sections:
                        raise ValueError("receiver sections must cover the container walls")
                    previous_top = None
                    for section in sections:
                        if (
                            set(section) != {"min_z_m", "max_z_m", "half_size_m"}
                            or not isfinite(section.min_z_m)
                            or not isfinite(section.max_z_m)
                            or section.min_z_m >= section.max_z_m
                            or len(section.half_size_m) != 2
                            or any(not isfinite(v) or v <= 0 for v in section.half_size_m)
                            or (previous_top is not None and section.min_z_m != previous_top)
                        ):
                            raise ValueError("invalid contiguous receiver sections")
                        previous_top = section.max_z_m

    def sample(self, state, *, detect_presses=False):
        # Keep the historical process path for the legacy continuous-fill task.
        dispenser = self.config.get("water_dispenser") is not None
        measured = dispenser and self._measured_delivery
        result = super().sample(state, detect_presses=detect_presses and not measured)
        if not dispenser:
            return result
        if measured and detect_presses:
            for i, name in enumerate(self.config.button_ids):
                button = state["entities"][name]
                q = button["displacement_m"]
                if not isfinite(q):
                    continue
                if q < 0.003:
                    self.armed[name] = True
                if (
                    q > 0.006
                    and hand_contact_force(button.get("contact_force_n")) > 0.1
                    and self.armed[name]
                ):
                    result["presses"].append(i)
                    self.armed[name] = False
        if measured:
            self._delivery_checks = {}
        for name, destination, item in zip(
            self.config.work_ids, self.config.destination_ids, result["items"], strict=True
        ):
            obj = state["entities"][name]
            vessel = self.vessel_geometry(name)
            if vessel.get("shape") == "cylinder":
                # This opt-in dispenser uses the authored vessel and its finite
                # supply model; the shared legacy task retains its 30mL cap.
                item["capacity_ml"] = min(
                    self.model.overflow,
                    cylindrical_retained_capacity_ml(
                        obj["rotation"],
                        radius=vessel["inner_radius_m"],
                        height=vessel["rim_m"] - vessel["floor_m"],
                    ),
                )
            if not measured:
                force = obj.get("contact_force_n") or {}
                item["delivered"] = (
                    item["delivered"]
                    and obj.get("support_contact_n", {}).get(destination, 0.0) > 0.01
                    and max(force.get("left_finger_n", 0.0), force.get("right_finger_n", 0.0))
                    <= 0.1
                )
                continue
            target = state["entities"][destination]
            scoring = self._delivery_scoring
            checks = placement_checks(
                obj,
                target,
                destination,
                geometry=self._delivery_geometry[name] if scoring else None,
                inner_half=scoring["receiver_half_size_m"] if scoring else None,
                floor_m=scoring["receiver_floor_m"] if scoring else None,
                inner_sections=scoring.get("receiver_sections") if scoring else None,
            )
            # Uncalibrated historical variants retain their geometric contract.
            if not scoring:
                checks["inside"] = item["delivered"]
            item["delivered"] = placement_ready(checks)
            self._delivery_checks[name] = checks
        return result

    def video_labels(self, state):
        labels = super().video_labels(state)
        if self.config.get("water_dispenser") is None:
            return labels
        bounds = f"{self.model.minimum:g}-{self.model.maximum:g}"
        return tuple(label.replace("target=22-26mL", f"target={bounds}mL") for label in labels)

    def expert_condition(self, name, state, context, condition):
        if name == "fill_stop":
            process = state["process"]
            return process["items"][0]["volume"] >= (
                process["targets_ml"][0] - condition["lead_ml"] * self.config.process_rate
            )
        return super().expert_condition(name, state, context, condition)


class Task(WaterDispenserTask):
    _measured_delivery = True
    dispenser_model = MeasuredWaterDispenserModel
    subtask_points = {"water_received": 20, "fill_stopped": 40, "cup_delivered": 20}

    def _reset_process(self, seed):
        super()._reset_process(seed)
        self._score_history = {"water_received": False, "fill_stopped": False}

    def _completion_sample(self, state):
        # The liquid model advances before physics. Scoring must use the same
        # post-physics capacity as overall completion, not model.last_sample.
        sample = super()._completion_sample(state)
        if self.config.get("water_dispenser") is not None:
            self._score_sample = sample
        return sample

    def evaluate(self, state):
        result = super().evaluate(state)
        if self.config.get("water_dispenser") is None:
            return result
        metrics = dict(result.metrics, **delivery_metrics(self._delivery_checks))
        metrics.update(
            volume_ml=self.model.items[0]["volume"],
            valid_stop=float(self.model.valid_stop),
            flow_ml_s=self.model.flow,
            dwell_s=0.0 if self.since is None else state["sim_time_s"] - self.since,
        )
        model = self.model
        volume = model.items[0]["volume"]
        epsilon = model.volume_epsilon_ml
        amount_ok = (
            isfinite(volume) and model.minimum - epsilon <= volume <= model.maximum + epsilon
        )
        capacity = self._score_sample["items"][0]["capacity_ml"]
        retained = isfinite(capacity) and volume <= capacity + epsilon
        stopped = (
            not model.failure
            and amount_ok
            and retained
            and model.valid_stop
            and not model.on
            and model.flow == 0.0
        )
        history = self.__dict__.setdefault(
            "_score_history", {"water_received": False, "fill_stopped": False}
        )
        checks = {
            "water_received": model.started and isfinite(volume) and volume > epsilon,
            "fill_stopped": stopped,
            # An empty or subsequently spoiled cup cannot earn delivery credit.
            # The earlier valid stopped-fill milestone remains independent.
            "cup_delivered": (history["fill_stopped"] or stopped)
            and not model.failure
            and amount_ok
            and retained
            and all(placement_ready(self._delivery_checks[name]) for name in self.config.work_ids),
        }
        return score_subtasks(
            replace(result, metrics=metrics), checks, self.subtask_points, history=history
        )

    @property
    def layout_enabled(self):
        return bool(self.config.get("dispenser_translation_xy_m")) and any(
            e["entity_id"] == self.config.station_id
            and e.get("parameters", {}).get("initial_subtree_poses")
            for e in self.config.entities
        )

    config_fields = WaterDispenserTask.config_fields | {
        "delivery_scoring",
        "dispenser_translation_xy_m",
        "cup_translation_xy_m",
        "receiver_translation_xy_m",
        "dispenser_layouts",
        "dispenser_yaw_jitter_rad",
        "cup_positions_xy_m",
    }

    def sample_episode(self, seed):
        self._score_history = {"water_received": False, "fill_stopped": False}
        super().sample_episode(seed)
        self.dispenser_offset = (0.0, 0.0)
        self.dispenser_yaw = 0.0
        self.dispenser_transfer_height = None
        if not self.layout_enabled:
            return
        offsets = []
        for key in (
            "dispenser_translation_xy_m",
            "cup_translation_xy_m",
            "receiver_translation_xy_m",
        ):
            bounds = self.config.get(key, (0.0, 0.0))
            if len(bounds) != 2 or any(
                type(v) not in (int, float) or not isfinite(v) or not 0 <= v <= 0.02 for v in bounds
            ):
                raise ValueError(f"{key} requires two finite bounds between 0 and 0.02 m")
            offsets.append(tuple(self.rng.uniform(-v, v) for v in bounds))
        self.dispenser_offset, cup_offset, receiver_offset = offsets
        layouts = self.config.get("dispenser_layouts", ())
        cup_positions = self.config.get("cup_positions_xy_m", ())
        base = {spec.entity_id: spec.position for spec in self.definitions}
        self._station_base = base[self.config.station_id]
        if layouts:
            for layout in layouts:
                for key in ("station_xy_m", "receiver_xy_m"):
                    self._validate_layout_position(layout.get(key), key)
                yaw = layout.get("yaw_rad", 0.0)
                if type(yaw) not in (int, float) or not isfinite(yaw):
                    raise ValueError("dispenser layout yaw_rad must be finite")
                height = layout.get("cup_transfer_height_m")
                if height is not None and (
                    type(height) not in (int, float) or not isfinite(height) or height <= 0
                ):
                    raise ValueError("cup_transfer_height_m must be positive and finite")
            layout = self.rng.choice(layouts)
            self.dispenser_yaw = layout.get("yaw_rad", 0.0)
            self.dispenser_transfer_height = layout.get("cup_transfer_height_m")
            self.dispenser_offset = self._offset_from_anchor(
                self.dispenser_offset, layout.station_xy_m, base[self.config.station_id]
            )
            receiver_offset = self._offset_from_anchor(
                receiver_offset, layout.receiver_xy_m, base[self.config.destination_ids[0]]
            )
            self.sampled["dispenser_layout"] = layout.name
        if cup_positions:
            for position in cup_positions:
                self._validate_layout_position(position, "cup_positions_xy_m")
            cup_position = self.rng.choice(cup_positions)
            cup_offset = self._offset_from_anchor(
                cup_offset, cup_position, base[self.config.work_ids[0]]
            )
            self.sampled["cup_position_xy_m"] = list(cup_position)
        yaw_bound = self.config.get("dispenser_yaw_jitter_rad", 0.0)
        if (
            type(yaw_bound) not in (int, float)
            or not isfinite(yaw_bound)
            or not 0 <= yaw_bound <= pi / 36
        ):
            raise ValueError("dispenser_yaw_jitter_rad must be finite and within 0-5 degrees")
        yaw_offset = self.rng.uniform(-yaw_bound, yaw_bound) if yaw_bound else 0.0
        self.dispenser_yaw += yaw_offset
        self.sampled["dispenser_yaw_offset_rad"] = yaw_offset
        dispenser_ids = {self.config.station_id, *self.config.button_ids}
        cup_ids = {*self.config.work_ids, *self.config.source_ids}
        receiver_ids = set(self.config.destination_ids)
        self.layout_ids = dispenser_ids | cup_ids | receiver_ids
        definitions = []
        for spec in self.definitions:
            if spec.entity_id in dispenser_ids:
                spec = replace(
                    spec,
                    position=tuple(self._dispenser_point(spec.position)),
                    parameters={
                        **spec.parameters,
                        "initial_orientation_wxyz": self._dispenser_orientation(
                            spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
                        ),
                    },
                )
            elif spec.entity_id in self.layout_ids:
                offset = receiver_offset if spec.entity_id in receiver_ids else cup_offset
                spec = replace(
                    spec,
                    position=(
                        spec.position[0] + offset[0],
                        spec.position[1] + offset[1],
                        spec.position[2],
                    ),
                )
            definitions.append(spec)
        self.definitions = tuple(definitions)
        with read_write(self.config):
            self.config.flow_origin_m = self._dispenser_point(self._flow_origin_base)
        self.sampled.update(
            dispenser_translation_xy_m=list(self.dispenser_offset),
            dispenser_yaw_rad=self.dispenser_yaw,
            cup_translation_xy_m=list(cup_offset),
            receiver_translation_xy_m=list(receiver_offset),
        )

    @staticmethod
    def _validate_layout_position(position, name):
        if (
            position is None
            or len(position) != 2
            or any(type(value) not in (int, float) or not isfinite(value) for value in position)
        ):
            raise ValueError(f"{name} requires a finite XY position")

    @staticmethod
    def _offset_from_anchor(jitter, anchor, base):
        return tuple(jitter[i] + anchor[i] - base[i] for i in range(2))

    def _dispenser_vector(self, vector, *, inverse=False):
        yaw = -self.dispenser_yaw if inverse else self.dispenser_yaw
        c, s = cos(yaw), sin(yaw)
        return [c * vector[0] - s * vector[1], s * vector[0] + c * vector[1], *vector[2:]]

    def _dispenser_orientation(self, orientation):
        w, x, y, z = orientation
        c, s = cos(self.dispenser_yaw / 2), sin(self.dispenser_yaw / 2)
        return [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]

    def _dispenser_point(self, position):
        relative = self._dispenser_vector([position[i] - self._station_base[i] for i in range(3)])
        return [
            relative[0] + self._station_base[0] + self.dispenser_offset[0],
            relative[1] + self._station_base[1] + self.dispenser_offset[1],
            position[2],
        ]

    def build_scene(self, builder):
        if not self.layout_enabled:
            return super().build_scene(builder)
        ProcessTask.build_scene(self, builder)
        station = next(e for e in self.definitions if e.entity_id == self.config.station_id)
        builder.add_ray(
            RaySpec(
                "supply",
                tuple(
                    self._dispenser_vector(
                        [self.config.flow_origin_m[i] - station.position[i] for i in range(3)],
                        inverse=True,
                    )
                ),
                origin_entity=self.config.station_id,
            )
        )

    def reset(self, context, rng):
        if not self.layout_enabled:
            return super().reset(context, rng)
        self._reset_process(getattr(self, "episode_seed", 0))
        # ProcessTask's legacy reset assumes identity mechanism orientation.
        # World-anchored pushbuttons require their declared rotated root pose.
        dx, dy = self.config.pickup_jitter_m
        for name, spec in context.entity_specs.items():
            orientation = spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
            if spec.role == "movable":
                p = spec.position
                context.set_initial_pose(
                    name,
                    (p[0] + rng.uniform(-dx, dx), p[1] + rng.uniform(-dy, dy), p[2]),
                    orientation,
                )
            elif spec.role == "mechanism":
                context.set_initial_pose(name, spec.position, orientation)
        for spec in self.definitions:
            if spec.entity_id in self.layout_ids:
                context.set_initial_pose(
                    spec.entity_id,
                    spec.position,
                    spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )

    def expert_targets(self, selector, state, completed, context):
        if selector == "dispenser_crossing_entry":
            # The far-side approach crosses the central workspace. Resolve the
            # waypoint from the actual cup pad, before entering the device lane.
            station = state["entities"][self.config.station_id]
            return ([{"key": "crossing"}] if station["position"][1] > 0 else []), True
        return super().expert_targets(selector, state, completed, context)

    def expert_condition(self, name, state, context, condition):
        if name == "cup_at_station_entry":
            cup = state["entities"][self.config.work_ids[0]]
            if "target_id" in condition:
                reference = state["entities"][condition["target_id"]]["position"]
                target = [reference[i] + condition["offset_m"][i] for i in range(3)]
                target[2] = condition["height_m"]
            else:
                target = condition["position_m"]
            distance_sq = sum((cup["position"][i] - target[i]) ** 2 for i in range(3))
            speed_sq = sum(v * v for v in cup["velocity"])
            return (
                cup.get("grasped", False)
                and cup["rotation"][2][2] > 0.99
                and distance_sq <= condition["tolerance_m"] ** 2
                and speed_sq < 0.03**2
            )
        return super().expert_condition(name, state, context, condition)

    def expert_step(self, step, state):
        step = super().expert_step(step, state)
        if not self.layout_enabled:
            return step
        step = deepcopy(step)
        if step.get("target_id") == self.config.station_id or (
            step.get("skill") == "grasp" and step.get("support_id") == self.config.station_id
        ):
            settings = step.get("settings", {})
            for key in ("lift_offset_xy_m", "retreat_offset_xy_m", "approach_offset_xy_m"):
                if key in settings:
                    settings[key] = self._dispenser_vector(settings[key])
        if (
            step.get("skill") == "place"
            and step.get("target_id") == self.config.station_id
            and self.dispenser_transfer_height is not None
        ):
            # Keep the wrist below the nozzle when bringing the empty cup in.
            step["settings"]["transport_height_m"] = self.dispenser_transfer_height
        # The upright cylindrical cup retains its world grasp orientation;
        # only the access paths around the dispenser rotate with its body.
        goal = step.get("goal", step)
        if "position_m" in goal:
            goal["position_m"] = self._dispenser_point(goal["position_m"])
        if (
            step.get("until", {}).get("name") == "cup_at_station_entry"
            and "position_m" in step["until"]
        ):
            step["until"]["position_m"] = self._dispenser_point(step["until"]["position_m"])
        return step

    def visual_commands(self):
        commands = super().visual_commands()
        if not self.layout_enabled:
            return commands
        # Stream and drops already use sampled world endpoints. The spill patch
        # retains an authored world location and must follow the dispenser too.
        patch = next(
            p
            for e in self.config.entities
            if e["entity_id"] == "flow_display"
            for p in e["parameters"]["parts"]
            if p["name"] == "patch"
        )
        return tuple(
            replace(c, translation=(*self.config.flow_origin_m[:2], patch["position"][2]))
            if c.entity_id == "flow_display" and c.part_id == "patch"
            else c
            for c in commands
        )

    task_id = "F-DEV-01"
    instruction = instruction_template("F-DEV-01")

    @property
    def _language_enabled(self):
        return self.config.get("water_dispenser") is not None

    @property
    def retain_partial_score_on_expert_failure(self):
        return self.config.get("water_dispenser") is not None

    def visual_commands_at_reset(self, _state):
        # The fill model resets to an empty cup. Hide its authored liquid mesh
        # before the first render, including the renderer's history warmup.
        return tuple(VisualCommand(name, "liquid", opacity=0.0) for name in self.config.work_ids)

    def stream_width_scale(self):
        if isinstance(self.model, WaterDispenserModel):
            # Assume a fixed outlet speed so the cross-section follows flow.
            return sqrt(min(1.0, self.model.flow / self.model.nominal_flow))
        return super().stream_width_scale()

    def __init__(self, config):
        config = deepcopy(config)
        self._flow_origin_base = list(config.flow_origin_m)
        super().__init__(config)
        self.sample_episode(self.configured_seed)
        if config.get("water_dispenser") is None:
            self.instruction = (
                "Remove the cup at 22-26 mL and deliver it upright to the receiving bin."
            )
        else:
            self.instruction = self.instructions[0]
