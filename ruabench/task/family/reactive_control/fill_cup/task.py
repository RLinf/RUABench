from copy import deepcopy
from dataclasses import replace
from functools import cached_property
from math import cos, isfinite, pi, sin, sqrt

import numpy as np
from omegaconf import OmegaConf, read_write

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.env.scene.scene_types import RaySpec, VisualCommand
from ruabench.task.base import TaskResult, TaskStatus
from ruabench.task.shared.liquids import LiquidModel as LiquidModel
from ruabench.task.shared.liquids import LiquidTask as LiquidTask
from ruabench.task.shared.liquids import (
    copy_sample,
    cylindrical_retained_capacity_ml,
    retained_capacity_ml,
)
from ruabench.task.shared.placement import (
    collision_geometry,
    delivery_metrics,
    hand_contact_force,
    measure_robot_contacts,
    placement_checks,
    placement_ready,
)
from ruabench.task.shared.process import ProcessTask
from ruabench.task.shared.scoring import score_subtasks
from ruabench.task.shared.scoring.score_window import ScoreWindow
from ruabench.task.shared.substep_guards import check_substep_min_z, substep_local_position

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
        if any(
            (
                not isinstance(v, (int, float, np.integer, np.floating))
                or isinstance(v, (bool, np.bool_))
            )
            or not isfinite(v)
            or v <= 0
            for v in values
        ):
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
        self.last_sample = copy_sample(sample)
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
        dispenser = getattr(self, "_has_water_dispenser", None)
        if dispenser is None:
            dispenser = self._has_water_dispenser = self.config.get("water_dispenser") is not None
        measured = dispenser and self._measured_delivery
        result = super().sample(state, detect_presses=detect_presses and not measured)
        if not dispenser:
            return result
        if measured and detect_presses:
            for i, name in enumerate(self._sample_config.button_ids):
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
            self._sample_config.work_ids,
            self._sample_config.destination_ids,
            result["items"],
            strict=True,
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
            scoring = self._delivery_scoring
            checks = self._placement_evidence(state, name, destination, scoring)
            # Uncalibrated historical variants retain their geometric contract.
            if not scoring:
                checks["inside"] = item["delivered"]
            item["delivered"] = placement_ready(checks)
            self._delivery_checks[name] = checks
        return result

    def _placement_evidence(self, state, name, destination, scoring):
        entities = state["entities"]
        cup = entities[name]
        dest = entities[destination]
        sig = (
            state.get("sim_time_s"),
            name,
            destination,
            bool(scoring),
            tuple(cup["position"]),
            tuple(tuple(row) for row in cup["rotation"]),
            tuple(cup.get("velocity", ())),
            cup.get("grasped"),
            (cup.get("contact_force_n") or {}).get("robot_n"),
            (cup.get("support_contact_n") or {}).get(destination),
            tuple((cup.get("support_contact_force_w") or {}).get(destination, ())),
            tuple(dest["position"]),
            tuple(tuple(row) for row in dest["rotation"]),
        )
        last = getattr(self, "_last_placement_result", None)
        if last is not None and last[0] == sig:
            return last[1]
        caches = getattr(self, "_placement_envelopes", None)
        envelope_cache = (
            caches.setdefault((name, destination), {}) if caches is not None and scoring else None
        )
        checks = placement_checks(
            cup,
            dest,
            destination,
            geometry=self._delivery_geometry[name] if scoring else None,
            inner_half=scoring["receiver_half_size_m"] if scoring else None,
            floor_m=scoring["receiver_floor_m"] if scoring else None,
            inner_sections=scoring.get("receiver_sections") if scoring else None,
            envelope_cache=envelope_cache,
        )
        self._last_placement_result = (sig, checks)
        return checks


class Task(WaterDispenserTask):
    _measured_delivery = True
    dispenser_model = MeasuredWaterDispenserModel
    subtask_points = {"water_received": 20, "fill_stopped": 40, "cup_delivered": 20}

    def _reset_process(self, seed):
        super()._reset_process(seed)
        self._score_history = {"water_received": False, "fill_stopped": False}
        self._latched_terminal = None
        self._saw_substep_events = False
        self._last_placement_result = None
        self._placement_envelopes = (
            {} if getattr(self, "_sample_config", self.config) is not self.config else None
        )

    def _read_substep_delivery_state(self, scene, dt, sim_time_s):
        names = (self._sample_config.work_ids[0], self._sample_config.destination_ids[0])
        if hasattr(scene, "read_substep_state"):
            return scene.read_substep_state(names, dt, sim_time_s)
        robot = getattr(scene, "_substep_robot_contacts", None)
        loader = getattr(scene, "loader", None)
        offset = getattr(loader, "offset", (0.0, 0.0, 0.0))
        has_offset = bool(offset[0] or offset[1] or offset[2])
        entities = {}
        for name in names:
            try:
                obj = scene.get(name)
            except KeyError:
                return None
            if obj is None:
                return None
            if hasattr(obj, "read_substep_state"):
                ent = obj.read_substep_state(dt, robot)
            elif hasattr(obj, "get_state"):
                ent = obj.get_state(robot)
            else:
                return None
            if has_offset and "position" in ent:
                pos = ent["position"]
                ent = {
                    **ent,
                    "position": [pos[0] - offset[0], pos[1] - offset[1], pos[2] - offset[2]],
                }
            entities[name] = ent
        return {"sim_time_s": sim_time_s, "entities": entities}

    def _substep_delivery_sample(self, state):
        name = self._sample_config.work_ids[0]
        destination = self._sample_config.destination_ids[0]
        obj = state["entities"][name]
        vessel = self.vessel_geometry(name)
        scoring = self._delivery_scoring
        if vessel.get("shape") == "cylinder":
            capacity = min(
                self.model.overflow,
                cylindrical_retained_capacity_ml(
                    obj["rotation"],
                    radius=vessel["inner_radius_m"],
                    height=vessel["rim_m"] - vessel["floor_m"],
                ),
            )
        else:
            capacity = min(
                self.model.overflow,
                retained_capacity_ml(obj["rotation"], half=(0.016, 0.016, 0.018)),
            )
        checks = self._placement_evidence(state, name, destination, scoring)
        if not scoring:
            dest = state["entities"][destination]
            p, center = obj["position"], dest["position"]
            extent = obj.get("extents", obj["half_size"])
            checks = dict(
                checks,
                inside=bool(
                    all(abs(p[j] - center[j]) + extent[j] < dest["half_size"][j] for j in (0, 1))
                    and abs(p[2] - extent[2] - dest["floor_z"]) < 0.012
                    and not obj.get("grasped", False)
                    and sqrt(sum(v * v for v in obj["velocity"])) < 0.08
                ),
            )
        self._delivery_checks = {name: checks}
        self._score_sample = {
            "items": [dict(delivered=placement_ready(checks), capacity_ml=capacity)]
        }
        return self._score_sample

    def step_substep_events(self, scene, dt, sim_time_s):
        self._saw_substep_events = True
        if getattr(self, "_latched_terminal", None) is not None:
            return
        # Recovery before the next observation must not erase a lost cup.
        if (
            not self.model.failure
            and check_substep_min_z(scene, self._sample_config.work_ids, 0.65, dt) is not None
        ):
            self.model.failure = "object_lost"
            self.since = None
            return
        if self.config.get("water_dispenser") is None or self.model.failure:
            if self.model.failure:
                self.since = None
            return
        model = self.model
        volume = model.items[0]["volume"]
        epsilon = model.volume_epsilon_ml
        history = self.__dict__.setdefault(
            "_score_history", {"water_received": False, "fill_stopped": False}
        )
        if model.started and isfinite(volume) and volume > epsilon:
            history["water_received"] = True
        fill_ready = (
            isfinite(volume)
            and model.minimum - epsilon <= volume <= model.maximum + epsilon
            and model.valid_stop
            and not model.on
            and model.flow == 0.0
        )
        if not fill_ready:
            self.since = None
            return
        sub_state = self._read_substep_delivery_state(scene, dt, sim_time_s)
        if sub_state is None:
            return
        name = self._sample_config.work_ids[0]
        destination = self._sample_config.destination_ids[0]
        cup = sub_state["entities"][name]
        if history["fill_stopped"] and (
            cup.get("grasped", False)
            or (cup.get("support_contact_n") or {}).get(destination, 0.0) <= 0.01
        ):
            self.since = None
            return
        sample = self._substep_delivery_sample(sub_state)
        capacity = sample["items"][0]["capacity_ml"]
        retained = isfinite(capacity) and volume <= capacity + epsilon
        if retained:
            history["fill_stopped"] = True
        ready = model.ready(sample) and (
            self._sample_config.variant != 3 or sample.get("cleared", False)
        )
        if not ready:
            self.since = None
            return
        if self.since is None:
            self.since = sim_time_s
        if sim_time_s - self.since >= self._sample_config.required_dwell_s - 1e-8:
            self._latched_terminal = self._build_scored_result(
                TaskResult(TaskStatus.SUCCESS, "process_complete"), sub_state
            )

    def begin_score_window(self, length):
        if getattr(self, "_latched_terminal", None) is not None:
            return None
        model = self.model
        if model.failure:
            return ScoreWindow(
                self, length, lambda _scene, _dt, _now: None, self._reduce_failure_window
            )
        has_dispenser = self.config.get("water_dispenser") is not None
        work_ids = self._sample_config.work_ids
        volume = model.items[0]["volume"]
        epsilon = getattr(model, "volume_epsilon_ml", 0.0)
        fill_ready = (
            has_dispenser
            and isfinite(volume)
            and model.minimum - epsilon <= volume <= model.maximum + epsilon
            and model.valid_stop
            and not model.on
            and model.flow == 0.0
        )

        def read_min_z(scene, dt, now):
            if not hasattr(scene, "get") and hasattr(scene, "read_substep_state"):
                sub = scene.read_substep_state(work_ids, dt, now)
                if sub is None:
                    return None
                return min(sub["entities"][wid]["position"][2] for wid in work_ids)
            min_z = None
            for wid in work_ids:
                pos = substep_local_position(scene, wid, dt)
                if pos is not None and (min_z is None or pos[2] < min_z):
                    min_z = pos[2]
            return min_z

        if not fill_ready:
            return ScoreWindow(self, length, read_min_z, self._reduce_pre_fill_window)

        names = (work_ids[0], self._sample_config.destination_ids[0])

        def observe_delivery(scene, dt, now):
            if hasattr(scene, "read_substep_state"):
                sub_state = scene.read_substep_state(names, dt, now)
                if sub_state is None:
                    min_z = read_min_z(scene, dt, now) if hasattr(scene, "get") else None
                elif len(work_ids) == 1:
                    objs = getattr(scene, "objects", None)
                    obj = objs.get(work_ids[0]) if isinstance(objs, dict) else None
                    min_z = (
                        None
                        if obj is not None and getattr(obj, "body", True) is None
                        else sub_state["entities"][work_ids[0]]["position"][2]
                    )
                else:
                    min_z = read_min_z(scene, dt, now)
                return (now, min_z, sub_state)
            return (
                now,
                read_min_z(scene, dt, now),
                self._read_substep_delivery_state(scene, dt, now),
            )

        return ScoreWindow(self, length, observe_delivery, self._reduce_delivery_window)

    def _reduce_failure_window(self, frames, dt):
        self._saw_substep_events = True
        if getattr(self, "_latched_terminal", None) is not None:
            return
        if self.model.failure:
            self.since = None

    def _reduce_pre_fill_window(self, frames, dt):
        self._saw_substep_events = True
        if getattr(self, "_latched_terminal", None) is not None:
            return
        if self.model.failure:
            self.since = None
            return
        z_vals = np.fromiter(
            (np.inf if z is None else float(z) for z in frames),
            dtype=np.float64,
            count=len(frames),
        )
        dropped = np.flatnonzero(z_vals < 0.65)
        drop_idx = int(dropped[0]) if dropped.size else None
        if drop_idx == 0:
            self.model.failure = "object_lost"
            self.since = None
            return
        if self.config.get("water_dispenser") is not None:
            model = self.model
            volume = model.items[0]["volume"]
            epsilon = model.volume_epsilon_ml
            history = self.__dict__.setdefault(
                "_score_history", {"water_received": False, "fill_stopped": False}
            )
            if model.started and isfinite(volume) and volume > epsilon:
                history["water_received"] = True
            self.since = None
        if drop_idx is not None:
            self.model.failure = "object_lost"
            self.since = None

    def _reduce_delivery_window(self, frames, dt):
        self._saw_substep_events = True
        if getattr(self, "_latched_terminal", None) is not None:
            return
        model = self.model
        if model.failure:
            self.since = None
            return
        z_vals = np.fromiter(
            (np.inf if z is None else float(z) for _, z, _ in frames),
            dtype=np.float64,
            count=len(frames),
        )
        dropped = np.flatnonzero(z_vals < 0.65)
        drop_idx = int(dropped[0]) if dropped.size else None
        limit = drop_idx if drop_idx is not None else len(frames)
        if limit == 0:
            model.failure = "object_lost"
            self.since = None
            return
        volume = model.items[0]["volume"]
        epsilon = model.volume_epsilon_ml
        history = self.__dict__.setdefault(
            "_score_history", {"water_received": False, "fill_stopped": False}
        )
        if model.started and isfinite(volume) and volume > epsilon:
            history["water_received"] = True
        name = self._sample_config.work_ids[0]
        destination = self._sample_config.destination_ids[0]
        active = frames[:limit]
        supports = np.fromiter(
            (
                0.0
                if s is None or s["entities"][name].get("grasped", False)
                else float(
                    (s["entities"][name].get("support_contact_n") or {}).get(destination, 0.0)
                )
                for _, _, s in active
            ),
            dtype=np.float64,
            count=limit,
        )
        fast_reject = (supports <= 0.01).tolist()
        if history["fill_stopped"] and all(fast_reject):
            if any(s is not None for _, _, s in active):
                self.since = None
        else:
            for (now, _, sub_state), rejected in zip(active, fast_reject, strict=True):
                if sub_state is None:
                    continue
                if history["fill_stopped"] and rejected:
                    self.since = None
                    continue
                sample = self._substep_delivery_sample(sub_state)
                capacity = sample["items"][0]["capacity_ml"]
                retained = isfinite(capacity) and volume <= capacity + epsilon
                if retained:
                    history["fill_stopped"] = True
                ready = model.ready(sample) and (
                    self._sample_config.variant != 3 or sample.get("cleared", False)
                )
                if not ready:
                    self.since = None
                    continue
                if self.since is None:
                    self.since = now
                if now - self.since >= self._sample_config.required_dwell_s - 1e-8:
                    self._latched_terminal = self._build_scored_result(
                        TaskResult(TaskStatus.SUCCESS, "process_complete"), sub_state
                    )
                    return
        if drop_idx is not None:
            model.failure = "object_lost"
            self.since = None

    def _completion_sample(self, state):
        # The liquid model advances before physics. Scoring must use the same
        # post-physics capacity as overall completion, not model.last_sample.
        if (
            self.model.__class__ is MeasuredWaterDispenserModel
            and self._sample_config.variant == 1
            and getattr(self.sample, "__func__", None) is WaterDispenserTask.sample
        ):
            name = self._sample_config.work_ids[0]
            destination = self._sample_config.destination_ids[0]
            vessel = self.vessel_geometry(name)
            scoring = self._delivery_scoring
            if scoring and vessel.get("shape") == "cylinder":
                checks = self._placement_evidence(state, name, destination, scoring)
                self._delivery_checks = {name: checks}
                capacity = cylindrical_retained_capacity_ml(
                    state["entities"][name]["rotation"],
                    radius=vessel["inner_radius_m"],
                    height=vessel["rim_m"] - vessel["floor_m"],
                )
                self._score_sample = {
                    "items": [
                        dict(
                            delivered=placement_ready(checks),
                            capacity_ml=min(self.model.overflow, capacity),
                        )
                    ]
                }
                return self._score_sample
        sample = super()._completion_sample(state)
        if self.config.get("water_dispenser") is not None:
            self._score_sample = sample
        return sample

    def _build_scored_result(self, result, state):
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

    def evaluate(self, state):
        latched = getattr(self, "_latched_terminal", None)
        if latched is not None:
            return latched
        result = super().evaluate(state)
        if self.config.get("water_dispenser") is None:
            if getattr(self, "_saw_substep_events", False) and result.status != TaskStatus.RUNNING:
                self._latched_terminal = result
            return result
        scored = self._build_scored_result(result, state)
        if getattr(self, "_saw_substep_events", False) and scored.status != TaskStatus.RUNNING:
            self._latched_terminal = scored
        return scored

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
        self._latched_terminal = None
        self._saw_substep_events = False
        self._last_placement_result = None
        super().sample_episode(seed)
        self.dispenser_offset = (0.0, 0.0)
        self.dispenser_yaw = 0.0
        self.dispenser_transfer_height = None
        self._spill_patch_position = None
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
                (
                    not isinstance(v, (int, float, np.integer, np.floating))
                    or isinstance(v, (bool, np.bool_))
                )
                or not isfinite(v)
                or not 0 <= v <= 0.02
                for v in bounds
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
                try:
                    as_float(yaw, "yaw_rad")
                except ValueError:
                    raise ValueError("dispenser layout yaw_rad must be finite") from None
                height = layout.get("cup_transfer_height_m")
                if height is not None:
                    try:
                        as_float(height, "cup_transfer_height_m", positive=True)
                    except ValueError:
                        raise ValueError(
                            "cup_transfer_height_m must be positive and finite"
                        ) from None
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
            (
                not isinstance(yaw_bound, (int, float, np.integer, np.floating))
                or isinstance(yaw_bound, (bool, np.bool_))
            )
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
        # The outlet is stationary during the episode. Resolve the patch's
        # authored height and sampled XY once for all subsequent camera frames.
        patch = next(
            p for p in self.declared_parameters("flow_display")["parts"] if p["name"] == "patch"
        )
        self._spill_patch_position = (*self.config.flow_origin_m[:2], patch["position"][2])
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
            or any(
                (
                    not isinstance(value, (int, float, np.integer, np.floating))
                    or isinstance(value, (bool, np.bool_))
                )
                or not isfinite(value)
                for value in position
            )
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

    def visual_commands(self):
        commands = super().visual_commands()
        if self._spill_patch_position is None:
            return commands
        return tuple(
            replace(c, translation=self._spill_patch_position)
            if c.entity_id == "flow_display" and c.part_id == "patch"
            else c
            for c in commands
        )

    task_id = "F-DEV-01"
    instruction = instruction_template("F-DEV-01")

    @property
    def _language_enabled(self):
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
