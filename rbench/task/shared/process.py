from copy import deepcopy
from math import exp, hypot, isfinite, sqrt
from types import SimpleNamespace

from omegaconf import OmegaConf

from rbench.env.scene.scene_types import VisualCommand, configured_entities
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus

__all__ = ["ProcessModel", "ProcessTask"]

# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).


class ProcessModel:
    def __init__(self, kind, count=1, rate=1.0, seed=0):
        if (
            kind not in {"thermal", "incubate", "roll"}
            or count not in (1, 2)
            or not isfinite(rate)
            or rate <= 0
        ):
            raise ValueError("invalid process kind/count/rate")
        if kind in {"thermal", "incubate"} and count != 1:
            raise ValueError("thermal/incubate require one sample")
        self.kind, self.rate = kind, rate
        self.time, self.failure = 0.0, ""
        self.on, self.presses, self.plate_temp = False, 0, 170.0
        self.items = [
            dict(
                temp=65.0,
                cook=0.22 if i == 0 else 0.48,
                burn=0.0,
                age=8.0 if i == 0 else 24.0,
                bond=0.0,
                pressed=0.0,
                soften=0.0,
                damage=0.0,
            )
            for i in range(count)
        ]
        if seed % 2 and count == 2:
            self.items.reverse()
        if kind in {"thermal", "incubate"}:
            self.items[0]["temp"] = 20.0 if kind == "thermal" else 25.0
        self.processed = False
        self.substrate, self.product, self.degraded = 1.0, 0.0, 0.0

    def advance(self, dt, sample):
        if not isfinite(dt) or dt <= 0:
            raise ValueError("process dt must be positive")
        if self.failure:
            return
        self.time += dt
        h = dt * self.rate
        for button in sample.get("presses", ()):
            self.on = button == 0
            self.presses += 1
        for s, o in zip(self.items, sample["items"], strict=True):
            if self.kind == "thermal":
                target, k = (120.0, 0.035) if o["heating_zone"] else (20.0, 0.04)
                s["temp"] = target + (s["temp"] - target) * exp(-k * h)
                self.processed |= s["temp"] >= 75.0
                if s["temp"] >= 100:
                    self.failure = "overheated"
            elif self.kind == "incubate":
                hot, cold = o["source_contact"], o["destination_contact"]
                target, k = (82.0, 0.14) if hot else (12.0, 0.22) if cold else (25.0, 0.035)
                s["temp"] = target + (s["temp"] - target) * exp(-k * dt)
                k1, k2 = (
                    (0.10 * self.rate, 0.016 * self.rate) if s["temp"] > 40 else (0.001, 0.0002)
                )
                a, b = (
                    min(self.substrate, k1 * self.substrate * dt),
                    min(self.product, k2 * self.product * dt),
                )
                self.substrate -= a
                self.product += a - b
                self.degraded += b
                if self.degraded > 0.42:
                    self.failure = "sample_degraded"
            if o["p"][2] < (0.65 if self.kind in {"thermal", "incubate"} else 0.60):
                self.failure = "object_lost"

    def ready(self, sample):
        if self.failure:
            return False
        delivered = all(o["delivered"] for o in sample["items"])
        if self.kind == "thermal":
            if delivered:
                if not self.processed:
                    self.failure = "underprocessed"
                elif not 40 <= self.items[0]["temp"] <= 55:
                    self.failure = "unsafe_temperature"
            return delivered and not self.failure
        if self.kind == "roll":
            return delivered
        return delivered and self.product >= 0.58 and self.items[0]["temp"] <= 32

    def observe(self):
        return {
            "kind": self.kind,
            "time_s": self.time,
            "on": self.on,
            "press_count": self.presses,
            "plate_temp": self.plate_temp,
            "items": deepcopy(self.items),
            "processed": self.processed,
            "substrate": self.substrate,
            "product": self.product,
            "degraded": self.degraded,
            "failure": self.failure,
        }


class ProcessTask(BaseTask):
    def expert_condition(self, name, state, context, condition):
        if name == "work_delivered":
            return self.sample(state)["items"][condition["index"]]["delivered"]
        if name == "work_value":
            value = state["process"]["items"][condition["index"]][condition["metric"]]
            return ("min" not in condition or value >= condition["min"]) and (
                "max" not in condition or value <= condition["max"]
            )
        return super().expert_condition(name, state, context, condition)

    def expert_targets(self, selector, state, completed, context):
        if selector != "workpieces":
            return super().expert_targets(selector, state, completed, context)
        indexes = list(range(len(self.config.work_ids)))
        if self.config.process_kind == "leak":
            items = state["process"]["items"]
            indexes.sort(key=lambda i: items[i]["wet"], reverse=True)
        return [
            dict(
                key=self.config.work_ids[i],
                object_id=self.config.work_ids[i],
                target_id=self.config.destination_ids[i],
                index=i,
            )
            for i in indexes
        ], True

    config_fields = frozenset(
        (
            "button_ids",
            "cover_ids",
            "destination_ids",
            "entities",
            "lid_id",
            "parking_id",
            "pickup_jitter_m",
            "process_kind",
            "process_rate",
            "required_dwell_s",
            "source_ids",
            "timeout_s",
            "variant",
            "visual_hz",
            "work_ids",
        )
    )

    def validate_config(self):
        super().validate_config()
        ids = {e["entity_id"] for e in self.config.entities}
        if len(self.config.destination_ids) != len(self.config.work_ids) or any(
            n not in ids
            for n in (
                *self.config.work_ids,
                *self.config.destination_ids,
                *self.config.source_ids,
                *self.config.button_ids,
            )
        ):
            raise ValueError("process IDs must reference matching declared work/destinations")
        if (
            self.config.variant not in (1, 2, 3)
            or not 1 <= self.config.visual_hz <= 500
            or 500 % self.config.visual_hz
        ):
            raise ValueError("invalid process variant/visual frequency")
        if self.config.variant == 3 and not {"blocker", self.config.parking_id} <= ids:
            raise ValueError("obstructed process requires blocker and parking pad")
        if not isfinite(self.config.process_rate):
            raise ValueError("process rate must be finite")

    def create_model(self, seed=0):
        return ProcessModel(
            self.config.process_kind, len(self.config.work_ids), self.config.process_rate, seed
        )

    def __init__(self, config):
        self.config, self.sampled = config, {}
        self.begin_episode(self.configured_seed)
        self.definitions = configured_entities(self.task_id, self.config.entities)
        self._declared_vessels = (
            {
                entity.entity_id: entity.parameters.get("liquid_vessel", {})
                for entity in self.definitions
            }
            if OmegaConf.is_config(config) and OmegaConf.is_readonly(config)
            else {}
        )
        self._sample_config = config
        if OmegaConf.is_config(config) and OmegaConf.is_readonly(config):
            self._sample_config = SimpleNamespace(
                work_ids=tuple(config.work_ids),
                destination_ids=tuple(config.destination_ids),
                source_ids=tuple(config.source_ids),
                button_ids=tuple(config.button_ids),
                process_kind=config.process_kind,
                variant=config.variant,
                parking_id=config.get("parking_id"),
            )
        self._reset_process(self.configured_seed)

    def vessel_geometry(self, entity_id):
        # Reuse resolved declarations for immutable runtime configurations.
        if entity_id in self._declared_vessels:
            return self._declared_vessels[entity_id]
        entity = next(e for e in self.config.entities if e["entity_id"] == entity_id)
        return entity["parameters"].get("liquid_vessel", {})

    def _reset_process(self, seed):
        self.model = self.create_model(seed)
        self.since, self.visual_tick = None, -1
        self.armed = {name: True for name in self.config.button_ids}

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)

    def reset(self, context, rng):
        self._reset_process(getattr(self, "episode_seed", 0))
        dx, dy = self.config.pickup_jitter_m
        for name, e in context.entity_specs.items():
            if e.role == "movable":
                p = e.position
                context.set_initial_pose(
                    name, (p[0] + rng.uniform(-dx, dx), p[1] + rng.uniform(-dy, dy), p[2])
                )
            elif e.role == "mechanism":
                context.set_initial_pose(name, e.position)

    def sample_episode(self, seed):
        self.begin_episode(seed)
        self.definitions = configured_entities(self.task_id, self.config.entities)

    def sample(self, state, *, detect_presses=False):
        config = self._sample_config
        entities = state["entities"]
        items = []
        for i, name in enumerate(config.work_ids):
            target_id = config.destination_ids[i]
            obj, dest = entities[name], entities[target_id]
            p, center = obj["position"], dest["position"]
            contacts = obj.get("support_contact_n", {})
            target_contact = contacts.get(target_id, 0) > 0.01
            destination_contact = any(contacts.get(n, 0) > 0.01 for n in config.destination_ids)
            source_contact = any(contacts.get(n, 0) > 0.01 for n in config.source_ids)
            force = obj.get("contact_force_n") or {}
            speed = sqrt(sum(v * v for v in obj["velocity"]))
            delivered = (
                hypot(p[0] - center[0], p[1] - center[1]) < 0.035
                and p[2] < 0.875
                and speed < 0.06
                and target_contact
            )
            if config.process_kind == "thermal":
                extent = obj.get("extents", obj["half_size"])
                delivered = (
                    all(abs(p[j] - center[j]) + extent[j] < dest["half_size"][j] for j in (0, 1))
                    and abs(p[2] - extent[2] - dest["floor_z"]) < 0.012
                    and not obj["grasped"]
                    and speed < 0.08
                )
            elif config.process_kind == "incubate":
                delivered = (
                    hypot(p[0] - center[0], p[1] - center[1]) < 0.027
                    and abs(p[2] - 0.02 - dest["floor_z"]) < 0.025
                    and not obj["grasped"]
                    and speed < 0.05
                )
            cover_removed = False
            items.append(
                dict(
                    p=p,
                    cover_removed=cover_removed,
                    source_contact=source_contact,
                    destination_contact=destination_contact,
                    press_contact=max(force.get("left_finger_n", 0), force.get("right_finger_n", 0))
                    > 0.1,
                    delivered=delivered,
                    heating_zone=abs(p[0] - 0.08) < 0.045
                    and abs(p[1] + 0.22) < 0.045
                    and p[2] < 0.85,
                )
            )
        sample = {"items": items, "presses": []}
        for i, name in enumerate(config.button_ids if detect_presses else ()):
            button = entities[name]
            q = button["displacement_m"]
            if q < 0.003:
                self.armed[name] = True
            force = button.get("contact_force_n") or {}
            if (
                q > 0.006
                and max(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) > 0.1
                and self.armed[name]
            ):
                sample["presses"].append(i)
                self.armed[name] = False
        if config.variant == 3:
            p, center = (
                entities["blocker"]["position"],
                entities[config.parking_id]["position"],
            )
            sample["cleared"] = hypot(p[0] - center[0], p[1] - center[1]) < 0.05 and p[2] < 0.88
        return sample

    def update(self, state, dt):
        self.model.advance(dt, self.sample(state, detect_presses=True))
        tick = int(self.model.time * self.config.visual_hz + 1e-8)
        if tick == self.visual_tick:
            return ()
        self.visual_tick = tick
        return self.visual_commands()

    def visual_commands(self):
        commands = []
        kind = self.config.process_kind
        for i, (name, s) in enumerate(zip(self.config.work_ids, self.model.items, strict=True)):
            if kind == "thermal":
                h = max(0, min(1, (s["temp"] - 20) / 80))
                commands.append(
                    VisualCommand(name, color=(0.35 + 0.65 * h, 0.35 - 0.25 * h, 0.4 - 0.35 * h))
                )
            elif kind == "incubate":
                params = next(
                    e["parameters"] for e in self.config.entities if e["entity_id"] == name
                )
                indicators = params.get("temperature_indicator_parts", ())
                if indicators:
                    for indicator in indicators:
                        active = max(
                            0.0, min(1.0, (s["temp"] - indicator["threshold_c"] + 1.0) / 2.0)
                        )
                        commands.append(
                            VisualCommand(
                                name,
                                indicator["part"],
                                color=(
                                    0.03 + 0.12 * active,
                                    0.03 + 0.77 * active,
                                    0.03 + 0.08 * active,
                                ),
                            )
                        )
                    continue
                h = max(0, min(1, (s["temp"] - 12) / 70))
                commands.append(
                    VisualCommand(
                        name,
                        color=tuple(
                            a * (1 - h) + b * h
                            for a, b in zip((0.08, 0.35, 0.95), (0.98, 0.22, 0.04), strict=True)
                        ),
                    )
                )
        return tuple(commands)

    def _completion_sample(self, state):
        return self.sample(state)

    def evaluate(self, state):
        sample = self._completion_sample(state)
        ready = self.model.ready(sample) and (self.config.variant != 3 or sample["cleared"])
        if self.model.failure:
            return TaskResult(TaskStatus.FAILURE, self.model.failure)
        if not ready:
            self.since = None
        elif self.since is None:
            self.since = state["sim_time_s"]
        if (
            self.since is not None
            and state["sim_time_s"] - self.since >= self.config.required_dwell_s - 1e-8
        ):
            return TaskResult(TaskStatus.SUCCESS, "process_complete")
        return TaskResult(TaskStatus.RUNNING, metrics={"process_time_s": self.model.time})

    def state_fields(self):
        return {"process": self.model.observe()}

    def video_labels(self, state):
        s = state["process"]
        lines = [
            f"{self.task_id} t={state['sim_time_s']:.2f}s | {s['kind']} | on={s['on']} presses={s['press_count']}"
        ]
        for name, item in zip(self.config.work_ids, s["items"], strict=True):
            if s["kind"] == "roll":
                obj = state["entities"][name]
                text = f"x={obj['position'][0]:.3f}m vx={obj['velocity'][0]:.3f}m/s"
            else:
                text = f"T={item['temp']:.1f} C"
            lines.append(f"{name}: {text}")
        if s["kind"] == "incubate":
            lines.append(
                f"substrate={s['substrate']:.3f} product={s['product']:.3f} degraded={s['degraded']:.3f}"
            )
        elif s["kind"] == "thermal":
            lines.append(
                f"Processed={s['processed']} | heat >=75 C, damage >=100 C, release 40-55 C"
            )
        return tuple(lines)
