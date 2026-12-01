from math import asin, exp, hypot, isfinite, pi, sqrt

from rbench.env.scene.scene_types import RaySpec, VisualCommand
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.process import ProcessTask as ProcessTask

__all__ = [
    "LiquidModel",
    "LiquidTask",
    "cylindrical_retained_capacity_ml",
    "ray_enters_cup",
    "ray_enters_cylinder",
    "retained_capacity_ml",
]


def _copy_sample(sample):
    """Fast structural copy of a liquid task sample dict (avoids copy.deepcopy overhead)."""
    if not sample:
        return {}
    out = dict(sample)
    items = sample.get("items")
    if items is not None:
        out["items"] = [dict(item) for item in items]
    presses = sample.get("presses")
    if presses is not None:
        out["presses"] = list(presses)
    for key in ("flow_start", "flow_end"):
        val = sample.get(key)
        if val is not None:
            out[key] = list(val)
    for key in ("ray", "delivery_diagnostics"):
        val = sample.get(key)
        if isinstance(val, dict):
            out[key] = dict(val)
    return out


# Episode setup and measured placement shared by continuous-world tasks.


# Copyright 2026 The RPent Authors.
# Licensed under the Apache License, Version 2.0 (see repository LICENSE).


def cylindrical_retained_capacity_ml(rotation, *, radius, height):
    """Volume below the lowest rim of a tilted, open cylindrical cavity."""
    nz = rotation[2][2]
    if nz <= 1e-8:
        return 0.0
    slope = sqrt(rotation[2][0] ** 2 + rotation[2][1] ** 2) / nz
    full = pi * radius**2 * height
    if slope < 1e-10:
        return full * 1e6
    limit = max(-radius, min(radius, height / slope - radius))
    root = sqrt(max(0, radius**2 - limit**2))
    area = limit * root + radius**2 * (asin(limit / radius) + pi / 2)
    volume = (height - radius * slope) * area + slope * 2 / 3 * root**3
    return max(0.0, min(full, volume)) * 1e6


def ray_enters_cylinder(start, center, rotation, *, radius, rim):
    """Test the descending supply ray against the actual circular opening."""
    origin = [sum(rotation[j][i] * (start[j] - center[j]) for j in range(3)) for i in range(3)]
    direction = [-v for v in rotation[2]]
    if direction[2] >= -1e-8:
        return False
    distance = (rim - origin[2]) / direction[2]
    x, y = [origin[i] + distance * direction[i] for i in (0, 1)]
    return distance >= 0 and x * x + y * y < radius * radius


def ray_enters_cup(start, center, rotation, *, half=(0.024, 0.024, 0.021), bottom=-0.014):
    origin = [sum(rotation[j][i] * (start[j] - center[j]) for j in range(3)) for i in range(3)]
    direction = [-v for v in rotation[2]]
    if direction[2] >= -1e-8:
        return False
    distance = (bottom + 2 * half[2] - origin[2]) / direction[2]
    point = [origin[i] + distance * direction[i] for i in range(3)]
    return distance >= 0 and abs(point[0]) < half[0] and abs(point[1]) < half[1]


def retained_capacity_ml(rotation, resolution=16, *, half=(0.024, 0.024, 0.021)):
    normal = rotation[2]
    if normal[2] <= 0:
        return 0.0
    axis = max(range(3), key=lambda i: abs(normal[i]))
    others = [i for i in range(3) if i != axis]
    rim = half[2] * normal[2] - half[0] * abs(normal[0]) - half[1] * abs(normal[1])
    projection = half[0] * abs(normal[0]) + half[1] * abs(normal[1])
    if axis == 2 and projection <= half[2] * normal[2]:
        return 4 * half[0] * half[1] * (2 * half[2] - projection / normal[2]) * 1e6
    total = 0.0
    for a in range(resolution):
        for b in range(resolution):
            offset = sum(
                ((index + 0.5) / resolution * 2 * half[i] - half[i]) * normal[i]
                for index, i in zip((a, b), others, strict=True)
            )
            total += max(0, min(2 * half[axis], (rim - offset) / abs(normal[axis]) + half[axis]))
    return total * 4 * half[others[0]] * half[others[1]] / resolution**2 * 1e6


class LiquidModel:
    def __init__(self, kind, count=1, rate=1.0, seed=0):
        if kind not in {"fill", "leak"} or count not in (1, 2):
            raise ValueError("invalid liquid kind/count")
        if not isfinite(rate) or rate <= 0 or (kind == "fill" and count != 1):
            raise ValueError("invalid liquid rate/count")
        self.kind, self.rate = kind, rate
        self.time, self.failure = 0.0, ""
        self.on, self.presses = kind in {"leak", "fill"}, 0
        self.items = [dict(volume=0.0, wet=0.0) for _ in range(count)]
        self.targets = [50 + 15 * i for i in range(count)]
        self.flow, self.total_out, self.spill = 0.0, 0.0, 0.0
        self.pool, self.caught, self.absorbed, self.radius = 0.0, 0.0, 0.0, 0.012
        self.last_sample = {}

    def advance(self, dt, sample):
        if not isfinite(dt) or dt <= 0:
            raise ValueError("liquid dt must be positive")
        if self.failure:
            return
        self.time += dt
        self.last_sample = _copy_sample(sample)
        h = dt * self.rate
        for button in sample.get("presses", ()):
            self.on = button == 0
            self.presses += 1
        if self.kind == "fill":
            amount = min(1.2 * h, max(0.0, 36 - self.total_out))
            self.flow = 1.2 * self.rate if self.total_out < 36 - 1e-8 else 0.0
            self.total_out += amount
            self.on = self.total_out < 36 - 1e-8
            obj = sample["items"][0]
            p = obj["p"]
            aligned = (
                sample["receiver"] == 0
                and abs(p[0] - 0.08) < 0.016
                and abs(p[1] + 0.22) < 0.016
                and p[2] < 0.88
                and obj["upright"] > 0.94
            )
            if aligned:
                kept = min(amount, 30 - self.items[0]["volume"])
                self.items[0]["volume"] += kept
                self.spill += amount - kept
                if self.items[0]["volume"] >= 30 - 1e-8:
                    self.failure = "overflow"
            else:
                self.spill += amount
            lost = max(0, self.items[0]["volume"] - obj["capacity_ml"])
            self.items[0]["volume"] -= lost
            self.spill += lost
            if lost > 1e-8:
                self.failure = self.failure or "spilled"
            if self.items[0]["volume"] + 36 - self.total_out < 22 - 1e-8:
                self.failure = self.failure or "insufficient_supply"
        else:
            desired = 2 if self.on else 0
            decay = 0.35
            self.flow = desired + (self.flow - desired) * exp(-h / decay)
            amount = self.flow * h
            self.total_out += amount
            if sample["caught"]:
                kept = min(amount, max(0, 90 - self.caught))
                self.caught += kept
                self.pool += amount - kept
            else:
                self.pool += amount
            lost = max(0, self.caught - sample["catch_capacity_ml"])
            self.caught -= lost
            self.spill += lost
            radius = sqrt(max(self.pool, 0) * 1e-6 / (pi * 0.0012))
            self.radius += (radius - self.radius) * (1 - exp(-h / 5))
            for s, obj in zip(self.items, sample["items"], strict=True):
                if obj["p"][2] < 0.85 and obj["distance_to_leak"] < self.radius + 0.023:
                    water = min(self.pool, 0.25 * h)
                    self.pool -= water
                    self.absorbed += water
                    s["wet"] += water / 2.5
                if s["wet"] > 1:
                    self.failure = "quality_failure"
        if any(o["p"][2] < (0.65 if self.kind == "fill" else 0.60) for o in sample["items"]):
            self.failure = "object_lost"

    def ready(self, sample):
        if self.failure:
            return False
        delivered = all(o["delivered"] for o in sample["items"])
        if self.kind == "fill":
            if delivered:
                if not 22 <= self.items[0]["volume"] <= 26:
                    self.failure = "incorrect_fill"
                elif sample["items"][0]["upright"] < 0.94:
                    self.failure = "spilled"
            return delivered and not self.failure
        return delivered and not self.on and sample["caught"]

    def observe(self):
        return {
            "kind": self.kind,
            "time_s": self.time,
            "on": self.on,
            "press_count": self.presses,
            "items": [dict(item) for item in self.items],
            "targets_ml": self.targets[:],
            "flow_ml_s": self.flow,
            "total_out_ml": self.total_out,
            "spill_ml": self.spill,
            "pool_ml": self.pool,
            "caught_ml": self.caught,
            "absorbed_ml": self.absorbed,
            "radius_m": self.radius,
            "geometry": _copy_sample(self.last_sample),
            "failure": self.failure,
            "balance_error_ml": self.total_out
            - self.spill
            - self.pool
            - self.caught
            - self.absorbed
            - sum(s["volume"] for s in self.items),
        }


class LiquidTask(ProcessTask):
    def has_catch_vessel(self):
        return True

    config_fields = frozenset(
        (
            "button_ids",
            "catch_id",
            "catchsite_id",
            "destination_ids",
            "entities",
            "flow_origin_m",
            "lid_id",
            "parking_id",
            "pickup_jitter_m",
            "process_kind",
            "process_rate",
            "required_dwell_s",
            "source_ids",
            "station_id",
            "timeout_s",
            "variant",
            "visual_hz",
            "work_ids",
        )
    )

    def create_model(self, seed=0):
        return LiquidModel(
            self.config.process_kind,
            len(self.config.work_ids),
            self.config.process_rate,
            seed,
        )

    def validate_config(self):
        super().validate_config()
        RaySpec("supply", self.config.flow_origin_m)
        ids = {e["entity_id"] for e in self.config.entities}
        if self.config.process_kind not in {"fill", "leak"}:
            raise ValueError("liquid task requires fill/leak")
        if self.config.process_kind != "fill" and len(self.config.button_ids) != 2:
            raise ValueError("controlled supply requires on/off buttons")
        needed = (
            {self.config.catch_id, self.config.catchsite_id}
            if self.config.process_kind == "leak"
            else set()
        )
        if not needed <= ids:
            raise ValueError("liquid fixture IDs must reference declared entities")

    def build_scene(self, builder):
        super().build_scene(builder)
        builder.add_ray(RaySpec("supply", self.config.flow_origin_m))

    def sample(self, state, *, detect_presses=False):
        result = super().sample(state, detect_presses=detect_presses)
        kind = self.config.process_kind
        entities = state["entities"]
        ray = state["rays"]["supply"]
        origin, end = self.config.flow_origin_m, list(ray["position"])
        half = (0.016, 0.016, 0.018) if kind == "fill" else (0.024, 0.024, 0.021)
        bottom = -0.016 if kind == "fill" else -0.014
        receiver, caught = -1, False
        for i, (name, sample) in enumerate(zip(self.config.work_ids, result["items"], strict=True)):
            obj = entities[name]
            rotation, p = obj["rotation"], obj["position"]
            vessel = self.vessel_geometry(name)
            capacity = retained_capacity_ml(rotation, half=half) if kind == "fill" else 90
            if vessel.get("shape") == "cylinder":
                capacity = cylindrical_retained_capacity_ml(
                    rotation,
                    radius=vessel["inner_radius_m"],
                    height=vessel["rim_m"] - vessel["floor_m"],
                )
            sample.update(
                capacity_ml=min(30 if kind == "fill" else 90, capacity),
                upright=rotation[2][2],
                distance_to_leak=hypot(p[0] - origin[0], p[1] - origin[1]),
            )
            cylindrical = vessel.get("shape") == "cylinder"
            enters = (
                ray_enters_cylinder(
                    origin, p, rotation, radius=vessel["inner_radius_m"], rim=vessel["rim_m"]
                )
                if cylindrical
                else ray_enters_cup(origin, p, rotation, half=half, bottom=bottom)
            )
            if (
                ray["entity_id"] == name
                and ray["part_id"] == ("collision_floor" if cylindrical else "floor")
                and enters
            ):
                receiver = i
                end[2] += (
                    self.model.items[i]["volume"]
                    * 1e-6
                    / vessel.get("section_area_m2", 4 * half[0] * half[1])
                )
            if kind == "fill":
                dest = entities[self.config.destination_ids[i]]
                extent, center = obj["extents"], dest["position"]
                sample["delivered"] = (
                    all(abs(p[j] - center[j]) + extent[j] < dest["half_size"][j] for j in (0, 1))
                    and abs(p[2] - extent[2] - dest["floor_z"]) < 0.012
                    and not obj["grasped"]
                    and sqrt(sum(v * v for v in obj["velocity"])) < 0.08
                )
        catch_capacity = 90
        if kind == "leak" and self.has_catch_vessel():
            obj = entities[self.config.catch_id]
            vessel = self.vessel_geometry(self.config.catch_id)
            cylindrical = vessel.get("shape") == "cylinder"
            capacity = (
                cylindrical_retained_capacity_ml(
                    obj["rotation"],
                    radius=vessel["inner_radius_m"],
                    height=vessel["rim_m"] - vessel["floor_m"],
                )
                if cylindrical
                else retained_capacity_ml(obj["rotation"])
            )
            catch_capacity = min(90, capacity)
            enters = (
                ray_enters_cylinder(
                    origin,
                    obj["position"],
                    obj["rotation"],
                    radius=vessel["inner_radius_m"],
                    rim=vessel["rim_m"],
                )
                if cylindrical
                else ray_enters_cup(origin, obj["position"], obj["rotation"])
            )
            caught = (
                ray["entity_id"] == self.config.catch_id
                and ray["part_id"] == ("collision_floor" if cylindrical else "floor")
                and enters
            )
            if caught:
                end[2] += self.model.caught * 1e-6 / vessel.get("section_area_m2", 0.048**2)
        end[2] = min(origin[2], end[2])
        result.update(
            receiver=receiver,
            caught=caught,
            catch_capacity_ml=catch_capacity,
            flow_start=list(origin),
            flow_end=end,
            ray=dict(ray),
        )
        return result

    def update(self, state, dt):
        self._visual_state = state
        return super().update(state, dt)

    def stream_width_scale(self):
        return 1.0

    def visual_commands(self):
        m, kind = self.model, self.config.process_kind
        commands = []
        vessels = (
            [(n, s["volume"]) for n, s in zip(self.config.work_ids, m.items, strict=True)]
            if kind != "leak"
            else [(self.config.catch_id, m.caught)]
            if self.has_catch_vessel()
            else []
        )
        half, bottom = (0.016, -0.016) if kind == "fill" else (0.024, -0.014)
        base_heights = getattr(self, "_cached_liquid_base_heights", None)
        if base_heights is None:
            base_heights = self._cached_liquid_base_heights = {}
        for name, volume in vessels:
            vessel = self.vessel_geometry(name)
            floor = vessel.get("floor_m", bottom)
            area = vessel.get("section_area_m2", 4 * half * half)
            height = max(0.0001 if kind == "fill" else 0.0005, volume * 1e-6 / area)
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
                base_heights[name] = base_height
            commands.append(
                VisualCommand(
                    name,
                    "liquid",
                    scale=(1, 1, height / base_height),
                    translation=(0, 0, floor + height / 2),
                    opacity=0.8
                    if volume > 0.03
                    and self._visual_state["entities"][name]["rotation"][2][2] >= 0.99
                    else 0,
                )
            )
        if kind == "leak":
            for name, s in zip(self.config.work_ids, m.items, strict=True):
                params = next(
                    e["parameters"] for e in self.config.entities if e["entity_id"] == name
                )
                if "wetness_part" in params:
                    commands.append(
                        VisualCommand(
                            name, params["wetness_part"], color=(min(1.0, s["wet"]), 0, 0)
                        )
                    )
                    continue
                commands.append(
                    VisualCommand(
                        name,
                        "core",
                        color=(max(0, 0.75 - 0.5 * s["wet"]), max(0, 0.56 - 0.4 * s["wet"]), 0.30),
                    )
                )
        sample = m.last_sample
        start, end = sample["flow_start"], sample["flow_end"]
        length = max(0.002, start[2] - end[2])
        stream_visible = m.flow > 0.04
        stream_width = self.stream_width_scale() if stream_visible else 1.0
        commands.append(
            VisualCommand(
                "flow_display",
                "stream",
                scale=(stream_width, stream_width, length / 0.18),
                translation=tuple((a + b) / 2 for a, b in zip(start, end, strict=True)),
                opacity=0.72 if stream_visible else 0,
            )
        )
        drop_visible = m.flow > 0.04
        for j in range(6):
            if drop_visible:
                ratio = (m.time * 1.8 + j / 6) % 1
                commands.append(
                    VisualCommand(
                        "flow_display",
                        f"drop{j}",
                        translation=tuple(start[i] + (end[i] - start[i]) * ratio for i in range(3)),
                        opacity=0.95,
                    )
                )
            else:
                commands.append(VisualCommand("flow_display", f"drop{j}", opacity=0))
        radius = max(0.002, m.radius if kind == "leak" else sqrt(m.spill * 1e-6 / 0.003 / pi))
        patch_scale_z = 1.0
        patch_translation = None
        patch_opacity = 0.7 if (m.pool if kind == "leak" else m.spill) > 0.03 else 0
        patch = getattr(self, "_cached_flow_patch", None)
        if patch is None:
            patch = self._cached_flow_patch = next(
                (
                    dict(e["parameters"].get("liquid_patch", {}))
                    for e in self.config.entities
                    if e["entity_id"] == "flow_display"
                ),
                {},
            )
        if kind == "leak" and patch.get("volume_linked_thickness"):
            # Existing water can spread after the cup intercepts the stream.
            # Its displayed depth must then decrease rather than add volume.
            depth = max(0.00001, m.pool * 1e-6 / (pi * radius**2))
            patch_scale_z = depth / (2 * patch["base_half_height_m"])
            patch_part = next(
                p
                for e in self.config.entities
                if e["entity_id"] == "flow_display"
                for p in e["parameters"]["parts"]
                if p["name"] == "patch"
            )
            patch_translation = (
                *patch_part["position"][:2],
                patch["surface_z_m"] + 0.0001 + depth / 2,
            )
            if "surface_opacity" in patch:
                # Spreading changes area and depth, not liquid composition.
                # Keep the thin surface's optical weight stable instead of
                # tinting the tabletop as the same water becomes shallower.
                patch_opacity = patch["surface_opacity"] if m.pool > 0.03 else 0
            else:
                patch_opacity = (
                    min(0.7, 1 - exp(-depth / patch["optical_depth_m"])) if m.pool > 0.03 else 0
                )
        commands.append(
            VisualCommand(
                "flow_display",
                "patch",
                scale=(radius / 0.01, radius / 0.01, patch_scale_z),
                translation=patch_translation,
                opacity=patch_opacity,
            )
        )
        return tuple(commands)

    def video_labels(self, state):
        s = state["process"]
        lines = [
            f"{self.task_id} t={state['sim_time_s']:.2f}s | {s['kind']} | on={s['on']} flow={s['flow_ml_s']:.2f}mL/s"
        ]
        if s["kind"] == "leak":
            lines += [
                f"pool={s['pool_ml']:.2f}mL radius={100 * s['radius_m']:.1f}cm caught={s['caught_ml']:.2f}mL",
                " | ".join(
                    f"{n}: wet={v['wet']:.3f} (failure >1)"
                    for n, v in zip(self.config.work_ids, s["items"], strict=True)
                ),
            ]
        else:
            target = "22-26" if s["kind"] == "fill" else "/".join(str(v) for v in s["targets_ml"])
            lines += [
                " | ".join(
                    f"{n}: {v['volume']:.2f}mL"
                    for n, v in zip(self.config.work_ids, s["items"], strict=True)
                )
                + f" | target={target}mL"
            ]
        lines.append(
            f"dispensed={s['total_out_ml']:.2f}mL spill={s['spill_ml']:.3f}mL balance={s['balance_error_ml']:.2e}mL"
        )
        return tuple(lines)
