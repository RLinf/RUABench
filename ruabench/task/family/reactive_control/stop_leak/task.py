from copy import deepcopy
from dataclasses import replace
from functools import cached_property
from math import cos, dist, exp, expm1, hypot, isclose, isfinite, pi, radians, sin, sqrt
from random import Random
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf, read_write

from ruabench.core.language import instruction_template
from ruabench.core.layout import Region2D
from ruabench.env.scene.scene_types import RaySpec, VisualCommand, configured_entities
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.family.reactive_control.stop_leak.layout import sample_faucet_layout
from ruabench.task.family.reactive_control.stop_leak.measurement import (
    advance_leak_substep,
    begin_leak_score_window,
    sample_leak_evidence,
)
from ruabench.task.shared.liquids import LiquidModel as LiquidModel
from ruabench.task.shared.liquids import LiquidTask as LiquidTask
from ruabench.task.shared.placement import (
    BOX_EDGES,
    box_slice_distance,
    box_vertices,
    delivery_metrics,
    footprint_distance,
    measure_robot_contacts,
    placement_checks,
    placement_ready,
    vertical_slice,
)
from ruabench.task.shared.predicates import max_hand_contact_n
from ruabench.task.shared.process import ProcessTask as ProcessTask
from ruabench.task.shared.scoring import score_subtasks

__all__ = [
    "DrainageTask",
    "FaucetLeakModel",
    "FaucetLeakTask",
    "MultiParcelLeakTask",
    "Task",
    "covered_area",
    "faucet_opening",
]

# Finite-volume drain emergency driven by actual obstruction geometry.


def covered_area(polygon, half=0.02):
    """Clip a projected blocker polygon to the square drain aperture."""
    for axis, sign in ((0, 1), (0, -1), (1, 1), (1, -1)):
        output = []
        for a, b in zip(polygon, polygon[1:] + polygon[:1]):
            da, db = half - sign * a[axis], half - sign * b[axis]
            if da >= 0:
                output.append(a)
            if (da >= 0) != (db >= 0):
                t = da / (da - db)
                output.append([a[j] + t * (b[j] - a[j]) for j in (0, 1)])
        polygon = output
        if not polygon:
            return 0.0
    return (
        abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(polygon, polygon[1:] + polygon[:1]))) / 2
    )


class DrainageTask(BaseTask):
    _language_enabled = False
    config_fields = frozenset(
        {
            "entities",
            "required_dwell_s",
            "timeout_s",
            "pickup_jitter_m",
            "initial_volume_ml",
            "inflow_ml_s",
            "drain_ml_s",
        }
    )

    def __init__(self, config):
        self.config = config
        self.sample_episode(self.configured_seed)

    def validate_config(self):
        super().validate_config()
        for key in ("initial_volume_ml", "inflow_ml_s", "drain_ml_s"):
            if not isfinite(self.config[key]) or self.config[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.config.drain_ml_s <= self.config.inflow_ml_s:
            raise ValueError("Drain capacity must exceed inflow")

    def sample_episode(self, seed):
        self.begin_episode(seed)
        self.definitions = configured_entities(self.task_id, self.config.entities)
        self.sampled = {"initial_volume_ml": self.config.initial_volume_ml}
        self.clear()

    def clear(self):
        self.volume = float(self.config.initial_volume_ml)
        self.incoming = self.drained = self.spill = 0.0
        self.on = True
        self.armed = {"button0": True, "button1": True}
        self.coverage = 1.0
        self.since = None
        self.tick = -1

    def build_scene(self, builder):
        for e in self.definitions:
            builder.add(e)

    def reset(self, context, rng):
        self.clear()
        for e in self.definitions:
            if e.role in {"movable", "mechanism"}:
                context.set_initial_pose(e.entity_id, e.position)

    def obstruction(self, state):
        b, p = state["entities"]["blocker"], state["entities"]["pan"]
        d = [b["position"][i] - p["position"][i] for i in range(3)]
        if abs(d[2] - 0.01) > 0.012 or b["rotation"][2][2] < 0.9:
            return 0.0
        r = b["rotation"]
        polygon = [
            [d[i] + r[i][0] * x + r[i][1] * y for i in (0, 1)]
            for x, y in ((-0.04, -0.04), (0.04, -0.04), (0.04, 0.04), (-0.04, 0.04))
        ]
        return min(1.0, covered_area(polygon) / 0.04**2)

    def update(self, state, dt):
        e = state["entities"]
        for name, value in (("button0", True), ("button1", False)):
            b = e[name]
            q = b["displacement_m"]
            f = b.get("contact_force_n") or {}
            if q < 0.003:
                self.armed[name] = True
            if q > 0.006 and max_hand_contact_n(f) > 0.1 and self.armed[name]:
                self.on = value
                self.armed[name] = False
        self.coverage = self.obstruction(state)
        incoming = self.config.inflow_ml_s * dt if self.on else 0
        height = self.volume * 1e-6 / (0.32 * 0.28)
        drainage = min(
            self.volume + incoming,
            self.config.drain_ml_s * (1 - self.coverage) * sqrt(max(0, height) / 0.04) * dt,
        )
        self.incoming += incoming
        self.drained += drainage
        self.volume += incoming - drainage
        capacity = 0.32 * 0.28 * 0.08 * 1e6
        excess = max(0, self.volume - capacity)
        self.spill += excess
        self.volume -= excess
        tick = int(state["sim_time_s"] * 10)
        if tick == self.tick:
            return ()
        self.tick = tick
        h = max(0.0001, self.volume * 1e-6 / (0.32 * 0.28))
        return (
            VisualCommand(
                "pan", "water", scale=(1, 1, h / 0.002), translation=(0, 0, 0.01 + h / 2)
            ),
            VisualCommand("pipes", "inflow", opacity=0.8 if self.on else 0),
        )

    def discarded(self, state):
        b, p = state["entities"]["blocker"], state["entities"]["waste"]
        return (
            dist(b["position"][:2], p["position"][:2]) < 0.025
            and abs(b["position"][2] - p["floor_z"]) < 0.008
            and b.get("support_contact_n", {}).get("waste", 0) > 0.01
            and not b.get("grasped", False)
        )

    def evaluate(self, state):
        if self.spill > 0.01:
            return TaskResult(TaskStatus.FAILURE, "pan_overflow")
        if state["entities"]["blocker"]["position"][2] < 0.65:
            return TaskResult(TaskStatus.FAILURE, "debris_lost")
        ready = (
            self.on
            and self.coverage < 0.05
            and self.discarded(state)
            and self.volume < 0.32 * 0.28 * 0.02 * 1e6
            and dist(
                state["robot"]["finger_mid_position"], state["entities"]["blocker"]["position"]
            )
            > 0.15
        )
        now = state["sim_time_s"]
        self.since = (now if self.since is None else self.since) if ready else None
        if self.since is not None and now - self.since >= self.config.required_dwell_s:
            return TaskResult(TaskStatus.SUCCESS, "drain_restored_under_flow")
        return TaskResult(TaskStatus.RUNNING)

    def state_fields(self):
        return {
            "drainage": dict(
                volume_ml=self.volume,
                incoming_ml=self.incoming,
                drained_ml=self.drained,
                spill_ml=self.spill,
                coverage=self.coverage,
                on=self.on,
                balance_error_ml=self.config.initial_volume_ml
                + self.incoming
                - self.drained
                - self.spill
                - self.volume,
            )
        }


# Task-local continuous faucet adapter for the original two-parcel leak model.


def faucet_opening(angle, closed=-pi / 2, opened=0.0, seat_rad=0.012):
    """Finite ceramic sealing land; continuous opening beyond the closed seat."""
    if not all(isfinite(x) for x in (angle, closed, opened, seat_rad)):
        raise ValueError("faucet angles must be finite")
    if not 0 <= seat_rad < opened - closed:
        raise ValueError("invalid faucet travel/sealing land")
    if angle <= closed + seat_rad:
        return 0.0
    return max(0.0, min(1.0, (angle - closed - seat_rad) / (opened - closed - seat_rad)))


class FaucetLeakModel(LiquidModel):
    """Continuous faucet with irreversible failure on first parcel-water contact."""

    flow_response_s = 0.35
    # Preserve the first five response times of the old exponential tail. Drain
    # its remaining inventory linearly over two response times: the area is the
    # same q(t_knee) * tau, but water now runs out after seven response times.
    # Reduced engineering model, not a measured faucet/CFD calibration.
    tail_knee_s = 5 * flow_response_s
    tail_end_s = 7 * flow_response_s

    def __init__(self, rate=1.0, seed=0, *, require_catch=True):
        super().__init__("leak", 2, rate, seed)
        self.opening = 1.0
        self.require_catch = require_catch
        self._tail_elapsed_s = None
        self._tail_start_flow = 0.0
        self._pool_contact_cache = {}
        for item in self.items:
            item.update(wet_contact=False, wet_source="")

    def water_contacts(self, sample):
        """Actual water-layer intersection or an active stream hitting a parcel.

        A residual display radius without water is dry. Both parcels are sampled
        before absorption changes the inventory, so ordering cannot hide a hit.
        """
        pool_present = self.pool > 0 and self.radius > 0
        depth = self.pool * 1e-6 / (pi * self.radius**2) if pool_present else 0.0
        contacts = []
        for index, obj in enumerate(sample["items"]):
            pool_contact = False
            if pool_present:
                if "pool_vertices" in obj:
                    surface = sample["pool_surface_z"]
                    origin = tuple(sample["pool_origin_xy"])
                    raw_verts = obj["pool_vertices"]
                    skip_exact = False
                    if isinstance(raw_verts, (list, tuple)) and len(raw_verts) == 8:
                        z0 = raw_verts[0][2]
                        min_z = max_z = z0
                        x0 = raw_verts[0][0]
                        min_x = max_x = x0
                        y0 = raw_verts[0][1]
                        min_y = max_y = y0
                        for vx, vy, vz in raw_verts[1:]:
                            if vz < min_z:
                                min_z = vz
                            elif vz > max_z:
                                max_z = vz
                            if vx < min_x:
                                min_x = vx
                            elif vx > max_x:
                                max_x = vx
                            if vy < min_y:
                                min_y = vy
                            elif vy > max_y:
                                max_y = vy
                        if min_z > surface + depth or max_z < surface - 0.001:
                            skip_exact = True
                        else:
                            ox, oy = origin
                            dx = min_x - ox if ox < min_x else (ox - max_x if ox > max_x else 0.0)
                            dy = min_y - oy if oy < min_y else (oy - max_y if oy > max_y else 0.0)
                            r_bound = self.radius + 1e-9
                            if dx * dx + dy * dy >= r_bound * r_bound:
                                skip_exact = True
                    if not skip_exact:
                        vertices = np.asarray(raw_verts)
                        # The same physical observation can be requested before
                        # integration and again during evaluation. Compare detached
                        # geometry and exact pool bounds, including vertex precision.
                        key = None
                        if vertices.dtype.kind in "fiu":
                            key = (
                                (surface, depth, self.radius, origin),
                                tuple(map(type, (surface, depth, self.radius, *origin))),
                                vertices.shape,
                                vertices.dtype,
                                vertices.tobytes(),
                            )
                        remembered = self._pool_contact_cache.get(index)
                        if key is not None and remembered is not None and remembered[0] == key:
                            pool_contact = remembered[1]
                        else:
                            if type(self)._pool_footprint is FaucetLeakModel._pool_footprint:
                                pool_contact = self._box_pool_contact(
                                    vertices, surface, depth, origin
                                )
                            else:
                                footprint = self._pool_footprint(
                                    raw_verts, surface - 0.001, surface + depth
                                )
                                pool_contact = self._pool_contact(origin, footprint)
                            if key is not None:
                                self._pool_contact_cache[index] = (key, pool_contact)
                else:
                    # Compatibility for direct legacy model samples. Production
                    # FaucetLeakTask always provides the measured box geometry.
                    pool_contact = (
                        obj["p"][2] < 0.85 and obj["distance_to_leak"] < self.radius + 0.023
                    )
            contacts.append(
                (bool(pool_contact), self.flow > 0 and bool(obj.get("stream_hit", False)))
            )
        return contacts

    def _box_pool_contact(self, vertices, surface, depth, origin):
        if not vertices.size:
            return False
        low, high = surface - 0.001, surface + depth
        min_z, max_z = vertices[:, 2].min(), vertices[:, 2].max()
        if min_z > high or max_z < low:
            return False
        # Planes beyond both endpoints cannot contribute edge intersections.
        if vertices.dtype == np.dtype(float):
            low = float("-inf") if low <= min_z else low
            high = float("inf") if high >= max_z else high
        return box_slice_distance(origin, vertices, low, high, cap=self.radius) < self.radius

    def record_water_contacts(self, contacts):
        for item, (pool, stream) in zip(self.items, contacts, strict=True):
            if pool or stream:
                if not item["wet_contact"]:
                    item["wet_source"] = (
                        "pool_and_stream" if pool and stream else "pool" if pool else "stream"
                    )
                item["wet_contact"] = True
            if item["wet_contact"] or item["wet"] > 0:
                self.failure = self.failure or "quality_failure"

    def ready(self, sample):
        # Physics can move a parcel into water after advance(), including the
        # final completion frame. Latch contact without integrating liquid twice.
        self.record_water_contacts(self.water_contacts(sample))
        # The valve can move during physics after advance(). Success uses the
        # current measured seal, while flow/damage retain their integrated history.
        if sample["valve_opening"] != 0.0:
            return False
        if self.require_catch:
            return super().ready(sample)
        return not self.failure and not self.on and all(o["delivered"] for o in sample["items"])

    def _advance_flow(self, h, opening):
        """Advance flow and return emitted mL; h uses the existing process clock."""
        tau = self.flow_response_s
        if opening > 0:
            self._tail_elapsed_s = None
            desired = 2.0 * opening
            self.flow = desired + (self.flow - desired) * exp(-h / tau)
            # Preserve the original open-valve response and accounting.
            return self.flow * h
        if self._tail_elapsed_s is None:
            self._tail_elapsed_s = 0.0
            self._tail_start_flow = self.flow
        start = self._tail_elapsed_s
        end = min(start + h, self.tail_end_s)
        if self.tail_end_s - end < 1e-12:
            end = self.tail_end_s
        amount = 0.0
        if start < self.tail_knee_s:
            span = min(end, self.tail_knee_s) - start
            amount = self._tail_start_flow * tau * exp(-start / tau) * -expm1(-span / tau)
        knee_flow = self._tail_start_flow * exp(-self.tail_knee_s / tau)
        if end > self.tail_knee_s:
            a, b = max(start, self.tail_knee_s) - self.tail_knee_s, end - self.tail_knee_s
            amount += knee_flow * (b - a) * (1 - (a + b) / (4 * tau))
        self._tail_elapsed_s = end
        if end == self.tail_end_s:
            self.flow = 0.0
        elif end < self.tail_knee_s:
            self.flow = self._tail_start_flow * exp(-end / tau)
        else:
            self.flow = knee_flow * (1 - (end - self.tail_knee_s) / (2 * tau))
        return max(0.0, amount)

    def advance(self, dt, sample, *, prechecked_dry=False, postchecked_dry=False):
        if not isfinite(dt) or dt <= 0:
            raise ValueError("liquid dt must be positive")
        opening = float(sample["valve_opening"])
        if not isfinite(opening) or not 0 <= opening <= 1:
            raise ValueError("invalid measured faucet opening")
        if self.failure:
            return
        previous_contacts = (
            [(False, False)] * len(sample["items"])
            if prechecked_dry
            else self.water_contacts(sample)
        )
        self.time += dt
        self.last_sample = sample
        h = dt * self.rate
        self.opening, self.on = opening, opening > 0
        amount = self._advance_flow(h, opening)
        self.total_out += amount
        if sample["caught"]:
            kept = min(amount, max(0.0, 90 - self.caught))
            self.caught += kept
            self.pool += amount - kept
        else:
            self.pool += amount
        lost = max(0, self.caught - sample["catch_capacity_ml"])
        self.caught -= lost
        self.spill += lost
        radius = sqrt(max(self.pool, 0) * 1e-6 / (pi * 0.0012))
        self.radius += (radius - self.radius) * (1 - exp(-h / 5))
        current_contacts = (
            [(False, False)] * len(sample["items"])
            if postchecked_dry
            else self.water_contacts(sample)
        )
        contacts = [
            (old[0] or new[0], old[1] or new[1])
            for old, new in zip(previous_contacts, current_contacts, strict=True)
        ]
        self.record_water_contacts(contacts)
        # Retain absorption and mass-balance diagnostics; success no longer
        # depends on an accumulated damage threshold or an arbitrary timestep.
        for item, (pool, _) in zip(self.items, contacts, strict=True):
            if pool:
                water = min(self.pool, 0.25 * h)
                self.pool -= water
                self.absorbed += water
                item["wet"] += water / 2.5
        if any(o["p"][2] < 0.60 for o in sample["items"]):
            self.failure = self.failure or "object_lost"

    def observe(self):
        return {**super().observe(), "valve_opening": self.opening}

    def _pool_footprint(self, vertices, low, high):
        return vertical_slice(vertices, BOX_EDGES, low, high)

    def _pool_contact(self, origin_xy, footprint):
        return footprint_distance(origin_xy, footprint) < self.radius

    def _water_state(self):
        return self.pool, self.radius, self.flow


class FaucetLeakTask(LiquidTask):
    _reuse_water_check = False
    task_id = "D-LEAK-02"
    subtask_points = {"parcel0_delivered_dry": 30, "parcel1_delivered_dry": 30, "valve_closed": 20}
    config_fields = LiquidTask.config_fields | {
        "multi_parcel_leak",
        "faucet_control",
        "valve_id",
        "valve_closed_rad",
        "valve_open_rad",
        "valve_seat_rad",
        "valve_friction_nm",
        "require_catch",
        "leak_layout",
    }

    def build_scene(self, builder):
        ProcessTask.build_scene(self, builder)
        display = next(e for e in self.definitions if e.entity_id == "flow_display")
        stream = next(p for p in display.parameters["parts"] if p["name"] == "stream")
        half = tuple(float(v) * self.stream_width_scale() for v in stream["half_size"][:2])
        builder.add_ray(
            RaySpec(
                "supply",
                self.config.flow_origin_m,
                footprint_half_size_m=half,
                footprint_targets=tuple(self.config.work_ids),
            )
        )

    @staticmethod
    def _footprint(entity):
        """The parcel recipes declare their full core envelope, not their tiny marker part."""
        half = entity.parameters["half_size"]
        return tuple(entity.position[i] - half[i] for i in (0, 1)), tuple(
            entity.position[i] + half[i] for i in (0, 1)
        )

    @staticmethod
    def _distance_to_box(point, box):
        low, high = box
        return hypot(*(max(low[i] - point[i], 0, point[i] - high[i]) for i in (0, 1)))

    @staticmethod
    def maximum_pool_radius(timeout_s, rate):
        """Flow never exceeds 2 mL/model-second; tail and delayed spread obey this bound.

        Ignoring parcel absorption bounds stored water over the whole episode, including
        any post-closure tail. The radius relaxation cannot overshoot this upper bound.
        """
        return sqrt(2.0 * rate * timeout_s * 1e-6 / (pi * 0.0012))

    @staticmethod
    def _sample_layout(entities, spec, seed, timeout_s, rate):
        def tabletop_region(low, high):
            return Region2D(
                low[0] + 0.025,
                high[0] - 0.025,
                low[1] + 0.025,
                high[1] - 0.025,
            )

        return sample_faucet_layout(
            entities,
            spec,
            seed,
            timeout_s,
            rate,
            FaucetLeakTask=FaucetLeakTask,
            Random=Random,
            tabletop_region=tabletop_region,
            cos=cos,
            hypot=hypot,
            isfinite=isfinite,
            radians=radians,
            replace=replace,
            sin=sin,
        )

    def __init__(self, config):
        # flow_origin is sampled per instance; never mutate another task's
        # resolved config or the configuration used to recreate this episode.
        self._require_catch = (
            config.get("require_catch", True)
            if OmegaConf.is_config(config) and OmegaConf.is_readonly(config)
            else None
        )
        super().__init__(deepcopy(config))
        self.definitions = measure_robot_contacts(self.definitions, self.config.work_ids)
        if self.config.get("leak_layout"):
            self.sample_episode(self.configured_seed)

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.definitions = measure_robot_contacts(self.definitions, self.config.work_ids)
        if not self.config.get("leak_layout"):
            return
        self.sampled = {}
        self.definitions, layout = self._sample_layout(
            self.definitions,
            self.config.leak_layout,
            seed,
            self.config.timeout_s,
            self.config.process_rate,
        )
        self.sampled["leak_layout"] = layout
        with read_write(self.config):
            self.config.flow_origin_m = layout["flow_origin_m"]
        self.__dict__.pop("_measurement_config", None)

    def reset(self, context, rng):
        layout = self.sampled.get("leak_layout")
        if layout:
            # The supply ray is fixed when the scene is built. A changed layout
            # requires a rebuild; moving fixtures alone would leave a stale ray.
            for name, position in layout["positions_m"].items():
                if tuple(context.entity_specs[name].position) != tuple(position):
                    raise ValueError("D-LEAK-02 layout changed: rebuild the scene before reset")
        super().reset(context, rng)
        if not layout:
            return
        # Restore static pads as well as movable parcels on same-layout reset.
        # Keep the reused tabletop in place.
        for entity in self.definitions:
            if entity.entity_id in {"valve", "work0", "work1", "dest0", "dest1"}:
                context.set_initial_pose(entity.entity_id, entity.position)

    def background_clutter_spec(self):
        spec = super().background_clutter_spec()
        layout = self.sampled.get("leak_layout")
        if not spec or not layout:
            return spec
        spec = deepcopy(spec)
        right = layout["station"] == "screen_right"
        with read_write(spec):
            spec.regions = [
                {
                    "support": "catchsite",
                    "bounds_xy_m": [[-0.15, -0.58], [0.22, -0.23]]
                    if right
                    else [[-0.15, 0.25], [0.22, 0.58]],
                    "surface_z_m": 0.8,
                }
            ]
            spec.reserved_xy_m = (
                [[[-0.4, -0.12], [0.32, 0.60]]] if right else [[[-0.4, -0.54], [0.32, 0.19]]]
            )
        return spec

    def visual_commands(self):
        commands = super().visual_commands()
        layout = self.sampled.get("leak_layout")
        if not layout:
            return commands
        # Stream/drop translations are already world coordinates. Keep the
        # flow_display root at zero and relocate only the patch's local center.
        return tuple(
            replace(command, translation=(*layout["flow_origin_m"][:2], command.translation[2]))
            if command.entity_id == "flow_display"
            and command.part_id == "patch"
            and command.translation is not None
            else command
            for command in commands
        )

    @property
    def _language_enabled(self):
        return not self.has_catch_vessel()

    @property
    def instruction(self):
        selected = getattr(self, "_episode_language", None)
        if selected is not None:
            return selected.instruction
        if self.has_catch_vessel():
            return (
                "Protect both paper packages: move the brown carton to the ivory pad and the"
                " pale flat parcel to the blue pad, place the catch cup under the outlet and"
                " close the long-lever faucet. Existing water can still damage packages."
            )
        return instruction_template("D-LEAK-02")

    def has_catch_vessel(self):
        value = getattr(self, "_require_catch", None)
        return self.config.get("require_catch", True) if value is None else value

    def create_model(self, seed=0):
        return FaucetLeakModel(
            self.config.process_rate, seed, require_catch=self.has_catch_vessel()
        )

    def validate_config(self):
        # Deliberately bypass LiquidTask's two-pushbutton requirement; validate the
        # replacement mechanism explicitly without changing any other liquid task.
        ProcessTask.validate_config(self)
        if (
            self.config.get("faucet_control") is not True
            or self.config.multi_parcel_leak is not True
        ):
            raise ValueError("faucet adapter requires explicit multi-parcel opt-in")
        if (
            self.config.process_kind != "leak"
            or self.config.variant != 2
            or len(self.config.work_ids) != 2
            or len(set(self.config.work_ids)) != 2
            or len(set(self.config.destination_ids)) != 2
            or self.config.button_ids
        ):
            raise ValueError("faucet leak needs two parcels/destinations and no pushbuttons")
        entities = {e["entity_id"]: e for e in self.config.entities}
        if not isinstance(self.has_catch_vessel(), (bool, np.bool_)):
            raise ValueError("require_catch must be boolean")
        needed = {self.config.valve_id, self.config.catchsite_id}
        if self.has_catch_vessel():
            needed.add(self.config.catch_id)
        if (
            len(needed) != (3 if self.has_catch_vessel() else 2)
            or not needed <= entities.keys()
            or needed.intersection((*self.config.work_ids, *self.config.destination_ids))
        ):
            raise ValueError("faucet, cup and catchsite must be separate declared entities")
        if (
            self.has_catch_vessel() and entities[self.config.catch_id]["role"] != "movable"
        ) or entities[self.config.catchsite_id]["role"] != "static":
            raise ValueError("catch cup must be movable and its support static")
        if any(entities[n]["role"] != "movable" for n in self.config.work_ids):
            raise ValueError("paper packages must be movable")
        if any(entities[n]["role"] != "static" for n in self.config.destination_ids):
            raise ValueError("safe pads must be static")
        valve = entities[self.config.valve_id]
        p = valve["parameters"]
        if valve["role"] != "mechanism" or p.get("joint_stiffness", 0) != 0:
            raise ValueError("faucet must be a passive physical mechanism")
        if list(p["angle_limits_rad"]) != [
            self.config.valve_closed_rad,
            self.config.valve_open_rad,
        ]:
            raise ValueError("faucet mechanical limits and flow calibration differ")
        faucet_opening(
            0, self.config.valve_closed_rad, self.config.valve_open_rad, self.config.valve_seat_rad
        )
        limit = self.config.valve_friction_nm
        damping = p.get("joint_damping", 0)
        effort = p.get("effort_limit_nm", 0)
        if not isfinite(limit) or limit <= 0:
            raise ValueError("invalid faucet seal friction")
        if not isfinite(damping) or damping <= 0:
            raise ValueError("faucet seal requires positive native damping")
        if not isfinite(effort) or not isclose(effort, limit, rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError("native faucet drive limit must equal declared seal friction")
        if p.get("drive_mode", "position") != "position":
            raise ValueError("faucet must not expose a commanded velocity drive")
        RaySpec("supply", self.config.flow_origin_m)

    def _reset_process(self, seed):
        super()._reset_process(seed)
        self.friction_diagnostics = {}
        self._cached_leak_evidence = None
        self._delivery_terminal = None
        self._evaluated_sample = None
        self._substep_leak_pending = 0
        self._substep_leak_skip_first = False
        self._substep_base_sample = None

    @cached_property
    def _measurement_config(self):
        config = self.config
        if OmegaConf.is_config(config) and OmegaConf.is_readonly(config):
            return SimpleNamespace(
                catchsite_id=config.catchsite_id,
                valve_id=config.valve_id,
                valve_closed_rad=config.valve_closed_rad,
                valve_open_rad=config.valve_open_rad,
                valve_seat_rad=config.valve_seat_rad,
                flow_origin_m=tuple(config.flow_origin_m),
            )
        return config

    def _sampling_flow_origin(self):
        return self._measurement_config.flow_origin_m

    def _valve_opening(self, angle):
        if self._reuse_water_check:
            return faucet_opening(angle, *self._get_fast_leak_cfg()[-3:])
        config = self._measurement_config
        return faucet_opening(
            angle, config.valve_closed_rad, config.valve_open_rad, config.valve_seat_rad
        )

    def sample(self, state, *, detect_presses=False):
        sample = super().sample(state, detect_presses=False)
        return self._sample_leak_evidence(state, sample, sample["ray"], sample["flow_start"])

    def _completion_sample(self, state):
        if self._reuse_water_check:
            sample = self.sample(state)
            self._evaluated_sample = (state, self.model.time, sample, self.model._water_state())
            return sample
        # The faucet without a catch vessel needs only physical wet-contact,
        # pad placement and the measured valve. The complete pre-step sample
        # remains available for flow integration and recorded diagnostics.
        if (
            self.model.__class__ is not FaucetLeakModel
            or self.model.require_catch
            or self.has_catch_vessel()
            or self._sample_config.variant != 2
            or getattr(self.sample, "__func__", None) is not FaucetLeakTask.sample
        ):
            return super()._completion_sample(state)
        sample = {"items": [{} for _ in self._sample_config.work_ids]}
        return self._sample_leak_evidence(
            state, sample, state["rays"]["supply"], self._sampling_flow_origin()
        )

    def _sample_leak_evidence(self, state, sample, ray, origin):
        return sample_leak_evidence(
            self,
            state,
            sample,
            ray,
            origin,
            box_vertices=box_vertices,
            placement_ready=placement_ready,
        )

    def evaluate(self, state):
        terminal = getattr(self, "_delivery_terminal", None)
        if terminal is not None:
            return terminal
        result = super().evaluate(state)
        angle = state["entities"][self._measurement_config.valve_id]["angle_rad"]
        return self._delivery_result(
            result, self._delivery_checks, self._valve_opening(angle) == 0.0, state["sim_time_s"]
        )

    def _delivery_result(self, result, delivery, closed, now):
        metrics = dict(result.metrics, **delivery_metrics(delivery))
        metrics.update(
            valve_closed=float(closed),
            dwell_s=0.0 if self.since is None else now - self.since,
            **{
                key: value
                for name, item in zip(self._sample_config.work_ids, self.model.items, strict=True)
                for key, value in (
                    (f"{name}_wet", item["wet"]),
                    (f"{name}_wet_contact", float(item["wet_contact"])),
                    (
                        f"{name}_wet_from_pool",
                        float(item["wet_source"] in {"pool", "pool_and_stream"}),
                    ),
                    (
                        f"{name}_wet_from_stream",
                        float(item["wet_source"] in {"stream", "pool_and_stream"}),
                    ),
                )
            },
        )
        checks = {
            f"parcel{index}_delivered_dry": placement_ready(delivery[name])
            and not item["wet_contact"]
            and item["wet"] == 0.0
            for index, (name, item) in enumerate(
                zip(self._sample_config.work_ids, self.model.items, strict=True)
            )
        }
        checks["valve_closed"] = bool(metrics["valve_closed"])
        return score_subtasks(replace(result, metrics=metrics), checks, self.subtask_points)

    def update(self, state, dt):
        if self._reuse_water_check:
            self._evaluated_sample = None
            return self._update_faucet(state, dt)
        # The authored zero-stiffness, zero-target-velocity joint drive supplies
        # bounded passive resistance inside PhysX. No task force, angle target,
        # gravity compensation or velocity reset is applied here. Task36 uses
        # its validated PGS environment profile; TGS creeps for this mechanism.
        substeps = getattr(self, "_ruabench_decimated_substeps", 1)
        if substeps > 1 and self.model.__class__ is FaucetLeakModel:
            # Advance only the first 5ms physics substep at t_0; the remaining
            # substeps advance causally in step_substep_forces at actual 5ms
            # physical time so earlier substeps never read future flow/pool state.
            self._visual_state = state
            step_dt = dt / substeps
            base_sample = self.sample(state, detect_presses=False)
            self._substep_base_sample = base_sample
            self.model.advance(step_dt, base_sample)
            self._substep_leak_pending = substeps - 1
            self._substep_leak_skip_first = True
            tick = int(self.model.time * self._sample_config.visual_hz + 1e-8)
            if tick == self.visual_tick:
                commands = ()
            else:
                self.visual_tick = tick
                commands = self.visual_commands()
        else:
            self._substep_leak_pending = 0
            self._substep_leak_skip_first = False
            commands = super().update(state, dt)
        valve_id = self._measurement_config.valve_id
        p = self.declared_parameters(valve_id)
        self.friction_diagnostics = dict(
            model="native_capped_viscous",
            damping_nm_s=p["joint_damping"],
            max_torque_nm=p["effort_limit_nm"],
            angular_velocity_rad_s=state["entities"][valve_id]["angular_velocity_rad_s"],
            external_wrench_applied=False,
        )
        return commands

    def _stream_half_xy(self):
        cached = getattr(self, "_cached_stream_half_xy", None)
        if cached is not None:
            return cached
        display = next(e for e in self.definitions if e.entity_id == "flow_display")
        stream = next(p for p in display.parameters["parts"] if p["name"] == "stream")
        cached = self._cached_stream_half_xy = tuple(
            float(v) * self.stream_width_scale() for v in stream["half_size"][:2]
        )
        return cached

    def _parcel_placement_checks(self, parcel, pad, name, destination):
        caches = getattr(self, "_delivery_envelope_caches", None)
        if caches is None:
            caches = self._delivery_envelope_caches = {}
        return placement_checks(
            parcel,
            pad,
            destination,
            full_containment=False,
            speed_m_s=0.06,
            envelope_cache=caches.setdefault(name, {}),
        )

    def step_substep_events(self, scene, dt, sim_time_s):
        """Preserve the first complete delivery outcome between snapshots."""
        if self.model.require_catch or getattr(self, "_delivery_terminal", None) is not None:
            return
        if self.model.on and not self.model.failure:
            self.since = None
            return
        cfg = self._sample_config
        valve = self._measurement_config.valve_id
        state = scene.read_substep_state(
            (*cfg.work_ids, *cfg.destination_ids, valve),
            dt,
            sim_time_s,
            joints=((valve, "angle_rad"),),
        )
        entities = state["entities"]
        closed = self._valve_opening(entities[valve]["angle_rad"]) == 0.0
        delivery = {
            name: self._parcel_placement_checks(entities[name], entities[dest], name, dest)
            for name, dest in zip(cfg.work_ids, cfg.destination_ids, strict=True)
        }
        if not self.model.failure:
            if not closed or not all(map(placement_ready, delivery.values())):
                self.since = None
                return
            if self.since is None:
                self.since = sim_time_s
            if sim_time_s - self.since < cfg.required_dwell_s - 1e-8:
                return
            # A parcel may first touch water on the very frame that completes
            # its hold. Confirm the current contact without advancing flow twice.
            if self.model.flow > 0 or self.model.pool > 0:
                self._check_delivery_water(scene, entities)
        if self.model.failure:
            result = TaskResult(TaskStatus.FAILURE, self.model.failure)
        else:
            result = TaskResult(TaskStatus.SUCCESS, "process_complete")
        self._delivery_terminal = self._delivery_result(result, delivery, closed, sim_time_s)

    def _check_delivery_water(self, scene, entities):
        names = self._sample_config.work_ids
        base = self.model.last_sample
        ray = {}
        if self.model.flow > 0:
            # The ray reader uses world positions. The scoring state is slot-local.
            offset = scene.loader.offset
            world = {
                name: dict(
                    entities[name],
                    position=tuple(
                        a + b for a, b in zip(entities[name]["position"], offset, strict=True)
                    ),
                )
                for name in names
            }
            ray = scene.get_ray_results(world, ray_ids=("supply",))["supply"]
        sample = {
            "pool_surface_z": base["pool_surface_z"],
            "pool_origin_xy": base["pool_origin_xy"],
            "items": [
                {
                    "pool_vertices": box_vertices(entities[name]).tolist(),
                    "stream_hit": name == ray.get("entity_id")
                    or name in ray.get("footprint_entities", ()),
                }
                for name in names
            ],
        }
        self.model.record_water_contacts(self.model.water_contacts(sample))

    def begin_score_window(self, length):
        """Collect lightweight 5ms faucet/parcel observations and reduce once at 20Hz."""
        if (
            self.task_id not in {"D-LEAK-02", "D-LEAK-02-DUAL"}
            or getattr(self, "_delivery_terminal", None) is not None
            or not isinstance(self.model, FaucetLeakModel)
            or (
                getattr(self, "_substep_leak_pending", 0) > 0
                and not getattr(self, "_substep_leak_skip_first", False)
            )
        ):
            return None
        return begin_leak_score_window(
            self,
            length,
            box_vertices=box_vertices,
            hypot=hypot,
            placement_ready=placement_ready,
            supports_postchecked_dry=(
                getattr(self.model.advance, "__func__", None) is FaucetLeakModel.advance
            ),
        )

    def step_substep_forces(self, scene, dt):
        """Advance FaucetLeakModel causally at each 5ms physics substep."""
        return advance_leak_substep(self, scene, dt, box_vertices=box_vertices, hypot=hypot)

    def state_fields(self):
        fields = super().state_fields()
        fields["process"]["seal_friction"] = dict(self.friction_diagnostics)
        return fields

    def _get_fast_leak_cfg(self):
        fc = getattr(self, "_fast_leak_cfg", None)
        if fc is not None:
            return fc
        c = self.config
        sample_cfg = getattr(self, "_sample_config", None)
        raw_work = c.get("work_ids") if "work_ids" in c else getattr(sample_cfg, "work_ids", ())
        raw_dest = (
            c.get("destination_ids")
            if "destination_ids" in c
            else getattr(sample_cfg, "destination_ids", ())
        )
        fc = (
            str(c.catchsite_id),
            tuple(str(x) for x in raw_work),
            tuple(str(x) for x in raw_dest),
            str(c.valve_id),
            float(c.valve_closed_rad),
            float(c.valve_open_rad),
            float(c.valve_seat_rad),
        )
        if OmegaConf.is_config(c) and OmegaConf.is_readonly(c):
            self._fast_leak_cfg = fc
        return fc

    def _update_faucet(self, state, dt, *, sample=None, prechecked_dry=False):
        substeps = getattr(self, "_ruabench_decimated_substeps", 1)
        if substeps > 1 and isinstance(self.model, FaucetLeakModel):
            self._visual_state = state
            step_dt = dt / substeps
            base_sample = sample if sample is not None else self.sample(state, detect_presses=False)
            self._substep_base_sample = base_sample
            commands = self._advance_from_sample(
                step_dt, base_sample, prechecked_dry=prechecked_dry
            )
            self._substep_leak_pending = substeps - 1
            self._substep_leak_skip_first = True
            return self._record_friction(state, commands)
        self._substep_leak_pending = 0
        self._substep_leak_skip_first = False
        if sample is not None:
            self._visual_state = state
            commands = self._advance_from_sample(dt, sample, prechecked_dry=prechecked_dry)
        else:
            commands = super().update(state, dt)
        return self._record_friction(state, commands)

    def _record_friction(self, state, commands):
        # The authored zero-stiffness, zero-target-velocity joint drive supplies
        # bounded passive resistance inside PhysX. No task force, angle target,
        # gravity compensation or velocity reset is applied here. Task36 uses
        # its validated PGS environment profile; TGS creeps for this mechanism.
        frozen_drive = getattr(self, "_seal_drive_parameters", None)
        if frozen_drive is None:
            valve_id = self.config.valve_id
            entities = self.config.get("entities", ()) if "entities" in self.config else ()
            p = next((e["parameters"] for e in entities if e["entity_id"] == valve_id), None)
            frozen_drive = (
                (valve_id, p["joint_damping"], p["effort_limit_nm"])
                if p is not None
                else (valve_id, 0.0, 0.0)
            )
            if (
                p is not None
                and OmegaConf.is_config(self.config)
                and OmegaConf.is_readonly(self.config)
            ):
                self._seal_drive_parameters = frozen_drive
        valve_id, damping, torque = frozen_drive
        self.friction_diagnostics = dict(
            model="native_capped_viscous",
            damping_nm_s=damping,
            max_torque_nm=torque,
            angular_velocity_rad_s=state["entities"][valve_id]["angular_velocity_rad_s"],
            external_wrench_applied=False,
        )
        return commands

    def update_from_snapshot(self, state, dt):
        if not self._reuse_water_check:
            return self.update(state, dt)
        cached = getattr(self, "_evaluated_sample", None)
        if cached is None or cached[0] is not state or cached[1] != self.model.time:
            return self.update(state, dt)
        # The owner issues this call for the same measured state after judging
        # it. The faucet's sample has no button-edge side effects.
        self._evaluated_sample = None
        prechecked_dry = bool(self._reuse_water_check and cached[3] == self.model._water_state())
        return self._update_faucet(state, dt, sample=cached[2], prechecked_dry=prechecked_dry)


class MultiParcelLeakTask(LiquidTask):
    _language_enabled = False
    """Opt-in restoration of the original two-parcel leakage task."""

    task_id = "D-LEAK-02"
    config_fields = LiquidTask.config_fields | {"multi_parcel_leak"}
    instruction = (
        "Protect both paper packages from the spreading water: move the brown carton"
        " to the ivory pad and the pale flat parcel to the blue pad. Place the catch"
        " cup under the leaking nozzle and press the red STOP button. The nearer"
        " carton is at risk sooner; act promptly, and leave each package supported"
        " on its own pad. Stopping the source does not remove water already on the"
        " table or undo wet damage. You may stop the source earlier or use another"
        " order, but both packages, source shutdown and the catch cup are required."
    )

    def validate_config(self):
        super().validate_config()
        if (
            self.config.get("multi_parcel_leak") is not True
            or self.config.process_kind != "leak"
            or self.config.variant != 2
            or len(self.config.work_ids) != 2
            or len(set(self.config.work_ids)) != 2
            or len(set(self.config.destination_ids)) != 2
        ):
            raise ValueError("multi-parcel leak requires two distinct parcels and destinations")
        entities = {e["entity_id"]: e for e in self.config.entities}
        if any(entities[n]["role"] != "movable" for n in self.config.work_ids):
            raise ValueError("multi-parcel leak work objects must be movable")
        if any(entities[n]["role"] != "static" for n in self.config.destination_ids):
            raise ValueError("multi-parcel leak destinations must be static")
        if self.config.catch_id in self.config.work_ids:
            raise ValueError("the catch cup must be separate from the paper parcels")


class Task(DrainageTask):
    """Keep approved drainage configurations; route explicit leak candidates locally."""

    task_id = "D-LEAK-02"
    config_fields = DrainageTask.config_fields | {"multi_parcel_leak", "faucet_control"}
    instruction = instruction_template("D-LEAK-02")

    def __new__(cls, config):
        faucet = config.get("faucet_control", False)
        if not isinstance(faucet, (bool, np.bool_)):
            raise ValueError("faucet_control must be a boolean")
        if faucet:
            return FaucetLeakTask(config)
        flag = config.get("multi_parcel_leak", False)
        if not isinstance(flag, (bool, np.bool_)):
            raise ValueError("multi_parcel_leak must be a boolean")
        if flag:
            return MultiParcelLeakTask(config)
        if config.get("process_kind") == "leak":
            raise ValueError("restored multi-parcel configurations require multi_parcel_leak=true")
        return super().__new__(cls)
