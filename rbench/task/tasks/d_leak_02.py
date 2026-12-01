from copy import deepcopy
from dataclasses import replace
from math import cos, dist, exp, expm1, hypot, isclose, isfinite, pi, radians, sin, sqrt
from random import Random

from omegaconf import read_write

from rbench.env.scene.scene_types import RaySpec, VisualCommand, configured_entities
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.language import instruction_template
from rbench.task.registry import public_task_id as public_task_id
from rbench.task.shared.liquids import LiquidModel as LiquidModel
from rbench.task.shared.liquids import LiquidTask as LiquidTask
from rbench.task.shared.placement import (
    BOX_EDGES,
    box_vertices,
    delivery_metrics,
    footprint_distance,
    measure_robot_contacts,
    placement_checks,
    placement_ready,
    vertical_slice,
)
from rbench.task.shared.predicates import max_hand_contact_n
from rbench.task.shared.process import ProcessTask as ProcessTask
from rbench.task.shared.subscores import score_subtasks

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

    def expert_condition(self, name, state, context, condition):
        if name == "discarded":
            return self.discarded(state)
        if name == "drained":
            return self.volume < 0.32 * 0.28 * 0.02 * 1e6
        return super().expert_condition(name, state, context, condition)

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

    def video_labels(self, state):
        return (
            f"{public_task_id(self.task_id)} | Clear the drain and restore flow",
            f"Blocked: {self.coverage:.0%} | Water: {self.volume:.0f} mL | Overflow: {self.spill:.1f} mL",
        )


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
        for obj in sample["items"]:
            pool_contact = False
            if pool_present:
                if "pool_vertices" in obj:
                    footprint = vertical_slice(
                        obj["pool_vertices"],
                        BOX_EDGES,
                        sample["pool_surface_z"] - 0.001,
                        sample["pool_surface_z"] + depth,
                    )
                    pool_contact = (
                        footprint_distance(sample["pool_origin_xy"], footprint) < self.radius
                    )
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

    def advance(self, dt, sample):
        if not isfinite(dt) or dt <= 0:
            raise ValueError("liquid dt must be positive")
        opening = float(sample["valve_opening"])
        if not isfinite(opening) or not 0 <= opening <= 1:
            raise ValueError("invalid measured faucet opening")
        if self.failure:
            return
        previous_contacts = self.water_contacts(sample)
        self.time += dt
        self.last_sample = deepcopy(sample)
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
        current_contacts = self.water_contacts(sample)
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


class FaucetLeakTask(LiquidTask):
    task_id = "D-LEAK-02"
    retain_partial_score_on_expert_failure = True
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
        base = {entity.entity_id: entity for entity in entities}
        radii = tuple(float(r) for r in spec["parcel_radii_m"])
        if len(radii) != 2:
            raise ValueError("Faucet layout requires near/far parcel radii")
        jitter = float(spec["station_jitter_y_m"])
        arc_jitter = float(spec["arc_jitter_deg"])
        pad_jitter = float(spec["pad_jitter_xy_m"])
        margin = float(spec["dry_margin_m"])
        if not all(isfinite(value) for value in (*radii, jitter, arc_jitter, pad_jitter, margin)):
            raise ValueError("Faucet layout bounds must be finite")
        if not (0.08 <= radii[0] <= 0.12 < 0.13 <= radii[1] <= 0.16) or not 0 <= jitter <= 0.025:
            raise ValueError("Faucet layout radius/edge translation exceeds its bounded domain")
        if not 0 <= arc_jitter <= 5 or not 0 <= pad_jitter <= 0.02 or margin < 0.025:
            raise ValueError("Faucet layout angular/pad bounds or dry margin are invalid")
        anchors = list(spec["station_y_m"])
        if len(anchors) != 2 or not (-0.32 <= anchors[0] <= -0.24 and 0.18 <= anchors[1] <= 0.30):
            raise ValueError("Faucet stations require the bounded screen-left/screen-right lanes")
        # Camera forward is -X, up is +Z, hence screen-right is world +Y.
        rng = Random(f"{seed}:D-LEAK-02/layout/v1")
        side = rng.randrange(2)
        faucet = base["valve"]
        anchor_y = anchors[side] + rng.uniform(-jitter, jitter)
        delta_y = anchor_y - faucet.position[1]
        origin = (faucet.position[0] + 0.26, anchor_y + 0.08, 1.2)
        # The non-mirrored spout points +Y. On the right lane use separated
        # inner/outer arcs so neither pickup is squeezed under its overhang.
        # Both lanes retain the same near/far radii.
        nominal_angles = (150, 85) if side == 0 else (90, -125)
        angles = [radians(angle + rng.uniform(-arc_jitter, arc_jitter)) for angle in nominal_angles]
        # Translate the faucet unchanged: no mirrored hose, hinge axis, or mesh.
        sign = 1 if side == 0 else -1
        parcel_positions = [
            (origin[0] + radius * cos(a), origin[1] + sign * radius * sin(a))
            for radius, a in zip(radii, angles, strict=True)
        ]
        swap = bool(rng.randrange(2))
        if swap:
            parcel_positions.reverse()
        positions = {"valve": (faucet.position[0], anchor_y, faucet.position[2])}
        for name, position in zip(("work0", "work1"), parcel_positions, strict=True):
            positions[name] = (*position, base[name].position[2])
        pad_y = (-0.16, 0.05) if side == 0 else (0.20, -0.01)
        for name, y in zip(("dest0", "dest1"), pad_y, strict=True):
            positions[name] = (
                -0.26 + rng.uniform(-pad_jitter, pad_jitter),
                y + rng.uniform(-pad_jitter, pad_jitter),
                base[name].position[2],
            )
        result = tuple(
            replace(entity, position=positions[entity.entity_id])
            if entity.entity_id in positions
            else entity
            for entity in entities
        )
        sampled = {entity.entity_id: entity for entity in result}
        table_low, table_high = FaucetLeakTask._footprint(base["catchsite"])
        # Full package/pad footprints must remain on the tabletop, not just origins.
        mount = next(p for p in faucet.parameters["fixed_parts"] if p["name"] == "mount_block")
        mount_center = (faucet.position[0] + mount["position"][0], anchor_y + mount["position"][1])
        mount_box = (
            tuple(mount_center[i] - mount["half_size"][i] for i in (0, 1)),
            tuple(mount_center[i] + mount["half_size"][i] for i in (0, 1)),
        )
        boxes = [mount_box]
        for name in ("work0", "work1", "dest0", "dest1"):
            box = FaucetLeakTask._footprint(sampled[name])
            if any(
                box[0][i] < table_low[i] + 0.025 or box[1][i] > table_high[i] - 0.025
                for i in (0, 1)
            ):
                raise ValueError("Faucet layout puts a work footprint outside tabletop margins")
            if any(
                all(
                    box[0][i] < other[1][i] + 0.015 and box[1][i] > other[0][i] - 0.015
                    for i in (0, 1)
                )
                for other in boxes
            ):
                raise ValueError("Faucet layout work footprints overlap")
            boxes.append(box)
        dry_radius = FaucetLeakTask.maximum_pool_radius(timeout_s, rate)
        pad_clearance, parcel_clearance = {}, {}
        for name in ("dest0", "dest1"):
            distance = FaucetLeakTask._distance_to_box(
                origin, FaucetLeakTask._footprint(sampled[name])
            )
            pad_clearance[name] = distance - dry_radius
            if distance < dry_radius + margin:
                raise ValueError(
                    "Receiving pad intersects conservative whole-episode water footprint"
                )
            # Scoring allows the center anywhere on its pad, with 1 mm contact
            # tolerance. Expand that entire region by the parcel's bounding
            # sphere to bound every allowed tilted/yawed footprint.
            parcel = sampled["work0" if name == "dest0" else "work1"]
            pad = sampled[name]
            parcel_extent = hypot(*parcel.parameters["half_size"]) + 0.001
            expanded = tuple(pad.parameters["half_size"][i] + parcel_extent for i in (0, 1))
            delivered_box = (
                tuple(pad.position[i] - expanded[i] for i in (0, 1)),
                tuple(pad.position[i] + expanded[i] for i in (0, 1)),
            )
            # Pads themselves stay on the tabletop (checked above). A stable
            # parcel may overhang them; its whole envelope need not retain an
            # artificial table-edge margin to count as placed.
            # Initial pad/parcel separation from the faucet was also checked
            # above. The union of hypothetical delivered poses may approach a
            # fixture; actual collisions exclude penetration at runtime.
            clearance = FaucetLeakTask._distance_to_box(origin, delivered_box) - dry_radius
            parcel_clearance[name] = clearance
            if clearance < margin:
                raise ValueError(
                    "Allowed delivered parcel footprint is not outside the water bound"
                )
        # Base feet stay supported. Hose's below-table turn deliberately remains
        # outside the X=-0.4 tabletop edge; Y-only relocation preserves that geometry.
        for dx in (-0.048, 0.048):
            for dy in (-0.04, 0.04):
                if not (
                    table_low[0] + 0.02 <= faucet.position[0] + dx <= table_high[0] - 0.02
                    and table_low[1] + 0.02 <= anchor_y + dy <= table_high[1] - 0.02
                ):
                    raise ValueError("Faucet feet leave tabletop support")
        record = dict(
            version=1,
            seed=seed,
            station="screen_left" if side == 0 else "screen_right",
            station_delta_y_m=delta_y,
            parcel_radii_m=list(radii),
            near_parcel_id="work1" if swap else "work0",
            far_parcel_id="work0" if swap else "work1",
            arc_angles_rad=angles,
            parcel_identity_swapped=swap,
            flow_origin_m=list(origin),
            positions_m={k: list(v) for k, v in positions.items()},
            maximum_pool_radius_m=dry_radius,
            pad_edge_clearance_m=pad_clearance,
            delivered_parcel_clearance_m=parcel_clearance,
            rng_stream="D-LEAK-02/layout/v1",
        )
        return result, record

    def __init__(self, config):
        # flow_origin is sampled per instance; never mutate another task's
        # resolved config or the configuration used to recreate this episode.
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

    def reset(self, context, rng):
        layout = self.sampled.get("leak_layout")
        if layout:
            # The supply ray is fixed when the scene is built. A changed layout
            # requires a rebuild; moving fixtures alone would leave a stale ray.
            for name, position in layout["positions_m"].items():
                if tuple(context.entity_specs[name].position) != tuple(position):
                    raise ValueError("D-LEAK-02 layout changed: rebuild the scene before reset")
        super().reset(context, rng)
        self.sampled.pop("leak_expert_rescue", None)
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

    def expert_targets(self, selector, state, completed, context):
        if selector != "leak_rescue_order":
            return super().expert_targets(selector, state, completed, context)
        destinations = dict(zip(self.config.work_ids, self.config.destination_ids, strict=True))
        layout = self.sampled.get("leak_layout")
        order = (
            [layout["near_parcel_id"], layout["far_parcel_id"]] if layout else self.config.work_ids
        )
        targets = [
            dict(key=name, object_id=name, target_id=destinations[name])
            for name in order
            if name not in completed
        ]
        if targets and layout:
            # The two fixed radial slots have different wetting deadlines.
            # Identity may swap, but each parcel keeps its own receiving pad.
            self.sampled.setdefault("leak_expert_rescue", []).append(
                dict(
                    time_s=state["sim_time_s"],
                    selected=targets[0]["object_id"],
                    destination=targets[0]["target_id"],
                    method="near_slot_before_far_slot",
                )
            )
        return targets, True

    def expert_step(self, step, state):
        step = super().expert_step(step, state)
        layout = self.sampled.get("leak_layout")
        if not layout:
            return step
        step = deepcopy(step)
        positions = layout["positions_m"]
        settings = step.get("settings", {})
        object_id = step.get("object_id")
        if object_id in self.config.work_ids:
            position = positions[object_id]
            right = layout["station"] == "screen_right"
            grasp_inset = 0.02 if right else 0.0
            if grasp_inset:
                # Keep the right-lane pinch 2 cm toward the robot, still on
                # both real package side walls and within their core collider.
                settings["world_grasp_offset_m"] = [-grasp_inset, 0.0, 0.0]
                settings["approach_clearance_m"] = (
                    0.10 if object_id == layout["far_parcel_id"] else 0.18
                )
            if "pre_grasp_waypoints_m" in settings:
                # Approach the right near slot from the workspace center,
                # without traversing directly above the faucet column.
                settings["pre_grasp_waypoints_m"] = (
                    [[-0.26, 0.0, 1.2], [0.12, position[1] - 0.08, 1.15]]
                    if right
                    else [[-0.08, position[1], 1.15]]
                )
                if right and object_id == layout["far_parcel_id"]:
                    # Reach the outer slot around the column's far side, rather
                    # than traversing the spout between the two water radii.
                    settings["pre_grasp_waypoints_m"] = [
                        [-0.26, 0.0, 1.2],
                        [-0.26, position[1], 1.2],
                        [0.02, position[1], 1.15],
                    ]
            if "lift_offset_xy_m" in settings:
                settings["lift_offset_xy_m"] = (
                    [
                        -0.26 - position[0] + grasp_inset,
                        min(position[1] - 0.10, positions[self.config.valve_id][1] - 0.14)
                        - position[1],
                    ]
                    if right
                    else [-0.08, 0.04]
                )
                if right and object_id == layout["far_parcel_id"]:
                    # Withdraw along X while still outside the faucet. Moving
                    # directly toward the center would cross its spout/column.
                    settings["lift_offset_xy_m"] = [-0.26 - position[0] + grasp_inset, 0.0]
            if right:
                if step.get("skill") == "grasp":
                    # A securely held parcel can settle a few millimeters below
                    # the lift endpoint under load. Use the existing measured
                    # contact/height/TCP completion rule instead of waiting for
                    # every joint to enter the unloaded 5 mrad tolerance.
                    settings["lift_contact_completion"] = True
                # Carry above the lever and return along the inner side. A direct
                # pad-to-front route can sweep the wrist across the tall faucet.
                settings["transport_height_m"] = 1.18
                settings["retreat_height_m"] = 1.2
                settings["retreat_offset_xy_m"] = [0.0, -0.12]
        valve_y = positions[self.config.valve_id][1]
        if step.get("skill") == "move":
            # Adapt only the two declared post-delivery waypoints. Future move
            # steps must not silently become a faucet approach.
            if step.get("position_m") == [-0.28, 0.05, 1.25]:
                last = self.sampled.get("leak_expert_rescue", [])
                target = last[-1]["destination"] if last else "dest1"
                step["position_m"] = [-0.28, positions[target][1], 1.25]
            elif step.get("position_m") == [-0.28, -0.4, 1.25] and step.get("linear_axis") == "y":
                step["position_m"] = [-0.28, valve_y - 0.12, 1.25]
        if step.get("target_id") == self.config.valve_id:
            settings["retreat_xy_m"] = [-0.28, valve_y - 0.12]
        return step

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
        return self.config.get("require_catch", True)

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
        if type(self.has_catch_vessel()) is not bool:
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

    def sample(self, state, *, detect_presses=False):
        sample = super().sample(state, detect_presses=False)
        sample["pool_surface_z"] = state["entities"][self.config.catchsite_id]["floor_z"]
        sample["pool_origin_xy"] = list(self.config.flow_origin_m[:2])
        self._delivery_checks = {}
        for name, destination, item in zip(
            self.config.work_ids, self.config.destination_ids, sample["items"], strict=True
        ):
            checks = placement_checks(
                state["entities"][name],
                state["entities"][destination],
                destination,
                full_containment=False,
                speed_m_s=0.06,
            )
            item["delivered"] = placement_ready(checks)
            item["pool_vertices"] = box_vertices(state["entities"][name]).tolist()
            item["stream_hit"] = sample["ray"]["entity_id"] == name or name in sample["ray"].get(
                "footprint_entities", ()
            )
            self._delivery_checks[name] = checks
        angle = float(state["entities"][self.config.valve_id]["angle_rad"])
        sample["valve_angle_rad"] = angle
        sample["valve_opening"] = faucet_opening(
            angle,
            self.config.valve_closed_rad,
            self.config.valve_open_rad,
            self.config.valve_seat_rad,
        )
        return sample

    def evaluate(self, state):
        result = super().evaluate(state)
        metrics = dict(result.metrics, **delivery_metrics(self._delivery_checks))
        metrics.update(
            valve_closed=float(
                faucet_opening(
                    state["entities"][self.config.valve_id]["angle_rad"],
                    self.config.valve_closed_rad,
                    self.config.valve_open_rad,
                    self.config.valve_seat_rad,
                )
                == 0.0
            ),
            dwell_s=0.0 if self.since is None else state["sim_time_s"] - self.since,
            **{
                key: value
                for name, item in zip(self.config.work_ids, self.model.items, strict=True)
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
            f"parcel{index}_delivered_dry": placement_ready(self._delivery_checks[name])
            and not item["wet_contact"]
            and item["wet"] == 0.0
            for index, (name, item) in enumerate(
                zip(self.config.work_ids, self.model.items, strict=True)
            )
        }
        checks["valve_closed"] = bool(metrics["valve_closed"])
        return score_subtasks(replace(result, metrics=metrics), checks, self.subtask_points)

    def update(self, state, dt):
        # The authored zero-stiffness, zero-target-velocity joint drive supplies
        # bounded passive resistance inside PhysX. No task force, angle target,
        # gravity compensation or velocity reset is applied here. Task36 uses
        # its validated PGS environment profile; TGS creeps for this mechanism.
        commands = super().update(state, dt)
        p = next(
            e["parameters"] for e in self.config.entities if e["entity_id"] == self.config.valve_id
        )
        self.friction_diagnostics = dict(
            model="native_capped_viscous",
            damping_nm_s=p["joint_damping"],
            max_torque_nm=p["effort_limit_nm"],
            angular_velocity_rad_s=state["entities"][self.config.valve_id][
                "angular_velocity_rad_s"
            ],
            external_wrench_applied=False,
        )
        return commands

    def state_fields(self):
        fields = super().state_fields()
        fields["process"]["seal_friction"] = dict(self.friction_diagnostics)
        return fields

    def video_labels(self, state):
        p = state["process"]
        return (
            f"D-LEAK-02 t={state['sim_time_s']:.2f}s | faucet={p['valve_opening']:.2f}",
            f"pool={p['pool_ml']:.2f}mL flow={p['flow_ml_s']:.3f}mL/s",
        )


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
    instruction = "Remove the drain obstruction into the waste tray and restore drainage under running water before overflow."

    def __new__(cls, config):
        faucet = config.get("faucet_control", False)
        if type(faucet) is not bool:
            raise ValueError("faucet_control must be a boolean")
        if faucet:
            return FaucetLeakTask(config)
        flag = config.get("multi_parcel_leak", False)
        if type(flag) is not bool:
            raise ValueError("multi_parcel_leak must be a boolean")
        if flag:
            return MultiParcelLeakTask(config)
        if config.get("process_kind") == "leak":
            raise ValueError("restored multi-parcel configurations require multi_parcel_leak=true")
        return super().__new__(cls)
