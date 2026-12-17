"""Pack the current laptop order, with zero or one independent timed revision.

Policies observe only current orders and public scene observations.
Proposed future revisions are not included in scene samples or public state fields.
"""

from dataclasses import replace
from math import hypot, isfinite

import numpy as np

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.env.scene.objects import RigidPoint
from ruabench.env.scene.scene_types import VisualCommand
from ruabench.task.base import TaskStatus
from ruabench.task.family.long_horizon_planning.pack_and_ship_carton.task import CartonShipTask
from ruabench.task.family.target_selection.pack_order.schedule import (
    GOODS,
    LABELS,
    ORDERS,
    order_page,
    sample_schedule,
)
from ruabench.task.shared.scoring import WeightedSubtaskScore


class OrderCartonLaptopTask(WeightedSubtaskScore, CartonShipTask):
    task_id = "C-ORDER-CARTON-LAPTOP"
    instruction = instruction_template("C-ORDER-CARTON-LAPTOP")
    subtask_weights = {
        "ordered_goods": 40,
        "exact_order": 15,
        "closed": 15,
        "loaded": 15,
        "stable_delivery": 15,
    }
    config_fields = CartonShipTask.config_fields | {
        "shipping_boundary",
        "order_revision_probability",
        "order_change_window_s",
        "order_slots_local_m",
    }

    def validate_config(self):
        super().validate_config()
        p = self.config.order_revision_probability
        try:
            as_float(p, "order_revision_probability", min_value=0, max_value=1)
        except ValueError:
            raise ValueError("order_revision_probability must be in [0, 1]") from None
        window = self.config.order_change_window_s
        if len(window) != 2 or any(
            (
                not isinstance(x, (int, float, np.integer, np.floating))
                or isinstance(x, (bool, np.bool_))
            )
            or not isfinite(x)
            for x in window
        ):
            raise ValueError("order_change_window_s requires two finite times")
        if not 0 <= window[0] <= window[1] < self.config.timeout_s:
            raise ValueError("order change window must precede the episode timeout")
        slots = np.asarray(self.config.order_slots_local_m, dtype=float)
        if (
            slots.shape != (2, 3)
            or not np.isfinite(slots).all()
            or np.linalg.norm(slots[0] - slots[1]) < 0.08
        ):
            raise ValueError("two separated finite packing slots are required")
        if set(self.cargo_ids) != set(GOODS):
            raise ValueError("laptop orders require exactly the three configured goods")

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.clutter_centers = {}
        self.home_positions = {n: tuple(self.parts[n].position) for n in GOODS}
        self._schedule = sample_schedule(
            self.rng, self.config.order_revision_probability, self.config.order_change_window_s
        )
        self._reset_orders()
        # Scene samples are observable. Do not put the proposal time/branch/target here.
        self.sampled.update(
            initial_order=list(self.current_order), order_protocol="at_most_one_timed_update"
        )

    def _reset_orders(self):
        self.current_order = self._schedule.initial
        self.order_version = 0
        self.revised_at_s = None
        self.delivery_committed = False
        self.delivered_order = None
        self._committed_result = None
        self._shipment_terminal = None
        self.since = None
        self._refresh_mass()

    def _refresh_mass(self):
        self.mass_kg = sum(self.parts[n].parameters["mass_kg"] for n in self.corners)
        self.mass_kg += sum(self.parts[n].parameters["mass_kg"] for n in self.current_order)

    def reset(self, context, rng):
        super().reset(context, rng)
        self.clutter_centers = {
            name: (np.asarray(spec.parameters["clutter_bounds_m"]).mean(axis=0))
            for name, spec in context.entity_specs.items()
            if "clutter_bounds_m" in spec.parameters
        }
        self._reset_orders()
        for command in self._screen_commands():
            context.get("order_screen").apply_visual(command)

    def _apply_due_order(self, now):
        schedule = self._schedule
        if (
            not self.delivery_committed
            and self._shipment_terminal is None
            and self.order_version == 0
            and schedule.revision is not None
            and now >= schedule.change_at_s
        ):
            self.current_order = schedule.revision
            self.order_version = 1
            self.revised_at_s = now
            self.since = None
            self._refresh_mass()

    def _advance_shipment(self, state):
        self._apply_due_order(state["sim_time_s"])
        return super()._advance_shipment(state)

    def begin_score_window(self, length):
        return self._begin_shipment_window(length)

    def state_fields(self):
        return {
            "current_order": list(self.current_order),
            "order_version": self.order_version,
            "delivery_committed": self.delivery_committed,
        }

    @staticmethod
    def _released(item):
        forces = item.get("contact_force_n") or {}
        return not item.get("grasped", False) and all(
            k in forces and forces[k] < 0.05 for k in ("robot_n", "left_finger_n", "right_finger_n")
        )

    def returned(self, name, state):
        item = state["entities"][name]
        home = self.home_positions[name]
        # The accepted workcell has two disjoint, coincident table colliders.
        # PhysX may split their reaction arbitrarily; measure the logical table
        # using both actual filter vectors, never net contact magnitude.
        vectors = item.get("support_contact_force_w", {})
        support = tuple(
            sum(vectors.get(n, (0, 0, 0))[i] for n in ("table_support", "table_slab_support"))
            for i in range(3)
        )
        return (
            self._released(item)
            and support[2] > 0.1
            and item.get("support_contact_n", {}).get("base", 0) < 0.01
            and all(abs(item["position"][i] - home[i]) < 0.035 for i in range(2))
            and abs(item["position"][2] - home[2]) < 0.025
            and max(abs(v) for v in item["velocity"]) < 0.035
            and max(abs(v) for v in item["angular_velocity"]) < 0.15
        )

    def cargo_ready(self, name, state):
        """Original containment/relative-speed rule plus explicit release sensing.

        Goods may rest on another required good: direct floor contact is not a
        packing requirement. The complete carton still needs real tray support.
        """
        return self.cargo_inside(name, state) and self._released(state["entities"][name])

    def extra_in_carton(self, state):
        base = state["entities"]["base"]
        params = self.parts["base"].parameters
        half = params["interior_half_size"]
        floor = params["support_height_m"]
        for name, center in self.clutter_centers.items():
            item = state["entities"][name]
            world = np.asarray(item["rotation"]) @ center + item["position"]
            x, y, z = (world - base["position"]) @ np.asarray(base["rotation"])
            if abs(x) <= half[0] and abs(y) <= half[1] and floor <= z <= floor + half[2]:
                return True
        return False

    def packed(self, state):
        return (
            all(self.cargo_ready(n, state) for n in self.current_order)
            and all(self.returned(n, state) for n in GOODS if n not in self.current_order)
            and not self.extra_in_carton(state)
        )

    def update(self, state, dt):
        self._apply_due_order(state["sim_time_s"])
        return (*super().update(state, dt), *self._screen_commands())

    def _screen_commands(self):
        page = order_page(self.current_order)
        return tuple(
            VisualCommand("order_screen", order_page(pair), opacity=float(order_page(pair) == page))
            for pair in ORDERS
        )

    def tray_contains_xy(self, point):
        # Intersection of inward halfplanes is an inscribed convex kernel of the
        # measured tray-rim contour, retaining its rounded corners. Distances
        # are normalized so the inherited 2 mm tolerance remains in metres.
        polygon = self.config.shipping_boundary.polygon_xy_m
        for a, b in zip(polygon, (*polygon[1:], polygon[0])):
            dx, dy = b[0] - a[0], b[1] - a[1]
            if (dx * (point[1] - a[1]) - dy * (point[0] - a[0])) / hypot(dx, dy) < -0.002:
                return False
        return True

    def loaded(self, state):
        if not self.closed(state) or not self.packed(state):
            return False
        entities = state["entities"]
        tray, base = entities["tray"], entities["base"]
        if min(base["rotation"][2][2], tray["rotation"][2][2]) < 0.98:
            return False
        floor = self.tray.parameters["support_height_m"]
        for name in self.corners:
            item = entities[name]
            if not self._released(item):
                return False
            if max(abs(v) for v in self.relative_velocity(item, tray)) > 0.03:
                return False
        bottom_z = min(p[2] for p in self.corners["base"])
        bottom = [p for p in self.corners["base"] if abs(p[2] - bottom_z) < 1e-9]
        for point in bottom:
            world = RigidPoint(point).position(base)
            delta = [world[i] - tray["position"][i] for i in range(3)]
            local = [sum(tray["rotation"][j][i] * delta[j] for j in range(3)) for i in range(3)]
            if (
                not self.tray_contains_xy(local[:2])
                or local[2] < floor - 0.002
                or local[2] > floor + 0.006
            ):
                return False
        return self._supported_on_tray(base, tray)

    def evaluate(self, state):
        state = self._shipment_terminal or state
        # Also protect direct evaluator callers: a due event wins a same-tick handoff.
        self._apply_due_order(state["sim_time_s"])
        if self.delivery_committed:
            return self._committed_result
        result = super().evaluate(state)
        metrics = {
            **result.metrics,
            "order_version": self.order_version,
            "required_objects": 2,
            "packed_count": sum(self.cargo_ready(n, state) for n in self.current_order),
            "unneeded_home": float(
                all(self.returned(n, state) for n in GOODS if n not in self.current_order)
            ),
            "revised_at_s": -1.0 if self.revised_at_s is None else self.revised_at_s,
        }
        for name in GOODS:
            metrics[f"required_{LABELS[name]}"] = float(name in self.current_order)
        metrics["extra_in_carton"] = int(self.extra_in_carton(state))
        exact_order = (
            metrics["packed_count"] == 2
            and bool(metrics["unneeded_home"])
            and not metrics["extra_in_carton"]
        )
        self._score_metrics = metrics
        checks = {
            "ordered_goods": metrics["packed_count"] == 2,
            "exact_order": exact_order,
            "closed": exact_order and bool(metrics.get("closed")),
            "loaded": bool(metrics.get("loaded")),
            "stable_delivery": result.status == TaskStatus.SUCCESS,
        }
        score, metrics = self.calculate_score(checks, result.status)
        result = replace(result, metrics=metrics, score=score)
        if result.status == TaskStatus.SUCCESS:
            self.delivery_committed = True
            self.delivered_order = self.current_order
            result = replace(result, reason="current_order_carton_shipped")
            self._committed_result = result
        return result

    def _subtask_points(self, subtasks):
        points = super()._subtask_points(subtasks)
        points["ordered_goods"] = (
            self.subtask_weights["ordered_goods"]
            * self._score_metrics["packed_count"]
            // len(self.current_order)
        )
        return points
