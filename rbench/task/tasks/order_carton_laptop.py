"""Pack the current laptop order, with zero or one independent timed revision.

The privileged reference expert sees current orders and measured geometry only.
Proposed future revisions are not included in scene samples or public state fields.
"""

from copy import deepcopy
from dataclasses import replace
from math import hypot, isfinite

import numpy as np
from omegaconf import OmegaConf

from rbench.env.scene.objects import RigidPoint
from rbench.env.scene.scene_types import VisualCommand
from rbench.task.base import TaskStatus
from rbench.task.language import instruction_template
from rbench.task.shared.subtask_score import WeightedSubtaskScore
from rbench.task.tasks.carton_ship import CartonShipTask
from rbench.task.tasks.order_carton_schedule import (
    GOODS,
    LABELS,
    ORDERS,
    order_page,
    sample_schedule,
)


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
        "order_expert_templates",
        "order_expert_max_actions",
    }

    def validate_config(self):
        super().validate_config()
        p = self.config.order_revision_probability
        if type(p) not in (int, float) or not isfinite(p) or not 0 <= p <= 1:
            raise ValueError("order_revision_probability must be in [0, 1]")
        window = self.config.order_change_window_s
        if len(window) != 2 or any(type(x) not in (int, float) or not isfinite(x) for x in window):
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
        if (
            type(self.config.order_expert_max_actions) is not int
            or self.config.order_expert_max_actions < 1
        ):
            raise ValueError("order_expert_max_actions must be a positive integer")
        if set(self.config.order_expert_templates) != {
            "table_grasp",
            "box_grasp",
            "box_place",
            "home_place",
            "before_tray",
            "after_tray",
        }:
            raise ValueError("incomplete current-order expert templates")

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
            and self.order_version == 0
            and schedule.revision is not None
            and now >= schedule.change_at_s
        ):
            self.current_order = schedule.revision
            self.order_version = 1
            self.revised_at_s = now
            self.since = None
            self._refresh_mass()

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
        support = base.get("support_contact_force_w", {}).get("tray", (0, 0, 0))
        upward = sum(support[i] * tray["rotation"][i][2] for i in range(3))
        required_support = self.mass_kg * 9.81 * 0.4
        return (
            base.get("support_contact_n", {}).get("tray", 0) > required_support
            and upward > required_support
            and abs(base["position"][2] - tray["floor_z"]) < 0.006
        )

    def evaluate(self, state):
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

    def expert_slot(self, name, state):
        """Use a vacant physical region; never move a retained good to rename slots."""
        base = state["entities"]["base"]
        slots = [tuple(p) for p in self.config.order_slots_local_m]
        occupied = set()
        for other in GOODS:
            if other == name or not self.cargo_inside(other, state, released=False):
                continue
            local = np.asarray(base["rotation"]).T @ (
                np.asarray(state["entities"][other]["position"]) - base["position"]
            )
            occupied.add(min(range(2), key=lambda i: np.linalg.norm(local[:2] - slots[i][:2])))
        available = [i for i in range(2) if i not in occupied]
        if not available:
            raise ValueError("no free packing region; remove an unneeded item first")
        # Prefer the validated right-hand drop region for the tall spray can
        # when the box is empty. Never displace a retained good to obtain it.
        selected = 1 if name == "cargo2" and len(available) == 2 else available[0]
        return slots[selected]

    def expert_target(self, name, state, context, step):
        if name in {"flap_above", "flap_outside", "flap_contact", "flap_push", "flap_retreat"}:
            point = super().expert_target(name, state, context, step)
            if step.get("target_id") == "west" and not self._over_tray(state):
                # Pushing the first flap can slide and turn the carton. When the
                # west approach is too close to the shoulder, use the outer half
                # of the same flap, keeping all waypoints on one hinge-parallel line.
                base = np.asarray(state["entities"]["base"]["rotation"])
                hinge = np.asarray(state["entities"]["west"]["position"])
                outside = self.config.fold.approach_m + self.config.fold.surface_clearance_m
                radial = hinge[:2] - outside * base[:2, 0] - self.parts["panda"].position[:2]
                distance = np.linalg.norm(radial)
                if distance < 0.25:
                    axis = base[:, 1]
                    shift = np.copysign(min(0.055, 0.28 - distance), radial @ axis[:2])
                    return (np.asarray(point) + shift * axis).tolist()
            return point
        if name == "return_home":
            home = self.home_positions[step["object_id"]]
            table = state["entities"]["table_support"]
            return {**table, "position": [*home[:2], table["floor_z"]], "half_size": [0.045, 0.045]}
        if name == "packing_slot":
            result = super().expert_target(name, state, context, step)
            return {
                **result,
                "position": RigidPoint(self.expert_slot(step["object_id"], state)).position(
                    state["entities"]["base"]
                ),
            }
        if name == "open_carton_flap":
            target = step["target_id"]
            item = state["entities"][target]
            angle, _, _ = self.angles(state)[target]
            base_r = state["entities"]["base"]["rotation"]
            local_axis = self.parts[target].parameters["hinge_axis_local"]
            return {
                **item,
                "handle_position": item["grasp_position"],
                "angle_rad": angle,
                "axis": tuple(
                    sum(base_r[i][j] * local_axis[j] for j in range(3)) for i in range(3)
                ),
            }
        return super().expert_target(name, state, context, step)

    def expert_step(self, step, state):
        # The standard repeat/selector interface dispatches one existing atomic skill.
        if (
            step.get("skill") == "wait"
            and step.get("condition", {}).get("name") == "dispatch_order_action"
        ):
            step = deepcopy(step["condition"]["step"])
        # A queued flap/push motion may become obsolete while the previous skill
        # retreats. Give an already supported carton time to complete its dwell.
        if self.since is not None and self.loaded(state):
            return {"skill": "wait", "condition": {"elapsed_s": 0.1}, "timeout_s": 1, "grip": -1}

        if (
            step.get("skill") == "move"
            and step.get("target_query") in {"flap_above", "flap_outside"}
            and step.get("target_id") in self.config.panel_ids
            and self._over_tray(state)
            and abs(self.angles(state)[step["target_id"]][0]) < 0.12
        ):
            # Recheck before each approach: descending beside an already closed
            # flap can hit its neighbour. Keep the later physical retreat and
            # every final closure/contact requirement unchanged.
            return {
                "skill": "wait",
                "condition": {"elapsed_s": 0.0},
                "timeout_s": 1,
                "grip": -1,
            }
        name = step.get("object_id")
        if step.get("skill") == "place" and name in GOODS:
            target = step.get("target_id")
            if target == "table_support" or (target == "base" and name == "cargo2"):
                # All three source meshes have bottom-local Z=0. This is an honest
                # small-drop home return. Only the tall spray can used the source
                # low box release; A/C retain the parent's above-rim placement.
                return {
                    **step,
                    "settings": {
                        "placement_entry_clearance_m": 0.04,
                        **step.get("settings", {}),
                        "placement_root_height_m": 0.0,
                        "placement_clearance_m": 0.0655 if target == "base" else 0.01,
                        "placement_support_id": target,
                        "require_precise_placement": True,
                        "release_on_support": False,
                        "stop_on_support": False,
                    },
                }
        selected = super().expert_step(step, state)
        if (
            selected.get("skill") == "grasp"
            and selected.get("object_id") == "cargo2"
            and selected.get("support_id") == "table_support"
            and self.order_version
            and state["entities"]["cargo2"]["rotation"][2][2] > 0.98
        ):
            unlisted = next(n for n in GOODS if n not in self.current_order)
            home = self.home_positions[unlisted]
            finger = state["robot"]["finger_mid_position"]
            if hypot(finger[0] - home[0], finger[1] - home[1]) < 0.05:
                # On a home return the wrist can sweep the adjacent upright can
                # off its base. Reorient above the can before lowering the jaws.
                x, y, z = state["entities"]["cargo2"]["grasp_position"]
                return {
                    **selected,
                    "settings": {
                        **selected["settings"],
                        "pre_grasp_waypoints_m": ((x, y, z + 0.24),),
                        "descent_linear_axis": "z",
                    },
                }
        if (
            selected.get("skill") == "grasp"
            and selected.get("object_id") == "cargo0"
            and selected.get("support_id") == "table_support"
        ):
            # Use a high pregrasp to clear the flaps, then approach the upper
            # body vertically with the jaws open on both sides of the stapler.
            return {
                **selected,
                "settings": {
                    **selected["settings"],
                    "approach_clearance_m": 0.32,
                    "grasp_clearance_m": 0.008,
                    "pre_grasp_width_m": state["robot"]["gripper_max_width_m"],
                    "descent_linear_axis": "z",
                },
            }
        return selected

    def expert_condition(self, name, state, context, condition):
        if name == "flap_contact_or_closed":
            # A finite-width finger can engage a rotating flap before its midpoint
            # reaches the nominal waypoint. Only contact on the requested flap
            # advances the approach; the subsequent fold still checks its angle.
            flap = state["entities"][condition["target_id"]]
            force = flap.get("contact_force_n") or {}
            if max(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) > 0.1:
                return True
        # Finish a stale waiting step so the selector can repair the new order.
        # This affects only the reference controller, never the task predicates.
        plan = context.get("order_action_plan", {})
        if (
            name in {"all_cargo_packed", "carton_carry_settled", "carton_loaded"}
            and plan.get("version", self.order_version) != self.order_version
        ):
            return True
        if name == "cargo_home":
            return self.returned(condition["object_id"], state)
        if name == "cargo_packed":
            return self.cargo_ready(condition["object_id"], state)
        if name == "order_action_budget_exhausted":
            return False
        return super().expert_condition(name, state, context, condition)

    def _template(self, key, name=None):
        data = OmegaConf.to_container(self.config.order_expert_templates[key], resolve=True)
        if name is None:
            return deepcopy(data)
        source = data.get("object_id")

        def swap(value):
            if isinstance(value, str):
                return name if value in {source, "$object_id"} else value
            if isinstance(value, list):
                return [swap(x) for x in value]
            if isinstance(value, dict):
                return {k: swap(v) for k, v in value.items()}
            return value

        return swap(data)

    @staticmethod
    def _expand_static_steps(steps):
        from rbench.experts.sequence import bind

        result = []
        for step in steps:
            if "repeat" not in step:
                result.append(deepcopy(step))
                continue
            repeat = step["repeat"]
            for item in repeat["targets"]:
                result.extend(
                    OrderCartonLaptopTask._expand_static_steps(bind(repeat["steps"], item))
                )
        return result

    def _plan_current_actions(self, state):
        held = [n for n in (*GOODS, "base") if state["entities"][n].get("grasped", False)]
        if "base" in held:
            # A revision while carrying must not ask for a second grasp or wait
            # for now-invalid contents before physically putting the carton down.
            step = next(
                s
                for s in self._template("before_tray")
                if s.get("skill") == "place" and s.get("object_id") == "base"
            )
            step["until"] = {"name": "carton_stage_on_tray"}
            return [step]
        if held:
            name = held[0]
            if name not in self.current_order:
                return [self._template("home_place", name)]
            # Put a currently held good down at home before opening a blocked lid.
            blocked = any(angle < 1.3 for angle, _, _ in self.angles(state).values())
            return [self._template("home_place" if blocked else "box_place", name)]
        if not self.packed(state):
            # Passive flaps are opened with a measured, contact-gated hinge skill.
            # This recovery route is a native-validation requirement, not a weld.
            blocked = [n for n, (angle, _, _) in self.angles(state).items() if angle < 1.3]
            if blocked:
                name = blocked[0]
                return [
                    {
                        "skill": "turn_handle",
                        "target_id": name,
                        "target_query": "open_carton_flap",
                        "angle_rad": 1.9198621771937625,
                        "timeout_s": 30,
                        "settings": {
                            "approach_height_m": 1.35,
                            "retreat_height_m": 1.4,
                            "grasp_height_offset_m": 0.025,
                            "gripper_open_width_m": 0.08,
                        },
                        "contacts": [[name, ["panda_leftfinger", "panda_rightfinger"]]],
                    }
                ]
            for name in GOODS:
                if name not in self.current_order and not self.returned(name, state):
                    grasp = self._template(
                        "box_grasp"
                        if self.cargo_inside(name, state, released=False)
                        else "table_grasp",
                        name,
                    )
                    return [grasp, self._template("home_place", name)]
            for name in self.current_order:
                if not self.cargo_ready(name, state):
                    grasp = (
                        "box_grasp"
                        if self.cargo_inside(name, state, released=False)
                        else "table_grasp"
                    )
                    return [self._template(grasp, name), self._template("box_place", name)]
        if not self._over_tray(state):
            return self._expand_static_steps(self._template("before_tray"))
        if self.loaded(state):
            # Check again after a short physical interval; do not wait for a
            # hidden schedule or end the controller before the evaluator commits.
            return [{"skill": "wait", "condition": {"elapsed_s": 0.1}, "timeout_s": 1}]
        return self._expand_static_steps(self._template("after_tray"))

    def expert_targets(self, selector, state, completed, context):
        if selector != "current_order_actions":
            return super().expert_targets(selector, state, completed, context)
        if self.delivery_committed:
            return [], True
        plan = context.setdefault(
            "order_action_plan", {"version": self.order_version, "steps": [], "count": 0}
        )
        if plan["version"] != self.order_version:
            plan["steps"] = []
            plan["version"] = self.order_version
        if plan["count"] >= self.config.order_expert_max_actions:
            return [
                {
                    "key": "order-action-budget",
                    "step": {
                        "skill": "wait",
                        "condition": {"name": "order_action_budget_exhausted"},
                        "timeout_s": 0.1,
                    },
                }
            ], False
        if not plan["steps"]:
            plan["steps"] = self._plan_current_actions(state)
        step = plan["steps"].pop(0)
        plan["count"] += 1
        return [{"key": f"order-action-{plan['count']}", "step": step}], False

    def video_labels(self, state):
        names = "+".join(LABELS[n] for n in self.current_order)
        return (
            f"52+61 laptop order | {names} | t={state['sim_time_s']:.1f}s",
            "A=wooden toy, B=spray can, C=stapler | return unneeded goods",
            f"Current order packed: {self.packed(state)} | Closed: {self.closed(state)}",
        )
