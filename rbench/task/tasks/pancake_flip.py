from copy import deepcopy
from dataclasses import replace
from functools import lru_cache
from itertools import product
from math import acos, ceil, cos, dist, exp, isfinite, pi, sin, sqrt, tan
from pathlib import Path

import numpy as np

from rbench.env.scene.scene_types import VisualCommand
from rbench.experts.geometry import multiply
from rbench.motion.types import Pose
from rbench.task.base import ContinuousTask as ContinuousTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.predicates import supported as supported
from rbench.task.shared.progress_score import weighted_score
from rbench.utils.config import keys

__all__ = [
    "PancakeFlipTask",
    "_SteakAppearance",
    "_adapt_pickup",
    "_food_touches_table",
    "_plate_fraction",
    "_prepare_tabletop_distractors",
    "_safely_lifted",
    "_seat_utensil",
    "_tabletop_geometry",
    "_tabletop_placement_clear",
    "_tabletop_rotated_bounds",
    "_tabletop_sample",
    "_tabletop_separated",
    "_tabletop_visible",
    "steak_on_hotplate",
    "step_single_side_cooking",
]

# Contact-gated steak cooking, with preserved two-sided and single-side modes.

_RELEASE_RETREAT_DISTANCES_M = {
    "spatula_release_retreat_15mm": 0.015,
    "spatula_release_retreat_30mm": 0.030,
    "spatula_release_retreat_50mm": 0.050,
}

_FIXED_TIP_ANGLES_DEG = {
    "spatula_fixed_tip_12p5": 12.5,
    "spatula_fixed_tip_10": 10.0,
    "spatula_fixed_tip_7p5": 7.5,
    "spatula_fixed_tip_5": 5.0,
}


def _fixed_tip_orientation(name):
    half_angle = _FIXED_TIP_ANGLES_DEG[name] * pi / 360
    return (cos(half_angle), 0.0, sin(half_angle), 0.0)


def _fixed_tip_frame(task, state, context):
    """One physical pivot and one deadline for all four contact-loaded segments."""
    key = "spatula_fixed_tip_frame"
    if key not in context:
        tool = state["entities"]["spatula"]
        pose = Pose(tuple(tool["position"]), tuple(tool["orientation_wxyz"]))
        toe = tuple(max(task.blade_points(), key=lambda point: point[0]))
        now = state["sim_time_s"]
        context[key] = {
            "toe_local_m": list(toe),
            "anchor_world_m": list(pose.apply(toe)),
            "started_s": now,
            "deadline_s": now + 20.0,
        }
    return context[key]


def _release_retreat_frame(state, context):
    """Freeze the open gripper's withdrawal ray once, before the first waypoint."""
    key = "spatula_release_retreat_frame"
    if key not in context:
        robot = state["robot"]
        origin = tuple(robot["finger_mid_position"])
        hand = tuple(robot["hand_position"])
        if (
            len(origin) != 3
            or len(hand) != 3
            or any(not isfinite(value) for value in (*origin, *hand))
        ):
            raise ValueError("release retreat requires finite hand and finger positions")
        delta = tuple(hand[i] - origin[i] for i in range(3))
        length = sqrt(sum(value * value for value in delta))
        if not isfinite(length) or length < 1e-6:
            raise ValueError("release retreat direction is degenerate")
        orientation = Pose((0, 0, 0), tuple(robot["hand_quaternion"])).orientation_wxyz
        context[key] = {
            "origin_m": list(origin),
            "direction": [value / length for value in delta],
            "orientation_wxyz": list(orientation),
            "captured_sim_time_s": state["sim_time_s"],
        }
    return context[key]


class PancakeFlipTask(ContinuousTask):
    task_id = "PANCAKE-FLIP-01"
    run_to_task_terminal = True
    instruction = "Cook both sides of the steak on the preheated hotplate with the spatula, use its browning faces and edges to judge heating, then serve it without burning either side."
    config_fields = ContinuousTask.config_fields | {
        "hotplate_temperature_c",
        "heating_time_constant_s",
        "cooking_scale",
        "cooked_range",
        "burn_limit",
        "cook_target",
        "entry_offset_m",
        "braced_entry_clearance_m",
        "scoop_offset_m",
        "surface_conduction_fraction",
        "layout_clearance_m",
        "adjust_fixed_plate_clearance",
        "recenter_tolerance_m",
        "scoop_clearance_m",
        "scoop_retry_distance_m",
        "scoop_max_attempts",
        "scoop_advance_m",
        "scoop_min_overlap_m",
        "scoop_deep_insertion",
        "scoop_min_coverage",
        "scoop_level_lift",
        "cooking_mode",
        "utensil_return_position_tolerance_m",
        "utensil_return_orientation_deg",
        "physical_serving_geometry",
        "table_contact_dwell_s",
        "tabletop_distractors",
        "expert_pickup_hand_half_turn",
    }

    def _pickup_hand_half_turn(self):
        enabled = self.config.get("expert_pickup_hand_half_turn", False)
        if type(enabled) is not bool:
            raise ValueError("expert_pickup_hand_half_turn must be boolean")
        if enabled and not self.single_side:
            raise ValueError("expert_pickup_hand_half_turn requires single_side cooking")
        return enabled

    def validate_config(self):
        super().validate_config()
        self._pickup_hand_half_turn()

    @property
    def single_side(self):
        return self.config.get("cooking_mode", "two_sided") == "single_side"

    def sample_episode(self, seed):
        half_turn = self._pickup_hand_half_turn()
        if self.config.get("cooking_mode", "two_sided") not in {"two_sided", "single_side"}:
            raise ValueError("cooking_mode must be two_sided or single_side")
        self.instruction = (
            "Cook one side of the steak, judge its doneness from the colour of the whole piece, "
            "then lift it once with the spatula and serve it on the plate without flipping it."
            if self.single_side
            else type(self).instruction
        )
        super().sample_episode(seed)
        original = {e["entity_id"]: e for e in self.config.entities}
        entities = {e.entity_id: e for e in self.definitions}
        if half_turn and not entities["spatula"].parameters.get("metadata", {}).get(
            "pickup_calibration"
        ):
            raise ValueError("expert_pickup_hand_half_turn requires spatula pickup_calibration")
        hotplate = entities["hotplate"]
        choices = hotplate.parameters.get("asset_choices")
        if choices:
            selected = self.rng.choice(choices)
            hotplate = replace(
                hotplate, asset_id=selected["asset_id"], parameters=dict(selected["parameters"])
            )
            entities["hotplate"] = hotplate
        adjust_plate = self.config.get("adjust_fixed_plate_clearance", False)
        if type(adjust_plate) is not bool:
            raise ValueError("adjust_fixed_plate_clearance must be boolean")
        for name, direction in (("spatula", -1), ("plate", 1)):
            entity = entities[name]
            center = original[name]["position"][1]
            radius = self.config.position_jitter_m[name][1]
            low, high = center - radius, center + radius
            half_y = entity.parameters["half_size"][1]
            if name == "spatula":
                half_y = max(half_y, entities["tool_pad"].parameters["half_size"][1])
            gap = hotplate.parameters["half_size"][1] + half_y + self.config.layout_clearance_m
            if direction < 0:
                high = min(high, hotplate.position[1] - gap)
            else:
                low = max(low, hotplate.position[1] + gap)
            if name == "plate" and radius == 0 and adjust_plate:
                # Keep a fixed destination only while the existing clearance allows it.
                low = high = max(center, hotplate.position[1] + gap)
            if low > high:
                raise ValueError(f"No collision-free {name} region for this cooker")
            entities[name] = replace(
                entity,
                position=(
                    entity.position[0],
                    self.rng.uniform(low, high),
                    entity.position[2],
                ),
            )
        surface = next(p for p in hotplate.parameters["parts"] if p["name"] == "plate")
        food = entities["pancake"]
        self._hotplate_surface_xy = tuple(surface["position"][:2])
        self._hotplate_support_height = hotplate.parameters["support_height_m"]
        self._hotplate_radius_squared = (
            hotplate.parameters.get("support_radius_m", min(surface["half_size"][:2])) ** 2
        )
        if self.single_side:
            self._food_mass = food.parameters["mass_kg"]
        self._food_half_height = food.parameters["half_size"][2]
        jitter = [food.position[i] - original["pancake"]["position"][i] for i in range(2)]
        entities["pancake"] = replace(
            food,
            position=(
                *(hotplate.position[i] + surface["position"][i] + jitter[i] for i in range(2)),
                hotplate.position[2]
                + hotplate.parameters["support_height_m"]
                + food.parameters["half_size"][2]
                + 0.001,
            ),
        )
        shift = [
            entities["spatula"].position[i] - original["spatula"]["position"][i] for i in range(3)
        ]
        pad = entities["tool_pad"]
        entities["tool_pad"] = replace(
            pad, position=tuple(pad.position[i] + shift[i] for i in range(3))
        )

        seated = _seat_utensil(entities) if self.single_side else None
        if seated is not None:
            self.sampled["natural_rest_initial_pose"] = seated
        self._utensil_grasp_state = {}
        self.definitions = tuple(entities[e.entity_id] for e in self.definitions)
        self.origins = {e.entity_id: e.position for e in self.definitions}
        self.sampled["positions"] = {
            name: list(entities[name].position)
            for name in ("hotplate", "pancake", "spatula", "tool_pad", "plate")
        }
        self.sampled["jittered_positions"] = {
            name: self.sampled["positions"][name] for name in self.config.position_jitter_m
        }
        self.sampled["hotplate_usd"] = hotplate.parameters["usd_path"]
        geometry = self.config.get("physical_serving_geometry")
        if self.single_side and geometry:
            if len(geometry["food_outline"]) < 3 or len(geometry["plate_outline"]) < 3:
                raise ValueError("Serving outlines need at least three vertices")
        self.palette = food.parameters["thermal_palette"]
        self.thermal_parts = food.parameters.get("metadata", {}).get("thermal_parts", {})
        self.steak_appearance = None
        self.steak_appearance_spec = None
        if food.parameters.get("metadata", {}).get("vertex_thermal_appearance"):
            self.steak_appearance_spec = (food.parameters["usd_path"], food.parameters["half_size"])

        self.apply_tabletop_distractors(seed)

    def apply_tabletop_distractors(self, seed):

        _attach_tabletop_distractors(self, seed)

    def steak_visual_model(self):
        # Configuration resolves before Kit loads its USD Python bindings.
        if self.steak_appearance is None and self.steak_appearance_spec is not None:
            self.steak_appearance = _SteakAppearance.from_usd(*self.steak_appearance_spec)
        return self.steak_appearance

    def surface_color(self, face):
        def mix(a, b, amount):
            amount = min(1, max(0, amount))
            return tuple(x + (y - x) * amount for x, y in zip(a, b))

        color = mix(self.palette["raw"], self.palette["warm"], (self.temperatures[face] - 25) / 45)
        color = mix(color, self.palette["golden"], self.cook[face] / self.config.cook_target)
        return mix(
            color,
            self.palette["burned"],
            (self.cook[face] - self.config.cook_target)
            / (self.config.burn_limit - self.config.cook_target),
        )

    def reset_state(self):
        self._utensil_grasp_state = {}
        self.temperatures = [25.0, 25.0]
        self.cook = [0.0, 0.0]
        self.last_spatula_s = -10.0
        self.flipped = False
        self.scooped = False
        self.steak_manipulated = False
        self.direct_grasp_first_s = None
        self.direct_grasp_left_n = 0.0
        self.direct_grasp_right_n = 0.0
        self._legal_steak_checks = dict.fromkeys(
            ("cooked", "scooped", "served", "utensil_returned"), False
        )
        self.table_contact_since = None
        self.table_contact_duration_s = 0.0
        self.table_contact_failed = False
        self.utensil_home = None
        self.utensil_home_locked = False
        getattr(self, "sampled", {}).pop("utensil_return_reference", None)
        self.last_face = 0
        self.color_step = -1
        if getattr(self, "steak_appearance", None) is not None:
            self.steak_appearance.reset()
        self.process = {
            "cook": [0.0, 0.0],
            "temperature_c": [25.0, 25.0],
            "flipped": False,
        }
        if self.single_side:
            self.process = {
                "cook": 0.0,
                "temperature_c": 25.0,
                "cooking_mode": "single_side",
                "scooped": False,
            }

    def utensil_return_reference(self):
        if self.utensil_home is not None:
            return self.utensil_home
        spec = next(e for e in self.definitions if e.entity_id == "spatula")
        return {
            "position": list(self.origins["spatula"]),
            "orientation_wxyz": list(spec.parameters["initial_orientation_wxyz"]),
        }

    def update_utensil_home(self, state):
        if self.utensil_home_locked:
            return
        tool = state["entities"]["spatula"]
        force = tool.get("contact_force_n", {})
        if (
            tool.get("grasped", False)
            or max(
                force.get("robot_n", 0),
                force.get("left_finger_n", 0),
                force.get("right_finger_n", 0),
            )
            >= 0.08
        ):
            self.utensil_home_locked = True
            return
        spec = next(e for e in self.definitions if e.entity_id == "spatula")
        q = tool.get("orientation_wxyz")
        if q is None:
            return
        initial = spec.parameters["initial_orientation_wxyz"]
        if (
            dist(tool["position"], self.origins["spatula"]) < 0.01
            and abs(sum(a * b for a, b in zip(q, initial))) > cos(5 * pi / 360)
            and tool.get("support_contact_force_w", {}).get("tool_pad", (0, 0, 0))[2]
            > 0.5 * spec.parameters["mass_kg"] * 9.81
            and sum(v * v for v in tool["velocity"]) < 0.005**2
            and sum(v * v for v in tool.get("angular_velocity", (0, 0, 0))) < 0.05**2
        ):
            self.utensil_home = {"position": list(tool["position"]), "orientation_wxyz": list(q)}
            self.sampled["utensil_return_reference"] = self.utensil_home

    def utensil_return_errors(self, state):
        tool = state["entities"]["spatula"]
        ref = self.utensil_return_reference()
        q = tool.get("orientation_wxyz")
        if q is None:
            return dist(tool["position"], ref["position"]), pi
        initial = ref["orientation_wxyz"]
        norm = sqrt(sum(v * v for v in q) * sum(v * v for v in initial))
        dot = abs(sum(a * b for a, b in zip(q, initial))) / norm if norm else 0
        return dist(tool["position"], ref["position"]), 2 * acos(min(1, dot))

    def utensil_return_ready(self, state, *, released):
        tool = state["entities"]["spatula"]
        spec = next(e for e in self.definitions if e.entity_id == "spatula")
        if self.single_side and self.config.get("physical_serving_geometry"):
            support = tool.get("support_contact_force_w", {}).get("tool_pad", (0, 0, 0))[2]
            if not released:
                return support > 0.005 and tool.get("grasped", False)
            return (
                support > 0.5 * spec.parameters["mass_kg"] * 9.81
                and not tool.get("grasped", False)
                and tool.get("contact_force_n", {}).get("robot_n", 0) < 0.08
                and sum(v * v for v in tool["velocity"]) < 0.025**2
                and sum(v * v for v in tool.get("angular_velocity", (0, 0, 0))) < 0.10**2
            )
        position_error, angle = self.utensil_return_errors(state)
        limit = (
            self.config.get("utensil_return_orientation_deg", 5) * pi / 180 if released else 0.025
        )
        position_limit = self.config.get("utensil_return_position_tolerance_m", 0.006)
        if not released:
            position_limit = min(position_limit, 0.002)
        # A closed gripper still carries weight; require contact before opening,
        # then verify load-bearing support once the gripper has released.
        support_threshold = 0.5 * spec.parameters["mass_kg"] * 9.81 if released else 0.005
        ready = (
            position_error <= position_limit
            and angle < limit
            and tool.get("support_contact_force_w", {}).get("tool_pad", (0, 0, 0))[2]
            > support_threshold
            and sum(v * v for v in tool["velocity"]) < 0.025**2
            and sum(v * v for v in tool.get("angular_velocity", (0, 0, 0))) < 0.10**2
        )
        if released:
            return (
                ready
                and supported(state, "spatula", "tool_pad", radius=0.09, height=0.10)
                and tool.get("contact_force_n", {}).get("robot_n", 0) < 0.08
            )
        return ready and tool.get("grasped", False)

    def physically_served(self, state):
        geometry = self.config.get("physical_serving_geometry")
        if not geometry or _food_touches_table(state) is not False:
            return False
        food = state["entities"]["pancake"]
        force = food.get("contact_force_n") or {}
        if not (
            food.get("support_contact_n", {}).get("plate", 0) > 0.005
            and food.get("support_contact_n", {}).get("spatula", 0) < 0.005
            and not food.get("grasped", False)
            and max(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) < 0.08
            and sum(v * v for v in food["velocity"]) < 0.025**2
        ):
            return False
        plate = state["entities"]["plate"]
        return _plate_fraction(food, plate, *self.serving_outlines(geometry)) > 0.5

    def serving_outlines(self, geometry):
        """Cache numeric outlines so per-step geometry checks avoid config lookups."""
        cached = getattr(self, "_serving_outlines_cache", None)
        if cached is None or cached[0] is not geometry:
            outlines = tuple(
                tuple(tuple(float(value) for value in point) for point in geometry[key])
                for key in ("food_outline", "plate_outline")
            )
            cached = (geometry, outlines)
            self._serving_outlines_cache = cached
        return cached[1]

    def thermal_visuals(self):
        appearance = self.steak_visual_model()
        if appearance is not None:
            return appearance.commands(
                self.cook,
                uniform=self.single_side,
                cooked_limit=self.config.cooked_range[1],
                burn_limit=self.config.burn_limit,
            )
        colors = [self.surface_color(i) for i in range(2)]
        commands = [VisualCommand("pancake", f"face{i}", color=colors[i]) for i in range(2)]
        for name, binding in self.thermal_parts.items():
            weight = binding["face1_weight"]
            if binding.get("fat", False):
                temperature = (1 - weight) * self.temperatures[0] + weight * self.temperatures[1]
                cook = (1 - weight) * self.cook[0] + weight * self.cook[1]
                amount = min(1, max(0, (temperature - 35) / 100))
                color = tuple(
                    a + amount * (b - a) for a, b in zip((0.94, 0.85, 0.66), (0.61, 0.40, 0.18))
                )
                char = min(
                    1,
                    max(
                        0,
                        (cook - self.config.cook_target)
                        / (self.config.burn_limit - self.config.cook_target),
                    ),
                )
                color = tuple(c * (1 - char) + 0.025 * char for c in color)
            else:
                color = tuple((1 - weight) * a + weight * b for a, b in zip(*colors))
            commands.append(VisualCommand("pancake", name, color=color))
        return tuple(commands)

    def on_hotplate(self, state):
        return steak_on_hotplate(
            state["entities"]["pancake"],
            state["entities"]["hotplate"],
            self._hotplate_surface_xy,
            self._hotplate_radius_squared,
            self._hotplate_support_height,
            self._food_half_height,
        )

    def update_table_contact(self, state):
        dwell = self.config.get("table_contact_dwell_s", 0.10)
        if (
            not isinstance(dwell, (int, float))
            or isinstance(dwell, bool)
            or not isfinite(dwell)
            or dwell <= 0
        ):
            raise ValueError("table_contact_dwell_s must be finite and positive")
        now = state["sim_time_s"]
        if _food_touches_table(state) is True:
            if self.table_contact_since is None:
                self.table_contact_since = now
            duration = max(0.0, now - self.table_contact_since)
            if duration + 1e-9 >= dwell:
                self.table_contact_failed = True
        else:
            self.table_contact_since = None
            duration = 0.0
        self.table_contact_duration_s = duration

    def _observe_steak_grasp(self, state):
        forces = state["entities"]["pancake"].get("contact_force_n") or {}
        left = forces.get("left_finger_n", 0.0)
        right = forces.get("right_finger_n", 0.0)
        # A proximity-only grasp estimate cannot disqualify the episode.
        if self.direct_grasp_first_s is None and left > 0.1 and right > 0.1:
            self.direct_grasp_first_s = state["sim_time_s"]
            self.direct_grasp_left_n = left
            self.direct_grasp_right_n = right

    def update(self, state, dt):
        single_side = self.single_side
        if single_side:
            self._observe_steak_grasp(state)
            self.update_table_contact(state)
            self.update_utensil_home(state)
        pancake = state["entities"]["pancake"]
        support = pancake.get("support_contact_n", {})
        face = 0 if pancake["rotation"][2][2] > 0 else 1
        if support.get("spatula", 0) > 0.01:
            self.last_spatula_s = state["sim_time_s"]
        if face != self.last_face and state["sim_time_s"] - self.last_spatula_s < 1.0:
            self.flipped = True
        self.last_face = face
        contact = self.on_hotplate(state)
        if single_side:
            floor = state["entities"]["hotplate"]["position"][2] + self._hotplate_support_height
            if (
                state["entities"]["spatula"].get("grasped", False)
                and pancake.get("support_contact_force_w", {}).get("spatula", (0, 0, 0))[2]
                > 0.5 * self._food_mass * 9.81
                and support.get("hotplate", 0) < 0.005
                and support.get("plate", 0) < 0.005
                and pancake["position"][2] > floor + self._food_half_height + 0.015
            ):
                self.scooped = True
            # One task-level doneness state drives every visible surface.
            temperature, cook = step_single_side_cooking(
                self.config, self.temperatures[0], self.cook[0], contact, dt
            )
            self.temperatures[:] = [temperature, temperature]
            self.cook[:] = [cook, cook]
        else:
            previous = list(self.temperatures)
            for i in range(2):
                target = (
                    self.config.hotplate_temperature_c
                    if contact and i == face
                    else 25.0
                    + self.config.surface_conduction_fraction * max(previous[1 - i] - 25, 0)
                )
                self.temperatures[i] += (target - self.temperatures[i]) * (
                    1 - exp(-dt / self.config.heating_time_constant_s)
                )
                self.cook[i] += max(self.temperatures[i] - 70, 0) * dt / self.config.cooking_scale
        appearance = self.steak_visual_model()
        if appearance is not None:
            appearance.step(self.temperatures, dt)
        self.process = {
            "cook": list(self.cook),
            "temperature_c": list(self.temperatures),
            "flipped": self.flipped,
        }
        if single_side:
            self.process = {
                "cook": self.cook[0],
                "temperature_c": self.temperatures[0],
                "cooking_mode": "single_side",
                "scooped": self.scooped,
                "table_contact_s": self.table_contact_duration_s,
                "table_contact_failed": self.table_contact_failed,
            }
        # Continuous vertex materials need smoother visual updates; the thermal
        # integration and all task thresholds still run at the physics rate.
        tick = int(state["sim_time_s"] * (5 if appearance is not None else 2))
        if tick == self.color_step:
            return ()
        self.color_step = tick
        return self.thermal_visuals()

    def hotplate_center(self, state):
        spec = next(e for e in self.definitions if e.entity_id == "hotplate")
        surface = next(p for p in spec.parameters["parts"] if p["name"] == "plate")
        body = state["entities"]["hotplate"]
        return [
            body["position"][i]
            + sum(body["rotation"][i][j] * surface["position"][j] for j in range(3))
            for i in range(3)
        ]

    def blade_points(self):
        from itertools import product

        spec = next(e for e in self.definitions if e.entity_id == "spatula")
        actual = spec.parameters.get("metadata", {}).get("scoop_blade_vertices_m")
        if actual:
            return actual
        blade = next(p for p in spec.parameters["parts"] if p["name"] == "blade")
        return [
            [blade["position"][j] + signs[j] * blade["half_size"][j] for j in range(3)]
            for signs in product((-1, 1), repeat=3)
        ]

    def projected_blade_edge(self, rotation):
        return max(
            sum(rotation[0][j] * point[j] for j in range(3)) for point in self.blade_points()
        )

    def scoop_boundary_radius(self, parameters):
        if self.config.get("scoop_deep_insertion", False) and parameters.get("metadata", {}).get(
            "scoop_braced_pan", False
        ):
            bounds = parameters["metadata"].get("pan_bounds_m")
            if bounds is not None:
                return bounds[1][0]
            return min(parameters["half_size"][:2])
        return parameters.get("support_radius_m", parameters["half_size"][0])

    def scoop_contact_ready(self, state):
        food, tool = state["entities"]["pancake"], state["entities"]["spatula"]
        specs = {e.entity_id: e for e in self.definitions}
        blade = next(p for p in specs["spatula"].parameters["parts"] if p["name"] == "blade")
        offset = [food["position"][i] - tool["position"][i] for i in range(3)]
        local = [sum(tool["rotation"][j][i] * offset[j] for j in range(3)) for i in range(3)]
        relative = [
            [
                sum(tool["rotation"][k][i] * food["rotation"][k][j] for k in range(3))
                for j in range(3)
            ]
            for i in range(3)
        ]
        normal_half = sum(
            abs(relative[2][j]) * specs["pancake"].parameters["half_size"][j] for j in range(3)
        )
        food_half_x = sum(
            abs(relative[0][j]) * specs["pancake"].parameters["half_size"][j] for j in range(3)
        )
        overlap_x = min(blade["position"][0] + blade["half_size"][0], local[0] + food_half_x) - max(
            blade["position"][0] - blade["half_size"][0], local[0] - food_half_x
        )
        overlap = self.config.get("scoop_min_overlap_m", 0.015)
        if type(overlap) not in (int, float) or not 0 < overlap <= 0.03:
            raise ValueError("scoop_min_overlap_m must be finite and within (0, 0.03]")
        return (
            tool.get("grasped", False)
            and not food.get("grasped", False)
            and overlap_x > min(overlap, 1.5 * food_half_x)
            and abs(local[1] - blade["position"][1]) < blade["half_size"][1] - 0.005
            and 0 < local[2] < blade["position"][2] + blade["half_size"][2] + normal_half + 0.006
            and food.get("support_contact_force_w", {}).get("spatula", (0, 0, 0))[2]
            > 0.5 * specs["pancake"].parameters["mass_kg"] * 9.81
        )

    def scoop_coverage(self, state):
        """Food footprint inside the blade envelope; force checks remain separate."""
        food, tool = (state["entities"][key] for key in ("pancake", "spatula"))
        specs = {e.entity_id: e for e in self.definitions}
        blade = next(p for p in specs["spatula"].parameters["parts"] if p["name"] == "blade")
        half = specs["pancake"].parameters["half_size"]
        relative = [
            [
                sum(tool["rotation"][j][i] * food["rotation"][j][k] for j in range(3))
                for k in range(3)
            ]
            for i in range(2)
        ]
        delta = [food["position"][i] - tool["position"][i] for i in range(3)]
        center = [sum(tool["rotation"][j][i] * delta[j] for j in range(3)) for i in range(2)]
        coverage = 1.0
        for i in range(2):
            radius = sum(abs(relative[i][j]) * half[j] for j in range(3))
            low = blade["position"][i] - blade["half_size"][i]
            high = blade["position"][i] + blade["half_size"][i]
            overlap = max(0, min(high, center[i] + radius) - max(low, center[i] - radius))
            coverage *= min(1, overlap / (2 * radius))
        return coverage

    def scoop_coverage_ready(self, state):
        minimum = self.config.get("scoop_min_coverage", 0.70)
        if type(minimum) not in (int, float) or not 0.5 < minimum <= 1:
            raise ValueError("scoop_min_coverage must be within (0.5, 1]")
        return self.scoop_coverage(state) >= minimum

    @staticmethod
    def scoop_pose_event(state):
        return {
            "time": state["sim_time_s"],
            **{key: list(state["entities"][key]["position"]) for key in ("pancake", "spatula")},
        }

    @staticmethod
    def recent_scoop_event(state, event):
        # Carrying and task scoring never use this one-step action handoff.
        return (
            event is not None
            and 0 <= state["sim_time_s"] - event["time"] <= 0.02
            and state["entities"]["spatula"].get("grasped", False)
            and not state["entities"]["pancake"].get("grasped", False)
            and all(
                dist(state["entities"][key]["position"], event[key]) <= 0.001
                for key in ("pancake", "spatula")
            )
        )

    def expert_observe(self, state, context):
        self._expert_context = context
        if self.scoop_contact_ready(state):
            context["scoop_contact_event"] = self.scoop_pose_event(state)
        if self.expert_condition("spatula_centered", state, context, {}):
            context["scoop_centered_event"] = self.scoop_pose_event(state)
        if self.config.get("scoop_deep_insertion", False) and self.expert_condition(
            "spatula_majority_supported", state, context, {}
        ):
            context["scoop_majority_event"] = self.scoop_pose_event(state)

    def side_push_plan(self, state, context):
        """Place the blade beside the food and push tangentially without lifting it."""
        from math import atan2, cos, hypot, sin

        from rbench.env.scene.objects import _rotation_matrix

        if "side_push_plan" in context:
            return context["side_push_plan"]
        food = state["entities"]["pancake"]
        center = self.hotplate_center(state)
        delta = [food["position"][i] - center[i] for i in range(2)]
        distance = hypot(*delta)
        outward = [x / max(distance, 1e-9) for x in delta]
        tangent = [-outward[1], outward[0]]
        if tangent[0] < 0:
            tangent = [-x for x in tangent]
        yaw = atan2(tangent[1], tangent[0])
        orientation = [cos(yaw / 2), 0, 0, sin(yaw / 2)]
        rotation = _rotation_matrix(orientation)
        specs = {e.entity_id: e for e in self.definitions}
        blade = next(p for p in specs["spatula"].parameters["parts"] if p["name"] == "blade")
        offset = [sum(rotation[i][j] * blade["position"][j] for j in range(3)) for i in range(3)]
        points = [
            [sum(rotation[i][j] * p[j] for j in range(3)) for i in range(3)]
            for p in self.blade_points()
        ]
        edge = min(sum(outward[i] * (p[i] - offset[i]) for i in range(2)) for p in points)
        food_rotation = food["rotation"]
        radius = sum(
            abs(sum(outward[i] * food_rotation[i][j] for i in range(2)))
            * specs["pancake"].parameters["half_size"][j]
            for j in range(3)
        )
        floor = (
            state["entities"]["hotplate"]["position"][2]
            + specs["hotplate"].parameters["support_height_m"]
        )
        start = [
            food["position"][i] + outward[i] * (radius - edge + 0.004) - offset[i] for i in range(2)
        ]
        start.append(floor + 0.0035 - min(p[2] for p in points))
        plan = dict(start=start, outward=outward, distance=distance, orientation=orientation)
        context["side_push_plan"] = plan
        return plan

    def inverted_push_plan(self, state, context, draw=False):
        """Turn the blade over and lower its front edge while keeping the handle raised."""
        from math import atan2, cos, hypot, radians, sin

        from rbench.env.scene.objects import _rotation_matrix

        key = "inverted_draw_plan" if draw else "inverted_push_plan"
        if key in context:
            return context[key]
        food = state["entities"]["pancake"]
        center = self.hotplate_center(state)
        delta = [food["position"][i] - center[i] for i in range(2)]
        distance = hypot(*delta)
        outward = [v / max(distance, 1e-9) for v in delta]
        yaw = atan2(outward[1], outward[0]) if draw else atan2(-outward[1], -outward[0])
        pitch = radians(30)
        # Rz(yaw) Ry(pitch) Rx(pi): the original top face faces downward.
        cy, sy, cp, sp = cos(yaw / 2), sin(yaw / 2), cos(pitch / 2), sin(pitch / 2)
        orientation = [sy * sp, cy * cp, sy * cp, -cy * sp]
        rotation = _rotation_matrix(orientation)
        points = [
            [sum(rotation[i][j] * p[j] for j in range(3)) for i in range(3)]
            for p in self.blade_points()
        ]
        specs = {e.entity_id: e for e in self.definitions}
        radius = sum(
            abs(sum(outward[i] * food["rotation"][i][j] for i in range(2)))
            * specs["pancake"].parameters["half_size"][j]
            for j in range(3)
        )
        edge = (max if draw else min)(sum(outward[i] * p[i] for i in range(2)) for p in points)
        floor = (
            state["entities"]["hotplate"]["position"][2]
            + specs["hotplate"].parameters["support_height_m"]
        )
        start = [food["position"][i] + outward[i] * (radius - edge + 0.003) for i in range(2)]
        start.append(floor + 0.003 - min(p[2] for p in points))
        plan = dict(start=start, outward=outward, distance=distance, orientation=orientation)
        context[key] = plan
        return plan

    def expert_motion_path(self, step, state, context):
        if step.get("target_query") not in _FIXED_TIP_ANGLES_DEG:
            return None
        frame = _fixed_tip_frame(self, state, context)
        robot, tool = state["robot"], state["entities"]["spatula"]
        hand = Pose(tuple(robot["hand_position"]), tuple(robot["hand_quaternion"]))
        actual_tip = Pose(tuple(tool["position"]), tuple(tool["orientation_wxyz"])).apply(
            frame["toe_local_m"]
        )
        return {
            # Re-measure the grip on each submission, while keeping the group anchor fixed.
            "point_in_tool_m": hand.inverse().apply(actual_tip),
            "anchor_world_m": tuple(frame["anchor_world_m"]),
            # Leave 2 mm between planned clearance and the unchanged actual 8 mm guard.
            "tolerance_m": 0.006,
        }

    def expert_step(self, step, state):
        from rbench.env.scene.objects import _rotation_matrix

        if step.get("target_query") in _FIXED_TIP_ANGLES_DEG:
            frame = _fixed_tip_frame(self, state, self._expert_context)
            return {
                **step,
                "orientation_wxyz": list(_fixed_tip_orientation(step["target_query"])),
                # SkillSequence enforces the remaining shared budget at physics rate.
                "timeout_s": max(0.0, frame["deadline_s"] - state["sim_time_s"]),
            }
        if step.get("target_query") in _RELEASE_RETREAT_DISTANCES_M:
            frame = _release_retreat_frame(state, self._expert_context)
            return {**step, "orientation_wxyz": list(frame["orientation_wxyz"])}
        if self.single_side:
            step = _adapt_pickup(self, step, state)
        query = step.get("target_query", "")
        context = getattr(self, "_expert_context", {})
        near_cooked_limit = self.single_side and self.cook[0] >= self.config.cooked_range[1] - 0.10
        if query == "spatula_serve" and near_cooked_limit:
            # When little cooking margin remains, avoid delaying an already
            # supported transfer; the original placement and score still apply.
            step = {**step, "time_scale": min(step.get("time_scale", 1.5), 1.5)}
        if (
            query == "spatula_rim_stage"
            and not step.get("trajectory_completion_dwell_s")
            and abs(step.get("offset_m", (0, 0, 0))[2] - 0.085) < 1e-6
        ):
            # The later low staging waypoint can repeat the completed entry.
            # Keep the entry's full-trajectory dwell; skip only an already
            # reached duplicate with the original measured pose tolerances.
            tool = state["entities"]["spatula"]
            target = self.expert_target(query, state, context, step)
            desired = step.get("orientation_wxyz", tool["orientation_wxyz"])
            angle = 2 * acos(
                min(1.0, abs(sum(a * b for a, b in zip(tool["orientation_wxyz"], desired))))
            )
            if (
                tool.get("grasped", False)
                and dist(tool["position"], target) < step.get("tolerance_m", 0.004)
                and angle < step.get("orientation_tolerance_rad", 0.015)
            ):
                return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
        if query == "spatula_blade_adjust":
            if near_cooked_limit:
                return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
            food, tool = (state["entities"][name] for name in ("pancake", "spatula"))
            support = food.get("support_contact_n", {})
            if (
                not tool.get("grasped", False)
                or max(support.get("hotplate", 0), support.get("spatula", 0)) < 0.005
            ):
                return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
            points = self.blade_points()
            lo, hi = min(p[0] for p in points), max(p[0] for p in points)
            delta = [food["position"][i] - tool["position"][i] for i in range(3)]
            local_x = sum(tool["rotation"][i][0] * delta[i] for i in range(3))
            advance = max(0.0, min(0.025, local_x - (lo + 0.6 * (hi - lo))))
            if advance < 0.002:
                return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
            context["blade_adjust_target"] = [
                tool["position"][i] + (advance * tool["rotation"][i][0] if i < 2 else 0)
                for i in range(3)
            ]
            step = {**step, "orientation_wxyz": list(tool["orientation_wxyz"])}
        if (
            self.single_side
            and self.config.get("physical_serving_geometry")
            and query in {"spatula_serve_low", "spatula_withdraw"}
            and self.physically_served(state)
        ):
            # The food has already landed; do not tilt or sweep the utensil across it.
            return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
        if query.startswith("spatula_entry_axis_y_short_"):
            context = getattr(self, "_expert_context", {})
            target = self.expert_target(query, state, context, step)
            if dist(target, state["entities"]["spatula"]["position"]) < 0.003:
                return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
        if self.single_side and step.get("target_query") == "spatula_rack":
            step = {**step, "orientation_wxyz": self.utensil_return_reference()["orientation_wxyz"]}
        if step.get("target_query", "").startswith(
            ("spatula_inverted_push", "spatula_inverted_draw")
        ):
            plan = self.inverted_push_plan(
                state, self._expert_context, "inverted_draw" in step["target_query"]
            )
            if plan["distance"] <= self.config.get("recenter_tolerance_m", 0.025):
                return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
            return super().expert_step({**step, "orientation_wxyz": plan["orientation"]}, state)
        if step.get("target_query", "").startswith("spatula_side_push"):
            plan = self.side_push_plan(state, self._expert_context)
            if plan["distance"] <= self.config.get("recenter_tolerance_m", 0.025):
                return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
            return super().expert_step({**step, "orientation_wxyz": plan["orientation"]}, state)
        plate = next(e for e in self.definitions if e.entity_id == "hotplate")
        braced = plate.parameters.get("metadata", {}).get("scoop_braced_pan", False)
        if step.get("target_query", "").startswith("spatula_rim_turn") and self.expert_condition(
            "flipped_on_hotplate", state, {}, {}
        ):
            return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
        if step.get("target_query") == "spatula_rim_brace":
            return super().expert_step(
                {
                    **step,
                    "orientation_wxyz": list(state["entities"]["spatula"]["orientation_wxyz"]),
                },
                state,
            )
        if step.get("target_query") == "spatula_turn" and self.expert_condition(
            "flipped_on_hotplate", state, {}, {}
        ):
            return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
        if step.get("target_query") in {"spatula_safe_lift", "spatula_carry_center"}:
            # Separate transport from wrist rotation while carrying food.
            step = {
                **step,
                "orientation_wxyz": list(state["entities"]["spatula"]["orientation_wxyz"]),
            }
        if step.get("target_query") == "spatula_under" and getattr(self, "_expert_context", {}).get(
            "scoop_insertion_aborted"
        ):
            return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
        if (
            braced
            and step.get("target_query") in {"spatula_entry", "spatula_retry_clear"}
            and "height_m" in step
        ):
            orientation = (
                state["entities"]["spatula"]["orientation_wxyz"]
                if step["target_query"] == "spatula_retry_clear"
                else step["orientation_wxyz"]
            )
            rotation = _rotation_matrix(orientation)
            bottom = min(
                sum(rotation[2][j] * point[j] for j in range(3)) for point in self.blade_points()
            )
            top = state["entities"]["hotplate"]["position"][2] + plate.parameters["half_size"][2]
            clearance = self.config.get("braced_entry_clearance_m", 0.02)
            step = {**step, "height_m": top - bottom + clearance}
        if step.get("target_query") == "spatula_retry_clear":
            tool = state["entities"]["spatula"]
            if tool["position"][2] >= step["height_m"] - 0.01:
                return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
            return {**step, "orientation_wxyz": list(tool["orientation_wxyz"])}
        if step.get("target_query") in {
            "spatula_flatten_half",
            "spatula_cradle",
            "spatula_probe_lift",
            "spatula_level_support",
        }:
            ready = (
                self.scoop_contact_ready(state)
                if braced and step["target_query"] != "spatula_probe_lift"
                else self.expert_condition("spatula_centered", state, {}, {})
            )
            context = getattr(self, "_expert_context", {})
            deep_probe = (
                self.config.get("scoop_deep_insertion", False)
                and step["target_query"] == "spatula_probe_lift"
            )
            grounded_level = step["target_query"] == "spatula_level_support"
            if grounded_level:
                food = state["entities"]["pancake"]
                ready = (
                    self.scoop_contact_ready(state)
                    and food.get("support_contact_force_w", {}).get("hotplate", (0, 0, 0))[2] > 0.02
                )
                if not ready:
                    return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
                actual = state["entities"]["spatula"]["orientation_wxyz"]
                desired = step.get("orientation_wxyz", actual)
                angle = 2 * acos(min(1.0, abs(sum(a * b for a, b in zip(actual, desired)))))
                return super().expert_step(
                    {
                        **step,
                        "orientation_wxyz": desired,
                        "orientation_path_tolerance_rad": angle + 0.10,
                    },
                    state,
                )
            if deep_probe:
                ready = self.expert_condition("spatula_majority_supported", state, {}, {})
            if context.get("scoop_insertion_aborted"):
                return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
            event_key = (
                "scoop_contact_event"
                if braced and step["target_query"] != "spatula_probe_lift"
                else "scoop_centered_event"
            )
            if deep_probe:
                event_key = "scoop_majority_event"
            ready = ready or self.recent_scoop_event(state, context.pop(event_key, None))
            if not ready:
                return {"skill": "wait", "condition": {"elapsed_s": 0}, "timeout_s": 1}
            if deep_probe and self.config.get("scoop_level_lift", False):
                actual = state["entities"]["spatula"]["orientation_wxyz"]
                desired = step.get("orientation_wxyz", actual)
                angle = 2 * acos(min(1.0, abs(sum(a * b for a, b in zip(actual, desired)))))
                return super().expert_step(
                    {
                        **step,
                        "orientation_wxyz": desired,
                        "orientation_path_tolerance_rad": angle + 0.10,
                    },
                    state,
                )
            if step["target_query"] == "spatula_probe_lift" or not braced:
                tool = state["entities"]["spatula"]
                return super().expert_step(
                    {
                        **step,
                        "orientation_wxyz": list(
                            tool.get("orientation_wxyz", step.get("orientation_wxyz", (1, 0, 0, 0)))
                        ),
                    },
                    state,
                )
        if (
            step.get("skill") == "move_object"
            and step.get("target_query")
            in {
                "spatula_entry",
                "spatula_under",
                "spatula_flatten_half",
                "spatula_cradle",
                "spatula_probe_lift",
            }
            and not (step.get("target_query") == "spatula_entry" and "height_m" in step)
            and "orientation_wxyz" in step
        ):
            actual = state["entities"]["spatula"].get("orientation_wxyz")
            if actual is not None:
                angle = 2 * acos(
                    min(1.0, abs(sum(a * b for a, b in zip(actual, step["orientation_wxyz"]))))
                )
                # Bound intentional rotations; nearly straight insertion cannot
                # use a wide wrist reconfiguration to reach a nearby waypoint.
                guard = angle + 0.10
                if guard >= pi / 2 and "orientation_path_tolerance_rad" not in step:
                    return super().expert_step(step, state)
                step = {
                    **step,
                    "orientation_path_tolerance_rad": min(
                        step.get("orientation_path_tolerance_rad", guard), guard
                    ),
                }
        return super().expert_step(step, state)

    def expert_recover_move_failure(self, step, state, feedback, context):
        """After rejected lowering, wait for genuine delivery rather than execute it."""
        query = step.get("target_query", "")
        rim_key = repr((query, tuple(step.get("offset_m", ()))))
        if (
            self.single_side
            and query == "spatula_rim_stage"
            and step.get("offset_m", (0, 0, 0))[2] >= 0.10
            and state["entities"]["spatula"].get("grasped", False)
            and "trajectory violates orientation path limit" in (feedback.error or "")
            and rim_key not in context.setdefault("rim_replanned", [])
        ):
            context["rim_replanned"].append(rim_key)
            replacement = dict(step)
            offset = list(step["offset_m"])
            offset[2] = 0.085
            replacement["offset_m"] = offset
            return replacement
        if (
            self.single_side
            and query.startswith("spatula_entry_axis_y_short_")
            and step.get("linear_axis") == "y"
            and state["entities"]["spatula"].get("grasped", False)
            and "collision or motion constraints rejected" in (feedback.error or "")
            and query not in context.setdefault("entry_replanned", [])
        ):
            context["entry_replanned"].append(query)
            replacement = dict(step)
            replacement.pop("linear_axis")
            return replacement
        geometry = self.config.get("physical_serving_geometry")
        if (
            not self.single_side
            or not geometry
            or step.get("target_query") != "spatula_serve_low"
            or context.get("plate_fall_recovery")
            or "trajectory violates unpermitted collision" not in (feedback.error or "")
            or _food_touches_table(state) is not False
        ):
            return None
        food, plate, tool = (state["entities"][name] for name in ("pancake", "plate", "spatula"))
        if (
            not tool.get("grasped", False)
            or food["position"][2] <= plate["floor_z"]
            or food["velocity"][2] >= -0.02
            or _plate_fraction(food, plate, *self.serving_outlines(geometry)) <= 0.5
        ):
            return None
        context["plate_fall_recovery"] = {
            "sim_time_s": state["sim_time_s"],
            "rejected_plan": feedback.error,
        }
        return {
            "skill": "wait",
            "condition": {"name": "pancake_served", "dwell_s": 0.2},
            "timeout_s": 3.0,
        }

    def expert_motion_issue(self, step, state):
        if step.get("target_query") in _FIXED_TIP_ANGLES_DEG:
            frame = _fixed_tip_frame(self, state, self._expert_context)
            tool = state["entities"]["spatula"]
            pose = Pose(tuple(tool["position"]), tuple(tool["orientation_wxyz"]))
            actual = pose.apply(frame["toe_local_m"])
            error = dist(actual, frame["anchor_world_m"])
            if error > 0.008:
                return f"fixed-tip pivot left 8 mm corridor (tip error {error:.6f} m)"
            return None
        if (
            self.single_side
            and self.scooped
            and step.get("target_query") == "spatula_serve"
            and state["entities"]["pancake"].get("support_contact_n", {}).get("hotplate", 0) > 0.005
        ):
            return "steak returned to pan during transfer"
        return None

    def expert_motion_issue_dwell_s(self, step):
        return 0.05 if step.get("target_query") in _FIXED_TIP_ANGLES_DEG else 0.1

    def expert_targets(self, selector, state, completed, context):
        if selector in {"steak_flattening", "steak_cradling"}:
            from rbench.env.scene.objects import _rotation_matrix

            tool, food = (state["entities"][key] for key in ("spatula", "pancake"))
            if context.get("scoop_insertion_aborted"):
                return [], True
            phase = context.get(selector)
            if phase is None:
                ready = self.scoop_contact_ready(state) or self.recent_scoop_event(
                    state, context.get("scoop_contact_event")
                )
                if selector == "steak_cradling":
                    ready = ready or context.get("scoop_flattening_complete", False)
                if not ready:
                    return [], True
                start = list(tool["orientation_wxyz"])
                end = (
                    [1, 0, 0, 0]
                    if selector == "steak_flattening"
                    else [cos(pi / 36), 0, -sin(pi / 36), 0]
                )
                if sum(a * b for a, b in zip(start, end)) < 0:
                    end = [-x for x in end]
                angle = 2 * acos(min(1, abs(sum(a * b for a, b in zip(start, end)))))
                steps = max(1, ceil(angle / (pi / 36)))
                plate = next(e for e in self.definitions if e.entity_id == "hotplate")
                blade = next(
                    p
                    for p in next(
                        e for e in self.definitions if e.entity_id == "spatula"
                    ).parameters["parts"]
                    if p["name"] == "blade"
                )
                offset = list(blade["position"])
                if selector == "steak_flattening":
                    offset = max(self.blade_points(), key=lambda p: (p[0], -abs(p[1])))
                pivot = [
                    tool["position"][i] + sum(tool["rotation"][i][j] * offset[j] for j in range(3))
                    for i in range(3)
                ]
                end_rotation = _rotation_matrix(end)
                end_xy = [
                    food["position"][i] - sum(end_rotation[i][j] * offset[j] for j in range(3))
                    for i in range(2)
                ]
                floor = (
                    state["entities"]["hotplate"]["position"][2]
                    + plate.parameters["support_height_m"]
                )
                targets = []
                for index in range(1, steps + 1):
                    alpha = index / steps
                    q = [(1 - alpha) * a + alpha * b for a, b in zip(start, end)]
                    norm = sqrt(sum(x * x for x in q))
                    q = [x / norm for x in q]
                    rotation = _rotation_matrix(q)
                    bottom = min(
                        sum(rotation[2][j] * p[j] for j in range(3)) for p in self.blade_points()
                    )
                    targets.append(
                        {
                            "key": f"{selector}_{index}",
                            "orientation": q,
                            "position": [
                                *(
                                    pivot[i] - sum(rotation[i][j] * offset[j] for j in range(3))
                                    if selector == "steak_flattening"
                                    else (1 - alpha) * tool["position"][i] + alpha * end_xy[i]
                                    for i in range(2)
                                ),
                                floor - bottom + self.config.get("scoop_clearance_m", 0),
                            ],
                        }
                    )
                phase = context[selector] = {"food": list(food["position"]), "targets": targets}
            if not tool.get("grasped", False) or dist(food["position"], phase["food"]) > 0.02:
                context["scoop_insertion_aborted"] = True
                return [], True
            remaining = [item for item in phase["targets"] if item["key"] not in completed]
            if not remaining and selector == "steak_flattening":
                context["scoop_flattening_complete"] = True
                context.pop("scoop_stroke_center", None)
                context.pop("scoop_under_target", None)
            return remaining[:1], not remaining
        if selector == "steak_scooping":
            if self.expert_condition("spatula_lifted", state, context, {}):
                return [], True
            attempts = self.config.get("scoop_max_attempts", 3)
            remaining = [
                {"key": f"scoop_{i}"} for i in range(attempts) if f"scoop_{i}" not in completed
            ]
            return remaining[:1], not remaining
        if selector != "steak_recentering":
            return super().expert_targets(selector, state, completed, context)
        offset = dist(state["entities"]["pancake"]["position"][:2], self.hotplate_center(state)[:2])
        if (
            not self.flipped
            or "recenter" in completed
            or offset <= self.config.get("recenter_tolerance_m", 0.025)
        ):
            return [], True
        return [{"key": "recenter"}], False

    def expert_condition(self, name, state, context, condition):
        if name == "rest_safely_lifted":
            return _safely_lifted(self, state)
        if name == "steak_ready_for_transfer":
            food = state["entities"]["pancake"]
            tool = state["entities"]["spatula"]
            spec = next(e for e in self.definitions if e.entity_id == "pancake")
            return (
                tool.get("grasped", False)
                and not food.get("grasped", False)
                and food.get("support_contact_force_w", {}).get("spatula", (0, 0, 0))[2]
                > 0.5 * spec.parameters["mass_kg"] * 9.81
                and food.get("support_contact_n", {}).get("hotplate", 0) < 0.005
            )
        if name == "serve_x_waypoint_ready":
            # Change transfer direction before the final short X-only segment.
            food, plate = (state["entities"][key] for key in ("pancake", "plate"))
            return abs(food["position"][0] - plate["position"][0]) <= 0.06
        if name == "rim_food_contact":
            # Advance the approach only after the held blade actually touches food.
            if not state["entities"]["spatula"].get("grasped", False):
                return False
            return any(
                any("/Objects/spatula/" in path for path in pair)
                and any("/Objects/pancake/body/" in path for path in pair)
                for pair in state.get("contact_pairs", ())
            )
        if name == "rim_food_supported":
            food = state["entities"]["pancake"]
            tool = state["entities"]["spatula"]
            spec = next(e for e in self.definitions if e.entity_id == "pancake")
            upward = food.get("support_contact_force_w", {}).get("spatula", (0, 0, 0))[2]
            return (
                tool.get("grasped", False)
                and not food.get("grasped", False)
                and upward > 0.5 * spec.parameters["mass_kg"] * 9.81
            )
        if name == "scoop_contact_started":
            return self.scoop_contact_ready(state) or self.expert_condition(
                "scoop_stroke_done", state, context, condition
            )
        if name == "spatula_majority_stable":
            return self.expert_condition("spatula_supported", state, context, {})
        if name == "spatula_majority_supported":
            return self.expert_condition("spatula_centered", state, context, {})
        if name == "spatula_lifted":
            food, plate = state["entities"]["pancake"], state["entities"]["hotplate"]
            specs = {e.entity_id: e for e in self.definitions}
            floor = plate["position"][2] + specs["hotplate"].parameters["support_height_m"]
            return (
                self.expert_condition("spatula_supported", state, context, {})
                and food["support_contact_n"].get("hotplate", 0) < 0.005
                and food["position"][2]
                > floor + specs["pancake"].parameters["half_size"][2] + 0.015
            )
        if name == "scoop_stroke_done":
            pan_spec = next(e for e in self.definitions if e.entity_id == "hotplate")
            braced = pan_spec.parameters.get("metadata", {}).get("scoop_braced_pan", False)
            contact_ready = (
                self.scoop_contact_ready(state)
                if braced
                else self.expert_condition("spatula_centered", state, context, {})
            )
            if self.config.get("scoop_deep_insertion", False):
                contact_ready = self.expert_condition(
                    "spatula_majority_supported", state, context, {}
                )
            if contact_ready:
                context["scoop_contact_event"] = self.scoop_pose_event(state)
                context["scoop_stop_reason"] = (
                    "deep real support; lift without wrist rotation"
                    if self.config.get("scoop_deep_insertion", False)
                    else "real contact; pivot toward flat support"
                )
                return True
            food = state["entities"]["pancake"]
            moved = dist(food["position"][:2], context["scoop_center"][:2])
            spec = next(e for e in self.definitions if e.entity_id == "hotplate")
            braced = spec.parameters.get("metadata", {}).get("scoop_braced_pan", False)
            max_move = 0.06 if braced else self.config.get("scoop_retry_distance_m", 0.004)
            if moved > max_move and not (braced and self.config.get("scoop_deep_insertion", False)):
                context["scoop_stop_reason"] = "food moved; retract and re-localize"
                return True
            specs = {e.entity_id: e for e in self.definitions}
            blade = next(p for p in specs["spatula"].parameters["parts"] if p["name"] == "blade")
            edge = self.hotplate_center(state)[0] + self.scoop_boundary_radius(
                specs["hotplate"].parameters
            )
            if (
                state["entities"]["spatula"]["position"][0]
                + self.projected_blade_edge(state["entities"]["spatula"]["rotation"])
                >= edge - 0.002
            ):
                context["scoop_stop_reason"] = "plate boundary; stop pushing"
                return True
            endpoint = context.get("scoop_under_target")
            if (
                not self.config.get("scoop_deep_insertion", False)
                and endpoint is not None
                and dist(state["entities"]["spatula"]["position"], endpoint)
                < context.get("scoop_under_tolerance", 0.003)
            ):
                context["scoop_stop_reason"] = "stroke ended without support; re-localize"
                return True
            return False
        if name in {"spatula_supported", "spatula_centered"}:
            food, tool = (state["entities"][key] for key in ("pancake", "spatula"))
            specs = {e.entity_id: e for e in self.definitions}
            blade = next(p for p in specs["spatula"].parameters["parts"] if p["name"] == "blade")
            food_half = specs["pancake"].parameters["half_size"]
            weight_n = specs["pancake"].parameters["mass_kg"] * 9.81
            offset = [food["position"][i] - tool["position"][i] for i in range(3)]
            local = [sum(tool["rotation"][j][i] * offset[j] for j in range(3)) for i in range(3)]
            lower = [blade["position"][i] - blade["half_size"][i] + 0.005 for i in (0, 1)] + [0]
            upper = [
                blade["position"][0] + blade["half_size"][0] * 0.5,
                blade["position"][1] + blade["half_size"][1] - 0.005,
                blade["position"][2] + blade["half_size"][2] + food_half[2] + 0.006,
            ]
            return (
                all(lower[i] < local[i] < upper[i] for i in range(3))
                and not food.get("grasped", False)
                and food.get("support_contact_force_w", {}).get("spatula", (0, 0, 0))[2]
                > 0.5 * weight_n
                and (
                    name == "spatula_centered"
                    or sum((food["velocity"][i] - tool["velocity"][i]) ** 2 for i in range(3))
                    < 0.025**2
                )
            )
        if name == "steak_recentered":
            food = state["entities"]["pancake"]
            return (
                self.on_hotplate(state)
                and dist(food["position"][:2], self.hotplate_center(state)[:2])
                <= self.config.get("recenter_tolerance_m", 0.025)
                and sum(v * v for v in food["velocity"]) < 0.03**2
            )
        if name == "spatula_cradle_contact":
            if self.single_side:
                return self.utensil_return_ready(state, released=False)
            tool = state["entities"]["spatula"]
            spec = next(e for e in self.definitions if e.entity_id == "spatula")
            orientation = spec.parameters["initial_orientation_wxyz"]
            return (
                sum((tool["position"][i] - self.origins["spatula"][i]) ** 2 for i in (0, 1))
                < 0.006**2
                and abs(sum(a * b for a, b in zip(tool["orientation_wxyz"], orientation)))
                > cos(0.025 / 2)
                and tool.get("support_contact_force_w", {}).get("tool_pad", (0, 0, 0))[2]
                > 0.5 * spec.parameters["mass_kg"] * 9.81
            )
        if name == "pancake_plate_contact":
            food = state["entities"]["pancake"]
            plate = state["entities"]["plate"]
            weight_n = (
                next(e for e in self.definitions if e.entity_id == "pancake").parameters["mass_kg"]
                * 9.81
            )
            return (
                sum((food["position"][i] - plate["position"][i]) ** 2 for i in (0, 1)) < 0.08**2
                and food.get("support_contact_force_w", {}).get("plate", (0, 0, 0))[2]
                > 0.5 * weight_n
            )
        if name == "pancake_served":
            food = state["entities"]["pancake"]
            if self.single_side and self.config.get("physical_serving_geometry"):
                return self.physically_served(state)
            return (
                supported(state, "pancake", "plate", radius=0.08, height=0.06)
                and food.get("support_contact_n", {}).get("spatula", 0) < 0.005
            )
        if name == "side_cooked":
            return self.cook[condition["face"]] >= self.config.cook_target
        if name == "flipped_on_hotplate":
            pancake = state["entities"]["pancake"]
            return (
                self.flipped
                and pancake["rotation"][2][2] < -0.85
                and self.on_hotplate(state)
                and sum(v * v for v in pancake["velocity"]) < 0.03**2
            )
        return super().expert_condition(name, state, context, condition)

    def expert_target(self, name, state, context, step):
        if name in _FIXED_TIP_ANGLES_DEG:
            frame = _fixed_tip_frame(self, state, context)
            offset = Pose((0, 0, 0), _fixed_tip_orientation(name)).apply(frame["toe_local_m"])
            return [frame["anchor_world_m"][i] - offset[i] for i in range(3)]
        if name in _RELEASE_RETREAT_DISTANCES_M:
            frame = _release_retreat_frame(state, context)
            distance = _RELEASE_RETREAT_DISTANCES_M[name]
            return [frame["origin_m"][i] + distance * frame["direction"][i] for i in range(3)]
        if name == "spatula_blade_adjust":
            return list(context["blade_adjust_target"])
        if name == "spatula_serve_diagonal":
            food, tool, plate = (state["entities"][key] for key in ("pancake", "spatula", "plate"))
            delta_y = plate["position"][1] - food["position"][1]
            advance = min(abs(delta_y), abs(step.get("offset_m", (0, 0.10, 0))[1]))
            return context.setdefault(
                "serve_diagonal_target",
                [
                    tool["position"][0] + plate["position"][0] - food["position"][0],
                    tool["position"][1] + (advance if delta_y >= 0 else -advance),
                    tool["position"][2],
                ],
            )
        if name == "spatula_rim_brace":
            tool = state["entities"]["spatula"]
            food = state["entities"]["pancake"]
            specs = {e.entity_id: e for e in self.definitions}
            center = self.hotplate_center(state)
            radius = specs["hotplate"].parameters["support_radius_m"]
            half = specs["pancake"].parameters["half_size"][0]
            advance = max(0.0, center[0] + radius - half - food["position"][0])
            return context.setdefault(
                "rim_brace_target", [tool["position"][0] + advance, *tool["position"][1:]]
            )
        if name.startswith("spatula_rim_turn_"):
            from rbench.env.scene.objects import _rotation_matrix

            tool = state["entities"]["spatula"]
            points = self.blade_points()
            front = max(p[0] for p in points)
            edge = [p for p in points if p[0] >= front - 0.001]
            offset = [sum(p[i] for p in edge) / len(edge) for i in range(3)]
            pan = next(e for e in self.definitions if e.entity_id == "hotplate")
            floor = (
                state["entities"]["hotplate"]["position"][2] + pan.parameters["support_height_m"]
            )
            pivot = context.setdefault(
                "rim_turn_pivot",
                [
                    tool["position"][i] + sum(tool["rotation"][i][j] * offset[j] for j in range(3))
                    if i < 2
                    else floor + 0.015
                    for i in range(3)
                ],
            )
            angle = int(name.rsplit("_", 1)[1])
            retreat = 0.10 * max(0.0, min(1.0, (angle - 60) / 105))
            rotation = _rotation_matrix(step["orientation_wxyz"])
            return [
                pivot[i]
                - (retreat if i == 0 else 0.0)
                - sum(rotation[i][j] * offset[j] for j in range(3))
                for i in range(3)
            ]
        if name.startswith(("spatula_inverted_push", "spatula_inverted_draw")):
            plan = self.inverted_push_plan(state, context, "inverted_draw" in name)
            stage = name.replace("spatula_inverted_draw_", "").replace("spatula_inverted_push_", "")
            fraction = (
                int(stage.rsplit("_", 1)[1]) / 5
                if stage.startswith("stroke_")
                else (1.0 if stage in {"retreat", "lift"} else 0.0)
            )
            retreat = 0.015 if stage in {"retreat", "lift"} else 0.0
            travel = fraction * (plan["distance"] + 0.003) - retreat
            return [plan["start"][i] - plan["outward"][i] * travel for i in range(2)] + [
                plan["start"][2] + (0.08 if stage in {"hover", "lift"} else 0.0)
            ]
        if name.startswith("spatula_side_push"):
            plan = self.side_push_plan(state, context)
            stage = name.removeprefix("spatula_side_push_")
            fraction = (
                int(stage.rsplit("_", 1)[1]) / 5
                if stage.startswith("stroke_")
                else (1.0 if stage in {"retreat", "lift"} else 0.0)
            )
            retreat = 0.025 if stage in {"retreat", "lift"} else 0.0
            travel = fraction * (plan["distance"] + 0.004) - retreat
            return [plan["start"][i] - plan["outward"][i] * travel for i in range(2)] + [
                plan["start"][2] + (0.10 if stage in {"hover", "lift"} else 0.0)
            ]
        if name == "spatula_safe_lift":
            tool = state["entities"]["spatula"]
            pan = next(e for e in self.definitions if e.entity_id == "hotplate")
            floor = (
                state["entities"]["hotplate"]["position"][2] + pan.parameters["support_height_m"]
            )
            return context.setdefault(
                "safe_lift_target", [*tool["position"][:2], step.get("height_m", floor + 0.12)]
            )
        if name == "spatula_carry_center":
            food, tool = (state["entities"][key] for key in ("pancake", "spatula"))
            center = self.hotplate_center(state)
            return context.setdefault(
                "carry_center_target",
                [
                    tool["position"][i] + center[i] - food["position"][i]
                    if i < 2
                    else tool["position"][2]
                    for i in range(3)
                ],
            )
        if name == "spatula_turn":
            from rbench.env.scene.objects import _rotation_matrix

            tool = state["entities"]["spatula"]
            blade = next(
                p
                for p in next(e for e in self.definitions if e.entity_id == "spatula").parameters[
                    "parts"
                ]
                if p["name"] == "blade"
            )
            pivot = context.setdefault(
                "flip_blade_pivot",
                [
                    tool["position"][i]
                    + sum(tool["rotation"][i][j] * blade["position"][j] for j in range(3))
                    for i in range(3)
                ],
            )
            rotation = _rotation_matrix(step["orientation_wxyz"])
            return [
                pivot[i] - sum(rotation[i][j] * blade["position"][j] for j in range(3))
                for i in range(3)
            ]
        if name == "spatula_retry_clear":
            tool = state["entities"]["spatula"]
            return [*tool["position"][:2], step["height_m"]]
        if name in {
            "spatula_flatten_half",
            "spatula_cradle",
            "spatula_probe_lift",
            "spatula_level_support",
        }:
            from rbench.env.scene.objects import _rotation_matrix

            plate = next(e for e in self.definitions if e.entity_id == "hotplate")
            tool = state["entities"]["spatula"]
            if name in {"spatula_probe_lift", "spatula_level_support"} and self.config.get(
                "scoop_level_lift", False
            ):
                specs = {e.entity_id: e for e in self.definitions}
                blade = next(
                    p for p in specs["spatula"].parameters["parts"] if p["name"] == "blade"
                )
                offset = [
                    *blade["position"][:2],
                    blade["position"][2]
                    + blade["half_size"][2]
                    + specs["pancake"].parameters["half_size"][2],
                ]
                rotation = _rotation_matrix(step["orientation_wxyz"])
                food = state["entities"]["pancake"]["position"]
                leveling = name == "spatula_level_support"
                return context.setdefault(
                    "scoop_level_target" if leveling else "scoop_probe_target",
                    [
                        food[i]
                        + ((0.0 if leveling else 0.05) if i == 2 else 0)
                        - sum(rotation[i][j] * offset[j] for j in range(3))
                        for i in range(3)
                    ],
                )
            if name != "spatula_probe_lift" and plate.parameters.get("metadata", {}).get(
                "scoop_braced_pan", False
            ):
                pivot = context.setdefault(
                    "scoop_food_anchor",
                    list(state["entities"]["pancake"]["position"]),
                )
                floor = (
                    state["entities"]["hotplate"]["position"][2]
                    + plate.parameters["support_height_m"]
                )
                rotation = _rotation_matrix(step["orientation_wxyz"])
                blade = next(
                    p
                    for p in next(
                        e for e in self.definitions if e.entity_id == "spatula"
                    ).parameters["parts"]
                    if p["name"] == "blade"
                )
                # First flatten beneath the near part of the food, then slide
                # the full blade in with its toe raised above the curved wall.
                offset = list(blade["position"])
                if name == "spatula_flatten_half":
                    offset[0] += 0.75 * blade["half_size"][0]
                bottom = min(
                    sum(rotation[2][j] * point[j] for j in range(3))
                    for point in self.blade_points()
                )
                return [
                    pivot[i] - sum(rotation[i][j] * offset[j] for j in range(3))
                    if i < 2
                    else floor - bottom + self.config.get("scoop_clearance_m", 0)
                    for i in range(3)
                ]
            return context.setdefault(
                "scoop_probe_target", [*tool["position"][:2], tool["position"][2] + 0.025]
            )
        if name in {"spatula_recenter", "spatula_recenter_seat"}:
            entities = state["entities"]
            offset = context.setdefault(
                "recenter_offset",
                [
                    entities["pancake"]["position"][i] - entities["spatula"]["position"][i]
                    for i in (0, 1)
                ],
            )
            center = self.hotplate_center(state)
            height = (
                step["height_m"]
                if name == "spatula_recenter"
                else state["entities"]["hotplate"]["position"][2]
                + next(e for e in self.definitions if e.entity_id == "hotplate").parameters[
                    "support_height_m"
                ]
                + 0.058
            )
            return [center[0] - offset[0], center[1] - offset[1], height]
        if name == "spatula_pickup":
            anchor = state["entities"]["spatula"]["grasp_position"]
            offset = step.get("offset_m", (0, 0, 0))
            target = [anchor[i] + offset[i] for i in range(3)]
            if "height_m" in step:
                target[2] = step["height_m"]
            return target
        if name == "spatula_withdraw":
            return context.setdefault(
                name,
                [
                    state["entities"]["spatula"]["position"][i] + (0.12 if i == 1 else 0)
                    for i in range(3)
                ],
            )
        if name == "spatula_rack":
            if self.single_side:
                p = self.utensil_return_reference()["position"]
                offset = step.get("offset_m", (0, 0, 0))
                return [p[0] + offset[0], p[1] + offset[1], step.get("height_m", p[2] + offset[2])]
            return [*self.origins["spatula"][:2], step.get("height_m", self.origins["spatula"][2])]
        if name == "spatula_home":
            return {
                "position": list(self.origins["spatula"]),
                "floor_z": self.origins["spatula"][2] - 0.001,
            }
        if name == "spatula_clear":
            hotplate = state["entities"]["hotplate"]["position"]
            return [hotplate[0] - 0.20, hotplate[1], step["height_m"]]
        if name == "spatula_lift":
            return [*state["entities"]["spatula"]["position"][:2], step["height_m"]]
        if name in {"spatula_serve", "spatula_serve_low", "spatula_flip"}:
            entities = state["entities"]
            serving = name in {"spatula_serve", "spatula_serve_low"}
            offset_key = ("spatula_serve" if serving else name) + "_offset_xy"
            if (
                serving
                and step.get("linear_axis") in {"x", "y"}
                and tuple(step.get("orientation_wxyz", (1, 0, 0, 0))) == (1, 0, 0, 0)
                and entities["pancake"]
                .get("support_contact_force_w", {})
                .get("spatula", (0, 0, 0))[2]
                > 0.1
            ):
                context[offset_key] = [
                    entities["pancake"]["position"][i] - entities["spatula"]["position"][i]
                    for i in (0, 1)
                ]
            offset = context.setdefault(
                offset_key,
                [
                    entities["pancake"]["position"][i] - entities["spatula"]["position"][i]
                    for i in (0, 1)
                ],
            )
            target_id = "plate" if serving else "hotplate"
            target = list(entities[target_id]["position"])
            if name == "spatula_flip":
                hotplate = next(e for e in self.definitions if e.entity_id == "hotplate")
                surface = next(p for p in hotplate.parameters["parts"] if p["name"] == "plate")
                target[:2] = [target[i] + surface["position"][i] for i in (0, 1)]
            shift = step.get("offset_m", [0, 0, 0])
            height = step["height_m"]
            if name == "spatula_serve_low":
                from rbench.env.scene.objects import _rotation_matrix

                rotation = _rotation_matrix(step.get("orientation_wxyz", (1, 0, 0, 0)))
                blade_bottom = min(
                    sum(rotation[2][j] * point[j] for j in range(3))
                    for point in self.blade_points()
                )
                height = entities["plate"]["floor_z"] - blade_bottom + shift[2]
            goal = [
                target[0] - offset[0] + shift[0],
                target[1] - offset[1] + shift[1],
                height,
            ]
            if step.get("linear_axis") in {"x", "y"}:
                axis = 0 if step["linear_axis"] == "x" else 1
                current = entities["spatula"]["position"]
                delta = max(-0.06, min(0.06, goal[axis] - current[axis]))
                return [current[i] + delta if i == axis else current[i] for i in range(3)]
            return goal
        if name in {"spatula_entry_axis_x", "spatula_entry_axis_y"} or name.startswith(
            "spatula_entry_axis_y_short_"
        ):
            # Translate above the pan one axis at a time before descending.
            current = state["entities"]["spatula"]["position"]
            desired = self.expert_target(
                "spatula_entry", state, context, {**step, "height_m": current[2]}
            )
            axis = 0 if name.endswith("_x") else 1
            if name.startswith("spatula_entry_axis_y_short_"):
                cache = context.setdefault("entry_short_targets", {})
                if name not in cache:
                    delta = max(-0.08, min(0.08, desired[1] - current[1]))
                    cache[name] = [current[0], current[1] + delta, current[2]]
                return list(cache[name])
            return [desired[i] if i == axis else current[i] for i in range(3)]
        if name == "spatula_rim_pivot":
            # Keep the measured blade tip fixed when changing its inclination.
            from rbench.env.scene.objects import _rotation_matrix

            tool = state["entities"]["spatula"]
            toe = max(self.blade_points(), key=lambda point: point[0])
            orientation = step.get("orientation_wxyz", (1.0, 0.0, 0.0, 0.0))
            cache = context.setdefault("rim_pivot_targets", {})
            key = repr(tuple(orientation))
            if key not in cache:
                rotation = _rotation_matrix(orientation)
                tip = [
                    tool["position"][i] + sum(tool["rotation"][i][j] * toe[j] for j in range(3))
                    for i in range(3)
                ]
                cache[key] = [
                    tip[i] - sum(rotation[i][j] * toe[j] for j in range(3)) for i in range(3)
                ]
            return list(cache[key])
        if name == "spatula_rim_stage":
            # Keep the blade tip near the food while the handle clears the rim.
            from rbench.env.scene.objects import _rotation_matrix

            food = state["entities"]["pancake"]
            pan = next(e for e in self.definitions if e.entity_id == "hotplate")
            offset = step.get("offset_m", (0.0, 0.0, 0.002))
            orientation = step.get("orientation_wxyz", (1.0, 0.0, 0.0, 0.0))
            rotation = _rotation_matrix(orientation)
            toe = max(self.blade_points(), key=lambda point: point[0])
            cache = context.setdefault("rim_stage_targets", {})
            key = repr((tuple(offset), tuple(orientation)))
            if key not in cache:
                edge = self.hotplate_center(state)[0] + self.scoop_boundary_radius(pan.parameters)
                tip_x = min(food["position"][0] + offset[0], edge - 0.005)
                floor = (
                    state["entities"]["hotplate"]["position"][2]
                    + pan.parameters["support_height_m"]
                )
                tip = (tip_x, food["position"][1] + offset[1], floor + offset[2])
                cache[key] = [
                    tip[i] - sum(rotation[i][j] * toe[j] for j in range(3)) for i in range(3)
                ]
            return list(cache[key])
        if name in {"spatula_entry", "spatula_under"}:
            if name == "spatula_entry":
                context["scoop_center"] = list(state["entities"]["pancake"]["position"])
                for key in (
                    "safe_lift_target",
                    "carry_center_target",
                    "flip_blade_pivot",
                    "serve_diagonal_target",
                ):
                    context.pop(key, None)
                context.pop("scoop_probe_target", None)
                context.pop("scoop_level_target", None)
                context.pop("scoop_stroke_center", None)
                context.pop("scoop_under_target", None)
                context.pop("scoop_food_anchor", None)
                context.pop("scoop_contact_event", None)
                context.pop("scoop_centered_event", None)
                context.pop("scoop_majority_event", None)
                for key in (
                    "steak_flattening",
                    "steak_cradling",
                    "scoop_flattening_complete",
                    "scoop_insertion_aborted",
                ):
                    context.pop(key, None)
            p = list(
                state["entities"]["pancake"]["position"]
                if name == "spatula_entry" or self.config.get("scoop_deep_insertion", False)
                else context.setdefault(
                    "scoop_stroke_center", list(state["entities"]["pancake"]["position"])
                )
            )
            offset = (
                self.config.entry_offset_m
                if name == "spatula_entry"
                else self.config.scoop_offset_m
            )
            target = [a + b for a, b in zip(p, offset)]
            from rbench.env.scene.objects import _rotation_matrix

            rotation = _rotation_matrix(step.get("orientation_wxyz", (1, 0, 0, 0)))
            specs = {e.entity_id: e for e in self.definitions}
            braced = specs["hotplate"].parameters.get("metadata", {}).get("scoop_braced_pan", False)
            if braced:
                if name == "spatula_entry":
                    target[0] = (
                        p[0]
                        - specs["pancake"].parameters["half_size"][0]
                        - 0.005
                        - self.projected_blade_edge(rotation)
                    )
                else:
                    blade = next(
                        x for x in specs["spatula"].parameters["parts"] if x["name"] == "blade"
                    )
                    offset = [
                        *blade["position"][:2],
                        blade["position"][2]
                        + blade["half_size"][2]
                        + specs["pancake"].parameters["half_size"][2],
                    ]
                    target[0] = p[0] - sum(rotation[0][j] * offset[j] for j in range(3))
            if name == "spatula_under":
                specs = {e.entity_id: e for e in self.definitions}
                plate = next(
                    part
                    for part in specs["hotplate"].parameters["parts"]
                    if part["name"] == "plate"
                )
                blade = next(
                    part for part in specs["spatula"].parameters["parts"] if part["name"] == "blade"
                )
                edge = (
                    state["entities"]["hotplate"]["position"][0]
                    + plate["position"][0]
                    + self.scoop_boundary_radius(specs["hotplate"].parameters)
                )
                target[0] = min(target[0], edge - self.projected_blade_edge(rotation) - 0.001)
            if "height_m" in step:
                target[2] = step["height_m"]
            else:
                from itertools import product

                from rbench.env.scene.objects import _rotation_matrix

                specs = {e.entity_id: e for e in self.definitions}
                blade = next(
                    p for p in specs["spatula"].parameters["parts"] if p["name"] == "blade"
                )
                rotation = _rotation_matrix(step.get("orientation_wxyz", (1, 0, 0, 0)))
                actual = (
                    specs["spatula"].parameters.get("metadata", {}).get("scoop_blade_vertices_m")
                )
                points = actual or [
                    [blade["position"][j] + signs[j] * blade["half_size"][j] for j in range(3)]
                    for signs in product((-1, 1), repeat=3)
                ]
                bottom = min(sum(rotation[2][j] * point[j] for j in range(3)) for point in points)
                surface = (
                    state["entities"]["hotplate"]["position"][2]
                    + specs["hotplate"].parameters["support_height_m"]
                )
                target[2] = surface - bottom + self.config.get("scoop_clearance_m", 0)
            # Per-pan entry alignment is opt-in; other task layouts keep their targets.
            if name == "spatula_entry" and specs["hotplate"].parameters.get("metadata", {}).get(
                "entry_xy_adjustment", False
            ):
                shift = step.get("offset_m", (0.0, 0.0, 0.0))
                target[0] += shift[0]
                target[1] += shift[1]
            # Optional expert clearance shifts only this entry or insertion target.
            target[2] += step.get("offset_m", (0.0, 0.0, 0.0))[2]
            if name == "spatula_under":
                # Replan short advances so contact can stop the stroke before
                # the food gains the momentum of a single long insertion.
                context["scoop_under_target"] = list(target)
                context["scoop_under_tolerance"] = step.get("tolerance_m", 0.003)
                current = state["entities"]["spatula"]["position"][0]
                advance = self.config.get("scoop_advance_m", blade["half_size"][0] / 4)
                if type(advance) not in (int, float) or not 0 < advance <= 0.15:
                    raise ValueError("scoop_advance_m must be finite and within (0, 0.15]")
                target[0] = current + max(-advance, min(advance, target[0] - current))
            return target
        return super().expert_target(name, state, context, step)

    def evaluate(self, state):
        if self.single_side:
            return self._evaluate_steak(state)
        food = state["entities"]["pancake"]
        if max(self.cook) > self.config.burn_limit:
            return TaskResult(TaskStatus.FAILURE, "pancake_burned")
        if food["position"][2] < 0.78:
            return TaskResult(TaskStatus.FAILURE, "pancake_dropped")
        if food.get("grasped", False):
            return TaskResult(TaskStatus.FAILURE, "direct_pancake_grasp")
        lo, hi = self.config.cooked_range
        ready = (
            self.flipped
            and all(lo <= v <= hi for v in self.cook)
            and supported(state, "pancake", "plate", radius=0.08, height=0.06)
            and supported(state, "spatula", "tool_pad", radius=0.09, height=0.10)
        )
        return self.held_success(
            state,
            ready,
            "both_sides_cooked_and_served",
            {"cook0": self.cook[0], "cook1": self.cook[1], "flipped": float(self.flipped)},
        )

    def _evaluate_steak(self, state):
        food = state["entities"]["pancake"]
        self._observe_steak_grasp(state)
        if self.direct_grasp_first_s is not None:
            # Keep precisely the last legal frame, including when grasp and delivery coincide.
            result = TaskResult(TaskStatus.FAILURE, "direct_pancake_grasp")
        else:
            lo, hi = self.config.cooked_range
            tool = state["entities"]["spatula"]
            self.steak_manipulated |= self.scooped or (
                tool.get("grasped", False)
                and food.get("support_contact_n", {}).get("spatula", 0) > 0.01
            )
            served = (
                self.physically_served(state)
                if self.config.get("physical_serving_geometry")
                else supported(state, "pancake", "plate", radius=0.08, height=0.06)
            )
            doneness_in_range = lo <= self.cook[0] <= hi
            returned = self.scooped and self.utensil_return_ready(state, released=True)
            self._legal_steak_checks = {
                "cooked": self.steak_manipulated and doneness_in_range,
                "scooped": self.scooped,
                "served": served,
                "utensil_returned": returned,
            }
            if max(self.cook) > hi:
                result = TaskResult(TaskStatus.FAILURE, "steak_overcooked")
            elif self.table_contact_failed:
                result = TaskResult(TaskStatus.FAILURE, "steak_touched_table")
            elif food["position"][2] < 0.78:
                result = TaskResult(TaskStatus.FAILURE, "pancake_dropped")
            else:
                result = self.held_success(
                    state,
                    self.scooped and doneness_in_range and served and returned,
                    "steak_cooked_and_served",
                )

        score, breakdown = self.calculate_score(self._legal_steak_checks, result.status)
        metrics = {
            "cook": self.cook[0],
            "scooped": float(self.scooped),
            "steak_manipulated": self.steak_manipulated,
            "direct_grasp_seen": self.direct_grasp_first_s is not None,
            **breakdown,
        }
        if self.direct_grasp_first_s is not None:
            metrics.update(
                direct_grasp_first_s=self.direct_grasp_first_s,
                direct_grasp_left_n=self.direct_grasp_left_n,
                direct_grasp_right_n=self.direct_grasp_right_n,
            )
        if result.status != TaskStatus.FAILURE:
            error, angle = self.utensil_return_errors(state)
            metrics.update(utensil_position_error_m=error, utensil_angle_error_deg=angle * 180 / pi)
        return TaskResult(result.status, result.reason, metrics, score)

    subtask_weights = {
        "cooked": 25,
        "scooped": 25,
        "served": 25,
        "utensil_returned": 15,
        "native": 10,
    }

    def calculate_score(self, subtasks, status):
        if not self.single_side:
            return super().calculate_score(subtasks, status)
        checks = {**subtasks, "native": status == TaskStatus.SUCCESS}
        return weighted_score(status, self.subtask_weights, checks)

    def video_labels(self, state):
        if self.single_side:
            heating = "Heating" if self.on_hotplate(state) else "Off cooker"
            return (
                f"Steak: cook one side, scoop once and serve | {heating} | t={state['sim_time_s']:.1f}s",
                f"Cook: {self.cook[0]:.2f} ({self.temperatures[0]:.0f} C) | Ready: {self.config.cook_target:.2f} | Lifted: {self.scooped}",
                f"Whole-piece colour follows doneness | Spatula seated: {self.utensil_return_ready(state, released=True)}",
            )
        bottom = "A" if self.last_face == 0 else "B"
        top = "B" if self.last_face == 0 else "A"
        heating = (
            f"Bottom {bottom} heating / Top {top}" if self.on_hotplate(state) else "Off cooker"
        )
        labels = (
            f"Steak: cook, flip and serve | {heating} | t={state['sim_time_s']:.1f}s",
            f"A: {self.cook[0]:.2f} ({self.temperatures[0]:.0f} C) | B: {self.cook[1]:.2f} ({self.temperatures[1]:.0f} C) | Ready: {self.config.cook_target:.2f} each | Contact flip: {self.flipped}",
        )
        if self.config.get("scoop_deep_insertion", False):
            return labels + ("Scoop: real support, straight lift, then turn",)
        return labels


# Heat diffusion and colour response are observability approximations,
# not calibrated meat thermodynamics. RGB shader values are linear-light.


def _thermal_smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _thermal_linear_rgb(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


class _SteakAppearance:
    def __init__(self, surfaces, half_size):
        self.surfaces = surfaces
        self.half_size = np.asarray(half_size)
        self._surface_factors = {
            id(surface): self._prepare_surface(surface) for surface in surfaces.values()
        }
        self.reset()

    @classmethod
    def from_usd(cls, path, half_size):
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(str(path))
        surfaces = {}
        for prim in stage.Traverse():
            raw = prim.GetAttribute("rbench:rawColor")
            if raw and raw.HasAuthoredValueOpinion():
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                colors = np.asarray(raw.Get(), dtype=float)
                if points.shape != colors.shape or len(points) < 3:
                    raise ValueError("steak visual points and raw colors must correspond")
                surfaces[prim.GetParent().GetName()] = {"point": points, "raw": colors}
        if not {"face0", "face1"}.issubset(surfaces):
            raise ValueError("steak appearance requires both declared visual faces")
        return cls(surfaces, half_size)

    def reset(self):
        self.denature = np.zeros(2)
        self.layers = np.full(9, 25.0)
        self.layer_grey = np.zeros(9)
        self.core_finish = 0.0

    def step(self, temperatures, dt):
        if not np.isfinite(dt) or dt < 0:
            raise ValueError("appearance step requires a finite nonnegative duration")
        temperatures = np.asarray(temperatures, dtype=float)
        if temperatures.shape != (2,) or not np.isfinite(temperatures).all():
            raise ValueError("appearance requires two finite surface temperatures")
        # Substep large diagnostic updates too; native physics uses 2 ms steps.
        count = max(1, int(np.ceil(dt / 0.02)))
        h = dt / count
        diffusion = 0.13 / (2 * self.half_size[2] * 1000 / 8) ** 2
        for _ in range(count):
            self.denature += np.maximum(temperatures - 43, 0) / 27 * (1 - self.denature) * h / 15
            previous = self.layers.copy()
            self.layers[1:-1] += diffusion * h * (previous[:-2] - 2 * previous[1:-1] + previous[2:])
            self.layers[0], self.layers[-1] = temperatures
            self.layer_grey += np.maximum(self.layers - 54, 0) / 22 * (1 - self.layer_grey) * h / 18
            self.core_finish += max(self.layers[4] - 70, 0) / 20 * (1 - self.core_finish) * h / 14

    def _prepare_surface(self, surface):
        p = surface["point"]
        a, b, h = self.half_size
        z = np.clip((p[:, 2] / h + 1) / 2, 0, 1)
        radial = np.sqrt((p[:, 0] / a) ** 2 + (p[:, 1] / b) ** 2)
        raw = surface["raw"]
        fat = _thermal_smooth(
            0.58,
            0.85,
            np.minimum(
                raw[:, 1] / np.maximum(raw[:, 0], 0.01),
                raw[:, 2] / np.maximum(raw[:, 0], 0.01) + 0.10,
            ),
        )
        detail = np.clip((raw @ np.array([0.25, 0.55, 0.20])) / 0.48, 0.65, 1.3)
        # Lift red without clipping away the source's muscle detail.
        raw = np.clip(raw * [0.95, 0.68, 0.70] + [0.14, 0.0, 0.0], 0, 0.98)
        noise = (
            0.5
            + 0.22 * np.sin(p[:, 0] * 315 + np.sin(p[:, 1] * 235))
            + 0.16 * np.sin(p[:, 1] * 410 - p[:, 0] * 190)
        )
        front_start = 0.015 + 0.14 * (1 - np.clip(radial, 0, 1))
        return dict(
            z=z,
            raw=raw,
            fat=fat,
            detail=detail,
            noise=noise,
            front_start=front_start,
            front_end=front_start + 0.26,
            side=_thermal_smooth(0.02, 0.12, z) * (1 - _thermal_smooth(0.88, 0.98, z)),
            sear_bottom=np.exp(-z * 9),
            sear_top=np.exp(-(1 - z) * 9),
            grey=np.array([0.66, 0.56, 0.47]) * detail[:, None],
            gold=np.array([0.39, 0.215, 0.105]) * detail[:, None],
        )

    def colors(self, surface, cook, *, uniform=False, cooked_limit=1.25, burn_limit=1.35):
        factors = self._surface_factors.get(id(surface))
        if factors is None:
            factors = self._prepare_surface(surface)
        z, raw, fat = factors["z"], factors["raw"], factors["fat"]
        detail, noise = factors["detail"], factors["noise"]
        d0, d1 = self.denature
        c0, c1 = cook
        # Thin edges show conducted heat before the centre. The front follows
        # irreversible layer history, so changing pose cannot reset its colour.
        bulk_grey = float(np.mean(self.layer_grey[1:-1]))
        if uniform:
            den = np.full_like(z, _thermal_smooth(0.03, 0.62, d0))
            sear = np.full_like(z, c0)
        else:
            front = _thermal_smooth(factors["front_start"], factors["front_end"], bulk_grey)
            dtop = np.maximum(_thermal_smooth(0.03, 0.62, d1), 0.99 * front)
            dbottom = np.maximum(_thermal_smooth(0.03, 0.62, d0), 0.99 * front)
            den = (1 - z) * dbottom + z * dtop
            side = factors["side"]
            den = den * (1 - side) + np.interp(z, np.linspace(0, 1, 9), self.layer_grey) * side
            sear = c0 * factors["sear_bottom"] + c1 * factors["sear_top"]
        brown = _thermal_smooth(0.05, 0.72, sear * (0.83 + 0.30 * noise))
        if uniform:
            if burn_limit <= cooked_limit:
                raise ValueError("burn limit must exceed the acceptable cooking limit")
            # Dark patches warn near the upper limit and reach charcoal at failure.
            span = burn_limit - cooked_limit
            start = cooked_limit - span * (0.10 + 1.10 * noise)
            char = np.sqrt(_thermal_smooth(start, burn_limit, sear))
        else:
            char = _thermal_smooth(1.15, 1.65, sear * (0.92 + 0.10 * noise))
        grey, gold = factors["grey"], factors["gold"]
        muscle = raw * (1 - den[:, None]) + grey * den[:, None]
        muscle = muscle * (1 - brown[:, None]) + gold * brown[:, None]
        # Continue changing across the acceptable range after initial searing;
        # the old brown blend saturated near 0.87 and hid later development.
        deepen = _thermal_smooth(0.72, 1.25, sear)
        muscle *= 1 - 0.22 * deepen[:, None]
        fatcolor = (
            np.array([0.91, 0.85, 0.72]) * (1 - brown[:, None] * 0.32)
            + np.array([0.16, 0.09, 0.025]) * brown[:, None] * 0.32
        )
        fatcolor *= 1 - 0.12 * deepen[:, None]
        # A previously seared upper face continues drying and its fat renders
        # while the other face cooks. This is a broad, gradual change in the
        # existing crust, not a copy of the hidden face's new sear marks.
        finish = _thermal_smooth(0.02, 0.98, self.core_finish)
        edge_finish = finish * _thermal_smooth(0.18, 0.70, brown)
        muscle = (
            muscle * (1 - edge_finish[:, None] * 0.48)
            + np.array([0.20, 0.09, 0.035]) * detail[:, None] * edge_finish[:, None] * 0.48
        )
        fatcolor = (
            fatcolor * (1 - edge_finish[:, None] * 0.84)
            + np.array([0.64, 0.39, 0.16]) * edge_finish[:, None] * 0.84
        )
        # Unseared fat warms from ivory to cream as heat reaches the interior.
        fatcolor *= 1 - (0.09 * bulk_grey * (1 - brown))[:, None]
        rgb = muscle * (1 - fat[:, None]) + fatcolor * fat[:, None]
        charcoal = np.full((len(z), 3), 0.003) * detail[:, None] if uniform else 0.035
        return _thermal_linear_rgb(
            np.clip(rgb * (1 - char[:, None]) + charcoal * char[:, None], 0, 1)
        )

    def commands(self, cook, *, uniform=False, cooked_limit=1.25, burn_limit=1.35):
        return tuple(
            VisualCommand(
                "pancake",
                name,
                mesh_colors=self.colors(
                    surface,
                    cook,
                    uniform=uniform,
                    cooked_limit=cooked_limit,
                    burn_limit=burn_limit,
                ),
                roughness=0.32 + 0.42 * float(np.mean(self.layer_grey)),
            )
            for name, surface in self.surfaces.items()
        )


def _polygon_area(points):
    if len(points) < 3:
        return 0.0
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))) / 2


def _clip_convex(subject, boundary):
    """Clip a polygon against a counter-clockwise convex plate outline."""
    result = list(subject)
    for a, b in zip(boundary, boundary[1:] + boundary[:1]):

        def side(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

        clipped = []
        for p, q in zip(result, result[1:] + result[:1]):
            dp, dq = side(p), side(q)
            if dp >= 0:
                clipped.append(p)
            if (dp >= 0) != (dq >= 0):
                u = dp / (dp - dq)
                clipped.append((p[0] + u * (q[0] - p[0]), p[1] + u * (q[1] - p[1])))
        result = clipped
        if not result:
            break
    return result


def _plate_fraction(food, plate, food_outline, plate_outline):
    """Project the asset-specific convex outlines into the plate's local plane."""
    position, rot = food["position"], food["rotation"]
    target, axes = plate["position"], plate["rotation"]
    projected = []
    for x, y in food_outline:
        delta = [position[i] + rot[i][0] * x + rot[i][1] * y - target[i] for i in range(3)]
        projected.append(tuple(sum(axes[j][i] * delta[j] for j in range(3)) for i in (0, 1)))
    area = _polygon_area(projected)
    if area <= 1e-12:
        return 0.0
    return min(1.0, _polygon_area(_clip_convex(projected, list(plate_outline))) / area)


def steak_on_hotplate(food, hotplate, surface_xy, radius_squared, support_height, half_height):
    if not (
        food.get("support_contact_force_w", {}).get("hotplate", (0, 0, 0))[2] > 0.02
        and abs(food["rotation"][2][2]) > 0.85
    ):
        return False
    offset = [food["position"][i] - hotplate["position"][i] for i in range(3)]
    local = [sum(hotplate["rotation"][j][i] * offset[j] for j in range(3)) for i in range(3)]
    return (
        sum((local[i] - surface_xy[i]) ** 2 for i in (0, 1)) < radius_squared
        and abs(local[2] - support_height - half_height) < 0.005
    )


def step_single_side_cooking(config, temperature, cook, contact, dt):
    target = config.hotplate_temperature_c if contact else 25.0
    temperature += (target - temperature) * (1 - exp(-dt / config.heating_time_constant_s))
    return temperature, cook + max(temperature - 70, 0) * dt / config.cooking_scale


def _food_touches_table(state, food_id="pancake"):
    """Only report clear when collider contact data is available."""
    if "contact_pairs" not in state:
        return None
    return _food_table_contacts(tuple(map(tuple, state["contact_pairs"])), food_id)


@lru_cache(maxsize=1)
def _food_table_contacts(pairs, food_id="pancake"):
    """Reuse the pure predicate only when the complete current contact snapshot matches."""
    food = f"/World/Objects/{food_id}"
    tables = ("/World/Workcell/table_slab", "/World/Workcell/TableSupport")
    food_descendant = food + "/"
    table_descendants = tuple(table + "/" for table in tables)
    for pair in pairs:
        if len(pair) != 2:
            continue
        left, right = pair
        if (left == food or left.startswith(food_descendant)) and (
            right in tables or right.startswith(table_descendants)
        ):
            return True
        if (right == food or right.startswith(food_descendant)) and (
            left in tables or left.startswith(table_descendants)
        ):
            return True
    return False


def _seat_utensil(entities):
    """Compose the validated tool pose with its actual sampled rest pose."""
    tool, rest = entities["spatula"], entities["tool_pad"]
    seating = rest.parameters.get("metadata", {}).get("utensil_seating")
    if not seating:
        return None
    pose = Pose(tuple(rest.position), tuple(rest.parameters["initial_orientation_wxyz"])).compose(
        Pose(tuple(seating["position_m"]), tuple(seating["orientation_wxyz"]))
    )
    entities["spatula"] = replace(
        tool,
        position=pose.position_m,
        parameters={**tool.parameters, "initial_orientation_wxyz": list(pose.orientation_wxyz)},
    )
    return dict(position_m=list(pose.position_m), orientation_wxyz=list(pose.orientation_wxyz))


def _adapt_pickup(task, step, state):
    query = step.get("target_query")
    pickup = query == "spatula_pickup" and step.get("skill") == "move"
    grasp = step.get("skill") == "grasp" and step.get("object_id") == "spatula"
    lift = query == "rest_lift_probe"
    if not (pickup or grasp or lift):
        return step
    spec = next(e for e in task.definitions if e.entity_id == "spatula")
    calibration = spec.parameters.get("metadata", {}).get("pickup_calibration")
    if not calibration:
        return step
    tool = state["entities"]["spatula"]
    nominal = calibration["tool_orientation_wxyz"]
    delta = multiply(tool["orientation_wxyz"], (nominal[0], *(-v for v in nominal[1:])))
    hand_q = multiply(delta, calibration["hand_orientation_wxyz"])
    if (pickup or grasp) and task._pickup_hand_half_turn():
        # Rotate the hand about its own approach axis, consistently for every
        # pickup waypoint and the explicit grasp orientation. Targets remain
        # world finger-midpoint anchors: cartesian_target already converts
        # those to the rotated hand frame, so no extra translation is added.
        hand_q = multiply(hand_q, (0, 0, 0, 1))
    data = task._utensil_grasp_state
    chosen = dict(step)
    if pickup:
        chosen["offset_m"] = list(Pose((0, 0, 0), delta).apply(step.get("offset_m", (0, 0, 0))))
        chosen["keep_orientation"] = True
        chosen["orientation_wxyz"] = list(hand_q)
    if grasp:
        chosen["settings"] = {**step.get("settings", {}), "grasp_orientation_wxyz": list(hand_q)}
    if pickup or grasp:
        data.update(hand_q=list(hand_q), tool_q=list(tool["orientation_wxyz"]))
    if lift:
        chosen.pop("target_query")
        data["lift_start_z"] = tool["position"][2]
        chosen["position_m"] = [
            *tool["position"][:2],
            step.get("height_m", tool["position"][2] + step.get("offset_m", (0, 0, 0.035))[2]),
        ]
        chosen["orientation_wxyz"] = list(tool["orientation_wxyz"])
        data["lift_threshold_m"] = min(
            0.05, max(0.02, chosen["position_m"][2] - tool["position"][2] - 0.008)
        )
    return chosen


def _safely_lifted(task, state):
    tool = state["entities"]["spatula"]
    data = task._utensil_grasp_state
    if "lift_start_z" not in data:
        return False
    force = tool.get("contact_force_n", {})
    support = tool.get("support_contact_force_w", {}).get("tool_pad", (0, 0, 0))[2]
    return (
        tool.get("grasped", False)
        and min(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) > 0.1
        and tool["position"][2] > data["lift_start_z"] + data["lift_threshold_m"]
        and abs(support) < 0.05
    )


def _tabletop_box(value):
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(not isinstance(row, (list, tuple)) or len(row) != 3 for row in value)
        or any(type(x) not in (float, int) or not isfinite(x) for row in value for x in row)
        or any(value[0][i] >= value[1][i] for i in range(3))
    ):
        raise ValueError("local_bounds_m requires finite ordered whole-model bounds")
    return value


def _tabletop_quaternion(value):
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 4
        or any(type(x) not in (int, float) or not isfinite(x) for x in value)
    ):
        raise ValueError("orientation_wxyz requires a finite quaternion")
    length = sqrt(sum(x * x for x in value))
    if length < 1e-8:
        raise ValueError("orientation_wxyz cannot be zero")
    return [x / length for x in value]


def _tabletop_rotated_bounds(bounds, q):
    w, x, y, z = _tabletop_quaternion(q)
    axes = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )
    points = [
        tuple(sum(axes[i][j] * p[j] for j in range(3)) for i in range(3))
        for p in product(*zip(*bounds))
    ]
    return [
        [min(p[i] for p in points) for i in range(3)],
        [max(p[i] for p in points) for i in range(3)],
    ]


def _tabletop_visible(bounds, position, view):
    def unit(v):
        norm = sqrt(sum(x * x for x in v))
        if norm < 1e-8:
            raise ValueError("camera view has a degenerate direction")
        return [x / norm for x in v]

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

    origin = view["position_m"]
    forward = unit([view["target_m"][i] - origin[i] for i in range(3)])
    right = unit(cross(forward, view["up_vector"]))
    up = cross(right, forward)
    limit = tan(view["vertical_fov_degrees"] * pi / 360) * 0.96
    for corner in product(*zip(*bounds)):
        delta = [corner[i] + position[i] - origin[i] for i in range(3)]
        depth = sum(delta[i] * forward[i] for i in range(3))
        if (
            depth <= 0
            or abs(sum(delta[i] * right[i] for i in range(3)))
            > depth * limit * view["aspect_ratio"]
            or abs(sum(delta[i] * up[i] for i in range(3))) > depth * limit
        ):
            return False
    return True


def _prepare_tabletop_distractors(declaration, owner, sources=None):
    from rbench.env.scene.assets import expand_entity
    from rbench.utils.config import read_document

    d = deepcopy(declaration)
    allowed = {
        "enabled",
        "profile",
        "count",
        "pool",
        "table_bounds_m",
        "sample_xy_m",
        "edge_margin_m",
        "minimum_gap_m",
        "task_clearance_m",
        "robot_keepout_xy_m",
        "camera_view",
        "clearance",
        "near_distance_m",
    }
    keys(d, allowed, allowed, "tabletop distractors")
    if d["enabled"] is not True or d["profile"] != "steak_tabletop":
        raise ValueError("unknown tabletop distractor profile")
    _tabletop_box(d["table_bounds_m"])
    view = d["camera_view"]
    keys(
        view,
        {"position_m", "target_m", "up_vector", "aspect_ratio", "vertical_fov_degrees"},
        {"position_m", "target_m", "up_vector", "aspect_ratio", "vertical_fov_degrees"},
        "camera view",
    )
    for name in ("position_m", "target_m", "up_vector"):
        if len(view[name]) != 3 or any(
            type(v) not in (float, int) or not isfinite(v) for v in view[name]
        ):
            raise ValueError("invalid camera vector")
    if (
        type(view["aspect_ratio"]) not in (float, int)
        or not isfinite(view["aspect_ratio"])
        or view["aspect_ratio"] <= 0
        or type(view["vertical_fov_degrees"]) not in (float, int)
        or not 0 < view["vertical_fov_degrees"] < 180
    ):
        raise ValueError("invalid camera frustum")
    _tabletop_visible([[0, 0, 0], [1, 1, 1]], [0, 0, 0], view)
    for name in ("sample_xy_m", "robot_keepout_xy_m"):
        v = d[name]
        if (
            not isinstance(v, (list, tuple))
            or len(v) != 2
            or any(not isinstance(a, (list, tuple)) or len(a) != 2 for a in v)
            or any(type(x) not in (float, int) or not isfinite(x) for a in v for x in a)
            or any(a[0] >= a[1] for a in v)
        ):
            raise ValueError(name + " requires ordered X/Y intervals")
    for name in ("edge_margin_m", "minimum_gap_m", "task_clearance_m"):
        v = d[name]
        if type(v) not in (float, int) or not isfinite(v) or v < 0:
            raise ValueError(name + " must be finite and nonnegative")
    count = d["count"]
    if (
        not isinstance(count, (list, tuple))
        or len(count) != 2
        or any(type(x) is not int for x in count)
        or not 1 <= count[0] <= count[1]
    ):
        raise ValueError("count requires positive ordered integer limits")
    if not isinstance(d["pool"], dict) or len(d["pool"]) < count[1]:
        raise ValueError("distractor pool is too small")
    prepared = {}
    for name, entry in d["pool"].items():
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("distractor name must be an identifier")
        keys(
            entry,
            {"asset", "local_bounds_m", "orientation_wxyz"},
            {"asset", "local_bounds_m", "orientation_wxyz"},
            "distractor asset",
        )
        _tabletop_box(entry["local_bounds_m"])
        q = _tabletop_quaternion(entry["orientation_wxyz"])
        entity = expand_entity(
            dict(
                entity_id="distractor_" + name,
                role="movable",
                asset=entry["asset"],
                position=[0, 0, 0],
                parameters=dict(support_contacts=[], robot_contact=True, collider_contacts=True),
            ),
            owner,
            read_document,
            sources,
        )
        if entity["parameters"].get("excluded_entity_collisions"):
            raise ValueError("distractor recipe contains scene-specific collision exclusions")
        prepared[name] = dict(
            entity=entity, local_bounds_m=entry["local_bounds_m"], orientation_wxyz=q
        )
    clearance = d["clearance"]
    if clearance.get("schema") != "rbench.tabletop_clearance.v2":
        raise ValueError("unsupported tabletop clearance schema")
    near = d["near_distance_m"]
    if len(near) != 2 or not 0 <= near[0] < near[1] <= 0.25:
        raise ValueError("near_distance_m requires ordered distances within .25 m")
    d["pool"] = prepared
    return d


def _tabletop_separated(a, b, gap=0):
    return any(a[1][i] + gap <= b[0][i] or b[1][i] + gap <= a[0][i] for i in (0, 1))


def _tabletop_hull(points):
    pts = sorted(set(tuple(p[:2]) for p in points))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    sides = []
    for seq in (pts, pts[::-1]):
        out = []
        for p in seq:
            while len(out) >= 2 and cross(out[-2], out[-1], p) <= 0:
                out.pop()
            out.append(p)
        sides.append(out[:-1])
    return sides[0] + sides[1]


def _tabletop_conservative_outline(points):
    # Circumscribed support polygon: never cuts into the measured model outline.
    if len(points) <= 32:
        return points
    axes = [(cos(i * 2 * pi / 32), sin(i * 2 * pi / 32)) for i in range(32)]
    supports = [max(p[0] * x + p[1] * y for p in points) for x, y in axes]
    out = []
    for i, (x, y) in enumerate(axes):
        u, v = axes[(i + 1) % 32]
        a, b = supports[i], supports[(i + 1) % 32]
        det = x * v - y * u
        out.append(((a * v - y * b) / det, (x * b - a * u) / det))
    return out


def _tabletop_rectangle(bounds):
    return [(bounds[i][0], bounds[j][1]) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))]


def _tabletop_polygon_distance(a, b):
    # Convex separating axes, followed by exact segment distances when disjoint.
    disjoint = False
    for poly in (a, b):
        for p, q in zip(poly, poly[1:] + poly[:1]):
            axis = (q[1] - p[1], p[0] - q[0])
            aa = [x * axis[0] + y * axis[1] for x, y in a]
            bb = [x * axis[0] + y * axis[1] for x, y in b]
            if max(aa) < min(bb) or max(bb) < min(aa):
                disjoint = True
                break
        if disjoint:
            break
    if not disjoint:
        return 0.0

    def point_segment(p, q, r):
        v = [r[i] - q[i] for i in (0, 1)]
        n = sum(x * x for x in v)
        t = max(0, min(1, sum((p[i] - q[i]) * v[i] for i in (0, 1)) / n)) if n else 0
        return sqrt(sum((p[i] - q[i] - t * v[i]) ** 2 for i in (0, 1)))

    return min(
        point_segment(p, q, r)
        for one, two in ((a, b), (b, a))
        for p in one
        for q, r in zip(two, two[1:] + two[:1])
    )


def _tabletop_rotate(points, q):
    w, x, y, z = _tabletop_quaternion(q)
    matrix = (
        (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
        (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
        (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
    )
    return [[sum(matrix[i][j] * p[j] for j in range(3)) for i in range(3)] for p in points]


def _tabletop_geometry(entities, config):
    data = config["clearance"]
    by_id = {e.entity_id: e for e in entities}
    targets = {}
    for name in ("hotplate", "pancake", "spatula", "tool_pad", "plate"):
        e = by_id[name]
        key = str(e.parameters["usd_path"])
        # Geometry annotations belong to the asset; the task owns only work zones.

        root = Path(e.parameters["usd_path"]).parent
        manifest = _tabletop_clearance_data(str(root / "asset.json"))
        metadata_file = manifest.get("metadata")
        if not metadata_file:
            raise ValueError("Missing asset clutter metadata for " + name)
        metadata = _tabletop_clearance_data(str(root / metadata_file))
        item = metadata.get("geometry", {}).get("clutter_outline")
        if item is None:
            raise ValueError("Missing asset clutter footprint for " + name)
        cache_key = (key, tuple(e.parameters.get("initial_orientation_wxyz", [1, 0, 0, 0])))
        if cache_key not in _outlines:
            _outlines[cache_key] = _tabletop_conservative_outline(
                _tabletop_hull(_tabletop_rotate(item["vertices_m"], cache_key[1]))
            )
        targets[name] = [[p[i] + e.position[i] for i in (0, 1)] for p in _outlines[cache_key]]
    zones = []
    for zone in data["work_zones"]:
        e = by_id[zone["anchor"]]
        zones.append(
            dict(
                anchor=zone["anchor"],
                z_m=[z + e.position[2] for z in zone["z_m"]],
                outline_m=[[p[i] + e.position[i] for i in (0, 1)] for p in zone["outline_m"]],
            )
        )
    return targets, zones


def _tabletop_close_enough(bounds, polygon, gap):
    return all(
        bounds[1][i] + gap > min(p[i] for p in polygon)
        and max(p[i] for p in polygon) + gap > bounds[0][i]
        for i in (0, 1)
    )


def _tabletop_placement_clear(bounds, z_range, targets, zones, config):
    polygon = _tabletop_rectangle(bounds)
    if any(
        _tabletop_close_enough(bounds, p, config["task_clearance_m"])
        and _tabletop_polygon_distance(polygon, p) < config["task_clearance_m"]
        for p in targets.values()
    ):
        return False
    robot = config["robot_keepout_xy_m"]
    if not _tabletop_separated(bounds, [[p[0] for p in robot], [p[1] for p in robot]]):
        return False
    for zone in zones:
        if z_range[1] < zone["z_m"][0] or z_range[0] > zone["z_m"][1]:
            continue
        if (
            _tabletop_close_enough(bounds, zone["outline_m"], 0.01)
            and _tabletop_polygon_distance(polygon, zone["outline_m"]) < 0.01
        ):
            return False
    return True


def _tabletop_protected_regions(entities, config):
    # Audit output retains the actual outlines and their vertical intervals.
    targets, zones = _tabletop_geometry(entities, config)
    return dict(targets=targets, work_zones=zones)


def _tabletop_sample(entities, config, rng):
    from rbench.env.scene.scene_types import EntitySpec

    count = rng.randint(*config["count"])
    names = rng.sample(sorted(config["pool"]), count)
    targets, zones = _tabletop_geometry(entities, config)
    protected = dict(targets=targets, work_zones=zones)
    near_required = 2 if count == 4 else 3
    table = config["table_bounds_m"]
    margin = config["edge_margin_m"]
    gap = config["minimum_gap_m"]
    # Retry only initial placements; keep the chosen models and task layout unchanged.
    for attempt in range(24):
        placed, records, bounds = [], [], []
        choices = []
        for name in names:
            item = config["pool"][name]
            angle = rng.uniform(-pi, pi)
            c, s = cos(angle / 2), sin(angle / 2)
            w, x, y, z = item["orientation_wxyz"]
            q = [c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w]
            local = _tabletop_rotated_bounds(item["local_bounds_m"], q)
            choices.append(
                (-(local[1][0] - local[0][0]) * (local[1][1] - local[0][1]), name, q, local)
            )
        ordered = sorted(choices, reverse=True)
        for index, (_, name, q, local) in enumerate(ordered):
            anchor = ("hotplate", "plate", "tool_pad")[index] if index < near_required else None
            intervals = [
                [
                    max(table[0][i] + margin, config["sample_xy_m"][i][0]) - local[0][i],
                    min(table[1][i] - margin, config["sample_xy_m"][i][1]) - local[1][i],
                ]
                for i in (0, 1)
            ]
            if any(a > b for a, b in intervals):
                break
            for _ in range(600):
                xy = [rng.uniform(a, b) for a, b in intervals]
                candidate = [
                    [xy[i] + local[0][i] for i in (0, 1)],
                    [xy[i] + local[1][i] for i in (0, 1)],
                ]
                z_range = [table[1][2] + 0.001, table[1][2] + 0.001 + local[1][2] - local[0][2]]
                if not _tabletop_placement_clear(candidate, z_range, targets, zones, config):
                    continue
                distances = {
                    key: _tabletop_polygon_distance(_tabletop_rectangle(candidate), targets[key])
                    for key in ("hotplate", "plate", "tool_pad")
                }
                if (
                    anchor
                    and not config["near_distance_m"][0]
                    <= distances[anchor]
                    <= config["near_distance_m"][1]
                ):
                    continue
                if any(not _tabletop_separated(candidate, region, gap) for region in bounds):
                    continue
                position = [*xy, table[1][2] - local[0][2] + 0.001]
                if not _tabletop_visible(local, position, config["camera_view"]):
                    continue
                entry = deepcopy(config["pool"][name]["entity"])
                entry["position"] = position
                entry["parameters"]["initial_orientation_wxyz"] = q
                if entry["entity_id"] in {e.entity_id for e in entities}:
                    raise ValueError("distractor entity identity conflicts with task entity")
                placed.append(EntitySpec(**entry))
                bounds.append(candidate)
                records.append(
                    dict(
                        name=name,
                        entity_id=entry["entity_id"],
                        asset_id=entry["asset_id"],
                        position=entry["position"],
                        orientation_wxyz=q,
                        bounds_xy_m=candidate,
                        local_bounds_m=config["pool"][name]["local_bounds_m"],
                        near_anchor=anchor,
                        target_distances_m=distances,
                        z_range_m=z_range,
                    )
                )
                break
            else:
                break
        else:
            return tuple(placed), dict(
                count=count,
                objects=records,
                edge_margin_m=margin,
                protected_regions=protected,
                near_required=near_required,
                placement_attempt=attempt + 1,
            )
    raise ValueError(
        "No legal tabletop distractor placement for this task layout and selected pool"
    )


def _attach_tabletop_distractors(task, seed):
    from omegaconf import OmegaConf

    config = task.config.get("tabletop_distractors")
    if not config:
        return
    if OmegaConf.is_config(config):
        cached = getattr(task, "_tabletop_config_cache", None)
        if cached is None or cached[0] is not config:
            cached = (config, OmegaConf.to_container(config, resolve=True))
            task._tabletop_config_cache = cached
        config = cached[1]
    old = {row["entity_id"] for row in task.sampled.get("distractors", {}).get("objects", [])}
    entities = tuple(e for e in task.definitions if e.entity_id not in old)
    extra, record = _tabletop_sample(entities, config, task.rng)
    task.definitions = (*entities, *extra)
    for name in old:
        task.origins.pop(name, None)
    task.origins.update({e.entity_id: e.position for e in extra})
    task.sampled["distractors"] = record


@lru_cache(maxsize=32)
def _tabletop_clearance_data(path):
    import json

    return json.loads(Path(path).read_text())


_outlines = {}
