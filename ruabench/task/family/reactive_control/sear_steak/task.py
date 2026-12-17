from dataclasses import replace
from math import acos, cos, dist, pi, sqrt

import numpy as np

from ruabench.core.language import instruction_template
from ruabench.env.scene.physics.contacts import is_contact_grasped
from ruabench.env.scene.scene_types import VisualCommand
from ruabench.task.base import ContinuousTask, TaskStatus
from ruabench.task.shared.dwell import continuous_hold
from ruabench.task.shared.predicates import grasp_contact_n, supported
from ruabench.task.shared.scoring.score_window import ScoreWindow

from . import dynamics as _dynamics
from . import layout as _layout
from .dynamics import (
    food_touches_table,
    plate_fraction,
    seat_utensil,
    steak_on_hotplate,
    step_single_side_cooking,
)
from .layout import prepare_tabletop_distractors

__all__ = [
    "PancakeFlipTask",
    "_SteakAppearance",
    "_food_touches_table",
    "_plate_fraction",
    "_prepare_tabletop_distractors",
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

# Contact-gated single-side steak cooking.


class PancakeFlipTask(ContinuousTask):
    task_id = "PANCAKE-FLIP-01"
    run_to_task_terminal = True
    instruction = instruction_template("PANCAKE-FLIP-01")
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
        "utensil_return_position_tolerance_m",
        "utensil_return_orientation_deg",
        "physical_serving_geometry",
        "table_contact_dwell_s",
        "tabletop_distractors",
    }

    def sample_episode(self, seed):
        self.instruction = instruction_template(self.task_id)
        super().sample_episode(seed)
        original = {e["entity_id"]: e for e in self.config.entities}
        entities = {e.entity_id: e for e in self.definitions}
        hotplate = entities["hotplate"]
        choices = hotplate.parameters.get("asset_choices")
        if choices:
            selected = self.rng.choice(choices)
            merged_params = dict(selected["parameters"])
            for key in (
                "collider_contacts",
                "replace_sdf_approximation",
                "simplify_concave_collider",
                "simplify_convex_collider",
                "solver_position_iteration_count",
                "solver_velocity_iteration_count",
                "rigid_properties",
            ):
                if key in hotplate.parameters:
                    merged_params[key] = hotplate.parameters[key]
            hotplate = replace(hotplate, asset_id=selected["asset_id"], parameters=merged_params)
            entities["hotplate"] = hotplate
        adjust_plate = self.config.get("adjust_fixed_plate_clearance", False)
        if not isinstance(adjust_plate, bool):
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

        seated = seat_utensil(entities)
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
        if geometry:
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
            self.steak_appearance = SteakAppearance.from_usd(*self.steak_appearance_spec)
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
        self.scooped = False
        self.steak_manipulated = False
        self.direct_grasp_first_s = None
        self.direct_grasp_left_n = 0.0
        self.direct_grasp_right_n = 0.0
        self.pancake_dropped_substep = False
        self._latched_result = None
        self._provisional_hold_at = None
        self._robot_contact_metadata = None
        self._legal_steak_checks = dict.fromkeys(
            ("cooked", "scooped", "served", "utensil_returned"), False
        )
        self.table_contact_since = None
        self.table_contact_duration_s = 0.0
        self.table_contact_failed = False
        self.utensil_home = None
        self.utensil_home_locked = False
        getattr(self, "sampled", {}).pop("utensil_return_reference", None)
        self.color_step = -1
        if getattr(self, "steak_appearance", None) is not None:
            self.steak_appearance.reset()
        self.process = {
            "cook": 0.0,
            "temperature_c": 25.0,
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
        if self.config.get("physical_serving_geometry"):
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
        return _dynamics.physically_served(self, state)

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
                uniform=True,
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
        return _dynamics.on_hotplate(self, state)

    def update_table_contact(self, state):
        return _dynamics.update_table_contact(self, state)

    def reset(self, context, rng):
        super().reset(context, rng)
        self._robot_contact_metadata = getattr(context, "robot_contact_metadata", None)

    def _read_serving_substep_state(self, scene, dt, sim_time_s):
        physical = bool(self.config.get("physical_serving_geometry"))
        names = ("pancake", "plate", "spatula")
        if not physical:
            names += ("tool_pad",)
        state = scene.read_substep_state(names, dt, sim_time_s, contacts=physical)
        state.setdefault("sim_time_s", sim_time_s)
        tool = state["entities"]["spatula"]
        if "orientation_wxyz" not in tool:
            spatula = scene.get("spatula")
            if spatula is not None and hasattr(spatula, "read_substep_kinematics"):
                tool["orientation_wxyz"] = spatula.read_substep_kinematics(dt)[1]
        return state

    def step_substep_events(self, scene, dt, sim_time_s):
        if getattr(self, "_latched_result", None) is not None:
            return
        food = scene.get("pancake")
        if food is None:
            return
        dropped_now = False
        if not self.pancake_dropped_substep:
            pos, *_ = food.read_substep_kinematics(dt)
            offset = scene.loader.offset
            if pos[2] - offset[2] < 0.78:
                self.pancake_dropped_substep = True
                dropped_now = True
        grasped_now = False
        if self.direct_grasp_first_s is None:
            forces = food.read_substep_contact_force(getattr(self, "_robot_contact_metadata", None))
            if is_contact_grasped(forces):
                self.direct_grasp_first_s = sim_time_s
                self.direct_grasp_left_n = float((forces or {}).get("left_finger_n", 0.0))
                self.direct_grasp_right_n = float((forces or {}).get("right_finger_n", 0.0))
                grasped_now = True
        if dropped_now or grasped_now:
            self.since = None
            if self.direct_grasp_first_s is not None:
                self._latched_result = _dynamics.evaluate_steak(
                    self, {"sim_time_s": sim_time_s, "entities": {"pancake": {}}}
                )
            elif hasattr(scene, "read_substep_state"):
                state = self._read_serving_substep_state(scene, dt, sim_time_s)
                self._latched_result = _dynamics.evaluate(self, state)
            return
        if self.pancake_dropped_substep or self.direct_grasp_first_s is not None:
            return

        if not self._serving_eligible():
            self.since = None
            return
        if (
            getattr(self, "since", None) is None
            and hasattr(food, "read_substep_support_contact")
            and food.read_substep_support_contact("plate") <= 0.005
        ):
            return
        if not hasattr(scene, "read_substep_state"):
            return
        # Never advance cooking or publish scores from a substep observation.
        state = self._read_serving_substep_state(scene, dt, sim_time_s)
        ready = all(_dynamics.serving_conditions(self, state))
        new_hold = getattr(self, "since", None) is None
        previous = getattr(self, "_provisional_hold_at", None)
        if previous is not None and sim_time_s > previous + dt + 1e-9:
            self.since = None
        self.since, complete = continuous_hold(
            getattr(self, "since", None), sim_time_s, ready, self.config.required_dwell_s
        )
        if self.since is None:
            self._provisional_hold_at = None
        elif new_hold or previous is not None:
            self._provisional_hold_at = sim_time_s
        if complete:
            result = _dynamics.evaluate(self, state)
            if result.status != TaskStatus.RUNNING:
                self._latched_result = result

    def _serving_eligible(self):
        lo, hi = self.config.cooked_range
        return (
            self.scooped
            and lo <= self.cook[0] <= hi
            and max(self.cook) <= hi
            and not self.table_contact_failed
        )

    def begin_score_window(self, length):
        if getattr(self, "_latched_result", None) is not None:
            return None
        already_dropped = bool(self.pancake_dropped_substep)
        already_grasped = self.direct_grasp_first_s is not None
        eligible = (not already_dropped) and (not already_grasped) and self._serving_eligible()
        had_since = getattr(self, "since", None) is not None
        robot_meta = getattr(self, "_robot_contact_metadata", None)

        def observe(scene, dt, now):
            food = scene.get("pancake")
            if food is None:
                return None
            if not already_dropped:
                pos, *_ = food.read_substep_kinematics(dt)
                loader = getattr(scene, "loader", None)
                offset = getattr(loader, "offset", (0.0, 0.0, 0.0))
                local_z = float(pos[2] - offset[2])
            else:
                local_z = float("inf")
            if not already_grasped:
                forces = food.read_substep_contact_force(robot_meta)
                grasped_now = is_contact_grasped(forces)
                left_n = float((forces or {}).get("left_finger_n", 0.0))
                right_n = float((forces or {}).get("right_finger_n", 0.0))
            else:
                grasped_now = False
                left_n = 0.0
                right_n = 0.0
            dropped_now = local_z < 0.78
            state_kind = "none"
            state = None
            if dropped_now or grasped_now:
                if (
                    dropped_now
                    and not grasped_now
                    and not already_grasped
                    and hasattr(scene, "read_substep_state")
                ):
                    state_kind = "drop_state"
                    state = self._read_serving_substep_state(scene, dt, now)
            elif eligible:
                if (
                    not had_since
                    and hasattr(food, "read_substep_support_contact")
                    and food.read_substep_support_contact("plate") <= 0.005
                ):
                    state_kind = "plate_unloaded"
                elif not hasattr(scene, "read_substep_state"):
                    state_kind = "no_reader"
                else:
                    state_kind = "state"
                    state = self._read_serving_substep_state(scene, dt, now)
            return (now, local_z, grasped_now, left_n, right_n, state_kind, state)

        return ScoreWindow(self, length, observe, self._pancake_window)

    def _pancake_window(self, frames, dt):
        if getattr(self, "_latched_result", None) is not None or not frames:
            return
        valid_indices = [i for i, frame in enumerate(frames) if frame is not None]
        if not valid_indices:
            return
        zs = np.asarray([frames[i][1] for i in valid_indices], dtype=np.float64)
        grasps = np.asarray([frames[i][2] for i in valid_indices], dtype=bool)
        dropped_arr = zs < 0.78
        eligible = self._serving_eligible()
        if (
            not eligible
            and not self.pancake_dropped_substep
            and self.direct_grasp_first_s is None
            and not (dropped_arr | grasps).any()
        ):
            self.since = None
            return
        valid_pos = {idx: k for k, idx in enumerate(valid_indices)}
        req_dwell = self.config.required_dwell_s
        for idx, frame in enumerate(frames):
            if getattr(self, "_latched_result", None) is not None:
                break
            if frame is None:
                continue
            now, _, _, left_n, right_n, state_kind, state = frame
            k = valid_pos[idx]
            dropped_now = False
            if not self.pancake_dropped_substep and bool(dropped_arr[k]):
                self.pancake_dropped_substep = True
                dropped_now = True
            grasped_now = False
            if self.direct_grasp_first_s is None and bool(grasps[k]):
                self.direct_grasp_first_s = now
                self.direct_grasp_left_n = left_n
                self.direct_grasp_right_n = right_n
                grasped_now = True
            if dropped_now or grasped_now:
                self.since = None
                if self.direct_grasp_first_s is not None:
                    self._latched_result = _dynamics.evaluate_steak(
                        self, {"sim_time_s": now, "entities": {"pancake": {}}}
                    )
                elif state_kind == "drop_state" and state is not None:
                    self._latched_result = _dynamics.evaluate(self, state)
                if getattr(self, "_latched_result", None) is not None:
                    break
                continue
            if self.pancake_dropped_substep or self.direct_grasp_first_s is not None:
                continue
            if not eligible:
                self.since = None
                continue
            if state_kind == "plate_unloaded":
                if getattr(self, "since", None) is not None:
                    self.since = None
                    self._provisional_hold_at = None
                continue
            if state_kind != "state" or state is None:
                continue
            ready = all(_dynamics.serving_conditions(self, state))
            new_hold = getattr(self, "since", None) is None
            previous = getattr(self, "_provisional_hold_at", None)
            if previous is not None and now > previous + dt + 1e-9:
                self.since = None
            self.since, complete = continuous_hold(
                getattr(self, "since", None), now, ready, req_dwell
            )
            if self.since is None:
                self._provisional_hold_at = None
            elif new_hold or previous is not None:
                self._provisional_hold_at = now
            if complete:
                result = _dynamics.evaluate(self, state)
                if result.status != TaskStatus.RUNNING:
                    self._latched_result = result
                    break

    def _observe_steak_grasp(self, state):
        food = state["entities"]["pancake"]
        forces = food.get("contact_force_n") or {}
        left = forces.get("left_finger_n", 0.0)
        right = forces.get("right_finger_n", 0.0)
        # A proximity-only grasp estimate cannot disqualify the episode.
        if self.direct_grasp_first_s is None and (
            (left > 0.1 and right > 0.1) or grasp_contact_n(forces) > 0.1
        ):
            self.direct_grasp_first_s = state["sim_time_s"]
            self.direct_grasp_left_n = left
            self.direct_grasp_right_n = right

    def update(self, state, dt):
        return _dynamics.update(self, state, dt)

    def evaluate(self, state):
        # Carry a newly observed recovery into the next snapshot only when
        # the substep observations covered the remainder of the interval.
        last = getattr(self, "_provisional_hold_at", None)
        if last is not None and state["sim_time_s"] > last + 1e-9:
            self.since = None
        self._provisional_hold_at = None
        return _dynamics.evaluate(self, state)

    def _evaluate_steak(self, state):
        return _dynamics.evaluate_steak(self, state)

    subtask_weights = {
        "cooked": 25,
        "scooped": 25,
        "served": 25,
        "utensil_returned": 15,
        "native": 10,
    }

    def calculate_score(self, subtasks, status):
        return _dynamics.calculate_score(self, subtasks, status)


# Heat diffusion and colour response are observability approximations,
# not calibrated meat thermodynamics. RGB shader values are linear-light.


def _thermal_smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _thermal_linear_rgb(rgb):
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


class SteakAppearance:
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
            if not prim.IsA(UsdGeom.Mesh):
                continue
            raw = UsdGeom.PrimvarsAPI(prim).GetPrimvar("rawColor")
            values = raw.ComputeFlattened() if raw else None
            # Published meshes stored the per-vertex source colors as custom attributes.
            for key in ("ruabench:rawColor", "rbench:rawColor"):
                if values is None:
                    values = prim.GetAttribute(key).Get()
            if values is not None:
                mesh = UsdGeom.Mesh(prim)
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                colors = np.asarray(values, dtype=float)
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


_polygon_area = _dynamics.polygon_area
_clip_convex = _dynamics.clip_convex
_food_table_contacts = _dynamics.food_table_contacts
_bounded_number = _layout.bounded_number
_tabletop_box = _layout.tabletop_box
_tabletop_quaternion = _layout.tabletop_quaternion
_tabletop_rotation = _layout.tabletop_rotation
_tabletop_rotated_bounds = _layout.tabletop_rotated_bounds
_tabletop_visible = _layout.tabletop_visible
_tabletop_separated = _layout.tabletop_separated
_tabletop_hull = _layout.tabletop_hull
_tabletop_conservative_outline = _layout.tabletop_conservative_outline
_tabletop_rectangle = _layout.tabletop_rectangle
_tabletop_polygon_distance = _layout.tabletop_polygon_distance
_tabletop_rotate = _layout.tabletop_rotate
_tabletop_geometry = _layout.tabletop_geometry
_tabletop_close_enough = _layout.tabletop_close_enough
_tabletop_placement_clear = _layout.tabletop_placement_clear
_tabletop_protected_regions = _layout.tabletop_protected_regions
_tabletop_sample = _layout.tabletop_sample
_attach_tabletop_distractors = _layout.attach_tabletop_distractors
_tabletop_clearance_data = _layout.tabletop_clearance_data
_outlines = _layout.TABLETOP_OUTLINES

# Compatibility names retained for the original task module.
_SteakAppearance = SteakAppearance
_food_touches_table = food_touches_table
_plate_fraction = plate_fraction
_prepare_tabletop_distractors = prepare_tabletop_distractors
_seat_utensil = seat_utensil
