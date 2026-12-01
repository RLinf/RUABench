from collections import deque
from dataclasses import replace
from math import atan2, cos, isfinite, sin
from pathlib import Path
from random import Random
from typing import Any

import yaml

from rbench.env.scene.scene_types import EntitySpec, configured_entities
from rbench.experts.tasks.c_tr_01_expert import ParcelSearch, load_label_metadata
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.composition import grasped_with_contact
from rbench.task.shared.parcel_geometry import align_long_axis_for_level_hand, cylinder_item
from rbench.task.shared.predicates import max_hand_contact_n
from rbench.task.shared.progress_score import weighted_score
from rbench.task.shared.sampling import choose as choose
from rbench.task.shared.sampling import uniform as uniform

__all__ = [
    "ConveyorPickTask",
    "ROOT",
    "build",
    "cavity_contains",
    "interception",
    "retention",
    "sample",
]


class ConveyorPickTask(BaseTask):
    run_to_task_terminal = True
    subtask_weights = {
        "target_intercepted": 35,
        "inside_supported": 25,
        "released_stable": 15,
        "other_parcels_retained": 15,
        "finish": 10,
    }

    config_fields = frozenset(
        (
            "numbered_parcels",
            "receiver_cavity",
            "timed_parcel_intercept",
            "parcel_asset_family",
            "parcel_count_range",
            "background_styles",
            "belt_speed_m_s",
            "box_jitter_m",
            "distractor_count_range",
            "entities",
            "light_scale_range",
            "material_roughness_range",
            "pickup_jitter_m",
            "required_dwell_s",
            "robot_jitter_m",
            "timeout_s",
        )
    )

    @property
    def _language_enabled(self):
        return self.config.get("numbered_parcels", False)

    def video_labels(self, state):
        if self.config.get("numbered_parcels", False):
            return (
                f"{self.task_id} request #{self.target_number} | {len(self.parcels)} parcels | t={state['sim_time_s']:.2f}s",
                "Deliver the requested parcel; keep all other parcels on the conveyor.",
            )
        cube = state["entities"][getattr(self, "target_parcel", "target_cube")]
        x, y, z = cube["position"]
        dwell = 0 if self._inside_since is None else state["sim_time_s"] - self._inside_since
        return (
            f"{self.task_id} request #{getattr(self, 'target_number', '-')} t={state['sim_time_s']:.2f}s | grasped={cube.get('grasped', False)}",
            f"parcel=({x:.3f}, {y:.3f}, {z:.3f})m | stable placement={dwell:.2f}/{self.config.required_dwell_s:.2f}s",
        )

    def validate_config(self) -> "None":
        super().validate_config()
        if self.config.get("numbered_parcels", False):
            lo, hi = self.config.parcel_count_range
            if not (isinstance(lo, int) and isinstance(hi, int) and 3 <= lo <= hi <= 6):
                raise ValueError("parcel count must be integers within [3, 6]")
        cavity = self.config.get("receiver_cavity")
        if cavity is not None:
            tolerance = cavity.get("containment_tolerance_m", 0.0)
            if type(tolerance) not in (int, float) or not isfinite(tolerance) or tolerance < 0:
                raise ValueError(
                    "receiver cavity containment tolerance must be finite and nonnegative"
                )
        if self.config.belt_speed_m_s <= 0:
            raise ValueError("belt speed must be positive")
        if any(value < 0 for value in self.config.pickup_jitter_m):
            raise ValueError("pickup jitter must be nonnegative")
        if any(value < 0 for value in self.config.box_jitter_m):
            raise ValueError("box jitter must be nonnegative")
        if self.config.box_jitter_m[0] > 0.02 or self.config.box_jitter_m[1] > 0.02:
            raise ValueError("box jitter exceeds the supported table area")
        if any(value < 0 for value in self.config.robot_jitter_m):
            raise ValueError("robot jitter must be nonnegative")
        if not 0 < self.config.light_scale_range[0] <= self.config.light_scale_range[1]:
            raise ValueError("light scale range must be positive and ordered")
        if (
            not 0
            <= self.config.distractor_count_range[0]
            <= self.config.distractor_count_range[1]
            <= 2
        ):
            raise ValueError("distractor count range must fit [0, 2]")
        if not self.config.entities or self.config.get("numbered_parcels", False):
            return
        entities = {entity["entity_id"]: entity for entity in self.config.entities}
        cube = entities["target_cube"]
        conveyor = entities["conveyor"]
        center = conveyor["position"]
        half_size = conveyor["parameters"]["half_size"]
        cube_half = cube["parameters"]["half_size"]
        cube_half = (cube_half,) * 3 if isinstance(cube_half, (int, float)) else cube_half
        for axis in (0, 1):
            if (
                abs(cube["position"][axis] - center[axis])
                + self.config.pickup_jitter_m[axis]
                + cube_half[axis]
                > half_size[axis]
            ):
                raise ValueError("cube may leave configured conveyor support")

    task_id = "C-TR-01"
    instruction = "Pick the parcel from the conveyor and place it in the wire basket."

    def __init__(self, config):
        self.config = config
        self.entities = {
            entity.entity_id: entity
            for entity in configured_entities(self.task_id, config.entities)
        }
        self._inside_since: "float | None" = None
        self._target_on_belt = self._lifting_target = self._target_intercepted = False
        self.initial_cube_position: "tuple[float, float, float] | None" = None
        self.receiver_center = tuple(self.entities["receiver"].position[:2])
        self.sampled: "dict[str, Any]" = {}

    def update(self, state, dt):
        if self.config.get("timed_parcel_intercept", False):
            self._interception = interception(self, state)
        return ()

    def state_fields(self):
        if self.config.get("timed_parcel_intercept", False):
            return {
                "free_loop": getattr(self, "_interception", {}),
                "expert_search": self._search.audit(),
            }
        return {}

    def expert_observe(self, state, context):
        if self.config.get("numbered_parcels", False):
            if not self._search.bound and getattr(self, "_search_context", None) is not None:
                self._search.bind(self._search_context)
            self._search.observe(state)

    def expert_targets(self, selector, state, completed, context):
        if selector == "parcel_search":
            return self._search.candidates(state, completed)
        if selector == "parcel_inspection_faces":
            return self._search.faces(state, completed)
        return super().expert_targets(selector, state, completed, context)

    def expert_target(self, name, state, context, step):
        if name == "parcel_search_destination":
            return self._search.destination(state)
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        if name == "searched_parcel_returned":
            from rbench.task.shared.predicates import placed

            item = state["entities"][self._search.active]
            if "grasp_position" not in item:
                item = cylinder_item(item)
            return item.get("support_contact_n", {}).get("conveyor", 0) > 0.02 and placed(
                item, self._search.belt(state)
            )
        return super().expert_condition(name, state, context, condition)

    def expert_step(self, step, state):
        if not self.config.get("numbered_parcels", False):
            return step
        candidate = self._search.active
        if step.get("object_id") != candidate:
            return step
        if step.get("skill") == "move_object":
            step = dict(step, settle_recovery={"wait_s": 0.4, "max_retries": 2})
            if "grasp_position" not in state["entities"][candidate]:
                step = dict(step, gripper_closing_effort_n=8.0, time_scale=1.5)
        if step.get("skill") == "place":
            # Dispatch uses only a number observed during this episode.
            step = dict(step, target_id=self._search.delivery(state))
        if step.get("skill") in {"grasp", "place"}:
            item = state["entities"][candidate]
            settings = dict(step.get("settings", {}))
            if "grasp_position" not in item:
                settings.update(
                    gripper_closing_effort_n=8.0,
                    held_time_scale=1.5,
                    monitor_held_object=True,
                    held_translation_limit_m=0.025,
                    held_rotation_limit_rad=0.5,
                )
                settings["closed_grasp_width_m"] = max(0.0, 2 * item["half_size"][1] - 0.010)
                if step["skill"] == "grasp":
                    settings["grasp_tolerance_m"] = 0.012
                    # Hold the tube off-centre so the fingers do not cover its label.
                    # The same shape-based offset applies before knowing any number/face.
                    settings["world_grasp_offset_m"] = [-0.055 * row[0] for row in item["rotation"]]
                elif step["target_id"] == "receiver":
                    rotation = item["rotation"]
                    roll = atan2(rotation[2][1], rotation[2][2])
                    settings.update(
                        placement_orientation_wxyz=[cos(roll / 2), sin(roll / 2), 0.0, 0.0],
                        placement_root_height_m=0.095,
                        placement_clearance_m=0.0,
                        release_width_m=0.08,
                        release_duration_s=1.5,
                        placement_settle_s=0.8,
                        held_time_scale=1.5,
                        held_settle_error_rad=0.05,
                        retreat_with_release_orientation=True,
                    )
            if step["skill"] == "place" and step["target_id"] == "conveyor":
                step = dict(step, until={"name": "searched_parcel_returned"})
                orientation = [1.0, 0.0, 0.0, 0.0]
                if "grasp_position" not in item:
                    orientation = align_long_axis_for_level_hand(
                        item, state["robot"]["hand_quaternion"], (1, 0, 0)
                    )
                settings.update(
                    placement_orientation_wxyz=orientation,
                    placement_root_height_m=item["half_size"][2] + 0.012,
                    placement_clearance_m=0.002,
                    require_precise_placement=False,
                    withdraw_on_support=True,
                    world_release_retract_offset_m=[0.0, 0.0, 0.08],
                    release_retract_world_z=True,
                    held_settle_error_rad=0.05,
                    release_width_m=0.08,
                    release_duration_s=0.6,
                    retreat_with_release_orientation=True,
                )
            step = dict(step, settings=settings)
        if step.get("skill") == "grasp":
            ordered = sorted(
                self.parcels, key=lambda p: state["entities"][p.entity_id]["position"][1]
            )
            index = next(i for i, p in enumerate(ordered) if p.entity_id == candidate)
            neighbors = ordered[max(0, index - 1) : index] + ordered[index + 1 : index + 2]
            step = {
                **step,
                "contacts": [
                    [p.entity_id, list(state["robot"]["finger_links"])] for p in neighbors
                ],
            }
        return step

    def retry_grasp_candidate(self, state, error):
        candidate = self._search.active
        if (
            candidate is None
            or error
            not in {
                "timed interception trajectory cannot meet arrival deadline",
                "capture_window_passed",
            }
            or state["entities"][candidate].get("grasped", False)
            or getattr(self, "_expert_capture_retries", 0) >= 2
        ):
            return False
        self._expert_capture_retries = getattr(self, "_expert_capture_retries", 0) + 1
        self._capture_time = state["sim_time_s"] + 4.0
        return True

    def sample_episode(self, seed: "int") -> "None":
        self.begin_episode(seed)
        rng = self.rng
        count = rng.randint(*self.config.distractor_count_range)
        self.sampled = {
            "lighting_scale": uniform(rng, *self.config.light_scale_range),
            "robot_offset_xy": tuple(
                uniform(rng, -bound, bound) for bound in self.config.robot_jitter_m
            ),
            "distractors": [
                {
                    "type": choose(rng, ("box", "cylinder")),
                    "slot": index,
                    "offset_y": uniform(rng, -0.015, 0.015),
                }
                for index in range(count)
            ],
            "background_style": choose(rng, self.config.background_styles),
            "box_offset_xy": tuple(
                uniform(rng, -bound, bound) for bound in self.config.box_jitter_m
            ),
        }
        self.receiver_center = tuple(
            center + offset
            for center, offset in zip(
                self.entities["receiver"].position[:2], self.sampled["box_offset_xy"]
            )
        )
        if self.config.material_roughness_range is not None:
            self.sampled["material_roughness"] = uniform(rng, *self.config.material_roughness_range)

        if self.config.get("numbered_parcels", False):
            sample(self, seed)
            self._search = ParcelSearch(self)

    def build_scene(self, builder):
        if self.config.get("numbered_parcels", False):
            if not hasattr(self, "parcels"):
                self.sample_episode(self.configured_seed)
            return build(self, builder)

        for entity in self.entities.values():
            parameters = dict(entity.parameters)
            if entity.role == "conveyor":
                parameters["speed_m_s"] = self.config.belt_speed_m_s
            if entity.entity_id == "panda":
                dx, dy = self.sampled.get("robot_offset_xy", (0.0, 0.0))
                entity = replace(
                    entity,
                    position=(entity.position[0] + dx, entity.position[1] + dy, entity.position[2]),
                )
            elif entity.entity_id == "receiver":
                entity = replace(entity, position=(*self.receiver_center, entity.position[2]))
            builder.add(replace(entity, parameters=parameters))

        # Distractors belong to the task specification, so every scene backend sees them.
        slots = ((0.34, 0.25), (0.34, -0.45))
        for item in self.sampled.get("distractors", []):
            x, y = slots[item["slot"]]
            part = {
                "name": "body",
                "shape": "box" if item["type"] == "box" else "cylinder",
                "half_size": [0.018] * 3,
                "position": [0, 0, 0],
                "color": [0.18, 0.35, 0.75],
            }
            builder.add(
                EntitySpec(
                    f"distractor_{item['slot']}",
                    "static",
                    "template/compound",
                    (x, y + item["offset_y"], 0.818),
                    {"parts": [part]},
                )
            )

    def reset(self, context: "Any", rng: "Random") -> "None":
        self._interception = {}
        self._capture_time = None
        self._capture_history = deque()
        self._expert_capture_retries = 0
        self._inside_since = None
        self._target_on_belt = False
        self._lifting_target = False
        self._target_intercepted = False
        if self.config.get("numbered_parcels", False):
            self._search = ParcelSearch(self)
            self._search_context = context
            return
        dx, dy = self.config.pickup_jitter_m
        x, y, z = context.entity_specs["target_cube"].position
        self.initial_cube_position = (x + rng.uniform(-dx, dx), y + rng.uniform(-dy, dy), z)
        context.set_initial_pose("target_cube", self.initial_cube_position)

    def _observe_intercept(self, cube, state):
        """Latch a measured grasp that carries this episode's target off its belt."""
        belt = conveyor_bounds(self, state)
        center, half = belt["position"], belt["half_size"]
        extent = cube.get("extents", cube["half_size"])
        position = cube["position"]
        height = position[2] - extent[2] - (center[2] + half[2])
        overlap = all(abs(position[i] - center[i]) <= half[i] + extent[i] for i in (0, 1))
        force = cube.get("support_contact_n", {}).get("conveyor")
        on_belt = force is not None and force > 0.1 and overlap and abs(height) < 0.012
        # A parcel can lose support on the very step its fingers engage.
        self._lifting_target = grasped_with_contact(cube) and (
            on_belt or self._target_on_belt or self._lifting_target
        )
        if (
            self._lifting_target
            and force is not None
            and force <= 0.1
            and (height >= 0.012 or not overlap)
        ):
            self._target_intercepted = True
        self._target_on_belt = on_belt

    def check_subtasks(self, state):
        numbered = self.config.get("numbered_parcels", False)
        failure = ""
        all_returned = True
        if numbered:
            retention_failure, all_returned = retention(self, state)
            if retention_failure is not None:
                failure = retention_failure.reason
        cube = state["entities"][getattr(self, "target_parcel", "target_cube")]
        if getattr(self, "target_parcel", None) in getattr(self, "tube_parcels", ()):
            cube = cylinder_item(cube)
        x, y, z = cube["position"]
        vx, vy, vz = cube["velocity"]
        if numbered:
            self._observe_intercept(cube, state)
        # Numbered episodes use the runtime simulation-step deadline.
        # Spatial misses block success without truncating the recovery window.
        if not numbered and (z < 0.3 or (not cube.get("grasped", False) and y > 0.65)):
            failure = "object_lost"
        half = cube.get("extents", cube["half_size"])
        receiver = state["entities"]["receiver"]
        bx, by, _ = receiver["position"]
        box_half = receiver["half_size"]
        floor_z = receiver["floor_z"]
        inside = (
            abs(x - bx) + half[0] <= box_half[0] + 0.003
            and abs(y - by) + half[1] <= box_half[1] + 0.003
        )
        cavity = self.config.get("receiver_cavity")
        if cavity is not None:
            inside = cavity_contains(cube, receiver, cavity)
        supported = floor_z - 0.006 <= z - half[2] <= floor_z + 0.009
        stable = (vx * vx + vy * vy + vz * vz) ** 0.5 < 0.08
        released = not cube["grasped"]
        contact = cube.get("contact_force_n")
        if contact is not None:
            supported = supported and contact["net_contact_n"] > 0.15
            released = released and max_hand_contact_n(contact) < 0.1
            if cavity is not None:
                released = released and contact.get("robot_n", 0.0) < 0.1
        # Basket support for partial credit is separate from the native delivery predicate.
        basket_supported = cube.get("support_contact_n", {}).get("receiver", 0) > 0.005
        in_basket = inside and supported and (basket_supported or not numbered)
        intercepted = numbered and self._target_intercepted
        checks = {
            "target_intercepted": intercepted,
            "inside_supported": in_basket,
            "released_stable": in_basket and stable and released,
            "other_parcels_retained": intercepted and all_returned,
            "inside": inside,
            "basket_supported": basket_supported,
            "all_other_parcels_returned": all_returned,
            "target_on_belt": self._target_on_belt if numbered else False,
            "delivery_ready": inside and supported and stable and released and all_returned,
        }
        return checks, failure

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        now = state["sim_time_s"]
        if not checks["delivery_ready"]:
            self._inside_since = None
        elif self._inside_since is None:
            self._inside_since = now
        if (
            self._inside_since is not None
            and now - self._inside_since >= self.config.required_dwell_s
        ):
            self._delivery_dwell_s = now - self._inside_since
            return TaskStatus.SUCCESS, "delivered"
        return TaskStatus.RUNNING, ""

    def calculate_score(self, subtasks, status):
        success = status == TaskStatus.SUCCESS
        checks = {
            key: success if key == "finish" else subtasks[key] for key in self.subtask_weights
        }
        score, metrics = weighted_score(status, self.subtask_weights, checks)
        for key in ("inside", "basket_supported", "all_other_parcels_returned", "target_on_belt"):
            metrics[key] = float(subtasks[key])
        if success:
            metrics["dwell_s"] = self._delivery_dwell_s
        return score, metrics


# C-TR-01-only numbered parcel sampling and non-target retention rules.


ROOT = Path(__file__).resolve().parents[3]


def sample(task, seed):
    rng = task.rng
    count = rng.randint(*task.config.parcel_count_range)
    numbers = rng.sample(range(1, 7), count)
    shapes = ["tube", "tube"] + ["carton"] * (count - 2)
    # At least two hidden numbers prevents identifying the only unseen parcel
    # by elimination. Target identity is sampled independently of face visibility.
    hidden_count = max(2, count // 2)
    faces = ["back"] * hidden_count + ["front"] * (count - hidden_count)
    rng.shuffle(shapes)
    rng.shuffle(faces)
    task.parcels = []
    task.tube_parcels = set()
    spacing = min(0.5, 1.4 / (count - 1))
    target_index = rng.randrange(count)
    task.target_parcel = f"parcel_{target_index}"
    for index, (number, shape, face) in enumerate(zip(numbers, shapes, faces)):
        directory = (
            ROOT
            / "assets/models"
            / task.config.parcel_asset_family
            / f"variants/{shape}_{number}_{face}/v1"
        )
        recipe = yaml.safe_load((directory / "parameters.yaml").read_text())
        parameters = dict(recipe["parameters"])
        parameters["support_contacts"] = list(
            dict.fromkeys([*parameters.get("support_contacts", ()), "conveyor", "receiver"])
        )
        parameters["usd_path"] = str(directory / "asset.usda")
        parameters["number_label"] = load_label_metadata(parameters["usd_path"])
        # Neutral names never reveal target identity. IDs are independent of printed number.
        name = f"parcel_{index}"
        if shape == "tube":
            task.tube_parcels.add(name)
        z = 0.84 + parameters["half_size"][2] + 0.002
        task.parcels.append(
            EntitySpec(
                name,
                "movable",
                recipe["asset_id"],
                (0.1, (index - count + 1) * spacing, z),
                parameters,
                f"/World/Parcels/{name}",
            )
        )
        if name == task.target_parcel:
            task.target_number = number
    task.instruction = task.instructions[0]
    # Count/target request is public; number-to-entity mapping remains task-private.
    task.sampled.update(parcel_count=count, requested_number=task.target_number)


def build(task, builder):
    for entity in task.entities.values():
        if entity.entity_id == "target_cube":
            continue
        parameters = dict(entity.parameters)
        if entity.role == "conveyor":
            parameters["speed_m_s"] = task.config.belt_speed_m_s
        if entity.entity_id == "panda":
            dx, dy = task.sampled.get("robot_offset_xy", (0.0, 0.0))
            entity = replace(
                entity,
                position=(entity.position[0] + dx, entity.position[1] + dy, entity.position[2]),
            )
        if entity.entity_id == "receiver":
            entity = replace(entity, position=(*task.receiver_center, entity.position[2]))
        builder.add(replace(entity, parameters=parameters))
    for parcel in task.parcels:
        builder.add(parcel)


def conveyor_bounds(task, state):
    return state["entities"].get(
        "conveyor",
        {
            "position": task.entities["conveyor"].position,
            "half_size": task.entities["conveyor"].parameters["half_size"],
        },
    )


def retention(task, state):
    """Check completion eligibility; runtime owns the simulation-step deadline."""
    belt = conveyor_bounds(task, state)
    center, half = belt["position"], belt["half_size"]
    surface = center[2] + half[2]
    all_returned = True
    for spec in task.parcels:
        if spec.entity_id == task.target_parcel:
            continue
        item = state["entities"][spec.entity_id]
        if spec.entity_id in getattr(task, "tube_parcels", ()):
            item = cylinder_item(item)
        p = item["position"]
        extent = item.get("extents", item["half_size"])
        held = item.get("grasped", False)
        if held:
            all_returned = False
            continue
        on_belt = (
            all(abs(p[i] - center[i]) + extent[i] <= half[i] + 0.003 for i in (0, 1))
            and abs(p[2] - extent[2] - surface) < 0.012
            and item.get("support_contact_n", {}).get("conveyor", 0) > 0.1
        )
        contacts = item.get("contact_force_n") or {}
        on_belt = on_belt and max_hand_contact_n(contacts) < 0.1
        if not on_belt:
            all_returned = False
    return None, all_returned


def interception(task, state):
    """Private expert forecast; never a public image-agent observation.

    Current measured rigid velocities are used, including paper-tube roll.
    This local constant-twist approximation is not a claim of belt locking.
    """
    now = state["sim_time_s"]
    prediction = {
        "geometry": "linear_rigid",
        "centers_local": {p.entity_id: (0, 0, 0) for p in task.parcels},
    }
    if now < 0.3:
        return {"motion_prediction": prediction}
    candidate = task._search.active
    if candidate is None:
        return {"motion_prediction": prediction}
    cube = state["entities"][candidate]
    history = getattr(task, "_capture_history", ())
    if not isinstance(history, deque):
        history = deque(history)
    history.append((now, tuple(cube["position"])))
    while history and now - history[0][0] > 0.5:
        history.popleft()
    task._capture_history = history
    velocity = cube.get("velocity", (0, 0, 0))
    if "grasp_position" not in cube and history and now - history[0][0] >= 0.3:
        elapsed = now - history[0][0]
        velocity = tuple((cube["position"][i] - history[0][1][i]) / elapsed for i in range(3))
    if getattr(task, "_capture_time", None) is None:
        # Upstream items must physically travel into the arm workspace first.
        # This is an expert wait, never a pause of conveyor or parcel physics.
        # Rolling tubes can catch the parcel ahead while the old six-second
        # appointment is still pending. Intercept them earlier, before the
        # gap between neighbouring parcels closes around the gripper.
        rolling = "grasp_position" not in cube
        closing_gap = any(
            other.entity_id != candidate
            and state["entities"][other.entity_id]["position"][1] > cube["position"][1]
            and (
                state["entities"][other.entity_id]["position"][1]
                - cube["position"][1]
                + 6.0
                * (state["entities"][other.entity_id].get("velocity", (0, 0, 0))[1] - velocity[1])
            )
            < 0.15
            for other in task.parcels
        )
        lead = (3.5 if velocity[1] > 0.045 and closing_gap else 6.0) if rolling else 4.0
        if cube["position"][1] < (-0.80 if rolling else -0.35) or (
            rolling and cube["position"][1] + lead * velocity[1] < (-0.50 if lead == 3.5 else -0.45)
        ):
            return {"motion_prediction": prediction}
        task._capture_time = now + lead
    horizon = max(0.0, task._capture_time - now)
    offset = tuple(v * horizon for v in velocity)
    forecast = {
        "position": tuple(cube["position"][i] + offset[i] for i in range(3)),
        "arrival_time_s": task._capture_time,
        "hold_after_arrival": True,
        "capture_window_passed": now > task._capture_time + 0.5,
        "station_s_m": task._capture_time,
    }
    # Scalar grasp offsets are world-up offsets; keep them for the shared
    # grasp target fallback rather than inventing a body-fixed point.
    if "grasp_position" in cube:
        forecast["grasp_position"] = tuple(cube["grasp_position"][i] + offset[i] for i in range(3))
    return {"intercept": forecast, "motion_prediction": prediction}


def cavity_contains(item, receiver, geometry):
    """Whole-body bounds below the measured rim; no sampling-region shortcut.

    The caller supplies the frozen geometry of its particular receiver asset.
    Bounds are conservative rotated object AABBs, not centre-only containment.
    """
    half = item.get("extents", item["half_size"])
    center = item["position"]
    origin = receiver["position"]
    containment_tolerance = max(0.0, float(geometry.get("containment_tolerance_m", 0.0)))
    return (
        all(
            abs(center[i] - origin[i]) + half[i]
            <= geometry["half_size_m"][i] + containment_tolerance
            for i in (0, 1)
        )
        and center[2] + half[2] <= origin[2] + geometry["rim_bottom_m"]
        and center[2] - half[2] >= receiver["floor_z"] - 0.006
    )
