from collections import Counter
from dataclasses import replace
from itertools import product
from math import atan2, cos, isclose, isfinite, pi, sin
from random import Random

from rbench.env.scene.scene_types import configured_entities
from rbench.motion.types import Pose
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.language import instruction_template
from rbench.task.shared.cumulative_score import CumulativeSubtaskScore
from rbench.task.shared.parcel_geometry import (
    align_long_axis_for_level_hand,
    cylinder_item,
    rim_clear_release_height,
)
from rbench.task.shared.predicates import placed

__all__ = ["SortTask"]


class SortTask(CumulativeSubtaskScore, BaseTask):
    config_fields = frozenset(
        (
            "belt_speed_m_s",
            "entities",
            "pickup_jitter_m",
            "required_dwell_s",
            "source_rim_height_m",
            "timeout_s",
            "timed_carton_intercept",
            "sort_goals",
            "carton_distribution",
        )
    )
    task_id = "C-TR-02"
    instruction = instruction_template("C-TR-02")

    def validate_config(self):
        super().validate_config()
        if (
            min(self.config.belt_speed_m_s, self.config.required_dwell_s, self.config.timeout_s)
            <= 0
        ):
            raise ValueError("speed and durations must be positive")
        rim = self.config.source_rim_height_m
        if not isfinite(rim) or rim <= 0:
            raise ValueError("source rim height must be positive and finite")
        if (
            any(v < 0 for v in self.config.pickup_jitter_m)
            or self.config.pickup_jitter_m[0] > 0.006
            or self.config.pickup_jitter_m[1] > 0.015
        ):
            raise ValueError("pickup jitter exceeds the supported source layout")

    goals = (("red", "box_a"), ("blue", "box_b"))

    def __init__(self, config=None):
        self.config = config
        self.sampled = {}
        self.goals = tuple(tuple(pair) for pair in self.config.get("sort_goals", self.goals))
        if (
            not self.goals
            or any(len(pair) != 2 for pair in self.goals)
            or len({pair[0] for pair in self.goals}) != len(self.goals)
        ):
            raise ValueError("sort_goals must have unique parcel IDs and one target each")
        ids = {e["entity_id"] for e in self.config.entities}
        if any(
            item not in ids or target not in ids or item == target for item, target in self.goals
        ):
            raise ValueError("sort_goals must reference distinct declared parcel and receiver IDs")
        self.tube_ids = {
            e["entity_id"]
            for e in self.config.entities
            if "/mailing_tube/" in str(e.get("parameters", {}).get("usd_path", e.get("asset", "")))
        }
        self.conditions = {
            item: StablePlacement(item, target, self.config.required_dwell_s, item in self.tube_ids)
            for item, target in self.goals
        }
        self.completed = set()
        self._expert_item = None
        self._capture_time = None
        self._interception = {}
        self.sample_episode(0)

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.sampled = {"seed": seed}
        self.grasped_ids = set()
        self.extraction_since = {}
        self.reset_scores()
        self.definitions = configured_entities(self.task_id, self.config.entities)
        self.carton_for = {}
        settings = self.config.get("carton_distribution")
        if not settings:
            return
        cartons = list(settings.carton_ids)
        specs = {e.entity_id: e for e in self.definitions}
        if (
            len(cartons) != len(set(cartons))
            or not cartons
            or any(name not in specs or specs[name].role != "movable_container" for name in cartons)
        ):
            raise ValueError("carton_distribution requires distinct declared carton containers")
        maximum = settings.max_per_carton
        if type(maximum) is not int or not 1 <= maximum <= 3:
            raise ValueError("max_per_carton must be an integer from one to three")
        count = len(self.goals)
        receiver_counts = Counter(target for _, target in self.goals)
        if len(receiver_counts) != 2 or set(receiver_counts.values()) != {2}:
            raise ValueError(
                "random carton sorting requires two parcels per category and two receivers"
            )
        distributions = [
            c for c in product(range(maximum + 1), repeat=len(cartons)) if sum(c) == count
        ]
        if not distributions:
            raise ValueError("parcel count exceeds available carton capacity")
        rng = self.rng
        counts = rng.choice(distributions)
        parcels = [name for name, _ in self.goals]
        rng.shuffle(parcels)
        poses, record = {}, {}
        jitter = tuple(settings.position_jitter_m)
        spacing = settings.slot_spacing_m
        if (
            len(jitter) != 2
            or any(not 0 <= x <= 0.004 for x in jitter)
            or not 0.08 <= spacing <= 0.1
        ):
            raise ValueError("carton slots require bounded jitter and 80–100 mm spacing")
        index = 0
        for carton, number in zip(cartons, counts):
            source = specs[carton]
            # Three transverse lanes avoid initial parcel overlap. Robot grasp
            # clearance still requires native validation after the contents settle.
            lanes = rng.sample([-spacing, 0.0, spacing], number)
            record[carton] = []
            for lane in lanes:
                name = parcels[index]
                index += 1
                item = specs[name]
                x = rng.uniform(-jitter[0], jitter[0])
                y = lane + rng.uniform(-jitter[1], jitter[1])
                half = item.parameters["half_size"]
                cavity = source.parameters["half_size"]
                if any(abs(v) + half[k] + 0.005 >= cavity[k] for k, v in enumerate((x, y))):
                    raise ValueError("parcel does not fit the configured carton slot")
                poses[name] = (
                    source.position[0] + x,
                    source.position[1] + y,
                    source.position[2] + source.parameters["support_height_m"] + half[2] + 0.001,
                )
                self.carton_for[name] = carton
                record[carton].append(name)
        self.definitions = tuple(
            replace(e, position=poses.get(e.entity_id, e.position)) for e in self.definitions
        )
        # This is privileged replay metadata, not a policy observation or instruction.
        self.sampled["carton_contents"] = record
        self.sampled["parcel_positions"] = poses

    def expert_targets(self, selector, state, completed, context):
        if selector != "carton_parcels":
            return super().expert_targets(selector, state, completed, context)
        targets = []
        slots = {}
        # Frontmost unprocessed parcel first; selection is refreshed between objects.
        for item, target in self.goals:
            slot = slots.get(target, 0)
            slots[target] = slot + 1
            targets.append(
                dict(
                    key=item,
                    object_id=item,
                    target_id=target,
                    support_id=self.carton_for[item],
                    place_x=(-0.035 if slot == 0 else 0.035),
                )
            )
        # Work on the frontmost occupied carton, clearing its central parcel
        # before reaching beside an end wall. This opens the finger corridor.
        targets.sort(
            key=lambda entry: (
                -state["entities"][entry["support_id"]]["position"][1],
                abs(
                    state["entities"][entry["object_id"]]["position"][1]
                    - state["entities"][entry["support_id"]]["position"][1]
                ),
            )
        )
        return targets, True

    def _normal_pickup_horizon(self, item, state):
        robot = state["robot"]
        hand = robot.get("finger_mid_position")
        if hand is None:
            hand = robot["hand_position"]
        position = state["entities"][item]["position"]
        distance = sum((hand[i] - position[i]) ** 2 for i in range(3)) ** 0.5
        return min(5.5, max(3.5, 2.0 + distance / 0.25))

    def _outflow_pickup(self, item, state):
        """Reach a final upstream tube before its source leaves the arm workspace."""
        if item not in getattr(self, "tube_ids", ()):
            return False
        obj = state["entities"][item]
        carton = self.carton_for[item]
        if not (
            obj["position"][1] - state["entities"][carton]["position"][1] < -0.060
            and obj["rotation"][0][0] > 0.98
            and abs(obj["rotation"][1][0]) < 0.15
            and not any(
                other != item and other not in self.completed and self.carton_for[other] == carton
                for other, _ in self.goals
            )
        ):
            return False
        velocity = (
            self._supported_motion(state)
            .get(item, {})
            .get("velocity_world_m_s", obj.get("velocity", (0, 0, 0)))
        )
        # Choose the near pickup before a normal appointment sends its target
        # past the arm workspace, even while the parcel is still upstream.
        return obj["position"][1] + velocity[1] * self._normal_pickup_horizon(item, state) > 0.25

    def _flat_outflow_pickup(self, item, state):
        """Use the validated near reach for an isolated end flat parcel."""
        if item in self.tube_ids:
            return False
        obj = state["entities"][item]
        carton = self.carton_for[item]
        if not (
            abs(obj["position"][1] - state["entities"][carton]["position"][1]) > 0.060
            and obj["rotation"][0][0] > 0.98
            and abs(obj["rotation"][1][0]) < 0.15
            and not any(
                other != item
                and other not in self.completed
                and self.carton_for[other] == carton
                and abs(state["entities"][other]["position"][1] - obj["position"][1]) < 0.12
                for other, _ in self.goals
            )
        ):
            return False
        velocity = (
            self._supported_motion(state)
            .get(item, {})
            .get("velocity_world_m_s", obj.get("velocity", (0, 0, 0)))
        )
        # Bound the normal 3.5--5.5 s appointment before requiring a hand pose.
        # Early source layouts cannot need this reach.
        maximum_lead = velocity[1] * (5.5 if velocity[1] >= 0 else 3.5)
        if obj["position"][1] + maximum_lead <= 0.25:
            return False
        return obj["position"][1] + velocity[1] * self._normal_pickup_horizon(item, state) > 0.25

    def expert_step(self, step, state):
        self._outflow_pickup_item = None
        item = step.get("object_id")
        # Fixed layouts retain their declared poses; carton geometry is only
        # available for parcels sampled through carton_distribution.
        if item in self.conditions and item in self.carton_for:
            if step.get("skill") == "grasp":
                step = self._grasp_step(step, state)
            elif step.get("skill") == "place":
                step = self._place_step(step, state)
        if self.config.get("timed_carton_intercept", False):
            self._expert_item = step.get("object_id") if step.get("skill") == "grasp" else None
            self._capture_time = None
            self._expert_grasp_retries = 0
            self._retry_settle_deadline_s = None
        return step

    def _grasp_step(self, step, state):
        """Choose a rim-clearing entry and retain the measured central pinch."""
        item = step["object_id"]
        obj = state["entities"][item]
        is_tube = item in self.tube_ids
        carton = self.carton_for[item]
        source_offset_y = obj["position"][1] - state["entities"][carton]["position"][1]
        neighbours = [
            other
            for other, _ in self.goals
            if other != item
            and other not in self.completed
            and self.carton_for[other] == carton
            and abs(state["entities"][other]["position"][1] - obj["position"][1]) < 0.12
        ]
        # Isolated flat parcels have room for a nearly upright, wide entry.
        wide_flat_entry = not is_tube and not neighbours and abs(source_offset_y) > 0.060
        upstream_flat_entry = wide_flat_entry and source_offset_y < -0.060
        outflow = self._outflow_pickup(item, state)
        flat_outflow = wide_flat_entry and self._flat_outflow_pickup(item, state)
        self._outflow_pickup_item = item if outflow or flat_outflow else None
        # Clear the carton end wall without pushing the wrist past its reach.
        end_tilt = pi / 36 if wide_flat_entry else pi / 9
        end_tilt *= 1 if source_offset_y > 0.060 else -1 if source_offset_y < -0.060 else 0
        if upstream_flat_entry:
            end_tilt = -pi / 12
        wrist_lean = 0.0
        if flat_outflow:
            wrist_lean = pi / 9 if upstream_flat_entry else pi / 12
        elif outflow:
            end_tilt, wrist_lean = -pi / 9, pi / 9
            if obj["position"][1] > 0.25:
                end_tilt, wrist_lean = -pi / 12, 5 * pi / 36
        # Lean toward the robot along the tube axis while preserving the
        # centre pinch. A small end tilt leaves room beside the carton rim.
        tool_orientation = [
            -cos(wrist_lean / 2) * sin(end_tilt / 2),
            cos(wrist_lean / 2) * cos(end_tilt / 2),
            sin(wrist_lean / 2) * sin(end_tilt / 2),
            sin(wrist_lean / 2) * cos(end_tilt / 2),
        ]
        # Move the tube's end anchor toward its centre. Flat parcels
        # already anchor at their COM, avoiding a cantilever during lift.
        grasp_offset = (
            [0.055 * obj["rotation"][j][0] for j in range(3)] if is_tube else [0.0, 0.0, 0.0]
        )
        # Keep the finger contact centre on the tilted tool axis above
        # the parcel. A world-vertical offset with a tilted palm moves
        # one finger over the parcel instead of beside it.
        parcel_yaw = atan2(obj["rotation"][1][0], obj["rotation"][0][0])
        base_height = obj.get("grasp_offset_m", 0.035)
        if is_tube:
            extra_height = 0.006 if end_tilt else 0.0
        elif upstream_flat_entry:
            extra_height = 0.0105 if flat_outflow else 0.011
        else:
            extra_height = 0.012
        grasp_height = base_height + extra_height
        tilt_offset = (
            grasp_height * sin(parcel_yaw) * sin(end_tilt),
            -grasp_height * cos(parcel_yaw) * sin(end_tilt),
            grasp_height * cos(end_tilt) - base_height,
        )
        if outflow or flat_outflow:
            tool_offset = Pose((0, 0, 0), tuple(tool_orientation)).apply((0, 0, -grasp_height))
            tilt_offset = (
                cos(parcel_yaw) * tool_offset[0] - sin(parcel_yaw) * tool_offset[1],
                sin(parcel_yaw) * tool_offset[0] + cos(parcel_yaw) * tool_offset[1],
                tool_offset[2] - base_height,
            )
        grasp_offset = [grasp_offset[i] + tilt_offset[i] for i in range(3)]
        half_width = obj["half_size"][1]
        if wide_flat_entry:
            pre_grasp_width = 0.080
        elif is_tube:
            pre_grasp_width = 2 * half_width + 0.010
        else:
            pre_grasp_width = min(0.078, (2 * half_width + 0.006) / cos(end_tilt))
        overrides = dict(step.get("settings_by_object", {}))
        if item in {"red", "red2"}:
            overrides[item] = {
                **overrides.get(item, {}),
                "gripper_yaw_rad": pi if source_offset_y < 0 else 0.0,
            }
        elif item in {"blue", "blue2"}:
            overrides[item] = {
                **overrides.get(item, {}),
                "gripper_yaw_rad": pi if source_offset_y > 0.060 else 0.0,
            }
        overrides[item] = {
            **overrides.get(item, {}),
            "world_grasp_offset_m": grasp_offset,
            "follow_object_yaw": True,
            "grasp_orientation_wxyz": tool_orientation,
            "grasp_clearance_m": 0.0,
            "route_approach_pose_completion": outflow,
            # Keep the near-outflow descent from swinging the wrist
            # through a longer redundant IK branch beside the rim.
            "descent_orientation_path_tolerance_rad": 0.15 if outflow else None,
            # Do not spread the outer fingertip into the adjacent parcel.
            "pre_grasp_width_m": pre_grasp_width,
            "closed_grasp_width_m": 2 * half_width - (0.010 if is_tube else 0.005),
            # Level/wide upright flat entries and tubes retain
            # ample pad overlap at 8 mm, allowing for belt
            # movement during settling. Crowded tilted end
            # flats keep the deeper 4-mm capture.
            "grasp_tolerance_m": (
                0.008 if is_tube or wide_flat_entry or abs(source_offset_y) <= 0.060 else 0.004
            ),
            "close_timeout_s": 1.5,
            "held_time_scale": 1.25,
            # Clear an upstream palm toward the carton centre
            # while lifting; retain belt feed-forward for all.
            "lift_offset_xy_m": [
                0.0,
                (-source_offset_y if upstream_flat_entry else 0.0)
                + 0.8 * self.config.belt_speed_m_s,
            ],
            "gripper_closing_effort_n": 8.0 if is_tube else 4.0,
            "minimum_grasp_force_n": 0.8,
            # Source carton keeps moving while the grasp closes. Clear
            # its rim promptly, then check retention at safe height.
            "close_duration_s": 0.25,
            "close_ramp_s": 0.12,
            "grasp_stable_dwell_s": 0.15,
            "grasp_stability_requires_upright": False,
            "monitor_held_object": True,
            "hold_grasp_orientation": True,
            "held_translation_limit_m": 0.025,
            "held_rotation_limit_rad": 0.5,
            "intercept_settle_s": 0.0,
            "lift_linear_axis": None,
        }
        step = {
            **step,
            "settings_by_object": overrides,
            "contacts": [
                [other, list(state["robot"]["finger_links"])] for other in [item, *neighbours]
            ],
        }
        return step

    def _place_step(self, step, state):
        """Pack across the receiver while keeping the measured palm above its rim."""
        item = step["object_id"]
        obj = state["entities"][item]
        target_id = dict(self.goals)[item]
        target = state["entities"][target_id]
        spec = next(e for e in self.definitions if e.entity_id == target_id)
        # Keep the long parcel axis across X and pack along Y. The palm's
        # wide direction then follows the basket's long opening.
        orientation = align_long_axis_for_level_hand(
            obj, state["robot"]["hand_quaternion"], (1.0, 0.0, 0.0)
        )
        pose = Pose((0, 0, 0), tuple(orientation))
        if item not in self.tube_ids and abs(pose.apply((0, 0, 1))[2]) < 0.65:
            # An edge-standing flat parcel is unstable; retain a flat face.
            orientation = (1, 0, 0, 0) if pose.apply((1, 0, 0))[0] >= 0 else (0, 0, 0, 1)
        rim = target["position"][2] + spec.parameters["wall_height_m"] - target["floor_z"]
        height = rim_clear_release_height(
            obj,
            state["robot"]["hand_position"],
            state["robot"]["hand_quaternion"],
            orientation,
            rim,
        )
        overrides = dict(step.get("settings_by_object", {}))
        settings = dict(overrides.get(item, {}))
        if item in {"red", "red2"}:
            settings.update(
                require_precise_placement=True,
                placement_tolerance_m=0.004,
                transfer_alignment_tolerance_m=0.004,
                held_time_scale=1.5,
            )
        elif item in {"blue", "blue2"}:
            settings.update(
                held_settle_error_rad=0.01,
                require_precise_placement=True,
                placement_tolerance_m=0.003,
                placement_orientation_tolerance_rad=0.06,
                transfer_alignment_tolerance_m=0.003,
                held_time_scale=1.5,
                release_duration_s=1.5,
                release_width_m=0.08,
            )
        overrides[item] = {
            **settings,
            "placement_orientation_wxyz": orientation,
            "placement_root_height_m": height,
            "placement_clearance_m": 0.0,
            "descent_linear_axis": "z",
            "descent_orientation_path_tolerance_rad": 0.15,
            "held_offset_follows_rotation": True,
            "hold_release_pose": True,
            "retreat_with_release_orientation": True,
        }
        overrides[item].update(
            gripper_closing_effort_n=8.0 if item in self.tube_ids else 4.0,
            closed_grasp_width_m=2 * obj["half_size"][1]
            - (0.010 if item in self.tube_ids else 0.005),
            # Place starts a new skill; continue monitoring the measured grasp through transport.
            monitor_held_object=True,
            held_translation_limit_m=0.025,
            held_rotation_limit_rad=0.5,
        )
        # Once the parcel settles in its receiver, keep the original stable-placement condition
        # instead of waiting indefinitely at an exact packing coordinate.
        step = {
            **step,
            "settings_by_object": overrides,
            "until": {"name": "parcel_sorted", "item_id": item},
        }
        step.pop("placement_goal", None)
        step["target_query"] = "sorted_drop_position"
        return step

    def expert_target(self, name, state, context, step):
        if name != "sorted_drop_position":
            return super().expert_target(name, state, context, step)
        item = step["object_id"]
        target_id = dict(self.goals)[item]
        items = [other for other, target in self.goals if target == target_id]
        offset = -0.045 if items.index(item) == 0 else 0.045
        target = state["entities"][target_id]
        y = target["position"][1] + offset
        if item in self.tube_ids:
            occupied = [
                cylinder_item(state["entities"][other])
                for other in items
                if other != item and other in self.completed
            ]
            radius = state["entities"][item]["half_size"][1]
            clearance = 0.012
            lower = target["position"][1] - target["half_size"][1] + radius + clearance
            upper = target["position"][1] + target["half_size"][1] - radius - clearance
            intervals = [(lower, upper)]
            for other in occupied:
                # A released tube can roll away from its nominal slot. Use
                # its measured footprint before dropping the next tube.
                gap = other["extents"][1] + radius + clearance
                left, right = other["position"][1] - gap, other["position"][1] + gap
                intervals = [(a, min(b, left)) for a, b in intervals if a < min(b, left)] + [
                    (max(a, right), b) for a, b in intervals if max(a, right) < b
                ]
            if occupied and intervals:
                plans = context.setdefault("sort_tube_drop_y", {})
                y = plans.get(item, y)
                if not any(a <= y <= b for a, b in intervals):
                    # Leave room on both sides of the largest empty interval,
                    # rather than releasing onto the already settled parcel.
                    a, b = max(intervals, key=lambda bounds: bounds[1] - bounds[0])
                    y = (a + b) / 2
                # Keep the selected side while its measured clearance remains
                # valid; tiny settling motions must not flip the transfer aim.
                plans[item] = y
        return {
            **target,
            "position": [target["position"][0], y, target["position"][2]],
            "placement_offset_m": [0.0, 0.0],
        }

    def expert_condition(self, name, state, context, condition):
        if name == "parcel_sorted":
            item = condition["item_id"]
            target = dict(self.goals)[item]
            obj = state["entities"][item]
            return item in self.completed and placed(
                cylinder_item(obj) if item in self.tube_ids else obj, state["entities"][target]
            )
        return super().expert_condition(name, state, context, condition)

    def retry_grasp_candidate(self, state, error):
        """Reschedule a missed moving parcel through the existing expert hook."""
        item = getattr(self, "_expert_item", None)
        if (
            item is None
            or state["entities"][item].get("grasped", False)
            or error
            not in {
                "capture_window_passed",
                "goal timeout",
                "empty grasp",
                "held object lost two-finger contact",
                "held object slipped within gripper",
                "held object rotated within gripper",
            }
            or getattr(self, "_expert_grasp_retries", 0) >= 2
            or (
                self._capture_time is None
                and getattr(self, "_retry_settle_deadline_s", None) is not None
                and state["sim_time_s"] >= self._retry_settle_deadline_s
            )
        ):
            return False
        self._expert_grasp_retries = getattr(self, "_expert_grasp_retries", 0) + 1
        self._capture_time = None
        self._retry_settled_since = None
        # Do not spend longer waiting for stable motion than the longest
        # existing appointment. Expiry uses the normal capture-window failure.
        self._retry_settle_deadline_s = state["sim_time_s"] + 5.5
        return True

    def _supported_motion(self, state):
        """Forecast seated bodies with their measured conveyor support.

        Contact solver velocities immediately before constraint resolution are
        not free-space trajectories: extrapolating their downward residual for
        several seconds predicts a parcel penetrating its supporting floor.
        This changes only the expert/planner forecast, never physical state.
        """
        entities = state["entities"]
        motion = {}
        for name in set(self.carton_for.values()):
            box = entities.get(name, {})
            velocity = box.get("velocity", (0, 0, 0))
            contacts = box.get("support_contact_n", {})
            if (
                not box.get("grasped", False)
                and contacts.get("conveyor", 0) > 0.01
                and abs(velocity[0]) < 0.005
                and abs(velocity[2]) < 0.03
                and abs(velocity[1] - self.config.belt_speed_m_s) < 0.005
            ):
                motion[name] = {
                    "velocity_world_m_s": [0.0, velocity[1], 0.0],
                    "angular_velocity_world_rad_s": [0.0, 0.0, 0.0],
                }
        for name, support in self.carton_for.items():
            item, box = entities.get(name, {}), entities.get(support, {})
            if support not in motion or item.get("grasped", False):
                continue
            if (
                not all(k in item for k in ("position", "extents", "velocity"))
                or "floor_z" not in box
            ):
                continue
            # Require the actual bottom at the floor, within the inner sides,
            # and negligible motion relative to the support. Never constrain a
            # held, falling, rolling or displaced parcel to a nominal source.
            # Axial roll changes the tube's rotated cuboid bounds, although
            # its real circular support footprint does not change.
            bounds = cylinder_item(item) if name in getattr(self, "tube_ids", ()) else item
            bottom = item["position"][2] - bounds["extents"][2]
            seated = abs(bottom - box["floor_z"]) < 0.003
            inside = all(
                abs(item["position"][i] - box["position"][i]) + bounds["extents"][i]
                < box["half_size"][i] - 0.003
                for i in range(2)
            )
            relative = [item["velocity"][i] - box.get("velocity", (0, 0, 0))[i] for i in range(3)]
            if (
                seated
                and inside
                and max(abs(v) for v in relative[:2]) < 0.006
                and abs(relative[2]) < 0.03
                and max(abs(v) for v in item.get("angular_velocity", (0, 0, 0))) < 0.15
            ):
                motion[name] = dict(motion[support])
        return motion

    def update(self, state, dt):
        self.record_extractions(state)
        if not self.config.get("timed_carton_intercept", False):
            return ()
        names = tuple(item for item, _ in self.goals) + tuple(
            e["entity_id"] for e in self.config.entities if e["entity_id"].startswith("outer")
        )
        supported_motion = self._supported_motion(state)
        self._interception = {
            "motion_prediction": {
                "geometry": "linear_rigid",
                "motion_overrides": supported_motion,
                "centers_local": {name: (0, 0, 0) for name in names},
            }
        }
        item = state["entities"].get(self._expert_item)
        if item is None or state["sim_time_s"] < 0.3:
            return ()
        now = state["sim_time_s"]
        if self._capture_time is None:
            deadline = getattr(self, "_retry_settle_deadline_s", None)
            if deadline is not None and now >= deadline:
                self._interception["intercept"] = {
                    "capture_window_passed": True,
                    "station_s_m": deadline,
                }
                return ()
            if item["position"][1] < -0.3:
                return ()
            if getattr(self, "_expert_grasp_retries", 0) and self._expert_item in self.carton_for:
                # A released parcel may still be rolling or sliding. Its
                # instantaneous velocity is not a several-second forecast:
                # chasing it spends the fixed appointment on two pregrasps.
                # Wait for measured motion to settle before booking a retry.
                support = state["entities"][self.carton_for[self._expert_item]]
                velocity = item.get("velocity", (0, 0, 0))
                support_velocity = support.get("velocity", (0, 0, 0))
                settled = (
                    max(abs(velocity[i] - support_velocity[i]) for i in range(2)) < 0.006
                    and abs(velocity[2]) < 0.03
                    and max(abs(v) for v in item.get("angular_velocity", (0, 0, 0))) < 0.15
                )
                if not settled:
                    self._retry_settled_since = None
                    return ()
                if getattr(self, "_retry_settled_since", None) is None:
                    self._retry_settled_since = now
                if now - self._retry_settled_since < 0.15:
                    return ()
            # Bound the near-outflow forecast before its target leaves reach.
            # The timed planner still rejects infeasible travel/settling deadlines.
            duration = (
                3.0
                if self._expert_item == getattr(self, "_outflow_pickup_item", None)
                else self._normal_pickup_horizon(self._expert_item, state)
            )
            self._capture_time = now + duration
        horizon = max(0.0, self._capture_time - now)
        velocity = supported_motion.get(self._expert_item, {}).get(
            "velocity_world_m_s", item.get("velocity", (0, 0, 0))
        )
        offset = tuple(v * horizon for v in velocity)
        forecast = {
            "position": tuple(item["position"][i] + offset[i] for i in range(3)),
            "arrival_time_s": self._capture_time,
            "hold_after_arrival": True,
            "capture_window_passed": now > self._capture_time + 0.5,
            # Passive finger contact during descent does not complete capture.
            # Stop at the bounded deadline instead of waiting while wedged.
            "expire_capture_with_contact": True,
            "station_s_m": self._capture_time,
        }
        if "grasp_position" in item:
            forecast["grasp_position"] = tuple(
                item["grasp_position"][i] + offset[i] for i in range(3)
            )
        if self._expert_item == getattr(self, "_outflow_pickup_item", None):
            # Preserve the pregrasp appointment after arm settling passes it.
            # Clamping this signed lead to zero moves the waypoint with the
            # parcel again. The capture budget includes measured arm settling.
            lead = self._capture_time - now - 1.3
            forecast["approach"] = {
                key: tuple(item[key][i] + velocity[i] * lead for i in range(3))
                for key in ("position", "grasp_position")
                if key in item
            }
        self._interception["intercept"] = forecast
        return ()

    def state_fields(self):
        return (
            {"free_loop": self._interception}
            if self.config.get("timed_carton_intercept", False)
            else {}
        )

    def build_scene(self, builder):
        for entity in self.definitions:
            parameters = dict(entity.parameters)
            if entity.role == "conveyor":
                parameters["speed_m_s"] = self.config.belt_speed_m_s
            if entity.entity_id in self.carton_for:
                source = self.carton_for[entity.entity_id]
                parameters["support_contacts"] = list(
                    dict.fromkeys((*parameters.get("support_contacts", ()), source))
                )
                parameters["max_contact_data_count_per_prim"] = max(
                    parameters.get("max_contact_data_count_per_prim", 0), 128
                )
            builder.add(replace(entity, parameters=parameters))

    def reset(self, context, rng: Random):
        for condition in self.conditions.values():
            condition.reset()
        self.completed.clear()
        self.grasped_ids.clear()
        self.extraction_since.clear()
        self.reset_scores()
        self._expert_item = None
        self._capture_time = None
        self._interception = {}
        for entity_id, _ in self.goals:
            entity = context.entity_specs[entity_id]
            x, y, z = entity.position
            dx, dy = (0, 0) if self.carton_for else self.config.pickup_jitter_m
            context.set_initial_pose(
                entity_id,
                (x + rng.uniform(-dx, dx), y + rng.uniform(-dy, dy), z),
                tuple(entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
            )
        if self.carton_for:
            context.set_state_reader(self.read_extraction_state)

    def read_extraction_state(self, scene, entities, robot_state):
        for name, source in self.carton_for.items():
            entities[source]["rim_height_m"] = self.config.source_rim_height_m
            obj = scene.get(name)
            sensor = obj.contact
            data = sensor.contact_physx_view.get_contact_data(dt=sensor._sim_physics_dt)
            magnitudes, _, _, _, counts, starts = data
            row = obj.contact_index * sensor.num_bodies
            force = 0.0
            for index in obj.support_filter_indices[source]:
                start = int(starts[row, index])
                end = start + int(counts[row, index])
                if start < end:
                    force += float(abs(magnitudes[start:end]).sum())
            # Sum per-contact magnitudes so opposing wall forces cannot cancel.
            entities[name]["source_box_contact_n"] = force

    @property
    def subtask_weights(self):
        return {
            "grasp_parcel_first": 5,
            "grasp_parcel_second": 4,
            "grasp_tube_first": 5,
            "grasp_tube_second": 4,
            **{f"place_{name}": 18 for name, _ in self.goals},
            "native": 10,
        }

    def record_extractions(self, state):
        now = state["sim_time_s"]
        for name, _ in self.goals:
            if name in self.grasped_ids:
                continue
            source = self.carton_for.get(name)
            item = state["entities"][name]
            contact = item.get("contact_force_n") or {}
            source_force = item.get("source_box_contact_n")
            ready = False
            if (
                source is not None
                and source_force is not None
                and 0 <= source_force <= 0.02
                and min(contact.get("left_finger_n", 0), contact.get("right_finger_n", 0)) > 0.1
            ):
                box = state["entities"][source]
                rim = box.get("rim_height_m")
                if rim is not None:
                    rotation = box["rotation"]
                    relative = tuple(
                        sum(rotation[k][i] * item["rotation"][k][j] for k in range(3))
                        for i in range(3)
                        for j in range(3)
                    )
                    relative = tuple(relative[i : i + 3] for i in (0, 3, 6))
                    local = {**item, "rotation": relative}
                    extent = (
                        cylinder_item(local)["extents"][2]
                        if name in self.tube_ids
                        else sum(abs(relative[2][k]) * item["half_size"][k] for k in range(3))
                    )
                    center_z = sum(
                        rotation[k][2] * (item["position"][k] - box["position"][k])
                        for k in range(3)
                    )
                    bottom = center_z - extent
                    ready = bottom > rim and not isclose(bottom, rim, rel_tol=1e-12, abs_tol=1e-12)
            if ready:
                since = self.extraction_since.setdefault(name, now)
                if now - since >= 0.1 - 1e-9:
                    self.grasped_ids.add(name)
            else:
                self.extraction_since.pop(name, None)

    def check_subtasks(self, state):
        self.record_extractions(state)
        conditions = {}
        failure = ""
        for item_id, _ in self.goals:
            item = state["entities"][item_id]
            if item["position"][2] + item["extents"][2] < 0.3:
                failure = "object_lost"
                break
            if (
                item["position"][1] - item["extents"][1] > 0.65
                and item["position"][2] + item["extents"][2] < 0.78
            ):
                failure = "missed_pick"
                break
            condition = self.conditions[item_id]
            if condition.update(state):
                self.completed.add(item_id)
            conditions[item_id] = condition.current
        complete = (
            not failure and len(self.completed) == len(self.goals) and all(conditions.values())
        )
        tubes = len(self.grasped_ids & self.tube_ids)
        parcels = len(self.grasped_ids - self.tube_ids)
        checks = {
            "grasp_parcel_first": parcels >= 1,
            "grasp_parcel_second": parcels >= 2,
            "grasp_tube_first": tubes >= 1,
            "grasp_tube_second": tubes >= 2,
            **{f"place_{name}": name in self.completed for name, _ in self.goals},
            "native": complete,
        }
        self._score_metrics = {
            "progress": len(self.completed) / len(self.goals),
            "grasped_count": len(self.grasped_ids),
            "extracted_count": len(self.grasped_ids),
            "sorted_count": len(self.completed),
        }
        return checks, failure

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["native"]:
            return TaskStatus.SUCCESS, "all_sorted"
        return TaskStatus.RUNNING, ""

    def video_labels(self, state):
        return (
            f"{self.task_id}  t={state['sim_time_s']:.2f}s",
            f"Sorted {len(self.completed)}/{len(self.goals)} | "
            + "; ".join(f"{item} -> {target}" for item, target in self.goals),
        )


class StablePlacement:
    def __init__(self, item_id, target_id, duration_s, cylindrical=False):
        from math import isfinite

        if not isfinite(duration_s) or duration_s <= 0:
            raise ValueError("placement duration must be positive and finite")
        self.item_id, self.target_id, self.duration_s = item_id, target_id, duration_s
        self.cylindrical = cylindrical
        self.reset()

    def reset(self):
        self.since = None
        self.current = False

    def update(self, state):
        item = state["entities"][self.item_id]
        self.current = placed(
            cylinder_item(item) if self.cylindrical else item, state["entities"][self.target_id]
        )
        if not self.current:
            self.since = None
            return False
        now = state["sim_time_s"]
        if self.since is None:
            self.since = now
        return now - self.since >= self.duration_s
