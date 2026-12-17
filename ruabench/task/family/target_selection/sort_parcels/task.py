from collections import Counter
from dataclasses import replace
from itertools import product
from math import isclose, isfinite
from random import Random

import numpy as np

from ruabench.core.language import instruction_template
from ruabench.core.layout import Region2D
from ruabench.env.scene.scene_types import configured_entities
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.parcel_geometry import cylinder_item
from ruabench.task.shared.predicates import placed
from ruabench.task.shared.scoring import CumulativeSubtaskScore
from ruabench.task.shared.scoring.score_window import ScoreWindow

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
        self._placement_terminal = None
        self._placement_sample_s = None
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
        if (
            not isinstance(maximum, (int, np.integer)) or isinstance(maximum, (bool, np.bool_))
        ) or not 1 <= maximum <= 3:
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

    def update(self, state, dt):
        self.record_extractions(state)
        return ()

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
        self._placement_terminal = None
        self._placement_sample_s = None
        self.grasped_ids.clear()
        self.extraction_since.clear()
        self.reset_scores()
        for entity_id, _ in self.goals:
            entity = context.entity_specs[entity_id]
            x, y, z = entity.position
            dx, dy = (0, 0) if self.carton_for else self.config.pickup_jitter_m
            offset_x, offset_y = Region2D(-dx, dx, -dy, dy).sample_xy(rng)
            context.set_initial_pose(
                entity_id,
                (x + offset_x, y + offset_y, z),
                tuple(entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
            )
        if self.carton_for:
            context.set_state_reader(self.read_extraction_state)

    def read_extraction_state(self, scene, entities, robot_state):
        for name, source in self.carton_for.items():
            entities[source]["rim_height_m"] = self.config.source_rim_height_m
            entities[name]["source_box_contact_n"] = self._source_contact_n(scene.get(name), source)

    @staticmethod
    def _source_contact_n(obj, source):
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
        return force

    @staticmethod
    def _gripped(item):
        contact = item.get("contact_force_n") or {}
        return min(contact.get("left_finger_n", 0), contact.get("right_finger_n", 0)) > 0.1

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
        if getattr(self, "_placement_terminal", None) is not None:
            return
        now = state["sim_time_s"]
        for name, _ in self.goals:
            if name in self.grasped_ids:
                continue
            source = self.carton_for.get(name)
            item = state["entities"][name]
            source_force = item.get("source_box_contact_n")
            ready = False
            if (
                source is not None
                and source_force is not None
                and 0 <= source_force <= 0.02
                and self._gripped(item)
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

    def step_substep_events(self, scene, dt, sim_time_s):
        if getattr(self, "_placement_terminal", None) is None:
            self._sort_window((self._observe_sort(scene, dt, sim_time_s),), dt)

    def begin_score_window(self, length):
        if getattr(self, "_placement_terminal", None) is not None:
            return None
        return ScoreWindow(self, length, self._observe_sort, self._sort_window)

    def _observe_sort(self, scene, dt, sim_time_s):
        names = tuple(dict.fromkeys(n for pair in self.goals for n in pair))
        state = scene.read_substep_state(names, dt, sim_time_s)
        entities = state["entities"]
        # Only a bilateral grip needs the source pose and individual wall forces.
        for name, source in self.carton_for.items():
            item = entities[name]
            if name in self.grasped_ids or not self._gripped(item):
                continue
            if source not in entities:
                box = scene.read_substep_state((source,), dt, sim_time_s)["entities"][source]
                box["rim_height_m"] = self.config.source_rim_height_m
                entities[source] = box
            if "source_box_contact_n" not in item:
                item["source_box_contact_n"] = self._source_contact_n(scene.get(name), source)
        return state

    def _sort_window(self, frames, dt):
        for state in frames:
            self.record_extractions(state)
            self._placement_sample_s = state["sim_time_s"]
            complete, failure = self._check_placements(state)
            if complete or failure:
                self._placement_terminal = complete, failure
                break

    def _check_placements(self, state):
        # Completed placements retain credit, but must still be in their baskets.
        all_present = True
        for item_id, _ in self.goals:
            item = state["entities"][item_id]
            if item["position"][2] + item["extents"][2] < 0.3:
                return False, "object_lost"
            if (
                item["position"][1] - item["extents"][1] > 0.65
                and item["position"][2] + item["extents"][2] < 0.78
            ):
                return False, "missed_pick"
            condition = self.conditions[item_id]
            if condition.update(state):
                self.completed.add(item_id)
            all_present = all_present and condition.current
        return len(self.completed) == len(self.goals) and all_present, ""

    def check_subtasks(self, state):
        self.record_extractions(state)
        terminal = getattr(self, "_placement_terminal", None)
        sampled = getattr(self, "_placement_sample_s", None)
        if terminal is not None:
            complete, failure = terminal
        elif sampled is not None and isclose(sampled, state["sim_time_s"], abs_tol=1e-9, rel_tol=0):
            # Replaying the window peak would erase dwell since the last touch.
            complete, failure = False, ""
        else:
            complete, failure = self._check_placements(state)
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
