from collections import deque
from dataclasses import replace
from itertools import product
from math import cos, dist, isfinite, sin, sqrt

from rbench.env.scene.scene_types import configured_entities
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.subtask_score import WeightedSubtaskScore

__all__ = ["BookExtractTask"]

# Replace a book's support before extraction and flat placement on the table.


class BookExtractTask(WeightedSubtaskScore, BaseTask):
    task_id = "BOOK-EXTRACT-01"
    instruction = (
        "Prevent the leaning books from falling, extract the yellow book, "
        "lay it flat on the table, and leave all other books upright and stable."
    )
    config_fields = frozenset(
        {
            "entities",
            "book_ids",
            "book_count_range",
            "target_id",
            "target_protrusion_m",
            "layout_jitter_m",
            "bookend_jitter_m",
            "distractor_ids",
            "distractor_count_range",
            "distractor_region_xy_m",
            "distractor_clearance_m",
            "operation_clearance_m",
            "max_tilt_rad",
            "upright_tilt_rad",
            "slide_physics_material",
            "target_physics_material",
            "slide_rigid_properties",
            "initial_tilt_rad",
            "required_dwell_s",
            "timeout_s",
        }
    )

    def __init__(self, config):
        self.config = config
        self.sample_episode(self.configured_seed)

    def validate_config(self):
        super().validate_config()
        angles = (
            self.config.upright_tilt_rad,
            self.config.initial_tilt_rad,
            self.config.max_tilt_rad,
        )
        if (
            not all(isfinite(v) for v in angles)
            or not 0 < angles[0] < angles[1] < angles[2] < 1.5707963267948966
        ):
            raise ValueError("book angles must satisfy 0 < upright < initial < failure < pi/2")

    def sample_episode(self, seed):
        self.begin_episode(seed)
        rng = self.rng
        count = rng.randint(*self.config.book_count_range)
        side = rng.choice((-1, 1))
        offset = [rng.uniform(-j, j) for j in self.config.layout_jitter_m]
        pickup = [rng.uniform(-j, j) for j in self.config.bookend_jitter_m]
        rng = self.rng
        offset = [rng.uniform(-j, j) for j in self.config.layout_jitter_m]
        definitions = configured_entities(self.task_id, self.config.entities)
        by_id = {e.entity_id: e for e in definitions}
        candidates = [n for n in self.config.book_ids if n != self.config.target_id]
        target = by_id[self.config.target_id]
        half = target.parameters["half_size"]
        shorter = [n for n in candidates if by_id[n].parameters["half_size"][2] < half[2]]
        taller = [n for n in candidates if n not in shorter]
        leaning_count = rng.randint(max(1, count - 1 - len(shorter)), min(len(taller), count - 2))
        target_index = count - 1 - leaning_count
        order = (
            rng.sample(shorter, target_index)
            + [self.config.target_id]
            + rng.sample(taller, leaning_count)
        )
        self.protected_ids = tuple(n for n in order if n != self.config.target_id)
        a = self.config.initial_tilt_rad
        y = [(i - target_index) * 2 * half[1] for i in range(target_index + 1)]
        lean_extent = half[2] * sin(a) + half[1] * cos(a)
        y.extend(
            half[1] + lean_extent + (i - target_index - 1) * 2 * half[1] / cos(a)
            for i in range(target_index + 1, count)
        )
        center = (min(y) - half[1] + max(y) + lean_extent) / 2
        table_z = (
            by_id["table_support"].position[2] + by_id["table_support"].parameters["half_size"][2]
        )
        row_x = target.position[0] + self.config.target_protrusion_m + offset[0]
        row_y = target.position[1] + offset[1] - side * (y[target_index] - center)
        positions, self.angles = {}, {}
        for index, name in enumerate(order):
            leaning = index > target_index
            self.angles[name] = side * a if leaning else 0
            positions[name] = (
                row_x
                - (
                    self.config.target_protrusion_m
                    if name == self.config.target_id
                    else 0.065
                    if not leaning
                    else 0
                ),
                row_y + side * (y[index] - center),
                table_z
                + (
                    by_id[name].parameters["half_size"][2] * cos(a) + half[1] * sin(a)
                    if leaning
                    else by_id[name].parameters["half_size"][2]
                ),
            )
        positions["bookend0"] = (
            row_x - 0.085,
            row_y + side * (y[0] - center - half[1] - 0.0035),
            table_z,
        )
        positions["bookend1"] = (
            by_id["bookend1"].position[0] + pickup[0],
            rng.choice((-1, 1)) * abs(by_id["bookend1"].position[1]) + pickup[1],
            table_z,
        )
        definitions = self._sample_covers(definitions, order, seed)
        self.definitions = tuple(
            replace(
                e,
                position=positions[e.entity_id],
                parameters={
                    **e.parameters,
                    "robot_contact": True,
                    "support_contacts": ["table_support", "table_slab_support"],
                    "physics_material": dict(
                        self.config.target_physics_material
                        if e.entity_id == self.config.target_id
                        else self.config.slide_physics_material
                    ),
                    **(
                        {
                            "rigid_properties": dict(self.config.slide_rigid_properties),
                        }
                        if e.entity_id != self.config.target_id
                        else {}
                    ),
                }
                if e.entity_id in order
                else {**e.parameters, "initial_orientation_wxyz": [0, 0, 0, 1]}
                if (e.entity_id == "bookend0" and side < 0)
                or (e.entity_id == "bookend1" and side < 0)
                else e.parameters,
            )
            if e.entity_id in positions
            else e
            for e in definitions
            if e.entity_id not in self.config.distractor_ids
            and (e.entity_id not in self.config.book_ids or e.entity_id in order)
        )
        self.bookend_site = [
            # Cover a broad rear section while leaving clearance from the upright books.
            row_x + 0.075,
            positions[self.config.target_id][1] - side * 0.005,
            table_z,
        ]
        self.bookend_entry_site = [
            self.bookend_site[0],
            positions[self.config.target_id][1] - side * 0.012,
            table_z,
        ]
        first = order[target_index + 1]
        self.support_book_id = first
        first_half = by_id[first].parameters["half_size"]
        self.bookend_site[1] = positions[first][1] + side * (
            first_half[2] * sin(a) - first_half[1] - 0.003
        )
        self.origins = {e.entity_id: e.position for e in self.definitions}
        self.sampled = {
            "seed": seed,
            "book_count": count,
            "book_order": order,
            "target_index": target_index,
            "leaning_side": "right" if side > 0 else "left",
            "layout_offset_xy_m": offset,
            "bookend_pickup_offset_xy_m": pickup,
            "initial_angles_rad": self.angles,
        }
        self.definitions += self._sample_distractors(definitions, seed, table_z)
        self.sampled["distractor_layout_attempts"] = self.distractor_layout_attempts
        self.sampled["selected_book_assets"] = {
            e.entity_id: str(e.parameters["usd_path"])
            for e in self.definitions
            if e.entity_id in order
        }
        self.sampled["distractors"] = [
            {
                "entity_id": e.entity_id,
                "asset": str(e.parameters["usd_path"]),
                "position_m": list(e.position),
                "orientation_wxyz": list(e.parameters["initial_orientation_wxyz"]),
            }
            for e in self.definitions
            if e.entity_id in self.config.distractor_ids
        ]
        self.since = None

    def _sample_covers(self, definitions, order, seed):
        from rbench.env.scene.assets import apply_asset_overrides

        rng, used, result = self.rng, set(), []
        for entity in definitions:
            choices = entity.parameters.get("asset_choices")
            if entity.entity_id in order and entity.entity_id != self.config.target_id and choices:
                available = [c for c in choices if c["parameters"]["appearance_id"] not in used]
                choice = rng.choice(available)
                used.add(choice["parameters"]["appearance_id"])
                assert list(choice["parameters"]["half_size"]) == list(
                    entity.parameters["half_size"]
                )
                entity = apply_asset_overrides(
                    (entity,),
                    [
                        {
                            "entity_id": entity.entity_id,
                            "asset_id": choice["asset_id"],
                            "parameters": dict(choice["parameters"]),
                        }
                    ],
                )[0]
            result.append(entity)
        return tuple(result)

    def _sample_distractors(self, source, seed, table_z, packing_attempt=0):
        rng = self.rng
        candidates = [e for e in source if e.entity_id in self.config.distractor_ids]
        chosen = rng.sample(candidates, rng.randint(*self.config.distractor_count_range))
        if packing_attempt:
            chosen.sort(
                key=lambda e: e.parameters["half_size"][0] * e.parameters["half_size"][1],
                reverse=True,
            )
        reservations = []
        for e in self.definitions:
            if e.entity_id in self.config.book_ids or e.entity_id.startswith("bookend"):
                half = list(e.parameters["half_size"][:2])
                angle = self.angles.get(e.entity_id, 0)
                if angle:
                    half[1] = (
                        abs(cos(angle)) * half[1] + abs(sin(angle)) * e.parameters["half_size"][2]
                    )
                reservations.append((list(e.position[:2]), half, self.config.operation_clearance_m))
        reservations.append(([-0.12, -0.32], [0.065, 0.075], self.config.operation_clearance_m))
        region = [tuple(p) for p in self.config.distractor_region_xy_m]
        bounds = [[min(p[i] for p in region), max(p[i] for p in region)] for i in (0, 1)]
        result = []
        for entity in chosen:
            half = list(entity.parameters["half_size"])
            for _ in range(3000):
                yaw = rng.uniform(-3.141592653589793, 3.141592653589793)
                extent = [
                    abs(cos(yaw)) * half[0] + abs(sin(yaw)) * half[1],
                    abs(sin(yaw)) * half[0] + abs(cos(yaw)) * half[1],
                ]
                xy = [rng.uniform(*b) for b in bounds]
                corners = [
                    (xy[0] + sx * extent[0], xy[1] + sy * extent[1])
                    for sx, sy in product((-1, 1), repeat=2)
                ]
                if not all(_inside_region(p, region) for p in corners):
                    continue
                if any(
                    all(abs(xy[i] - center[i]) < extent[i] + size[i] + margin for i in (0, 1))
                    for center, size, margin in reservations
                ):
                    continue
                p = {
                    **entity.parameters,
                    "initial_orientation_wxyz": [cos(yaw / 2), 0, 0, sin(yaw / 2)],
                }
                result.append(
                    replace(entity, position=(*xy, table_z + half[2] + 0.0005), parameters=p)
                )
                reservations.append((xy, extent, self.config.distractor_clearance_m))
                break
            else:
                if packing_attempt < 8:
                    return self._sample_distractors(source, seed, table_z, packing_attempt + 1)
                raise ValueError(
                    "cannot place the declared desk distractors with operation clearance"
                )
        self.distractor_layout_attempts = packing_attempt + 1
        return tuple(result)

    def build_scene(self, builder):
        for e in self.definitions:
            builder.add(e)

    def reset(self, context, rng):
        self.since = None
        for e in self.definitions:
            if e.role == "movable" or e.entity_id == "bookend0":
                angle = self.angles.get(e.entity_id, 0)
                context.set_initial_pose(
                    e.entity_id,
                    e.position,
                    e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
                    if e.entity_id not in self.angles
                    else (cos(angle / 2), sin(angle / 2), 0, 0),
                )

    def protected(self, state):
        table = state["entities"]["table_support"]
        for name in self.protected_ids:
            obj = state["entities"][name]
            half = [
                sum(abs(row[i]) * obj["half_size"][i] for i in range(3)) for row in obj["rotation"]
            ]
            if (
                obj["rotation"][2][2] < cos(self.config.max_tilt_rad)
                or obj["position"][2] < table["floor_z"] + 0.5 * obj["half_size"][2]
                or any(
                    abs(obj["position"][i] - table["position"][i]) + half[i] > table["half_size"][i]
                    for i in (0, 1)
                )
            ):
                return False
        return True

    @staticmethod
    def table_support_force(obj):
        # The workcell has two coincident tabletop colliders. PhysX distributes
        # their reaction; sum the measured filter vectors of the logical table.
        vectors = obj.get("support_contact_force_w")
        if vectors is None:
            return obj.get("support_contact_n", {}).get("table_support", 0)
        return sqrt(
            sum(
                sum(
                    vectors.get(name, (0, 0, 0))[axis]
                    for name in ("table_support", "table_slab_support")
                )
                ** 2
                for axis in range(3)
            )
        )

    def neighbours_upright(self, state):
        return all(
            state["entities"][n]["rotation"][2][2] >= cos(self.config.upright_tilt_rad)
            and sqrt(sum(v * v for v in state["entities"][n]["velocity"])) < 0.025
            and sqrt(sum(v * v for v in state["entities"][n].get("angular_velocity", (0, 0, 0))))
            < 0.12
            and not state["entities"][n].get("grasped", False)
            and (state["entities"][n].get("contact_force_n") or {}).get("robot_n", 0) < 0.05
            and self.table_support_force(state["entities"][n]) > 0.02
            for n in self.protected_ids
        )

    def delivered(self, state):
        obj = state["entities"][self.config.target_id]
        table = state["entities"]["table_support"]
        half = [sum(abs(row[i]) * obj["half_size"][i] for i in range(3)) for row in obj["rotation"]]
        clear = all(
            any(
                abs(obj["position"][i] - state["entities"][n]["position"][i])
                > half[i]
                + state["entities"][n].get("extents", state["entities"][n]["half_size"])[i]
                for i in (0, 1)
            )
            for n in self.protected_ids
        )
        return (
            clear
            and all(
                abs(obj["position"][i] - table["position"][i]) + half[i] <= table["half_size"][i]
                for i in (0, 1)
            )
            and abs(obj["position"][2] - half[2] - table["floor_z"]) < 0.012
            and self.table_support_force(obj) > 0.05
            and abs(obj["rotation"][2][1]) > 0.98
            and not obj.get("grasped", False)
            and (obj.get("contact_force_n") or {}).get("robot_n", 0) < 0.1
            and sqrt(sum(v * v for v in obj["velocity"])) < 0.025
        )

    def expert_step(self, step, state):
        if step.get("object_id") == "bookend1" and step.get("skill") in {"grasp", "place"}:
            step = {
                **step,
                "settings": {**step.get("settings", {}), "gripper_closing_effort_n": 8.0},
            }
        if step.get("skill") == "grasp" and step.get("object_id") == self.config.target_id:
            from rbench.experts.geometry import multiply

            orientation = state["entities"][self.config.target_id]["orientation_wxyz"]
            return {
                **step,
                "settings": {
                    **step.get("settings", {}),
                    "grasp_orientation_wxyz": multiply(orientation, (0, 1, 0, 0)),
                },
            }
        if step.get("object_id") == "bookend1" and step.get("skill") == "move_object":
            step = dict(step)
            step["gripper_closing_effort_n"] = 8.0
            if step.get("target_query") == "bookend_entry_above":
                step["hold_at_target_until_ready"] = True
            step["orientation_wxyz"] = (
                [0, 0, 0, 1] if self.sampled["leaning_side"] == "left" else [1, 0, 0, 0]
            )
            if step.get("target_query") == "bookend_settle":
                # Lower with the achieved orientation: snapping the loaded
                # support to its nominal rotation can kick the neighbouring books.
                step["orientation_wxyz"] = list(state["entities"]["bookend1"]["orientation_wxyz"])
                step["measured_pose_feedback"] = True
                step["linear_axis"] = "z"
        if step.get("skill") == "move_object" and step.get("target_query") == "book_exit":
            step = {**step, "measured_pose_feedback": True}
        if step.get("object_id") == "bookend1" and step.get("skill") == "place":
            step = {
                **step,
                "settings": {
                    **step["settings"],
                    "placement_yaw_rad": 3.141592653589793
                    if self.sampled["leaning_side"] == "left"
                    else 0,
                },
            }
        return step

    def expert_target(self, name, state, context, step):
        if name == "bookend_rear_clear":
            return [
                state["entities"][self.config.target_id]["position"][0] - 0.18,
                state["entities"]["bookend1"]["position"][1],
                0.98,
            ]
        if name == "bookend_rear_entry":
            return [
                state["entities"][self.config.target_id]["position"][0] - 0.18,
                self.bookend_entry_site[1],
                0.98,
            ]
        if name == "bookend_entry_above":
            return [*self.bookend_entry_site[:2], 0.98]
        if name == "bookend_entry":
            return [*self.bookend_entry_site[:2], self.bookend_entry_site[2] + 0.003]
        if name == "bookend_push_ready":
            return context.setdefault(
                "bookend_push_ready_position",
                [
                    self.bookend_site[0],
                    state["entities"]["bookend1"]["position"][1],
                    self.bookend_site[2] + 0.008,
                ],
            )
        if name == "bookend_upright":
            book = state["entities"][self.support_book_id]
            side = 1 if self.sampled["leaning_side"] == "right" else -1
            half = book["half_size"]
            bottom_edge = (
                book["position"][1]
                - book["rotation"][1][2] * half[2]
                + side * book["rotation"][1][1] * half[1]
            )
            self.bookend_site[1] = bottom_edge - side * (2 * half[1] + 0.001)
            # Re-measure the grip between slow strokes. The execution loop
            # checks the physical upright condition throughout every stroke.
            current = state["entities"]["bookend1"]["position"]
            # Approach the upright stopping angle with smaller strokes. A
            # full 8 mm stroke near vertical can push a thin book past its
            # balance point before the physics feedback cancels the motion.
            remaining_lean = max(0.0, abs(book["rotation"][1][2]) - sin(0.1308996938995747))
            stroke = max(0.002, min(0.008, 0.5 * half[2] * remaining_lean))
            target_y = current[1] + max(-stroke, min(stroke, self.bookend_site[1] - current[1]))
            # Unload the table contact before translating the held bookend.
            # Pushing at handle height while its foot is loaded only tips it.
            # Keep the rear support aligned in x. Reusing the slipped x
            # position let its foot drift into the target book extraction path.
            return [self.bookend_site[0], target_y, self.bookend_site[2] + 0.008]
        if name == "bookend_settle":
            return context.setdefault(
                "bookend_settle_position",
                [*state["entities"]["bookend1"]["position"][:2], self.bookend_site[2] + 0.001],
            )
        if name == "bookend_retreat":
            return context.setdefault(
                "bookend_retreat_position",
                [
                    state["robot"]["finger_mid_position"][0] - 0.12,
                    state["robot"]["finger_mid_position"][1],
                    1.23,
                ],
            )
        if name == "bookend_lift":
            return [*state["entities"]["bookend1"]["position"][:2], step["height_m"]]
        if name == "bookend_site":
            return {
                **state["entities"]["table_support"],
                "position": self.bookend_site,
            }
        if name == "book_lift_clear":
            book = state["entities"][self.config.target_id]
            # Freeze a vertical lift before any transport or rotation. The
            # extracted book can still be touching the table at its lower edge.
            return context.setdefault(
                "book_lift_clear_position",
                [*book["position"][:2], max(1.06, book["position"][2] + 0.12)],
            )
        if name == "book_rotate_clear":
            return context.setdefault(
                "book_rotate_clear_position",
                list(state["entities"][self.config.target_id]["position"]),
            )
        if name == "book_release":
            table = state["entities"]["table_support"]
            book = state["entities"][self.config.target_id]
            offset = step["offset_m"]
            return [
                table["position"][0] + offset[0],
                table["position"][1] + offset[1],
                table["floor_z"]
                + sum(abs(book["rotation"][2][i]) * book["half_size"][i] for i in range(3))
                + offset[2],
            ]
        if name == "book_withdraw":
            return context.setdefault(
                "book_withdraw_position_m",
                [state["robot"]["finger_mid_position"][i] + step["offset_m"][i] for i in range(3)],
            )
        if name == "book_exit":
            book = state["entities"][self.config.target_id]
            front = min(
                state["entities"][n]["position"][0]
                - state["entities"][n].get("extents", state["entities"][n]["half_size"])[0]
                for n in self.protected_ids
            )
            half = book.get("extents", book["half_size"])
            return [front - half[0] - 0.015, *book["position"][1:]]
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        if name == "book_clear_of_neighbours":
            entities = state["entities"]

            def vertical_extent(entity):
                return sum(abs(entity["rotation"][2][i]) * entity["half_size"][i] for i in range(3))

            book = entities[self.config.target_id]
            bottom = book["position"][2] - vertical_extent(book)
            neighbour_top = max(
                entities[name]["position"][2] + vertical_extent(entities[name])
                for name in self.protected_ids
            )
            return bottom >= neighbour_top + condition["clearance_m"]
        if name == "books_and_bookend_standing":
            return self.expert_condition(
                "neighbours_standing", state, context, condition
            ) and state["entities"]["bookend1"]["rotation"][2][2] >= cos(0.03490658503988659)
        if name == "bookend_release_ready":
            obj = state["entities"]["bookend1"]
            return (
                obj["rotation"][2][2] >= cos(0.03490658503988659)
                and sum(v * v for v in obj["velocity"]) < 0.0001
                and self.table_support_force(obj) > 0.05
                and self.neighbours_upright(state)
            )
        if name == "bookend_gripper_open":
            return state["robot"]["finger_gap"] >= 0.075
        if name == "bookend_entry_above_ready":
            obj = state["entities"]["bookend1"]
            # Measure actual held motion over time: contact-solver velocity
            # spikes can reset a dwell despite sub-mm displacement. Keep pose
            # correction active until the entire measured window is stable.
            history = context.setdefault("bookend_entry_window", deque())
            if not (
                obj.get("grasped", False)
                and dist(obj["position"], [*self.bookend_entry_site[:2], 0.98]) < 0.004
                and obj["rotation"][2][2] >= cos(0.03490658503988659)
            ):
                history.clear()
                return False
            now = state["sim_time_s"]
            if not history or now > history[-1][0]:
                history.append(
                    (now, tuple(obj["position"]), tuple(tuple(row) for row in obj["rotation"]))
                )
            while len(history) > 1 and history[1][0] <= now - 0.3:
                history.popleft()
            if now - history[0][0] < 0.3 - 1e-9:
                return False
            span = [max(s[1][i] for s in history) - min(s[1][i] for s in history) for i in range(3)]
            reference = history[0][2]
            angular_cos = [
                (sum(reference[i][j] * sample[2][i][j] for i in range(3) for j in range(3)) - 1) / 2
                for sample in history
            ]
            return sum(v * v for v in span) < 0.002**2 and min(angular_cos) > cos(0.02)
        if name == "bookend_entry_supported":
            obj = state["entities"]["bookend1"]
            return (
                dist(obj["position"][:2], self.bookend_entry_site[:2]) < 0.015
                and obj["rotation"][2][2] > 0.99
                and self.table_support_force(obj) > 0.05
            )
        if name == "neighbours_standing":
            return all(
                state["entities"][n]["rotation"][2][2]
                >= cos(condition.get("max_tilt_rad", self.config.upright_tilt_rad))
                for n in self.protected_ids
            )
        if name == "neighbours_upright":
            return self.neighbours_upright(state)
        if name == "bookend_ready":
            obj = state["entities"]["bookend1"]
            force = obj.get("contact_force_n") or {}
            return (
                obj["rotation"][2][2] > 0.95
                and dist(obj["position"][:2], self.bookend_site[:2]) < 0.025
                and self.table_support_force(obj) > 0.05
                and not obj.get("grasped", False)
                and force.get("robot_n", 0) < 0.05
                and sqrt(sum(v * v for v in obj["velocity"])) < 0.03
            )
        if name == "book_delivered":
            return self.delivered(state) and self.neighbours_upright(state)
        return super().expert_condition(name, state, context, condition)

    subtask_weights = {"B1": 25, "B2": 35, "B3": 30, "B4": 10}

    def check_subtasks(self, state):
        checks = {
            "B1": self.protected(state),
            "B2": self.delivered(state),
            "B3": self.neighbours_upright(state),
            "B4": False,
        }
        failure = (
            "neighbour_disturbed"
            if not checks["B1"]
            else (
                "book_lost" if state["entities"][self.config.target_id]["position"][2] < 0.6 else ""
            )
        )
        if not failure:
            now = state["sim_time_s"]
            ready = checks["B2"] and checks["B3"]
            self.since = (now if self.since is None else self.since) if ready else None
            checks["B4"] = (
                self.since is not None and now - self.since >= self.config.required_dwell_s
            )
        self._score_metrics = {
            "neighbours_preserved": float(checks["B1"]),
            "delivered": float(checks["B2"]),
            "neighbours_upright": float(checks["B3"]),
        }
        return checks, failure

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["B4"]:
            return TaskStatus.SUCCESS, "book_extracted_and_laid_flat"
        return TaskStatus.RUNNING, ""

    def video_labels(self, state):
        return (
            f"Extract the yellow book | {self.sampled['book_count']} books | Leaning {self.sampled['leaning_side']} | t={state['sim_time_s']:.1f}s",
            f"Neighbours within limits: {self.protected(state)} | Book flat and released: {self.delivered(state)} | Others upright and released: {self.neighbours_upright(state)}",
        )


def _inside_region(point, polygon):
    signs = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
        if abs(cross) > 1e-10:
            signs.append(cross > 0)
    return not signs or all(s == signs[0] for s in signs)
