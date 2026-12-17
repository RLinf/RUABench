"""Set the movable bookend while the opposite Panda guards the leaning book."""

from dataclasses import replace
from math import atan2, cos, sin, sqrt

from ruabench.core.language import instruction_template
from ruabench.core.state import contact_forces_by_arm, grasping_arm_ids
from ruabench.env.scene.physics.contacts import is_contact_grasped
from ruabench.task.base import TaskResult
from ruabench.task.family.precise_execution.pull_yellow_book.task import BookExtractTask
from ruabench.task.shared.scoring.score_window import ScoreWindow


class BookExtractDualTask(BookExtractTask):
    subtask_credit_requires_delivery = False
    task_id = "BOOK-EXTRACT-DUAL-01"
    instruction = instruction_template("BOOK-EXTRACT-DUAL-01")

    @staticmethod
    def table_support_force(obj):
        vectors = obj.get("support_contact_force_w")
        if vectors is None:
            return BookExtractTask.table_support_force(obj)
        # A side contact with the table can restrain the book without bearing it.
        upward = sum(
            vectors.get(name, (0, 0, 0))[2] for name in ("table_support", "table_slab_support")
        )
        return max(0.0, upward)

    def _extra_distractor_reservations(self):
        # Reserve twin tabletop ARX5 pedestals/bases so distractors never clip them on any seed.
        return (
            ([-0.30, -0.24], [0.145, 0.145], 0.02),
            ([-0.30, 0.24], [0.145, 0.145], 0.02),
        )

    def sample_episode(self, seed):
        super().sample_episode(seed)
        bookend = next(entity for entity in self.definitions if entity.entity_id == "bookend1")
        pickup = self._left_bookend_pickup(bookend)
        self.origins["bookend1"] = pickup
        primary = {
            "bookend1": "right",
            self.config.target_id: "left",
        }
        self.definitions = tuple(
            replace(
                entity,
                position=pickup if entity.entity_id == "bookend1" else entity.position,
                parameters={
                    **entity.parameters,
                    "grasp_arm_id": primary[entity.entity_id],
                    "grasp_arm_ids": ["left", "right"],
                },
            )
            if entity.entity_id in primary
            else entity
            for entity in self.definitions
        )

    def reset(self, context, rng):
        super().reset(context, rng)
        self._latched_subtasks = set()
        self._batch_observation = None

    def _read_book_state(self, scene, dt, now):
        dynamic = (self.config.target_id, *self.protected_ids)
        state = scene.read_substep_state((*dynamic, "table_support"), dt, now)
        for name in dynamic:
            arm_forces = scene.get(name).read_substep_arm_contact_forces()
            state["entities"][name]["contact_force_by_arm_n"] = arm_forces
        return state

    def begin_score_window(self, length):
        if self._book_terminal():
            return None
        return ScoreWindow(self, length, self._read_book_state, self._book_window)

    def _score_book_step(self, state):
        # B2 and B3 are historical, but B4 requires both on the same substep.
        checked = self.check_subtasks(state)
        self._batch_observation = (state["sim_time_s"], checked)
        self._substep_success = checked[0]["B4"]
        self._substep_neighbour_lost = checked[1] == "neighbour_disturbed"
        self._substep_book_lost = checked[1] == "book_lost"
        return self._book_terminal()

    def _book_window(self, frames, dt):
        import numpy as np

        target = self.config.target_id
        names = (target, *self.protected_ids)
        speed = np.asarray(
            [[s["entities"][name]["velocity"] for name in names] for s in frames], dtype=np.float64
        )
        slow = ((speed * speed).sum(axis=2) ** 0.5 < 0.05).tolist()
        for state, mask in zip(frames, slow, strict=True):
            self._window_speed = mask
            try:
                if self._score_book_step(state):
                    break
            finally:
                self._window_speed = None

    def evaluate(self, state):
        last = getattr(self, "_batch_observation", None)
        if last is not None and (
            self._book_terminal() or abs(last[0] - state["sim_time_s"]) < 1e-9
        ):
            checked = last[1]
            status, reason = self.verify(state, checked)
            score, metrics = self.calculate_score(checked[0], status)
            return TaskResult(status, reason, metrics=metrics, score=score)
        return super().evaluate(state)

    def step_substep_events(self, scene, dt, sim_time_s):
        if self._book_terminal():
            return
        if hasattr(scene, "read_substep_state"):
            self._score_book_step(self._read_book_state(scene, dt, sim_time_s))
            return
        # Legacy scenes expose only the loss guards and neighbour contacts.
        super().step_substep_events(scene, dt, sim_time_s)
        if (
            "B3" in self._latched_subtasks
            or self._substep_neighbour_lost
            or self._substep_book_lost
        ):
            return
        # Dual-arm B3 is historical. Every neighbour must be upright, released
        # and supported on the very same step. Reuse the vector sum for both
        # coplanar surfaces so opposing reactions cannot earn support credit.
        neighbours = {}
        for name in self.protected_ids:
            obj = scene.get(name)
            _, _, rotation, velocity, angular = obj.read_substep_kinematics(dt)
            forces, supports = obj.read_substep_contacts(None)
            if forces is None:
                return
            neighbours[name] = {
                "rotation": rotation,
                "velocity": velocity,
                "angular_velocity": angular,
                "grasped": is_contact_grasped(forces),
                "contact_force_n": forces,
                "contact_force_by_arm_n": obj.read_substep_arm_contact_forces(),
                "support_contact_force_w": supports,
            }
        if self.neighbours_upright({"entities": neighbours}):
            self._latched_subtasks.add("B3")

    @staticmethod
    def _released_both_arms(obj, *, threshold=0.10):
        if obj.get("grasped", False) or grasping_arm_ids(obj):
            return False
        if (obj.get("contact_force_n") or {}).get("robot_n", 0.0) >= threshold:
            return False
        for row in contact_forces_by_arm(obj).values():
            if (
                max((row or {}).get(k, 0.0) for k in ("left_finger_n", "right_finger_n"))
                >= threshold
            ):
                return False
        return True

    protected_height_fraction = 0.35
    neighbour_touch_threshold = 0.10

    def protected(self, state):
        if getattr(self, "_substep_neighbour_lost", False):
            return False
        table = state["entities"]["table_support"]
        eff_max_tilt = max(float(self.config.max_tilt_rad), 1.22)
        for name in self.protected_ids:
            obj = state["entities"][name]
            half = [
                sum(abs(row[i]) * obj["half_size"][i] for i in range(3)) for row in obj["rotation"]
            ]
            if (
                obj["rotation"][2][2] < cos(eff_max_tilt)
                or obj["position"][2]
                < table["floor_z"] + self.protected_height_fraction * obj["half_size"][2]
                or any(
                    abs(obj["position"][i] - table["position"][i]) + half[i]
                    > table["half_size"][i] + 0.04
                    for i in (0, 1)
                )
            ):
                return False
        return True

    def neighbours_upright(self, state):
        eff_upright_tilt = min(
            float(self.config.initial_tilt_rad) - 0.05,
            max(float(self.config.upright_tilt_rad), 0.33),
        )
        speeds = getattr(self, "_window_speed", None)
        return all(
            state["entities"][n]["rotation"][2][2] >= cos(eff_upright_tilt)
            and (
                speeds[i]
                if speeds is not None
                else sqrt(sum(v * v for v in state["entities"][n]["velocity"])) < 0.05
            )
            and sqrt(sum(v * v for v in state["entities"][n].get("angular_velocity", (0, 0, 0))))
            < 0.25
            and self._released_both_arms(state["entities"][n])
            and BookExtractTask.table_support_force(state["entities"][n]) > 0.01
            for i, n in enumerate(self.protected_ids, 1)
        )

    def delivered(self, state):
        speeds = getattr(self, "_window_speed", None)
        obj = state["entities"][self.config.target_id]
        table = state["entities"]["table_support"]
        half = [sum(abs(row[i]) * obj["half_size"][i] for i in range(3)) for row in obj["rotation"]]
        clear = all(
            any(
                abs(obj["position"][i] - state["entities"][n]["position"][i])
                > half[i]
                + state["entities"][n].get("extents", state["entities"][n]["half_size"])[i]
                - 0.006
                for i in (0, 1)
            )
            for n in self.protected_ids
        )
        return (
            clear
            and all(
                abs(obj["position"][i] - table["position"][i]) + half[i]
                <= table["half_size"][i] + 0.03
                for i in (0, 1)
            )
            and abs(obj["position"][2] - half[2] - table["floor_z"]) < 0.020
            and BookExtractTask.table_support_force(obj) > 0.02
            and abs(obj["rotation"][2][1]) > 0.94
            and self._released_both_arms(obj)
            and (
                speeds[0]
                if speeds is not None
                else sqrt(sum(v * v for v in obj["velocity"])) < 0.05
            )
        )

    def check_subtasks(self, state):
        checks, failure = super().check_subtasks(state)
        latched = getattr(self, "_latched_subtasks", None)
        if latched is None:
            latched = self._latched_subtasks = set()
        for key in ("B2", "B3"):
            if checks.get(key):
                latched.add(key)
        # Preserve achieved B2/B3 if a late disturbance happens, matching non-zeroing single-arm principle
        for key in latched:
            checks[key] = True
        return checks, failure

    def _left_bookend_pickup(self, bookend):
        x, y, z = bookend.position
        # Keep the original desk props and use a clear pickup patch near the left Panda.
        occupied = []
        for entity in self.definitions:
            if entity.entity_id not in self.config.distractor_ids:
                continue
            hx, hy = entity.parameters["half_size"][:2]
            w, _, _, rz = entity.parameters["initial_orientation_wxyz"]
            yaw = 2 * atan2(rz, w)
            c, s = abs(cos(yaw)), abs(sin(yaw))
            occupied.append((entity.position, (c * hx + s * hy, s * hx + c * hy)))
        hx, hy = bookend.parameters["half_size"][:2]
        for dx, dy in (
            (0, 0),
            (-0.09, 0),
            (0.07, 0),
            (0, -0.12),
            (-0.09, -0.12),
            (0.07, -0.12),
            (-0.09, 0.08),
            (-0.09, -0.20),
        ):
            px, py = x + dx, -abs(y) + dy
            if all(
                abs(px - pos[0]) >= hx + half[0] + 0.025 or abs(py - pos[1]) >= hy + half[1] + 0.025
                for pos, half in occupied
            ):
                return (px, py, z)
        raise ValueError("No clear bookend pickup position near the left arm")
