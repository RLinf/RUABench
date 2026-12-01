from collections import Counter
from dataclasses import replace
from itertools import product
from math import atan2, pi

from rbench.env.scene.scene_types import BodyWrenchCommand, DeviceCommand, VisualCommand
from rbench.task.base import BaseTask
from rbench.task.base import ContinuousTask as ContinuousTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.shared.cumulative_score import CumulativeSubtaskScore
from rbench.task.shared.predicates import max_hand_contact_n
from rbench.task.shared.predicates import supported as supported

__all__ = ["OrderedFeedTask", "WordAssemblyTask"]

# Finite, continuously moving supplies and order-independent slot completion.


class OrderedFeedTask(ContinuousTask):
    config_fields = ContinuousTask.config_fields | {
        "feed_speed_m_s",
        "symbols",
        "slots",
        "pickup_y_range_m",
        "lost_is_failure",
    }

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.symbols = dict(self.config.symbols)
        self.required_symbols = tuple(self.config.get("target_word", self.config.get("slots", {})))
        groups = {}
        for name in self.symbols:
            group = name.split("_")[1] if "_" in name else "documents"
            groups.setdefault(group, []).append(name)
        positions = {}
        for items in groups.values():
            slots = [self.origins[n] for n in items]
            self.rng.shuffle(items)
            positions.update(zip(items, slots))
        self.definitions = tuple(
            replace(e, position=positions[e.entity_id]) if e.entity_id in positions else e
            for e in self.definitions
        )
        self.colors = {
            name: [self.rng.uniform(0.2, 0.8) for _ in range(3)] for name in self.symbols
        }
        self.sampled.update(
            supply_positions={k: list(v) for k, v in positions.items()}, colors=self.colors
        )

    def reset_state(self):
        self.colored = False
        self.completed = set()
        self.process = {"completed": 0}

    def correct(self, state, object_id, slot_id):
        obj = state["entities"][object_id]
        angle = atan2(obj["rotation"][1][0], obj["rotation"][0][0])
        return (
            supported(state, object_id, slot_id, radius=0.035, height=0.05)
            and obj["rotation"][2][2] > 0.98
            and abs(angle) < 0.15
        )

    def progress(self, state):
        return {
            symbol
            for symbol, slot in self.config.slots.items()
            if any(
                self.symbols[name] == symbol and self.correct(state, name, slot)
                for name in self.symbols
            )
        }

    def visual_commands_at_reset(self, state):
        if self.colored:
            return ()
        return tuple(
            VisualCommand(name, "body", color=tuple(rgb)) for name, rgb in self.colors.items()
        )

    def update(self, state, dt):
        self.completed = self.progress(state)
        self.process = {"completed": len(self.completed), "required": len(self.required_symbols)}
        commands = [DeviceCommand("conveyor", self.config.feed_speed_m_s)]
        if not self.colored:
            commands.extend(
                VisualCommand(name, "body", color=tuple(rgb)) for name, rgb in self.colors.items()
            )
            self.colored = True
        if "clip" in state["entities"]:
            clip = state["entities"]["clip"]
            from math import sin

            torque = -0.018 * sin(4 * clip["angle_rad"]) - 0.004 * clip["angular_velocity_rad_s"]
            commands.append(
                BodyWrenchCommand("clip", torque_nm=tuple(torque * v for v in clip["axis"]))
            )
        return tuple(commands)

    def expert_targets(self, selector, state, completed, context):
        if selector == "incoming_slots":
            done = self.progress(state)
            if len(done) == len(self.config.slots):
                return [], True
            lo, hi = self.config.pickup_y_range_m
            candidates = [
                dict(key=name, object_id=name, target_id=self.config.slots[symbol])
                for name, symbol in self.symbols.items()
                if symbol in self.config.slots
                and symbol not in done
                and lo < state["entities"][name]["position"][1] < hi
                and state["entities"][name]["position"][2] > 0.83
            ]
            candidates.sort(
                key=lambda item: state["entities"][item["object_id"]]["position"][1], reverse=True
            )
            return candidates, False
        return super().expert_targets(selector, state, completed, context)

    def expert_condition(self, name, state, context, condition):
        if name == "slot_filled":
            return self.correct(state, condition["object_id"], condition["target_id"])
        return super().expert_condition(name, state, context, condition)

    def evaluate(self, state):
        if self.config.lost_is_failure:
            for name in self.symbols:
                if state["entities"][name]["position"][2] < 0.75:
                    return TaskResult(TaskStatus.FAILURE, "document_lost")
        ready = len(self.progress(state)) == len(self.required_symbols)
        if "clip" in state["entities"]:
            clip = state["entities"]["clip"]
            ready = (
                ready
                and abs(clip["angle_rad"]) < 0.12
                and abs(clip["angular_velocity_rad_s"]) < 0.08
                and not clip.get("grasped", False)
            )
        return self.held_success(
            state, ready, "ordered_delivery_complete", {"completed": len(self.progress(state))}
        )

    def video_labels(self, state):
        goal = self.config.get("target_word", "Pages 1 / 2 / 3")
        labels = (
            f"Assemble {goal} | t={state['sim_time_s']:.1f}s",
            f"Completed: {' '.join(sorted(self.progress(state)))} | Belt: {self.config.feed_speed_m_s:.3f}m/s",
        )
        if "clip" in state["entities"]:
            clip = state["entities"]["clip"]
            stable = 0 if self.since is None else state["sim_time_s"] - self.since
            labels += (
                f"Clip: {clip['angle_rad']:.3f}rad | Speed: {clip['angular_velocity_rad_s']:.3f}rad/s | Stable: {stable:.2f}s",
            )
        return labels


class WordAssemblyTask(CumulativeSubtaskScore, OrderedFeedTask):
    task_id = "WORD-ASSEMBLY-01"
    instruction = (
        "Collect uppercase letters from the conveyor and spell the requested word "
        "from left to right on the table as seen by the main camera."
    )
    config_fields = (OrderedFeedTask.config_fields - {"slots"}) | {
        "target_word",
        "distractor_count",
        "letter_yaw_rad",
        "assembly_origin_m",
        "letter_spacing_m",
        "alignment_tolerance_m",
        "gap_range_m",
    }

    def _describe_instruction(self):
        return f"Collect uppercase letters from the conveyor and spell {self.config.target_word} from left to right on the table as seen by the main camera."

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.instruction = self._describe_instruction()
        target = set(self.config.target_word)
        pool = sorted(set(self.symbols.values()) - target)
        distractors = self.rng.sample(pool, self.config.distractor_count)
        active = target | set(distractors)
        kept = [
            e
            for e in self.definitions
            if not e.entity_id.startswith("token_r0_") or self.symbols[e.entity_id] in active
        ]
        positions = {}
        index = 0
        for group in ("r0", "r1", "r2"):
            items = [e for e in kept if e.entity_id.startswith("token_" + group + "_")]
            self.rng.shuffle(items)
            for e in items:
                positions[e.entity_id] = (e.position[0], 0.16 - 0.11 * index, e.position[2])
                index += 1
        self.definitions = tuple(
            replace(e, position=positions[e.entity_id]) if e.entity_id in positions else e
            for e in kept
        )
        self.symbols = {name: symbol for name, symbol in self.symbols.items() if name in positions}
        self.colors = {name: rgb for name, rgb in self.colors.items() if name in positions}
        self.origins = {e.entity_id: e.position for e in self.definitions}
        self.sampled.update(
            distractors=distractors,
            supply_positions={k: list(v) for k, v in positions.items()},
            colors=self.colors,
        )

    def correct(self, state, object_id, target_id="table_support"):
        obj = state["entities"][object_id]
        forces = obj.get("contact_force_n") or {}
        if not (
            obj.get("support_contact_n", {}).get("table_support", 0) > 0.005
            and abs(
                obj["position"][2]
                - obj["half_size"][2]
                - state["entities"]["table_support"]["floor_z"]
            )
            < 0.002
            and not obj.get("grasped", False)
            and max_hand_contact_n(forces) < 0.08
            and max(abs(v) for v in obj["velocity"]) < 0.025
            and obj["rotation"][2][2] > 0.98
        ):
            return False
        angle = atan2(obj["rotation"][1][0], obj["rotation"][0][0])
        period = pi if self.symbols[object_id] in {"H", "N"} else 2 * pi
        error = (angle - self.config.letter_yaw_rad + period / 2) % period - period / 2
        return abs(error) < 0.15

    def _placed_names(self, state):
        return tuple(name for name in self.symbols if self.correct(state, name))

    def progress(self, state, *, placed_names=None):
        if placed_names is None:
            placed_names = self._placed_names(state)
        available = Counter(self.symbols[name] for name in placed_names)
        collected = []
        for letter in self.config.target_word:
            if available[letter] > 0:
                collected.append(letter)
                available[letter] -= 1
        return tuple(collected)

    def word_ready(self, state, *, placed_names=None):
        # Read left to right in the frontal camera. No target slots or fixed success coordinates.
        if placed_names is None:
            placed_names = self._placed_names(state)
        names = sorted(placed_names, key=lambda n: state["entities"][n]["position"][1])
        count = len(self.config.target_word)
        for first in names:
            if self.symbols[first] != self.config.target_word[0]:
                continue
            x, y, _ = state["entities"][first]["position"]
            row = [
                n
                for n in names
                if abs(state["entities"][n]["position"][0] - x) <= self.config.alignment_tolerance_m
                and state["entities"][n]["position"][1] >= y
            ][:count]
            if "".join(self.symbols[n] for n in row) != self.config.target_word:
                continue
            bodies = [state["entities"][n] for n in row]
            xs = [b["position"][0] for b in bodies]
            if max(xs) - min(xs) > self.config.alignment_tolerance_m:
                continue
            gaps = [
                b["position"][1]
                - a["position"][1]
                - sum(abs(a["rotation"][1][k]) * a["half_size"][k] for k in range(3))
                - sum(abs(b["rotation"][1][k]) * b["half_size"][k] for k in range(3))
                for a, b in zip(bodies, bodies[1:])
            ]
            if all(self.config.gap_range_m[0] <= g <= self.config.gap_range_m[1] for g in gaps):
                return True
        return False

    def expert_targets(self, selector, state, completed, context):
        if selector == "incoming_letters":
            done = Counter(self.progress(state))
            required = Counter(self.config.target_word)
            lo, hi = self.config.pickup_y_range_m
            candidates = [
                dict(key=n, object_id=n, target_id="table_support")
                for n, letter in self.symbols.items()
                if letter in self.config.target_word
                and done[letter] < required[letter]
                and lo < state["entities"][n]["position"][1] < hi
                and state["entities"][n]["position"][2] > 0.83
            ]
            candidates.sort(
                key=lambda item: state["entities"][item["object_id"]]["position"][1], reverse=True
            )
            return candidates, sum(done.values()) == len(self.config.target_word)
        return super().expert_targets(selector, state, completed, context)

    def expert_target(self, name, state, context, step):
        if name == "letter_site":
            object_id = step["object_id"]
            letter = self.symbols[object_id]
            indices = [i for i, symbol in enumerate(self.config.target_word) if symbol == letter]
            placed = sum(
                n != object_id and self.symbols[n] == letter and self.correct(state, n)
                for n in self.symbols
            )
            index = indices[min(placed, len(indices) - 1)]
            origin = self.config.assembly_origin_m
            return dict(
                position=[origin[0], origin[1] + index * self.config.letter_spacing_m, origin[2]],
                floor_z=origin[2],
                velocity=[0, 0, 0],
            )
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        if name == "letter_placed":
            return self.correct(state, condition["object_id"])
        return super().expert_condition(name, state, context, condition)

    evaluate = BaseTask.evaluate

    def reset_state(self):
        super().reset_state()
        self.placed_letter_ids = set()
        self.reset_scores()

    @property
    def subtask_weights(self):
        count = len(self.config.target_word)
        return {
            **{f"letter_{i}": 6 for i in range(count)},
            **{f"pair_{i}": 15 for i in range(count - 1)},
            "native": 10,
        }

    def record_achieved_subtasks(self, subtasks):
        self._achieved_subtasks.update(
            key for key, passed in subtasks.items() if passed and key.startswith("letter_")
        )
        # Retain the best observed row as a unit. OR-ing pair flags across
        # rows lets the same tile receive credit for multiple word positions.
        pairs = {key for key, passed in subtasks.items() if passed and key.startswith("pair_")}
        previous = {key for key in self._achieved_subtasks if key.startswith("pair_")}
        if len(pairs) > len(previous):
            self._achieved_subtasks.difference_update(previous)
            self._achieved_subtasks.update(pairs)

    def partial_word_pairs(self, state, placed):
        """Find adjacent pairs within one ordered, distinct-entity word assignment."""
        word = self.config.target_word
        entities = state["entities"]
        options = [
            (None, *(name for name in placed if self.symbols[name] == letter)) for letter in word
        ]
        best = (False,) * (len(word) - 1)
        for assignment in product(*options):
            selected = [name for name in assignment if name is not None]
            if len(selected) < 2 or len(set(selected)) != len(selected):
                continue
            positions = [entities[name]["position"] for name in selected]
            if any(a[1] >= b[1] for a, b in zip(positions, positions[1:])):
                continue
            if (
                max(p[0] for p in positions) - min(p[0] for p in positions)
                > self.config.alignment_tolerance_m
            ):
                continue
            row_x = positions[0][0]
            pairs = []
            for first, second in zip(assignment, assignment[1:]):
                valid = first is not None and second is not None
                if valid:
                    a, b = entities[first], entities[second]
                    gap = (
                        b["position"][1]
                        - a["position"][1]
                        - sum(abs(a["rotation"][1][k]) * a["half_size"][k] for k in range(3))
                        - sum(abs(b["rotation"][1][k]) * b["half_size"][k] for k in range(3))
                    )
                    valid = self.config.gap_range_m[0] <= gap <= self.config.gap_range_m[1]
                    valid = valid and not any(
                        a["position"][1] < entities[name]["position"][1] < b["position"][1]
                        and abs(entities[name]["position"][0] - row_x)
                        <= self.config.alignment_tolerance_m
                        for name in placed
                    )
                pairs.append(bool(valid))
            if sum(pairs) > sum(best):
                best = tuple(pairs)
        return best

    def check_subtasks(self, state):
        placed = self._placed_names(state)
        self.placed_letter_ids.update(placed)
        collected = len(self.progress(state, placed_names=tuple(self.placed_letter_ids)))
        pairs = self.partial_word_pairs(state, placed)
        ready = self.word_ready(state, placed_names=placed)
        now = state["sim_time_s"]
        self.since = (now if self.since is None else self.since) if ready else None
        complete = self.since is not None and now - self.since >= self.config.required_dwell_s
        self._score_metrics = {"completed": len(self.progress(state, placed_names=placed))}
        return {
            **{f"letter_{i}": collected > i for i in range(len(self.config.target_word))},
            **{f"pair_{i}": passed for i, passed in enumerate(pairs)},
            "native": complete,
        }, ""

    def verify(self, state, checked):
        checks, _ = checked
        if checks["native"]:
            return TaskStatus.SUCCESS, "word_assembled_on_table"
        return TaskStatus.RUNNING, ""

    def video_labels(self, state):
        placed = self._placed_names(state)
        progress = self.progress(state, placed_names=placed)
        return (
            f"Spell {self.config.target_word} on the table | t={state['sim_time_s']:.1f}s",
            f"Collected: {' '.join(progress)} ({len(progress)}/{len(self.config.target_word)})"
            f" | Aligned word: {self.word_ready(state, placed_names=placed)}",
        )
