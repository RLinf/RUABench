"""Two arms inspect four hidden digits and deliver the maximum three-digit number."""

from ruabench.core.language import instruction_template
from ruabench.core.state import contact_forces_by_arm, grasping_arm_ids
from ruabench.task.base import TaskResult, TaskStatus
from ruabench.task.family.target_selection.build_largest_number.task import DigitArrangementTask
from ruabench.task.shared.rules import RuleInstance, digit_readable, item_resting
from ruabench.task.shared.scoring import weighted_score


class Task(DigitArrangementTask):
    task_id = "W-U15-DUAL"
    measure_arm_contacts = True
    run_to_task_terminal = True
    subtask_weights = {"revealed": 20, "selected": 15, "positions": 45, "success": 20}
    instruction = instruction_template("W-U15-DUAL")

    def sample_episode(self, seed):
        super().sample_episode(seed)
        labels = self.instance["labels"]
        self.unused_tile = f"part{min(range(len(labels)), key=lambda i: int(labels[i]))}"

    @staticmethod
    def _released(tile):
        force = tile.get("contact_force_n") or {}
        if tile.get("grasped", False) or grasping_arm_ids(tile):
            return False
        if (
            max(
                force.get("robot_n", 0.0),
                force.get("left_finger_n", 0.0),
                force.get("right_finger_n", 0.0),
            )
            >= 0.08
        ):
            return False
        for row in contact_forces_by_arm(tile).values():
            if max((row or {}).get(k, 0.0) for k in ("left_finger_n", "right_finger_n")) >= 0.08:
                return False
        return True

    def _spare_supported(self, state):
        spare = state["entities"][self.unused_tile]
        vectors = spare.get("support_contact_force_w", {})
        table_z = sum(vectors.get(k, (0, 0, 0))[2] for k in ("table_support", "table_slab_support"))
        sup = spare.get("support_contact_n") or {}
        table_n = max(table_z, sup.get("table_support", 0.0), sup.get("table_slab_support", 0.0))
        return self._released(spare) and (
            table_n > 0.01 or abs(spare["position"][2] - 0.82) < 0.025
        )

    def scoring_seat(self, state, item_id, slot_index):
        binding = self.bindings[slot_index]
        return item_resting(state, item_id, binding) and digit_readable(state, item_id)

    def evaluate(self, state):
        if self.outcome is not None:
            return self.outcome
        score_state = {**state, "rule": {**state["rule"], "labels": self.instance["labels"]}}
        result, arrangement = self.evaluate_placements(score_state, score_failure_frame=True)
        result = self._tile_loss(state) or result

        tile_count = len(self.instance["labels"])
        if result.status == TaskStatus.SUCCESS and (
            len(self.revealed) < tile_count or not self._spare_supported(state)
        ):
            result = TaskResult(
                TaskStatus.RUNNING,
                metrics={
                    **result.metrics,
                    "unused_tile_on_table": self._spare_supported(state),
                    "revealed_tiles": len(self.revealed),
                },
            )

        expected = {slot: item for item, slot in RuleInstance.solve(self.instance)}
        selected = set(arrangement.values()).intersection(expected.values())
        correct = {slot for slot, item in expected.items() if arrangement.get(slot) == item}
        weights = self.subtask_weights
        score, points = weighted_score(
            result.status,
            weights,
            {
                "revealed": len(self.revealed) == tile_count,
                "selected": len(selected) == len(expected),
                "positions": len(correct) == len(expected),
                "success": result.status == TaskStatus.SUCCESS,
            },
            {
                "revealed": weights["revealed"] * len(self.revealed) // tile_count,
                "selected": weights["selected"] * len(selected) // len(expected),
                "positions": weights["positions"] * len(correct) // len(expected),
            },
        )
        details = dict(result.metrics)
        for i in range(tile_count):
            details[f"part{i}_revealed"] = f"part{i}" in self.revealed
            details[f"part{i}_selected"] = i in selected
        for slot in expected:
            details[f"slot{slot}_item_index"] = arrangement.get(slot, -1)
            details[f"slot{slot}_correct"] = slot in correct
        scored = TaskResult(result.status, result.reason, {**details, **points}, score)
        if scored.status != TaskStatus.RUNNING:
            self.outcome = scored
        return scored
