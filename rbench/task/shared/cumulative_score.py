"""Episode subtask credit retained until the next reset."""

from rbench.task.base import TaskStatus


class CumulativeSubtaskScore:
    def reset_scores(self):
        self._achieved_subtasks = set()
        self._score_metrics = {}

    def record_achieved_subtasks(self, subtasks):
        self._achieved_subtasks.update(
            key for key, passed in subtasks.items() if passed and key != "native"
        )

    def calculate_score(self, subtasks, status):
        if not hasattr(self, "_achieved_subtasks"):
            self._achieved_subtasks = set()
        self.record_achieved_subtasks(subtasks)
        achieved = self._achieved_subtasks
        complete = status == TaskStatus.SUCCESS
        points = {
            key: weight if (complete if key == "native" else key in achieved) else 0
            for key, weight in self.subtask_weights.items()
        }
        subtotal = sum(points.values())
        score = 100 if complete else min(subtotal, 99)
        metrics = dict(self._score_metrics)
        metrics.update({f"current_subtask_{key}": bool(value) for key, value in subtasks.items()})
        metrics.update(
            {f"subtask_{key}": complete if key == "native" else key in achieved for key in points}
        )
        metrics.update({f"score_{key}": value for key, value in points.items()})
        metrics["score_completion_adjustment"] = score - subtotal
        return score, metrics
