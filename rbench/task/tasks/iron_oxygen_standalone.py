"""Success and scoring rules for the standalone R-IRON-OXYGEN-01 task."""

from dataclasses import replace

from rbench.task.base import TaskResult, TaskStatus
from rbench.task.shared.iron_handling import IronHandlingGuard
from rbench.task.shared.scoring import reset_scoring, scored_evaluation
from rbench.task.tasks.iron_oxygen import IronOxygenTask

_DEFAULT_HANDLING = {"gauze_dwell_s": 0.3}


class StandaloneIronOxygenTask(IronOxygenTask):
    config_fields = IronOxygenTask.config_fields | {"handling_rules"}
    # Archive the refreshed jar check together with the score.
    evaluate_before_state_fields = True

    def _describe_instruction(self):
        text = super()._describe_instruction()
        if self.config.get("handling_rules", _DEFAULT_HANDLING):
            text = text.replace(
                "You can rest the holder on the ceramic-center wire gauze to free the hand for the lid. ",
                "Release and stably rest the holder on the ceramic-center wire gauze at least once. ",
            )
            text += " Open the lid separately; do not use the held wire assembly to push it open."
        return text

    def _reset_process(self):
        super()._reset_process()
        rules = self.config.get("handling_rules", _DEFAULT_HANDLING)
        self.handling = (
            IronHandlingGuard(
                next(e.parameters for e in self.definitions if e.entity_id == "stand"),
                gauze_dwell_s=rules["gauze_dwell_s"],
            )
            if rules
            else None
        )

    @reset_scoring
    def sample_episode(self, seed):
        super().sample_episode(seed)
        if self.handling is None:
            return
        fixture = next(entity for entity in self.definitions if entity.entity_id == "fixture")
        contacts = fixture.parameters.get("support_contacts", ())
        if "lid" not in contacts:
            # Add the measurement to this episode's fixture, preserving the shared recipe.
            fixture_with_lid_contact = replace(
                fixture, parameters={**fixture.parameters, "support_contacts": [*contacts, "lid"]}
            )
            self.definitions = tuple(
                fixture_with_lid_contact if entity is fixture else entity
                for entity in self.definitions
            )

    @reset_scoring
    def reset(self, context, rng):
        super().reset(context, rng)

    def update(self, state, dt):
        commands = super().update(state, dt)
        if self.handling is not None:
            self.handling.observe(state, lid_open=self.flags["lid_open"])
        return commands

    def state_fields(self):
        fields = super().state_fields()
        if self.handling is not None:
            fields["handling"] = self.handling.state_fields()
        return fields

    @scored_evaluation
    def evaluate(self, state):
        current = self.geometric_conditions(state)
        # The model has already advanced using the earlier pose. Score the ending pose.
        self.flags["in_jar"] = current["in_jar"]
        handling = self.handling
        if handling is not None:
            handling.observe(state, lid_open=current["lid_open"])

        result = super().evaluate(state)
        if handling is not None:
            metrics = {**result.metrics, "gauze_rest_completed": float(handling.gauze_completed)}
            if handling.violation is not None:
                return TaskResult(TaskStatus.FAILURE, "wire_used_to_open_lid", metrics)
            result = replace(result, metrics=metrics)
        if result.status != TaskStatus.SUCCESS:
            return result

        if state["entities"]["fixture"]["position"][2] < 0.65:
            return TaskResult(TaskStatus.FAILURE, "sample_dropped", result.metrics)
        now, deadline = state["sim_time_s"], self.config.timeout_s
        needs_rest = handling is not None and not handling.gauze_completed
        if now > deadline or (needs_rest and now >= deadline):
            return TaskResult(TaskStatus.FAILURE, "reaction_target_not_reached", result.metrics)
        if needs_rest:
            return TaskResult(TaskStatus.RUNNING, "gauze_rest_required", result.metrics)
        return result
