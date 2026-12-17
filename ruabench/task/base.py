from abc import ABC, abstractmethod
from dataclasses import replace
from random import Random
from typing import (
    TYPE_CHECKING,
    Any,
    Mapping,
)

from omegaconf import DictConfig, OmegaConf

from ruabench.core.config import as_float
from ruabench.core.task_contract import (
    EntityState,
    FrameProcessor,
    SubstepEventHook,
    SubstepHook,
    SubtaskChecks,
    TaskCapabilities,
    TaskContract,
    TaskResetContext,
    TaskResult,
    TaskState,
    TaskStatus,
    VisualHook,
    copy_state_fields,
    task_contract,
)
from ruabench.env.scene.scene_types import configured_entities
from ruabench.task.shared.dwell import continuous_hold

# Kept for runtime consumers until their state-copy imports are migrated.
_copy_state_fields = copy_state_fields

__all__ = [
    "BaseTask",
    "ContinuousTask",
    "EntityState",
    "FrameProcessor",
    "SubstepEventHook",
    "SubstepHook",
    "SubtaskChecks",
    "TaskCapabilities",
    "TaskContract",
    "TaskResetContext",
    "TaskResult",
    "TaskState",
    "TaskStatus",
    "VisualHook",
    "copy_state_fields",
    "task_contract",
]

if TYPE_CHECKING:
    from ruabench.env.scene.scene_types import SceneBuilder


class BaseTask(TaskContract, ABC):
    task_id: "str"
    instruction: "str"
    config: "DictConfig"

    @property
    def instructions(self) -> tuple[str, ...]:
        """Equivalent commands for this episode's public goal and behaviour."""
        from ruabench.core.language import task_language

        return task_language(self).instructions

    @property
    def description(self) -> str:
        """Agent-facing task context, without fixed process timings."""
        from ruabench.core.language import task_language

        return task_language(self).description

    def validate_config(self):
        """Validate shared duration; task families own their own parameters."""
        if (
            unknown := set(self.config)
            - self.config_fields
            - {"asset_overrides", "_random_state", "background_clutter"}
        ):
            raise ValueError(f"Unknown task fields: {sorted(unknown)}")
        for name in ("required_dwell_s", "timeout_s"):
            if name in self.config:
                try:
                    as_float(self.config[name], name, positive=True)
                except ValueError:
                    raise ValueError(f"{name} must be positive and finite") from None

    def scene_spec(self):
        from ruabench.env.scene.scene_types import SceneBuilder, SceneSpec

        builder = SceneBuilder()
        self.build_scene(builder)
        from ruabench.env.scene.assets import apply_asset_overrides

        config = getattr(self, "config", None)
        selections = config.get("asset_overrides", ()) if config is not None else ()
        entities = apply_asset_overrides(builder.entities, selections)
        clutter = self.background_clutter_spec()
        if clutter:
            from ruabench.task.shared.background_clutter import sample_background_clutter

            seed = getattr(self, "episode_seed", getattr(self, "sampled", {}).get("seed"))
            if seed is None:
                raise ValueError(
                    "background clutter requires sample_episode(seed) before scene_spec"
                )
            clutter_task_id = getattr(self, "background_clutter_reference_id", self.task_id)
            entities, record = sample_background_clutter(
                entities, clutter, seed, clutter_task_id, dual_arm=clutter_task_id != self.task_id
            )
            if not hasattr(self, "sampled"):
                self.sampled = {}
            self.sampled["background_clutter"] = record
        return SceneSpec(
            entities,
            dict(getattr(self, "sampled", {})),
            self.task_id,
            rays=builder.rays,
        )

    def background_clutter_spec(self):
        config = getattr(self, "config", None)
        return config.get("background_clutter") if config is not None else None

    @property
    def configured_seed(self):
        return self.config.get("_random_state", {}).get("seed", 0)

    def begin_episode(self, seed):
        from ruabench.task.shared.sampling import episode_random

        self.__dict__.pop("_episode_language", None)
        if "_language_original_instruction" in self.__dict__:
            self.instruction = self.__dict__.pop("_language_original_instruction")
        self.episode_seed = seed
        self.rng = episode_random(seed, self.config.get("_random_state"))

    def sample_episode(self, seed: "int") -> "None":
        self.begin_episode(seed)

    def _sample_initial_episode(self):
        seed = self.configured_seed
        self.sample_episode(seed)
        self._initial_episode_seed = seed

    def state_fields(self) -> "Mapping[str, Any]":
        return {}

    @abstractmethod
    def build_scene(self, builder: "SceneBuilder") -> "None":
        pass

    @abstractmethod
    def reset(self, context: "TaskResetContext", rng: "Random") -> "None":
        pass

    def update(self, state: "TaskState", dt: "float") -> "tuple[Any, ...]":
        return ()

    def check_subtasks(self, state: "TaskState") -> SubtaskChecks:
        """Check this step once and return pass flags and an optional failure reason."""
        return {}, ""

    def verify(self, state: "TaskState", checked: SubtaskChecks) -> tuple[TaskStatus, str]:
        """Return the task status and reason from the existing checks."""
        raise NotImplementedError("implement verify() or override evaluate()")

    def calculate_score(
        self, subtasks: Mapping[str, bool], status: TaskStatus
    ) -> tuple[int, Mapping[str, float]]:
        """Return the integer episode score and its reporting details."""
        return (100 if status == TaskStatus.SUCCESS else 0), {}

    def evaluate(self, state: "TaskState") -> "TaskResult":
        """Evaluate the current simulation state and return one task result."""
        checked = self.check_subtasks(state)
        subtasks, _ = checked
        status, reason = self.verify(state, checked)
        score, metrics = self.calculate_score(subtasks, status)
        return TaskResult(status, reason, metrics=metrics, score=score)


class ContinuousTask(BaseTask):
    sample_asset_choices = False

    config_fields = frozenset({"entities", "required_dwell_s", "timeout_s", "position_jitter_m"})

    def __init__(self, config):
        self.config = config
        self._sample_initial_episode()

    def sample_episode(self, seed):
        super().sample_episode(seed)
        declarations = OmegaConf.to_container(self.config.entities, resolve=True)
        selected = {}
        for index, declaration in enumerate(declarations):
            choices = (
                declaration["parameters"].pop("asset_choices", ())
                if self.sample_asset_choices
                else ()
            )
            if choices:
                allowed = [
                    c
                    for c in choices
                    if self.asset_choice_compatible(declaration["entity_id"], c, selected)
                ]
                if not allowed:
                    raise ValueError("no compatible asset remains for " + declaration["entity_id"])
                chosen = self.rng.choice(allowed)
                declarations[index] = {
                    **declaration,
                    "asset_id": chosen["asset_id"],
                    "parameters": chosen["parameters"],
                }
                selected[declaration["entity_id"]] = {
                    "asset_id": chosen["asset_id"],
                    "usd_path": chosen["parameters"].get("usd_path"),
                }
        self.definitions = configured_entities(self.task_id, declarations)
        jitter = self.config.get("position_jitter_m", {})
        self.definitions = tuple(
            replace(
                e,
                position=tuple(
                    e.position[i]
                    + self.rng.uniform(-jitter[e.entity_id][i], jitter[e.entity_id][i])
                    for i in range(3)
                ),
            )
            if e.entity_id in jitter
            else e
            for e in self.definitions
        )
        self.origins = {e.entity_id: e.position for e in self.definitions}
        self.sampled = {"seed": seed}
        if selected:
            self.sampled["selected_assets"] = selected
        self.sampled["jittered_positions"] = {
            e.entity_id: list(e.position) for e in self.definitions if e.entity_id in jitter
        }
        self.since = None
        self.process = {}
        self.reset_state()

    def asset_choice_compatible(self, entity_id, choice, selected):
        """Optional task-level constraints on independently sampled entity pools."""
        return True

    def reset_state(self):
        pass

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)

    def reset(self, context, rng):
        self.since = None
        self.reset_state()
        for entity in self.definitions:
            if entity.role in {"movable", "movable_container", "mechanism"}:
                context.set_initial_pose(
                    entity.entity_id,
                    entity.position,
                    entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )

    def state_fields(self):
        return {"process": dict(self.process)}

    def held_success(self, state, ready, reason, metrics=None):
        self.since, complete = continuous_hold(
            self.since, state["sim_time_s"], ready, self.config.required_dwell_s
        )
        status = TaskStatus.SUCCESS if complete else TaskStatus.RUNNING
        return TaskResult(status, reason if complete else "", metrics or {})
