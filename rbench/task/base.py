from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import StrEnum
from math import isfinite
from random import Random
from typing import TYPE_CHECKING, Any, Callable, Mapping, NotRequired, Protocol, Sequence, TypedDict

from omegaconf import DictConfig, OmegaConf

from rbench.env.scene.scene_types import configured_entities
from rbench.task.shared.predicates import supported

__all__ = [
    "BaseTask",
    "EntityState",
    "SubtaskChecks",
    "TaskResetContext",
    "TaskResult",
    "TaskState",
    "TaskStatus",
    "ContinuousTask",
]

if TYPE_CHECKING:
    from rbench.env.scene.objects import SceneObject
    from rbench.env.scene.scene_manager import SceneManager
    from rbench.env.scene.scene_types import EntitySpec, SceneBuilder


_STATE_ATOMIC_TYPES = frozenset((str, int, float, bool, bytes, type(None)))


def _copy_state_fields(value, memo=None):
    """Copy plain state containers, retaining deepcopy for all other object types."""
    kind = type(value)
    if kind in _STATE_ATOMIC_TYPES:
        return value
    if memo is None:
        memo = {}
    identity = id(value)
    if identity in memo:
        return memo[identity]
    if kind is dict:
        result = {}
        memo[identity] = result
        for key, item in value.items():
            result[_copy_state_fields(key, memo)] = _copy_state_fields(item, memo)
        return result
    if kind is tuple:
        if not value or all(type(item) in _STATE_ATOMIC_TYPES for item in value):
            return value
        result = tuple(
            item if type(item) in _STATE_ATOMIC_TYPES else _copy_state_fields(item, memo)
            for item in value
        )
        memo[identity] = result
        return result
    if kind is list:
        if not value or all(type(item) in _STATE_ATOMIC_TYPES for item in value):
            result = value.copy()
            memo[identity] = result
            return result
        result = []
        memo[identity] = result
        result.extend(
            item if type(item) in _STATE_ATOMIC_TYPES else _copy_state_fields(item, memo)
            for item in value
        )
        return result
    return deepcopy(value, memo)


class EntityState(TypedDict):
    position: "Sequence[float]"
    velocity: "Sequence[float]"
    half_size: "Sequence[float]"
    extents: "NotRequired[Sequence[float]]"
    floor_z: "NotRequired[float]"
    grasped: "NotRequired[bool]"
    contact_force_n: "NotRequired[Mapping[str, float] | None]"


class TaskState(TypedDict):
    sim_time_s: "float"
    robot: "Mapping[str, Any]"
    entities: "Mapping[str, EntityState]"


class TaskResetContext(Protocol):
    @property
    def entity_specs(self) -> "Mapping[str, EntitySpec]": ...

    def set_initial_pose(
        self,
        entity_id: "str",
        position: "Sequence[float]",
        orientation: "Sequence[float]" = (1, 0, 0, 0),
    ) -> "None": ...

    def reset_connections(self) -> "None":
        """Restore rigid connections after all task entity poses are reset."""
        ...

    def get(self, entity_id: "str") -> "SceneObject": ...

    def select(self, *, role: "str | None" = None) -> "tuple[SceneObject, ...]": ...

    def set_state_reader(
        self, reader: "Callable[[SceneManager, dict[str, Any], Mapping[str, Any]], None]"
    ) -> "None": ...


class TaskStatus(StrEnum):
    RUNNING = "running"
    SUCCESS = "success"
    FAILURE = "failure"


# Subtask pass flags and the first task-level failure found during the checks.
SubtaskChecks = tuple[Mapping[str, bool], str]


@dataclass(frozen=True)
class TaskResult:
    """Current episode score in integer points. Success earns 100."""

    status: "TaskStatus"
    reason: "str" = ""
    metrics: "Mapping[str, float]" = field(default_factory=dict)
    score: int = 0

    def __post_init__(self):
        if type(self.score) is not int or not 0 <= self.score <= 100:
            raise ValueError("task score must be an integer in [0, 100]")
        if self.status == TaskStatus.SUCCESS:
            object.__setattr__(self, "score", 100)
        elif self.score == 100:
            raise ValueError("only successful task results may score 100")


class BaseTask(ABC):
    task_id: "str"
    instruction: "str"
    config: "DictConfig"

    @property
    def instructions(self) -> tuple[str, ...]:
        """Equivalent commands for this episode's public goal and behaviour."""
        from rbench.task.language import task_language

        return task_language(self).instructions

    @property
    def description(self) -> str:
        """Agent-facing task context, without fixed process timings."""
        from rbench.task.language import task_language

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
            if name in self.config and (
                type(self.config[name]) not in (int, float)
                or not isfinite(self.config[name])
                or self.config[name] <= 0
            ):
                raise ValueError(f"{name} must be positive and finite")

    def scene_spec(self):
        from rbench.env.scene.scene_types import SceneBuilder, SceneSpec

        builder = SceneBuilder()
        self.build_scene(builder)
        from rbench.env.scene.assets import apply_asset_overrides

        config = getattr(self, "config", None)
        selections = config.get("asset_overrides", ()) if config is not None else ()
        entities = apply_asset_overrides(builder.entities, selections)
        clutter = self.background_clutter_spec()
        if clutter:
            from rbench.task.shared.background_clutter import sample_background_clutter

            seed = getattr(self, "episode_seed", getattr(self, "sampled", {}).get("seed"))
            if seed is None:
                raise ValueError(
                    "background clutter requires sample_episode(seed) before scene_spec"
                )
            entities, record = sample_background_clutter(entities, clutter, seed, self.task_id)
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

    def video_labels(self, state: "Mapping[str, Any]") -> "tuple[str, ...]":
        return ()

    @property
    def configured_seed(self):
        return self.config.get("_random_state", {}).get("seed", 0)

    def begin_episode(self, seed):
        from rbench.task.shared.sampling import episode_random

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

    def expert_step(self, step, state):
        """Resolve task-owned episode geometry before constructing a skill."""
        return step

    def expert_observe(self, state, context):
        """Update estimates from public observations; never command the world."""

    def expert_condition(self, name, state, context, condition):
        """Task-owned predicates can be reused by YAML and task evaluation."""
        if name == "placed":
            from rbench.task.shared.predicates import placed as placed

            return placed(
                state["entities"][condition["object_id"]], state["entities"][condition["target_id"]]
            )
        if name == "goal":
            from rbench.task.shared.predicates import Goal as Goal
            from rbench.task.shared.predicates import goal_satisfied as goal_satisfied

            return goal_satisfied(Goal(**condition["goal"]), state)
        raise ValueError(f"Unknown expert condition: {name}")

    def expert_targets(self, selector, state, completed, context):
        """Return target records and whether selection is finished, without moving objects."""
        raise ValueError(f"Unknown expert selector: {selector}")

    def expert_target(self, name, state, context, step):
        """Compute task-specific geometry from the current observation."""
        raise ValueError(f"Unknown expert target: {name}")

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

    def expert_condition(self, name, state, context, condition):
        if name == "supported":
            return supported(
                state,
                condition["object_id"],
                condition["target_id"],
                radius=condition.get("radius_m", 0.06),
                height=condition.get("height_m", 0.14),
            )
        return super().expert_condition(name, state, context, condition)

    def held_success(self, state, ready, reason, metrics=None):
        now = state["sim_time_s"]
        self.since = (now if self.since is None else self.since) if ready else None
        status = (
            TaskStatus.SUCCESS
            if self.since is not None and now - self.since >= self.config.required_dwell_s
            else TaskStatus.RUNNING
        )
        return TaskResult(status, reason if status == TaskStatus.SUCCESS else "", metrics or {})
