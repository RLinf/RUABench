"""Pure, simulation-independent task contracts and compatibility adapters."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import (
    Any,
    Callable,
    Mapping,
    NotRequired,
    Protocol,
    Sequence,
    TypedDict,
    cast,
)

from ruabench.core.config import as_int
from ruabench.core.state import copy_state_fields as copy_state_fields

__all__ = [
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
    def entity_specs(self) -> "Mapping[str, Any]": ...

    def set_initial_pose(
        self,
        entity_id: "str",
        position: "Sequence[float]",
        orientation: "Sequence[float]" = (1, 0, 0, 0),
    ) -> "None": ...

    def reset_connections(self) -> "None":
        """Restore rigid connections after all task entity poses are reset."""
        ...

    def get(self, entity_id: "str") -> "Any": ...

    def select(self, *, role: "str | None" = None) -> "tuple[Any, ...]": ...

    def set_state_reader(
        self, reader: "Callable[[Any, dict[str, Any], Mapping[str, Any]], None]"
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
        try:
            score = as_int(self.score, "task score", min_value=0, max_value=100)
        except ValueError:
            raise ValueError("task score must be an integer in [0, 100]") from None
        if self.status == TaskStatus.SUCCESS:
            score = 100
        elif score == 100:
            raise ValueError("only successful task results may score 100")
        object.__setattr__(self, "score", score)


@dataclass(frozen=True)
class TaskCapabilities:
    """Declarative boolean switches controlling runtime execution."""

    requires_scene_queries: bool = False
    measure_arm_contacts: bool = False
    use_paired_state_snapshot: bool = True
    evaluate_before_state_fields: bool = False
    run_to_task_terminal: bool = False


class SubstepHook(Protocol):
    def __call__(self, scene: Any, dt: float, /) -> None: ...


class SubstepEventHook(Protocol):
    def __call__(self, scene: Any, dt: float, sim_time_s: float, /) -> None: ...


class VisualHook(Protocol):
    def __call__(self, state: Mapping[str, Any], /) -> "Sequence[Any]": ...


class FrameProcessor(Protocol):
    def snapshot(self) -> Mapping[str, Any]: ...


class TaskContract:
    """Default declarative capabilities and hooks shared by tasks and runtime adapters."""

    requires_scene_queries: bool = False
    measure_arm_contacts: bool = False
    use_paired_state_snapshot: bool = True
    evaluate_before_state_fields: bool = False
    run_to_task_terminal: bool = False

    visual_commands_at_reset: VisualHook | None = None
    visual_commands_at_capture: VisualHook | None = None
    frame_processors: tuple[FrameProcessor, ...] = ()
    augment_snapshot: (
        Callable[[dict[str, Any], Any, tuple[float, float, float]], dict[str, Any]] | None
    ) = None
    update_from_snapshot: Callable[[TaskState, float], Sequence[Any]] | None = None
    should_cast_rays: Callable[[Mapping[str, EntityState]], bool] | None = None
    peer_motion_guard: Callable[[Any], Any] | None = None
    normalize_rebuild_entity: Callable[[Any, dict[str, Any]], dict[str, Any]] | None = None
    on_fast_reset: Callable[[Any, Any, Any], None] | None = None
    before_sim_reset: Callable[[Any], None] | None = None
    before_task_reset: Callable[[Any, Callable[[], None]], None] | None = None
    after_task_reset: Callable[[Any, Callable[[], None]], None] | None = None

    # Optional 200Hz substep force callback: (scene, physics_dt) -> None.
    # Tasks with velocity-dependent explicit BodyWrenchCommand forces override this
    # to run cheaply inside the physics substep loop without full scene snapshots.
    step_substep_forces: SubstepHook | None = None

    # Optional 200Hz post-physics substep event monitor: (scene, physics_dt, sim_time_s) -> None.
    # Tasks with sub-50ms transient events (button taps, cup touches, leak dips, etc.)
    # override this to latch events on inner substeps without building full state dicts.
    step_substep_events: SubstepEventHook | None = None

    # Opt-in observation collection for a single 2-10 step scoring batch.
    begin_score_window: Callable[[int], Any] | None = None

    sampled: Mapping[str, Any]
    _cached_world_extra: tuple[Mapping[str, Any], Mapping[str, Any]] | None = None
    _initial_episode_seed: int | None = None

    def capabilities(self) -> TaskCapabilities:
        return TaskCapabilities(
            requires_scene_queries=self.requires_scene_queries,
            measure_arm_contacts=self.measure_arm_contacts,
            use_paired_state_snapshot=self.use_paired_state_snapshot,
            evaluate_before_state_fields=self.evaluate_before_state_fields,
            run_to_task_terminal=self.run_to_task_terminal,
        )

    @property
    def has_frame_processors(self) -> bool:
        """Preserve the renderer startup guard for tasks declaring processors, even empty."""
        return "frame_processors" in vars(self) or any(
            cls is not TaskContract and "frame_processors" in vars(cls)
            for cls in type(self).__mro__
        )


class _TaskContractAdapter:
    """Supply contract defaults for lightweight tasks that do not inherit BaseTask."""

    __slots__ = ("_source",)

    def __init__(self, source: object):
        self._source = source

    def __getattr__(self, name: str) -> Any:
        try:
            return getattr(self._source, name)
        except AttributeError:
            return getattr(TaskContract, name)

    @property
    def has_frame_processors(self) -> bool:
        return hasattr(self._source, "frame_processors")

    def capabilities(self) -> TaskCapabilities:
        return TaskContract.capabilities(cast(TaskContract, self))


def task_contract(task: object) -> TaskContract:
    """Use the task directly, with a compatibility adapter only for non-TaskContract objects."""
    if isinstance(task, TaskContract):
        return task
    return cast(TaskContract, _TaskContractAdapter(task))
