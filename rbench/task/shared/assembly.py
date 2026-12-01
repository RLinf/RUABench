from math import cos, isfinite, sqrt
from typing import ClassVar

from rbench.env.scene.scene_types import JointVelocityCommand
from rbench.task.base import BaseTask as BaseTask
from rbench.task.base import TaskResult as TaskResult
from rbench.task.base import TaskStatus as TaskStatus
from rbench.task.base import _copy_state_fields

__all__ = [
    "AssemblyTask",
    "assembly_seated",
    "touching",
    "touching_any",
    "touching_paths",
]


def touching(state, first, second):

    def matches(path, prefix):
        return path == prefix or path.startswith(prefix + "/")

    return any(
        (matches(a, first) and matches(b, second)) or (matches(b, first) and matches(a, second))
        for a, b in state.get("contact_pairs", ())
    )


def touching_any(state, first_paths, second):
    """Match any first path against one second path in a single contact scan."""
    candidates = tuple(path + "/" for path in first_paths)
    second_descendant = second + "/"
    for a, b in state.get("contact_pairs", ()):
        if b == second or b.startswith(second_descendant):
            if (a + "/").startswith(candidates):
                return True
        if a == second or a.startswith(second_descendant):
            if (b + "/").startswith(candidates):
                return True
    return False


def touching_paths(state, first_paths, second):
    """Return first paths touching one second path, in the original order."""
    descendants = second + "/"
    opposite = set()
    for a, b in state.get("contact_pairs", ()):
        if b == second or b.startswith(descendants):
            opposite.add(a)
        if a == second or a.startswith(descendants):
            opposite.add(b)
    return [
        path
        for path in first_paths
        if any(other == path or other.startswith(path + "/") for other in opposite)
    ]


def assembly_seated(state, i, j, *, z_bounds=None, xy_limits_m=(0.045, 0.038)):
    a = state["assembly"]
    item, slot = state["entities"][f"part{i}"], state["entities"][a["slots"][j]["entity_id"]]
    dx, dy, dz = (item["position"][k] - slot["position"][k] for k in range(3))
    if not (abs(dx) < xy_limits_m[0] and abs(dy) < xy_limits_m[1]):
        return False
    dynamic_bounds = callable(z_bounds)
    if not dynamic_bounds:
        if z_bounds is None:
            z_bounds = (0.004, 0.050) if a["kind"] == "nesting" else (0.012, 0.042)
        low, high = z_bounds
        if not low < dz < high:
            return False

    path = a["paths"][f"part{i}"]
    floor = a["paths"][a["slots"][j]["entity_id"]] + "/" + a["slots"][j]["floor_part"]
    support = touching(state, path, floor)
    orientation = True
    if a["kind"] == "nesting":
        if i > 0:
            previous = state["entities"][f"part{i - 1}"]
            support = support or touching(state, path, a["paths"][f"part{i - 1}"])
            orientation = (
                item["position"][2] > previous["position"][2] + 0.003
                and item["rotation"][2][2] > 0.97
            )
    elif a["kind"] == "keyed":
        yaw = a["slots"][j]["yaw_rad"]
        from math import sin

        alignment = item["rotation"][0][0] * cos(yaw) + item["rotation"][1][0] * sin(yaw)
        orientation = alignment > cos(0.12) and item["rotation"][2][2] > 0.98
    speed = sqrt(sum((item["link_velocity"][k] - slot["velocity"][k]) ** 2 for k in range(3)))
    if not (
        support and not touching(state, path, a["robot_path"]) and speed < 0.05 and orientation
    ):
        return False
    if dynamic_bounds:
        # Resolve the exact asset support height only after physical seating is possible.
        low, high = z_bounds()
        return low < dz < high
    return True


class AssemblyTask(BaseTask):
    def expert_targets(self, selector, state, completed, context):
        if selector != "assembly":
            return super().expert_targets(selector, state, completed, context)
        return [
            dict(
                key=f"{i}:{j}",
                object_id=f"part{i}",
                target_id=state["assembly"]["slots"][j]["entity_id"],
                i=i,
                j=j,
            )
            for i, j in state["assembly"]["goals"]
        ], True

    def expert_condition(self, name, state, context, condition):
        if name == "assembly_seated":
            return assembly_seated(state, condition["i"], condition["j"])
        return super().expert_condition(name, state, context, condition)

    def expert_target(self, name, state, context, step):
        if name == "nesting_support":
            from copy import deepcopy

            target = deepcopy(state["entities"][step["target_id"]])
            i = int(step["object_id"][4:])
            if i > 0:
                previous = state["entities"][f"part{i - 1}"]
                target["position"] = [*previous["position"][:2], target["position"][2]]
                target["floor_z"] = (
                    previous["position"][2] + 0.016 - step["settings"]["placement_root_height_m"]
                )
            return target
        return super().expert_target(name, state, context, step)

    config_fields = frozenset(
        (
            "assembly_kind",
            "carrier_speed_m_s",
            "departure_y_m",
            "entities",
            "pickup_jitter_m",
            "required_dwell_s",
            "start_after_s",
            "timeout_s",
        )
    )
    kind_choices: ClassVar[set[str]] = {"nesting", "tools", "keyed"}
    object_loss_z_m: ClassVar[float | None] = 0.65

    def validate_config(self):
        super().validate_config()
        departure_y = self.config.departure_y_m
        if (
            self.config.assembly_kind not in self.kind_choices
            or (departure_y is not None and not isfinite(departure_y))
            or any(
                not isfinite(v)
                for v in (
                    self.config.carrier_speed_m_s,
                    self.config.start_after_s,
                )
            )
            or not 0 < self.config.carrier_speed_m_s <= 0.05
            or self.config.start_after_s < 0
        ):
            raise ValueError("invalid assembly kind or carrier timing")

    def sample_episode(self, seed):
        self.begin_episode(seed)

    def __init__(self, config):
        self.config = config
        self._sample_initial_episode()

    def _set_entities(self, entities, slots, goals, items, seed):
        self.definitions = tuple(entities)
        self.slots, self.goals, self.items = slots, goals, items
        self.paths = {
            e.entity_id: (e.prim_path or "/World/Objects/" + e.entity_id)
            + ("/moving" if e.role == "mechanism" else "")
            for e in self.definitions
            if e.role != "robot"
        }
        self.robot_path = next(
            (e.prim_path or "/World/Robot" for e in self.definitions if e.role == "robot"),
            "/World/Robot",
        )
        self.sampled = dict(assembly_kind=self.config.assembly_kind, seed=seed)
        self.since, self.completed, self.current, self.accepted = {}, {}, {}, {}
        self.outcome, self.last_speed = None, None

    def build_scene(self, builder):
        for entity in self.definitions:
            builder.add(entity)

    def reset(self, context, rng):
        # Scene bindings may reuse shared workcell colliders under a different USD path.
        # Publish the actual paths before predicates inspect contact pairs.
        for name, entity in getattr(context, "entity_specs", {}).items():
            if name in self.paths:
                self.paths[name] = (entity.prim_path or "/World/Objects/" + name) + (
                    "/moving" if entity.role == "mechanism" else ""
                )
        self.since.clear()
        self.completed.clear()
        self.current.clear()
        self.accepted.clear()
        self.outcome, self.last_speed = None, None
        for e in self.definitions:
            if e.role in {"movable", "mechanism"}:
                if e.role == "mechanism" and "world_axis" in e.parameters:
                    context.set_initial_pose(
                        e.entity_id, e.position, e.parameters["initial_orientation_wxyz"]
                    )
                else:
                    context.set_initial_pose(e.entity_id, e.position)

    def update(self, state, dt):
        speed = (
            self.config.carrier_speed_m_s
            if state["sim_time_s"] >= self.config.start_after_s
            else 0.0
        )
        if speed == self.last_speed:
            return ()
        self.last_speed = speed
        return tuple(JointVelocityCommand(b["entity_id"], speed) for b in self.slots if b["moving"])

    def evaluate(self, state, *, placement_checks=None):
        if self.outcome:
            return self.outcome
        stable, failure = self._check_placement_progress(state, placement_checks=placement_checks)
        if failure:
            self.outcome = TaskResult(TaskStatus.FAILURE, failure)
        elif all(stable.values()) and self.completion_ready(state):
            self.outcome = TaskResult(TaskStatus.SUCCESS, "assembly_complete")
        return self.outcome or TaskResult(TaskStatus.RUNNING)

    def _check_placement_progress(self, state, *, placement_checks=None):
        """Advance placement timers once, returning checks up to the first failure."""
        now = state["sim_time_s"]
        stable_by_goal = {}
        object_loss_z = self.object_loss_z_m
        if object_loss_z is not None and any(
            state["entities"][f"part{i}"]["position"][2] < object_loss_z
            for i in self.critical_items()
        ):
            return stable_by_goal, "object_lost"
        departure_y = self.config.departure_y_m
        for i, j in self.active_goals(state):
            key = f"part_{i}_slot_{j}"
            if placement_checks is not None and (i, j) in placement_checks:
                good = placement_checks[i, j]
            else:
                good = self.placement_good(state, i, j)
            self.current[key] = good
            if good:
                self.since.setdefault(key, now)
            else:
                self.since.pop(key, None)
            stable = self._placement_stable(key, now)
            stable_by_goal[i, j] = stable
            if stable:
                self.completed.setdefault(key, now)
            if departure_y is not None:
                if not stable and self.source_departed(state, i):
                    return stable_by_goal, "missed_window"
                destination = self.slots[j]
                departed = (
                    destination["moving"]
                    and state["entities"][destination["entity_id"]]["position"][1] > departure_y
                )
                if departed and key not in self.accepted:
                    if not stable:
                        return stable_by_goal, "missed_window"
                    self.accepted[key] = now
        return stable_by_goal, ""

    def _placement_stable(self, key, now):
        return self.current.get(key, False) and (
            now - self.since[key] >= self.config.required_dwell_s - 1e-8
        )

    def source_departed(self, state, i):
        if i >= len(self.slots) or not self.slots[i].get("source", False):
            return False
        source = self.slots[i]["entity_id"]
        return state["entities"][source]["position"][1] > self.config.departure_y_m and touching(
            state, self.paths[f"part{i}"], self.paths[source] + "/body_floor"
        )

    def active_goals(self, state):
        return self.goals

    def critical_items(self):
        return {i for i, _ in self.goals}

    def placement_good(self, state, i, j):
        return assembly_seated(state, i, j)

    def completion_ready(self, state):
        return True

    def state_fields(self):
        return dict(
            assembly=dict(
                kind=self.config.assembly_kind,
                slots=_copy_state_fields(self.slots),
                goals=list(self.goals),
                items=list(self.items),
                paths=dict(self.paths),
                robot_path=self.robot_path,
            ),
            assembly_progress=dict(
                current=dict(self.current),
                completed=dict(self.completed),
                accepted=dict(self.accepted),
            ),
        )

    def video_labels(self, state):
        progress = state["assembly_progress"]
        return (
            f"{self.task_id} | t={state['sim_time_s']:.2f}s | {self.config.assembly_kind}",
            f"已稳定 {len(progress['completed'])}/{len(self.goals)} | 当前真实接触 {sum(progress['current'].values())}/{len(self.goals)} | 离手稳定0.5秒",
        )
