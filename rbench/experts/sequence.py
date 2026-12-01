"""A single YAML sequence runner; skills own operations, tasks expose read-only queries."""

from copy import deepcopy
from dataclasses import replace
from math import isfinite, pi

from rbench.experts.base import Decision, ExpertStepUnavailable


def validate_recipe(specification, entities=None):
    """Reject ambiguous recipes at the YAML boundary, before starting Isaac."""
    if (
        set(specification) - {"steps"}
        or not isinstance(specification.get("steps"), list)
        or not specification["steps"]
    ):
        raise ValueError("expert requires nonempty steps")
    common = {"skill", "robot_id", "timeout_s", "until"}
    fields = {
        "grasp": {
            "object_id",
            "settings",
            "settings_by_object",
            "support_id",
            "before_lift",
            "contacts",
        },
        "place": {
            "object_id",
            "target_id",
            "settings",
            "settings_by_object",
            "placement_goal",
            "release_when",
            "contacts",
            "target_query",
        },
        "handle": {
            "target_id",
            "operation",
            "threshold_m",
            "settings",
            "keep_grasp",
            "continue_grasp",
        },
        "press": {"target_id", "settings"},
        "slow_press": {"target_id", "settings"},
        "turn_handle": {
            "target_id",
            "angle_rad",
            "settings",
            "target_query",
            "continue_grasp",
            "keep_grasp",
            "contacts",
        },
        "set_gripper": {"width_m", "object_id", "gripper_closing_effort_n"},
        "wait": {"condition", "position_m", "target_id", "height_m", "grip", "object_id"},
        "move": {
            "require_motion_complete",
            "time_scale",
            "keep_orientation",
            "orientation_wxyz",
            "goal",
            "position_m",
            "target_id",
            "target_query",
            "offset_m",
            "height_m",
            "tolerance_m",
            "grip",
            "object_id",
            "reference",
            "upright",
            "yaw_rad",
            "contacts",
            "linear_axis",
        },
        "move_object": {
            "require_motion_complete",
            "hold_at_target_until_ready",
            "gripper_closing_effort_n",
            "object_id",
            "position_m",
            "target_id",
            "target_query",
            "offset_m",
            "height_m",
            "tolerance_m",
            "orientation_tolerance_rad",
            "orientation_path_tolerance_rad",
            "path_position_cost_scale",
            "trajectory_completion_dwell_s",
            "measured_pose_feedback",
            "object_pose_recovery",
            "settle_recovery",
            "time_scale",
            "yaw_rad",
            "orientation_wxyz",
            "contacts",
            "predict_target",
            "linear_axis",
            "linear_speed_m_s",
        },
        "seat": {
            "object_id",
            "target_id",
            "target_query",
            "offset_m",
            "height_m",
            "tolerance_m",
            "yaw_rad",
            "orientation_wxyz",
            "contacts",
            "predict_target",
        },
        "shake": {"object_id", "center_m", "amplitude_m", "angular_speed_rad_s"},
        "pour": {
            "object_id",
            "target_id",
            "feature_points_m",
            "feature_query",
            "tilt_rad",
            "tilt_axis",
            "height_m",
        },
    }

    def inspect(steps, held=None):
        for step in steps:
            if "repeat" in step:
                if set(step) != {"repeat"}:
                    raise ValueError("repeat is a separate sequence group")
                repeat = step["repeat"]
                if (
                    set(repeat) - {"steps", "targets", "selector"}
                    or not repeat.get("steps")
                    or ("targets" in repeat) == ("selector" in repeat)
                ):
                    raise ValueError("repeat requires steps and exactly one target source")
                inspect(repeat["steps"])
                continue
            kind = step.get("skill")
            if kind not in SKILLS:
                raise ValueError(f"unknown skill: {kind}")
            if set(step) - common - fields[kind]:
                raise ValueError(
                    f"unknown {kind} skill fields: {sorted(set(step) - common - fields[kind])}"
                )
            if (
                "require_motion_complete" in step
                and type(step["require_motion_complete"]) is not bool
            ):
                raise ValueError("require_motion_complete must be boolean")
            if kind == "move" and "orientation_wxyz" in step:
                from rbench.motion.types import Pose

                Pose((0, 0, 0), tuple(step["orientation_wxyz"]))
            if step.get("timeout_s", 1) <= 0:
                raise ValueError("skill timeout must be positive")
            effort = step.get("gripper_closing_effort_n")
            if effort is not None and (type(effort) not in (int, float) or not 0 <= effort <= 20):
                raise ValueError("gripper_closing_effort_n must be finite and in [0, 20]")
            if (
                "orientation_tolerance_rad" in step
                and not 0 < step["orientation_tolerance_rad"] <= pi
            ):
                raise ValueError("orientation_tolerance_rad must be in (0, pi]")
            scale = step.get("time_scale", 1)
            if type(scale) not in (int, float) or not 1 <= scale <= 5:
                raise ValueError("time_scale must be finite and within [1, 5]")
            guard = step.get("orientation_path_tolerance_rad")
            if guard is not None and (type(guard) not in (int, float) or not 0 < guard < pi / 2):
                raise ValueError("orientation_path_tolerance_rad must be finite and in (0, pi/2)")
            speed = step.get("linear_speed_m_s")
            if speed is not None and (
                type(speed) not in (int, float)
                or not isfinite(speed)
                or speed <= 0
                or step.get("linear_axis") is None
            ):
                raise ValueError("linear_speed_m_s requires a positive finite speed and axis")
            position_cost = step.get("path_position_cost_scale", 0)
            if type(position_cost) not in (int, float) or not 0 <= position_cost < float("inf"):
                raise ValueError("path_position_cost_scale must be finite and nonnegative")
            completion_dwell = step.get("trajectory_completion_dwell_s", 0)
            if (
                type(completion_dwell) not in (int, float)
                or not 0 <= completion_dwell < float("inf")
                or (completion_dwell > 0 and not step.get("object_pose_recovery", False))
            ):
                raise ValueError(
                    "trajectory_completion_dwell_s requires object_pose_recovery and a finite nonnegative dwell"
                )
            if step.get("linear_axis") not in {None, "x", "y", "z"}:
                raise ValueError("linear_axis must be x, y or z")
            if kind == "move":
                from rbench.experts.movement import validate_move_time_scale

                validate_move_time_scale(step)
            if kind == "grasp":
                if held is not None:
                    raise ValueError("cannot grasp while already holding an object")
                held = step["object_id"]
            elif kind == "set_gripper" and step.get("object_id") is not None:
                if held is not None and held != step["object_id"]:
                    raise ValueError("cannot clamp a different object while holding one")
                held = step["object_id"]
            elif kind == "place":
                if held != step["object_id"]:
                    raise ValueError("place requires the previously grasped object")
                held = None
                step["target_id"]
            elif kind == "turn_handle":
                if step.get("continue_grasp") and held != step["target_id"]:
                    raise ValueError("continued turn requires the previously grasped object")
                if step.get("keep_grasp"):
                    if held not in (None, step["target_id"]):
                        raise ValueError("cannot turn while holding a different object")
                    held = step["target_id"]
                elif step.get("continue_grasp"):
                    held = None
            if entities is not None:
                for key in ("object_id", "target_id", "support_id", "robot_id", "ball_id"):
                    value = step.get(key)
                    if (
                        isinstance(value, str)
                        and not value.startswith("$")
                        and value not in entities
                    ):
                        raise ValueError(f"unknown entity: {value}")
            if kind in {"grasp", "place"}:
                from rbench.experts.manipulation import PickPlaceSettings

                PickPlaceSettings(**step.get("settings", {}))
                if entities is not None and any(
                    name not in entities or entities[name].role != "movable"
                    for name in step.get("settings_by_object", {})
                ):
                    raise ValueError("settings_by_object must reference goal items")
                for values in step.get("settings_by_object", {}).values():
                    PickPlaceSettings(**{**step.get("settings", {}), **values})
            elif kind == "move_object" and (
                "settle_recovery" in step or "object_pose_recovery" in step
            ):
                from rbench.experts.movement import Movement

                Movement(step, None)
            elif kind in {"handle", "turn_handle"}:
                from rbench.experts.mechanisms import HandleSettings

                HandleSettings(**step.get("settings", {}))
                if kind == "turn_handle":
                    from rbench.experts.mechanisms import HingeSkill

                    HingeSkill(
                        step["target_id"],
                        step["angle_rad"],
                        step.get("settings"),
                        keep_grasp=step.get("keep_grasp", False),
                        until=(lambda state: False) if "until" in step else None,
                    )
            elif kind == "press":
                from rbench.experts.mechanisms import PressSettings

                PressSettings(**step.get("settings", {}))
                step["until"]
            elif kind == "slow_press":
                from rbench.experts.slow_press import SlowPressSettings

                settings = step["settings"]
                if not isinstance(settings, str) or not settings.startswith("$"):
                    SlowPressSettings(**settings)
                step["until"]
            elif kind == "set_gripper":
                from rbench.motion.types import GripperGoal

                width = step["width_m"]
                if not isinstance(width, str) or not width.startswith("$"):
                    GripperGoal(step.get("robot_id", "gripper"), width)

    inspect(specification["steps"])
    return deepcopy(specification)


def bind(data, item):
    if isinstance(data, str) and data.startswith("$"):
        value = item
        for key in data[1:].split("."):
            value = value[key]
        return deepcopy(value)
    if isinstance(data, dict):
        return {key: bind(value, item) for key, value in data.items()}
    if isinstance(data, list):
        return [bind(value, item) for value in data]
    return data


def field(state, path):
    value = state
    for key in path.split("."):
        value = value[int(key)] if isinstance(value, (list, tuple)) else value[key]
    return value


class SkillSequence:
    """One active skill; repeat frames contain data, never robot or planner resources."""

    def __init__(self, specification, task=None):
        self.steps = validate_recipe(specification)["steps"]
        self.task = task
        self.phase = "pending"
        self.failure = None

    def reset(self, state):
        self.frames = [{"steps": self.steps, "index": 0, "item": {}, "done": set()}]
        self.context = {}
        self.active = None
        self.failure = None
        self.phase = "pending"
        self.condition_times = {}
        self.next_selection_s = state["sim_time_s"]

    def condition(self, condition, state):
        if condition is None:
            return False
        if "all" in condition:
            return all(self.condition(c, state) for c in condition["all"])
        if "any" in condition:
            return any(self.condition(c, state) for c in condition["any"])
        if "counter_field" in condition:
            ready = field(state, condition["counter_field"]) > self.active.counter_before
        elif "name" in condition:
            if self.task is None:
                raise ValueError("named condition requires task")
            ready = self.task.expert_condition(condition["name"], state, self.context, condition)
        elif "elapsed_s" in condition:
            ready = state["sim_time_s"] - self.active.started_s >= condition["elapsed_s"]
        else:
            value = field(state, condition["field"])
            ready = (
                ("min" not in condition or value >= condition["min"])
                and ("max" not in condition or value <= condition["max"])
                and ("equals" not in condition or value == condition["equals"])
            )
        dwell = condition.get("dwell_s", 0)
        if not dwell:
            return bool(ready)
        key = id(condition)
        if not ready:
            self.condition_times.pop(key, None)
            return False
        self.condition_times.setdefault(key, state["sim_time_s"])
        return state["sim_time_s"] - self.condition_times[key] >= dwell

    def recover_motion_failure(self, state, feedback):
        recover = getattr(self.active, "recover_motion_failure", None)
        return recover(state, feedback) if recover is not None else None

    @staticmethod
    def _failed_decision(state, decision):
        # Only an explicitly enabled additive effort needs clearing. Ordinary
        # phase-completion cancellations must keep supporting the held object.
        if (
            state.get("robot", {}).get("gripper_closing_effort_n", 0) > 0
            or (decision.gripper_closing_effort_n or 0) > 0
        ):
            return replace(decision, gripper_closing_effort_n=0.0)
        return decision

    def step(self, state, feedback):
        self.current_state = state
        if self.task is not None:
            self.task.expert_observe(state, self.context)
        if self.failure:
            return self._failed_decision(
                state, Decision("finish", reason=self.failure, status="failed")
            )
        if self.active is not None:
            if (
                self.timeout is not None
                and state["sim_time_s"] - self.active.started_s > self.timeout
            ):
                self.failure = f"{self.phase}: skill timeout"
                diagnose = getattr(self.active, "failure_diagnostics", None)
                return self._failed_decision(
                    state,
                    Decision(
                        "cancel",
                        reason=self.failure,
                        status="failed",
                        diagnostics=diagnose(state, feedback, "skill_timeout")
                        if diagnose
                        else None,
                    ),
                )
            decision = self.active.step(state, feedback)
            if decision.status == "failed":
                self.failure = f"{self.phase}: {decision.reason}"
                return self._failed_decision(state, decision)
            if decision.status != "succeeded":
                return decision
            if getattr(self.active, "keep_grasp", False):
                self.context["held_handle"] = self.active
            self.active = None
            self.condition_times.clear()
            self.frames[-1]["index"] += 1
            # Preserve explicit effort writes even when an already-open gripper
            # completes immediately and its successful decision is consumed here.
            return Decision(gripper_closing_effort_n=decision.gripper_closing_effort_n)
        while self.frames:
            frame = self.frames[-1]
            if frame["index"] == len(frame["steps"]):
                self.frames.pop()
                if self.frames:
                    parent = self.frames[-1]
                    parent["done"].add(frame["key"])
                continue
            entry = frame["steps"][frame["index"]]
            if "repeat" in entry:
                repeat = entry["repeat"]
                if "targets" in repeat:
                    targets = repeat["targets"]
                    finished = True
                else:
                    if self.task is None:
                        raise ValueError("selector requires task")
                    if state["sim_time_s"] < self.next_selection_s:
                        return Decision()
                    self.next_selection_s = state["sim_time_s"] + 0.05
                    targets, finished = self.task.expert_targets(
                        bind(repeat["selector"], frame["item"]), state, frame["done"], self.context
                    )
                candidates = [item for item in targets if item["key"] not in frame["done"]]
                if not candidates:
                    if finished:
                        frame["index"] += 1
                        frame["done"].clear()
                        continue
                    return Decision()
                item = candidates[0]
                self.frames.append(
                    {
                        "steps": repeat["steps"],
                        "index": 0,
                        "item": item,
                        "key": item["key"],
                        "done": set(),
                    }
                )
                continue
            step = bind(entry, frame["item"])
            if self.task is not None:
                try:
                    step = self.task.expert_step(step, state)
                except ExpertStepUnavailable as error:
                    self.phase = f"{len(self.frames) - 1}:{frame['index']}:{step['skill']}"
                    self.failure = f"{self.phase}: {error}"
                    return self._failed_decision(
                        state, Decision("finish", reason=self.failure, status="failed")
                    )
            self.phase = f"{len(self.frames) - 1}:{frame['index']}:{step['skill']}"
            task_skills = getattr(self.task, "expert_skills", {})
            factory = task_skills.get(step["skill"]) or SKILLS[step["skill"]]
            self.active = factory(step, self)
            self.active.reset(state)
            self.timeout = step.get("timeout_s")
            return Decision()
        self.phase = "completed"
        return Decision("finish", status="succeeded")


def manipulation(step, sequence, *, skill_type=None):
    from rbench.experts.manipulation import Manipulation

    goal = None
    if step.get("placement_goal"):
        from rbench.task.shared.predicates import Goal as Goal

        goal = Goal(**step["placement_goal"])
    settings = {
        **step.get("settings", {}),
        **step.get("settings_by_object", {}).get(step["object_id"], {}),
    }
    profile = getattr(getattr(sequence, "task", None), "expert_manipulation_settings", None)
    if profile is not None:
        settings.update(profile(step))
    until = (lambda state: sequence.condition(step["until"], state)) if "until" in step else None
    skill = (skill_type or Manipulation)(
        step["object_id"],
        step.get("target_id"),
        settings,
        operation=step["skill"],
        goal=goal,
        until=until,
    )
    skill.release_when = (
        (lambda state: sequence.condition(step["release_when"], state))
        if "release_when" in step
        else None
    )
    skill.support_ids = (step["support_id"],) if "support_id" in step else ()
    skill.retry_grasp = getattr(getattr(sequence, "task", None), "retry_grasp_candidate", None)
    skill.contacts = tuple((name, tuple(links)) for name, links in step.get("contacts", []))
    skill.before_lift = (
        (lambda state: sequence.condition(step["before_lift"], state))
        if "before_lift" in step
        else None
    )
    skill.destination = (
        (
            lambda state: sequence.task.expert_target(
                step["target_query"], state, sequence.context, {**step, "settings": settings}
            )
        )
        if "target_query" in step
        else None
    )
    return skill


def handle(step, sequence):
    from rbench.experts.mechanisms import HandleSkill
    from rbench.task.shared.predicates import Goal as Goal

    goal = Goal(
        "handle", step["operation"], target=step["target_id"], threshold_m=step.get("threshold_m")
    )
    if step.get("continue_grasp"):
        skill = sequence.context.pop("held_handle")
        skill.retarget(goal, sequence.current_state, keep_grasp=step.get("keep_grasp", False))
        skill.continuing = True
        return skill
    return HandleSkill(goal, step.get("settings"), keep_grasp=step.get("keep_grasp", False))


def press(step, sequence):
    from rbench.experts.mechanisms import PressSkill

    condition = step["until"]
    return PressSkill(
        step["target_id"],
        step.get("settings"),
        until=lambda state: sequence.condition(condition, state),
        counter_field=condition.get("counter_field"),
    )


def slow_press(step, sequence):
    from rbench.experts.slow_press import SlowPressSkill

    return SlowPressSkill(
        step["target_id"],
        step["settings"],
        until=lambda state: sequence.condition(step["until"], state),
    )


def turn_handle(step, sequence):
    from rbench.experts.mechanisms import HingeSkill

    if step.get("continue_grasp") and isinstance(sequence.context.get("held_handle"), HingeSkill):
        sequence.context.pop("held_handle")
    query = (
        (
            lambda state: sequence.task.expert_target(
                step["target_query"], state, sequence.context, step
            )
        )
        if "target_query" in step
        else None
    )
    return HingeSkill(
        step["target_id"],
        step["angle_rad"],
        step.get("settings"),
        query=query,
        continue_grasp=step.get("continue_grasp", False),
        keep_grasp=step.get("keep_grasp", False),
        until=(lambda state: sequence.condition(step["until"], state)) if "until" in step else None,
        contacts=tuple((entity, tuple(links)) for entity, links in step.get("contacts", [])),
    )


def movement(step, sequence):
    from rbench.experts.movement import Movement

    return Movement(step, sequence)


def liquid(step, sequence):
    from rbench.experts.liquid import LiquidOperation

    return LiquidOperation(step, sequence)


# Register an actual operation here. Task IDs and workflow types do not belong here.
SKILLS = {
    "grasp": manipulation,
    "place": manipulation,
    "handle": handle,
    "turn_handle": turn_handle,
    "press": press,
    "slow_press": slow_press,
    "move": movement,
    "set_gripper": movement,
    "wait": movement,
    "move_object": movement,
    "seat": movement,
    "shake": liquid,
    "pour": liquid,
}
