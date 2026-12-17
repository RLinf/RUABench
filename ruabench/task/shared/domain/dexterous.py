"""Shared plumbing for the DX dexterous-hand tasks: hand contact, poses and latched results."""

from math import isfinite, sqrt

from ruabench.core.config import as_float
from ruabench.core.layout import Region2D
from ruabench.env.scene.scene_types import configured_entities
from ruabench.task.base import BaseTask, TaskResult, TaskStatus


def torricelli_horizontal_range(head_m: float, drop_height_m: float) -> float:
    """Horizontal range R(h) = 2 * sqrt(h * H_drop) for a horizontal jet."""
    if head_m <= 0.0 or drop_height_m <= 0.0:
        return 0.0
    return 2.0 * sqrt(head_m * drop_height_m)


def sample_xy_jitter(rng, jitter):
    """Draw X then Y from symmetric offset bounds, including zero-width bounds."""
    x, y = float(jitter[0]), float(jitter[1])
    if isfinite(x) and isfinite(y) and x >= 0.0 and y >= 0.0:
        return Region2D(-x, x, -y, y).sample_xy(rng)
    # Preserve the legacy uniform behavior for reversed or non-finite bounds.
    return float(rng.uniform(-x, x)), float(rng.uniform(-y, y))


def local_axis(entity, axis):
    """World direction of a body's local axis (0 = x, 1 = y, 2 = z)."""
    rotation = entity["rotation"]
    return tuple(rotation[i][axis] for i in range(3))


def speed(entity):
    return sum(v * v for v in entity["velocity"]) ** 0.5


def hand_force(entity):
    """Largest contact force any hand finger presses on ``entity`` with (contact sensor, N)."""
    arm_forces = entity.get("arm_contact_force_n")
    if not arm_forces:
        return 0.0
    peak = 0.0
    for forces in arm_forces.values():
        if not isinstance(forces, dict):
            continue
        if (
            forces.get("hand_total_n") == 0.0
            and forces.get("thumb_n", 0.0) == 0.0
            and forces.get("opposing_finger_n", 0.0) == 0.0
        ):
            continue
        t_n = float(forces.get("thumb_n", 0.0))
        o_n = float(forces.get("opposing_finger_n", 0.0))
        if t_n > peak:
            peak = t_n
        if o_n > peak:
            peak = o_n
        per_link = forces.get("finger_forces_n")
        if per_link:
            for v in per_link.values():
                fv = float(v)
                if fv > peak:
                    peak = fv
    return peak


def held(entity, threshold_n=0.5):
    """True while a hand still presses on ``entity`` (contact sensor forces per arm)."""
    return hand_force(entity) > threshold_n


def positive(config, name, allow_none=False):
    value = config.get(name)
    if value is None and allow_none:
        return
    try:
        as_float(value, name, positive=True)
    except ValueError:
        raise ValueError(f"{name} must be positive and finite") from None


class DexterousTask(BaseTask):
    """Configured entities, task-chosen initial poses and a latched terminal result.

    Subclasses implement ``sample``, ``judge`` and optionally ``initial_pose`` and
    ``reset_visuals``; ``judge`` runs only until a success or failure is latched.
    """

    def __init__(self, config):
        self.config = config
        self._required_dwell_s = (
            float(config.required_dwell_s) if "required_dwell_s" in config else None
        )
        self._lost_height_m = float(config.lost_height_m) if "lost_height_m" in config else None
        self._sample_initial_episode()

    def sample_episode(self, seed):
        self.begin_episode(seed)
        self.sampled = {"seed": seed}
        self.terminal, self.since = None, None
        self.sample()

    def sample(self):
        pass

    def build_scene(self, builder):
        for entity in configured_entities(self.task_id, self.config.entities):
            builder.add(entity)

    def initial_pose(self, name, spec):
        return spec.position, spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))

    def reset(self, context, rng):
        self.terminal, self.since = None, None
        self.reset_progress()
        for name, spec in context.entity_specs.items():
            if spec.role in {"movable", "movable_container", "mechanism"}:
                context.set_initial_pose(name, *self.initial_pose(name, spec))
        for command in self.reset_visuals():
            context.get(command.entity_id).apply_visual(command)

    def reset_progress(self):
        pass

    def reset_visuals(self):
        return ()

    def finish(self, status, reason, metrics=None, score=0):
        self.terminal = TaskResult(status, reason, dict(metrics or {}), score=score)
        return self.terminal

    def dwell_done(self, ready, now):
        """Track how long ``ready`` has held; True once it reaches ``required_dwell_s``."""
        self.since = (now if self.since is None else self.since) if ready else None
        if not ready:
            return False
        dwell = getattr(self, "_required_dwell_s", None)
        if dwell is None:
            dwell = float(self.config.required_dwell_s)
            self._required_dwell_s = dwell
        # Sim times are step counts over physics_hz; their difference can round a hair below the dwell.
        return now - self.since >= dwell - 1e-9

    def hold(self, ready, now, reason, metrics=None):
        """Succeed once ``ready`` has held for ``required_dwell_s``."""
        if self.dwell_done(ready, now):
            return self.finish(TaskStatus.SUCCESS, reason, metrics)
        return TaskResult(TaskStatus.RUNNING, metrics=dict(metrics or {}))

    def lost(self, state, ids):
        floor = getattr(self, "_lost_height_m", None)
        if floor is None:
            floor = float(self.config.lost_height_m)
            self._lost_height_m = floor
        entities = state["entities"]
        return next((name for name in ids if entities[name]["position"][2] < floor), None)

    def timed_out(self, state):
        limit = self.config.get("time_limit_s")
        return limit is not None and state["sim_time_s"] >= limit

    def evaluate(self, state):
        if self.terminal is not None:
            return self.terminal
        return self.judge(state)

    def judge(self, state):
        raise NotImplementedError
