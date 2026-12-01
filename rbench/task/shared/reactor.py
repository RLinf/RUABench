"""Scientific process clocks, device queues and shared task grading."""

from collections import deque
from dataclasses import dataclass

import numpy as np

from rbench.task.base import TaskResult, TaskStatus
from rbench.task.shared.process import ProcessTask

# PC-Gym model metadata; MIT license in PC_GYM_LICENSE.
# Copyright belongs to the upstream PC-Gym authors.
__all__ = ["BaseModel", "Process", "ScientificModel", "ScientificTask"]


@dataclass(frozen=False, kw_only=True)
class BaseModel:
    int_method: str = "numpy"

    def info(self) -> dict:
        info = {
            "parameters": self.__dict__.copy(),
            "states": self.states,
            "inputs": self.inputs,
            "disturbances": self.disturbances,
            "uncertainties": list(self.uncertainties.keys()) if self.uncertainties else [],
        }
        info["parameters"].pop("int_method", None)
        return info


class Process:
    @property
    def time(self) -> float:
        return round(self.tick * self.config.dt, 10)

    @property
    def done(self) -> bool:
        return self.failure is not None or self.time >= self.horizon - 1e-09

    def _record(self) -> None:
        self.history.append(
            {
                "time_s": self.time,
                "state": self.state.tolist(),
                "observation": self.observe(),
                "command": self.command.tolist(),
                "actuator": self.actuator.tolist(),
            }
        )

    def _reset_clock(self):
        self.tick = 0
        self.queue = []
        self.next_id = 0
        self.events = []
        self.history = []
        self.samples = deque()

    def _apply_controls(self):
        while self.queue and self.queue[0][0]["scheduled_s"] <= self.time + 1e-09:
            event, self.command = self.queue.pop(0)
            event["applied_s"] = self.time
        dt = self.config.dt
        self.actuator += np.clip(self.command - self.actuator, -self.slew * dt, self.slew * dt)
        return dt

    def _integrate(self, x, dt):
        k1 = self._rhs(x)
        k2 = self._rhs(x + dt * k1 / 2)
        k3 = self._rhs(x + dt * k2 / 2)
        k4 = self._rhs(x + dt * k3)
        return x + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

    def _publish_sample(self):
        self.tick += 1
        self.samples.append((self.time + self.config.sensor_delay, self.time, self.state.copy()))
        while self.samples and self.samples[0][0] <= self.time + 1e-09:
            _, self._sample_time, self._sample = self.samples.popleft()
        self._record()


class ScientificModel:
    time_scale = 0.5

    def __init__(self, kind, process):
        self.kind, self.time, self.process = (kind, 0.0, process)
        self.selected, self.photo_light, self.photo_feed = (-1, 150.0, 0.0)
        self.button_events = []

    def advance(self, dt, sample):
        for index in sample["presses"] if not self.process.done else ():
            self.selected = index
            action = self.button_action(index)
            command_id = self.process.submit(action, self.process.time)
            self.button_events.append(
                dict(
                    button=index,
                    robot_time_s=self.time,
                    science_time_s=self.process.time,
                    command_id=command_id,
                )
            )
        self._advance_time(dt)

    def observe(self):
        return dict(
            kind=self.kind,
            robot_time_s=self.time,
            science=self.process.observe(),
            actual_state=self.process.state.tolist(),
            result=self.process.result(),
            selected_cooling=self.selected,
            photo_light=self.photo_light,
            photo_feed=self.photo_feed,
            press_count=len(self.button_events),
            button_events=list(self.button_events),
            device_events=[dict(e) for e in self.process.events],
        )

    def _advance_time(self, dt):
        self.time += dt
        while (
            not self.process.done
            and self.process.time + self.process.config.dt <= self.time * self.time_scale + 1e-09
        ):
            self.process.advance()


class ScientificTask(ProcessTask):
    config_fields = frozenset(
        (
            "button_ids",
            "destination_ids",
            "entities",
            "lid_id",
            "parking_id",
            "pickup_jitter_m",
            "process_kind",
            "process_rate",
            "required_dwell_s",
            "source_ids",
            "timeout_s",
            "variant",
            "visual_hz",
            "work_ids",
        )
    )

    def expected_button_count(self):
        return 3

    def validate_config(self):
        super().validate_config()
        count = self.expected_button_count()
        if len(self.config.button_ids) != count or self.config.work_ids or self.config.variant != 1:
            raise ValueError(
                f"scientific console requires {count} buttons and no carried samples (variant 1)"
            )

    def evaluate(self, state):
        result = self.model.process.result()
        if result["finished"]:
            if result["success"] and self.model.button_events:
                return TaskResult(TaskStatus.SUCCESS, "scientific_quality")
            return TaskResult(TaskStatus.FAILURE, result["failure"] or "process_quality_failure")
        return TaskResult(TaskStatus.RUNNING)
