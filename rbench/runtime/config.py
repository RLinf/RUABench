"""Run frequencies and wall-clock validity rules."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite


class RunMode(StrEnum):
    OFFLINE = "offline"
    REALTIME = "realtime"


def offline_vla(mode, factory):
    """Only the native GR00T worker opts into synchronous offline chunks."""
    return mode == RunMode.OFFLINE and factory == "policy.gr00t.client:create"


def validate_vla_mode(mode, factory, *, camera_enabled):
    # All factories use the shared interactive lifecycle in owner run().
    if mode not in (RunMode.REALTIME, RunMode.OFFLINE):
        raise ValueError("VLA requires offline or realtime mode")
    if not camera_enabled:
        raise ValueError("VLA requires an enabled camera")


@dataclass(frozen=True)
class RunConfig:
    physics_hz: int = 200
    control_hz: int = 20
    camera_hz: int = 20
    max_lag_s: float = 0.25
    max_sim_time_s: float = 30.0
    mode: RunMode = RunMode.OFFLINE
    time_scale: float = 1.0
    difficulty: str | None = None
    max_env_steps: int | None = None
    finish_expert_after_success: bool = False
    initial_settle_s: float = 1.0
    realtime_overrun_grace_s: float = 0.25

    def __post_init__(self) -> None:
        if type(self.finish_expert_after_success) is not bool:
            raise ValueError("finish_expert_after_success must be boolean")
        if type(self.physics_hz) is not int or self.physics_hz <= 0:
            raise ValueError("physics_hz must be a positive integer")
        from rbench.runtime.clock import difficulty_metadata, validate_time_scale
        from rbench.runtime.settling import settling_steps

        scale = validate_time_scale(self.time_scale, mode=str(self.mode))
        object.__setattr__(self, "time_scale", scale)
        if self.difficulty is not None:
            meta = difficulty_metadata(
                mode=str(self.mode), time_scale=scale, preset=self.difficulty
            )
            object.__setattr__(self, "difficulty", meta["preset"])
        settling_steps(self.initial_settle_s, self.physics_dt)
        steps = self.max_env_steps
        if steps is None:
            steps = round(self.max_sim_time_s * self.physics_hz)
        if type(steps) is not int or steps < 1:
            raise ValueError("max_env_steps must be a positive integer")
        object.__setattr__(self, "max_env_steps", steps)
        object.__setattr__(self, "max_sim_time_s", steps / self.physics_hz)
        if min(self.physics_hz, self.control_hz, self.camera_hz) <= 0:
            raise ValueError("frequencies must be positive")
        if self.physics_hz % self.control_hz or self.physics_hz % self.camera_hz:
            raise ValueError("control and camera frequencies must divide physics_hz")
        if not isfinite(self.realtime_overrun_grace_s) or self.realtime_overrun_grace_s < 0:
            raise ValueError("realtime_overrun_grace_s must be nonnegative and finite")
        if self.max_lag_s <= 0 or self.max_sim_time_s <= 0:
            raise ValueError("time limits must be positive")

    @property
    def physics_dt(self) -> float:
        return 1.0 / self.physics_hz

    @property
    def control_steps(self) -> int:
        return self.physics_hz // self.control_hz

    @property
    def camera_steps(self) -> int:
        return self.physics_hz // self.camera_hz

    @classmethod
    def from_config(cls, config, world) -> RunConfig:
        return cls(
            physics_hz=world.simulation.physics_hz,
            initial_settle_s=world.simulation.get("initial_settle_s", 1.0),
            camera_hz=world.camera.frequency_hz,
            control_hz=config.control_hz,
            max_lag_s=config.max_lag_s,
            realtime_overrun_grace_s=config.get("realtime_overrun_grace_s", 0.25),
            max_sim_time_s=config.max_sim_time_s,
            max_env_steps=config.get("max_env_steps"),
            mode=RunMode(config.mode),
            time_scale=config.get("time_scale", 1.0),
            difficulty=config.get("difficulty"),
            finish_expert_after_success=config.get("finish_expert_after_success", False),
        )


def resolve_step_budget(layers, physics_hz):
    """Last explicit budget wins; seconds remain accepted for older configs."""
    steps = None
    if type(physics_hz) is not int or physics_hz <= 0:
        raise ValueError("physics_hz must be a positive integer")
    for layer in layers:
        count, seconds = layer.get("max_env_steps"), layer.get("max_sim_time_s")
        if count is not None:
            if type(count) is not int or count <= 0:
                raise ValueError("max_env_steps must be a positive integer")
            if seconds is not None and (
                type(seconds) not in (int, float)
                or not isfinite(seconds)
                or abs(seconds * physics_hz - count) > 1e-6
            ):
                raise ValueError("conflicting max_env_steps and max_sim_time_s")
            steps = count
        elif seconds is not None:
            if type(seconds) not in (int, float) or not isfinite(seconds) or seconds <= 0:
                raise ValueError("max_sim_time_s must be positive and finite")
            steps = round(seconds * physics_hz)
    if steps is None or steps < 1:
        raise ValueError("episode budget must cover at least one environment step")
    return steps
