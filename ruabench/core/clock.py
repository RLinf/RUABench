"""Wall-clock pacing and extensible difficulty metadata for RUABench episodes."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from itertools import zip_longest
from typing import Any

import numpy as np

DIFFICULTY_SCHEMA = "ruabench.difficulty.v1"
DEFAULT_TIME_SCALE = 1.0

DIFFICULTY_PRESETS: dict[str, tuple[str, float]] = {
    "offline": ("offline", 1.0),
    "low": ("realtime", 0.125),
    "medium": ("realtime", 0.25),
    "realtime": ("realtime", 1.0),
}
DIFFICULTY_PRESET_ALIASES: dict[str, str] = {}
DIFFICULTY_CHOICES: tuple[str, ...] = (
    "offline",
    "low",
    "medium",
    "realtime",
    "custom",
)


def normalize_difficulty_preset(value: Any) -> str | None:
    """Normalize a difficulty preset name or alias, returning None when unset."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(
            "runtime.difficulty must be one of offline, low, medium, realtime, or custom"
        )
    key = value.strip().lower()
    canonical = DIFFICULTY_PRESET_ALIASES.get(key, key)
    if canonical in DIFFICULTY_PRESETS or canonical == "custom":
        return canonical
    raise ValueError(
        f"unknown difficulty preset {value!r}; choose from offline, low, medium, realtime, or custom"
    )


def validate_time_scale(value: Any, *, mode: str = "realtime") -> float:
    """Validate a pacing rate in (0, 1] and enforce the offline clock rate."""
    if mode not in {"offline", "realtime"}:
        raise ValueError("runtime.mode must be offline or realtime")
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(value)
        or value <= 0
        or value > 1
    ):
        raise ValueError("runtime.time_scale must be finite and in (0, 1]")
    scale = float(value)
    if mode == "offline" and abs(scale - 1.0) > 1e-12:
        raise ValueError("runtime.time_scale != 1.0 is only valid in realtime mode")
    return scale


def infer_difficulty_preset(*, mode: str, time_scale: float = DEFAULT_TIME_SCALE) -> str:
    """Map resolved (mode, time_scale) to its canonical preset name or 'custom'."""
    scale = validate_time_scale(time_scale, mode=mode)
    if mode == "offline":
        return "offline"
    for name, (preset_mode, preset_scale) in DIFFICULTY_PRESETS.items():
        if preset_mode == "realtime" and math.isclose(
            scale, preset_scale, rel_tol=1e-6, abs_tol=1e-9
        ):
            return name
    return "custom"


def resolve_difficulty_settings(
    *,
    difficulty: Any = None,
    mode: Any = None,
    time_scale: Any = None,
    default_mode: str = "offline",
) -> tuple[str, float, str]:
    """Resolve and validate (difficulty, mode, time_scale) within a single config layer."""
    canonical = normalize_difficulty_preset(difficulty)
    if canonical is None:
        resolved_mode = default_mode if mode is None else str(mode)
        resolved_scale = validate_time_scale(
            DEFAULT_TIME_SCALE if time_scale is None else time_scale,
            mode=resolved_mode,
        )
        return (
            resolved_mode,
            resolved_scale,
            infer_difficulty_preset(mode=resolved_mode, time_scale=resolved_scale),
        )
    if canonical == "custom":
        if mode is not None and str(mode) != "realtime":
            raise ValueError("runtime.difficulty='custom' is only valid in realtime mode")
        if time_scale is None:
            raise ValueError(
                "runtime.difficulty='custom' requires an explicit time_scale greater than zero"
            )
        resolved_scale = validate_time_scale(time_scale, mode="realtime")
        return "realtime", resolved_scale, "custom"

    preset_mode, preset_scale = DIFFICULTY_PRESETS[canonical]
    if mode is not None and str(mode) != preset_mode:
        raise ValueError(
            f"runtime.difficulty={canonical!r} requires mode={preset_mode!r}, got {mode!r}"
        )
    if time_scale is not None:
        validated = validate_time_scale(time_scale, mode=preset_mode)
        if abs(validated - preset_scale) > 1e-9:
            raise ValueError(
                f"runtime.difficulty={canonical!r} fixes time_scale={preset_scale:g}; "
                "use difficulty='custom' for a custom time_scale"
            )
    return preset_mode, preset_scale, canonical


def resolve_difficulty_layers(
    layers: Sequence[Mapping[str, Any]],
) -> tuple[str, float, str]:
    """Resolve (mode, time_scale, preset) across layered runtime configs (base -> YAML -> CLI)."""
    mode = "offline"
    time_scale = DEFAULT_TIME_SCALE
    preset: str | None = None
    custom_needs_scale = False

    for layer in layers:
        if not layer:
            continue
        has_diff = "difficulty" in layer and layer["difficulty"] is not None
        has_mode = "mode" in layer and layer["mode"] is not None
        has_scale = "time_scale" in layer and layer["time_scale"] is not None
        if not (has_diff or has_mode or has_scale):
            continue

        if has_diff:
            canonical = normalize_difficulty_preset(layer["difficulty"])
            if canonical == "custom":
                if has_mode and str(layer["mode"]) != "realtime":
                    raise ValueError("runtime.difficulty='custom' is only valid in realtime mode")
                mode = "realtime"
                preset = "custom"
                if has_scale:
                    time_scale = validate_time_scale(layer["time_scale"], mode="realtime")
                    custom_needs_scale = False
                else:
                    custom_needs_scale = True
            else:
                mode, time_scale, preset = resolve_difficulty_settings(
                    difficulty=canonical,
                    mode=layer["mode"] if has_mode else None,
                    time_scale=layer["time_scale"] if has_scale else None,
                )
                custom_needs_scale = False
            continue

        next_mode = str(layer["mode"]) if has_mode else mode
        if has_scale:
            next_scale = validate_time_scale(layer["time_scale"], mode=next_mode)
            custom_needs_scale = False
        elif has_mode and next_mode == "offline" and mode != "offline":
            next_scale = DEFAULT_TIME_SCALE
            custom_needs_scale = False
        else:
            next_scale = validate_time_scale(time_scale, mode=next_mode)
        mode, time_scale = next_mode, next_scale
        if preset != "custom" or mode == "offline":
            preset = infer_difficulty_preset(mode=mode, time_scale=time_scale)

    if custom_needs_scale:
        raise ValueError(
            "runtime.difficulty='custom' requires an explicit time_scale greater than zero"
        )
    resolved_scale = validate_time_scale(time_scale, mode=mode)
    resolved_preset = (
        preset
        if preset is not None
        else infer_difficulty_preset(mode=mode, time_scale=resolved_scale)
    )
    return mode, resolved_scale, resolved_preset


def difficulty_metadata(
    *,
    mode: str,
    time_scale: float = DEFAULT_TIME_SCALE,
    preset: str | None = None,
) -> dict[str, Any]:
    """Build the forward-compatible difficulty projection for reports and metadata."""
    scale = validate_time_scale(time_scale, mode=mode)
    canonical = normalize_difficulty_preset(preset)
    if canonical is None:
        resolved_preset = infer_difficulty_preset(mode=mode, time_scale=scale)
    elif canonical == "custom":
        if mode != "realtime":
            raise ValueError("runtime.difficulty='custom' is only valid in realtime mode")
        resolved_preset = "custom"
    else:
        preset_mode, preset_scale = DIFFICULTY_PRESETS[canonical]
        if mode != preset_mode or abs(scale - preset_scale) > 1e-9:
            raise ValueError(
                f"difficulty preset {canonical!r} does not match mode={mode!r}, time_scale={scale:g}"
            )
        resolved_preset = canonical
    return {
        "schema": DIFFICULTY_SCHEMA,
        "preset": resolved_preset,
        "timing_mode": str(mode),
        "time_scale": None if mode == "offline" else scale,
    }


def action_chunk_duration_s(payload: dict, *, control_hz: float | None = None) -> float:
    """Estimate requested motion time; synchronized arms start each frame together."""

    def durations(chunk):
        actions = chunk.get("actions") if isinstance(chunk, dict) else None
        if not isinstance(actions, (list, tuple)):
            return
        for action in actions:
            value = (
                action.get("duration_s")
                if isinstance(action, dict)
                else getattr(action, "duration_s", None)
            )
            if (
                not isinstance(value, (bool, np.bool_))
                and isinstance(value, (int, float, np.integer, np.floating))
                and math.isfinite(value)
                and value > 0
            ):
                yield float(value)
            else:
                yield 0.0

    arms = payload.get("arms")
    chunks = arms.values() if isinstance(arms, dict) else (payload,)
    frames = zip_longest(*(durations(chunk) for chunk in chunks), fillvalue=0.0)
    lengths = (max(frame) for frame in frames)
    if not control_hz:
        return sum(lengths, 0.0)
    # New targets only start on control ticks. Match MotionExecutor's completion
    # tolerance and conservatively budget a whole tick for the last frame.
    ticks = sum(max(1, math.ceil((d - 1e-12) * control_hz)) for d in lengths if d > 0)
    return float(ticks / control_hz)


def scale_wall_timeout(
    base_timeout_s: float,
    time_scale: float | None,
    *,
    sim_duration_s: float = 0.0,
    margin_s: float = 30.0,
) -> float:
    """Ensure a wall-clock timeout covers sim_duration_s paced at time_scale."""
    sim_s = float(sim_duration_s) if math.isfinite(sim_duration_s) and sim_duration_s > 0 else 0.0
    if sim_s <= 0.0:
        return float(base_timeout_s)
    scale = 1.0 if time_scale is None else float(time_scale)
    return max(float(base_timeout_s), sim_s / scale + float(margin_s))


class SimulationClock:
    """Single source of truth for realtime pacing, lag checks, and RTF metrics."""

    def __init__(
        self,
        *,
        mode: str = "realtime",
        time_scale: float = DEFAULT_TIME_SCALE,
        preset: str | None = None,
        clock=None,
    ):
        self.mode = str(mode)
        self.time_scale = validate_time_scale(time_scale, mode=self.mode)
        self.preset = difficulty_metadata(
            mode=self.mode, time_scale=self.time_scale, preset=preset
        )["preset"]
        self._clock = clock if clock is not None else lambda: time.monotonic()
        self.epoch: float | None = None

    @property
    def offline(self) -> bool:
        return self.mode == "offline"

    @property
    def target_rtf(self) -> float | None:
        return None if self.offline else self.time_scale

    def start(self, now_wall_s: float | None = None) -> float:
        self.epoch = self._clock() if now_wall_s is None else float(now_wall_s)
        return self.epoch

    def wall_duration_for(self, sim_time_s: float) -> float:
        return sim_time_s / self.time_scale

    def deadline_for(self, sim_time_s: float) -> float:
        if self.epoch is None:
            raise RuntimeError("simulation clock has not started")
        return self.epoch + sim_time_s / self.time_scale

    def lag_s(self, sim_time_s: float, *, now_wall_s: float | None = None) -> float:
        if self.epoch is None:
            return 0.0
        now = self._clock() if now_wall_s is None else float(now_wall_s)
        return now - self.deadline_for(sim_time_s)

    def elapsed_wall_s(self, *, now_wall_s: float | None = None) -> float:
        if self.epoch is None:
            return 0.0
        now = self._clock() if now_wall_s is None else float(now_wall_s)
        return now - self.epoch

    def shift_epoch(self, delta_wall_s: float) -> None:
        if self.epoch is not None:
            self.epoch += delta_wall_s

    def rebase_after_reset(
        self,
        *,
        had_active: bool,
        reset_wall_s: float,
        sim_time_s: float,
        now_wall_s: float | None = None,
    ) -> None:
        if self.epoch is None:
            return
        if had_active:
            self.epoch += reset_wall_s
        else:
            now = self._clock() if now_wall_s is None else float(now_wall_s)
            self.epoch = now - self.wall_duration_for(sim_time_s)

    def rtf(self, sim_time_s: float, wall_time_s: float) -> float:
        return sim_time_s / wall_time_s if wall_time_s else 0.0

    def pace_ratio(self, sim_time_s: float, wall_time_s: float) -> float | None:
        """Achieved RTF divided by target_rtf (~1.0 when pacing stays on schedule)."""
        if self.offline or not wall_time_s:
            return None
        return self.rtf(sim_time_s, wall_time_s) / self.time_scale

    def image_age_budget_s(
        self, max_lag_s: float, max_image_age_s: float | None = None, *, max_scaled_s: float = 30.0
    ) -> float:
        """Wall-clock budget for pending render snapshots.

        Explicit ``max_image_age_s`` is honored verbatim. Otherwise, realtime runs
        preserve the ``max_lag_s`` freshness bound in simulation seconds
        (``max_lag_s / time_scale``, capped at ``max_scaled_s``) so slower tiers do
        not falsely abort on brief host/GPU stalls (e.g. concurrent worker teardown)
        whose duration is negligible in simulation time.
        """
        if max_image_age_s is not None:
            return float(max_image_age_s)
        base = float(max_lag_s)
        if self.offline:
            return base
        return max(base, min(base / self.time_scale, float(max_scaled_s)))

    def difficulty(self) -> dict[str, Any]:
        return difficulty_metadata(mode=self.mode, time_scale=self.time_scale, preset=self.preset)


class RealtimeOverrun(RuntimeError):
    def __init__(self, reason, value_s, limit_s):
        self.reason = reason
        super().__init__(f"{reason}: {value_s:.3f}s exceeded limit {limit_s:.3f}s")
