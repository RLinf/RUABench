"""Wall-clock area under cumulative, native-weighted task progress."""

import hashlib
import json
import math
from dataclasses import dataclass, field

import numpy as np

SCHEMA = "ruabench.anytime-progress.v1"


@dataclass
class ProgressTrace:
    events: list = field(default_factory=list)
    _keys: tuple | None = None
    _previous: tuple | None = None

    def observe(self, result, wall_s, sim_s, weights):
        # Native evaluation owns scoring. Only copy a sample when the score state changes.
        if self._keys is None:
            self._keys = tuple((name, "score_" + name) for name in (weights or {}))
        values = tuple(result.metrics.get(key) for _, key in self._keys)
        state = (result.status, result.score, values)
        if state != self._previous:
            self._previous = state
            self.events.append(
                dict(
                    wall_s=wall_s,
                    sim_s=sim_s,
                    native_status=str(result.status),
                    native_score=result.score,
                    points={
                        name: value
                        for (name, _), value in zip(self._keys, values)
                        if value is not None
                    },
                )
            )


def _finite(value):
    return (
        not isinstance(value, (bool, np.bool_))
        and isinstance(value, (int, float, np.integer, np.floating))
        and math.isfinite(value)
    )


def wall_horizon(budget, scale):
    seconds = budget["max_sim_time_s"]
    if not _finite(seconds) or seconds <= 0 or not _finite(scale) or scale <= 0:
        raise ValueError("invalid AT-Score horizon or time scale")
    return seconds / scale


def calculate(events, weights, horizon, verdict):
    """Integrate a right-continuous step curve, initially zero, up to the fixed horizon."""
    if not _finite(horizon) or horizon <= 0:
        raise ValueError("invalid AT-Score wall horizon")
    peaks = {}
    height = 0.0
    wall = sim = 0.0
    curve = []
    increments = []
    for event in events:
        t, s = event["wall_s"], event["sim_s"]
        score, status, points = event["native_score"], event["native_status"], event["points"]
        if (
            not _finite(t)
            or t < wall
            or not _finite(s)
            or s < sim
            or isinstance(score, (bool, np.bool_))
            or not isinstance(score, (int, np.integer))
            or not 0 <= score <= 100
            or status not in {"success", "running", "failure"}
            or (score == 100) != (status == "success")
            or any(
                k not in weights or not _finite(v) or not 0 <= v <= weights[k]
                for k, v in points.items()
            )
        ):
            raise ValueError("invalid AT-Score native observation")
        wall, sim = t, s
        # A native settlement may void displayed points. It cannot grant new milestones.
        if sum(points.values()) <= score:
            for name, value in points.items():
                peaks[name] = max(peaks.get(name, 0), value)
        # 99 is the largest legal non-success score in the native integer rubric.
        new_height = (
            100.0
            if status == "success"
            else max(height, float(score), min(99.0, float(sum(peaks.values()))))
        )
        curve.append(dict(event, progress=new_height))
        increments.append((new_height - height) * max(0, horizon - t))
        height = new_height
    measured = verdict is not None and bool(curve)
    area = math.fsum(increments) if measured else None
    return dict(
        schema=SCHEMA,
        t_max_wall_s=horizon,
        events=curve,
        area_wall_s=area,
        at_score=area / horizon if measured else None,
    )


def verify_progress(metrics, tier):
    trace = metrics.get("anytime_progress")
    if not isinstance(trace, dict) or trace.get("schema") not in (
        SCHEMA,
        "rbench.anytime-progress.v1",
    ):
        raise ValueError("missing or unsupported AT-Score trace")
    if metrics["execution"]["time_scale"] != tier["time_scale"]:
        raise ValueError("AT-Score time scale differs from tier")
    horizon = wall_horizon(metrics["budget"], tier["time_scale"])
    events = trace["events"]
    weights = metrics["task_score"]["weights"]
    verdict = metrics["native_verdict"]
    # Remove derived heights so replay of the raw native observations can verify them.
    raw = [{k: v for k, v in event.items() if k != "progress"} for event in events]
    expected = calculate(raw, weights, horizon, verdict)
    expected["schema"] = trace["schema"]
    if expected != trace:
        raise ValueError("AT-Score trace differs from recomputed integral or progress")
    timing = metrics["timing"]
    if (
        verdict is None
        or not events
        or events[-1]["native_score"] != metrics["task_score"]["total"]
        or events[-1]["native_status"] != metrics["native_task_status"]
        or events[-1]["points"]
        != {k: v for k, v in metrics["task_score"]["points"].items() if k in weights}
        or events[-1]["wall_s"] > timing["stop_s"]
        or events[-1]["sim_s"] > timing["terminal_sim_s"] + 1e-8
    ):
        raise ValueError("AT-Score trace differs from the native episode")
    success = next((e for e in events if e["native_status"] == "success"), None)
    if (success is not None) != verdict or (
        success
        and (
            success["wall_s"] != timing["success_s"]
            or not math.isclose(success["sim_s"], timing["success_sim_s"], abs_tol=1e-8, rel_tol=0)
        )
    ):
        raise ValueError("AT-Score success time differs from native timing")
    payload = json.dumps(trace, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()
