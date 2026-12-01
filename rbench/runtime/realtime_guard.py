"""Bound brief realtime overruns without changing the episode clock."""

from dataclasses import dataclass, field


class RealtimeOverrun(RuntimeError):
    def __init__(self, reason, value_s, limit_s):
        self.reason = reason
        super().__init__(f"{reason}: {value_s:.3f}s exceeded limit {limit_s:.3f}s")


@dataclass
class _TimingSignal:
    warning_s: float
    grace_s: float
    reason: str
    peak_s: float = 0.0
    started_s: float | None = None
    intervals: list[dict] = field(default_factory=list)

    @property
    def hard_s(self):
        return self.warning_s + self.grace_s

    def remaining_grace_s(self, now_s):
        if self.started_s is None:
            return float("inf")
        return max(0.0, self.started_s + self.grace_s - now_s)

    def check(self, value_s, now_s):
        self.peak_s = max(self.peak_s, value_s)
        if value_s <= self.warning_s:
            if self.started_s is not None:
                self._end(now_s, "recovered")
            return
        if self.started_s is None:
            self.started_s = now_s
            self.intervals.append({"started_s": now_s, "peak_s": value_s})
        else:
            interval = self.intervals[-1]
            interval["peak_s"] = max(interval["peak_s"], value_s)
        if value_s > self.hard_s:
            self._end(now_s, "hard_limit")
            raise RealtimeOverrun(self.reason, value_s, self.hard_s)
        if self.remaining_grace_s(now_s) <= 0:
            duration_s = now_s - self.started_s
            self._end(now_s, "sustained_overrun")
            raise RealtimeOverrun(self.reason, duration_s, self.grace_s)

    def _end(self, now_s, outcome):
        self.intervals[-1].update(duration_s=now_s - self.started_s, outcome=outcome)
        self.started_s = None

    def report(self, epoch, now_s):
        incidents = []
        for interval in self.intervals:
            entry = interval.copy()
            started_s = entry.pop("started_s")
            entry["wall_offset_s"] = max(0.0, started_s - epoch)
            if "duration_s" not in entry:
                entry.update(duration_s=max(0.0, now_s - started_s), outcome="episode_ended")
            incidents.append(entry)
        return {
            "warning_s": self.warning_s,
            "hard_s": self.hard_s,
            "peak_s": self.peak_s,
            "incidents": incidents,
        }


class RealtimeGuard:
    def __init__(self, *, lag_warning_s, image_warning_s, grace_s):
        self.clock = _TimingSignal(lag_warning_s, grace_s, "realtime_clock_overrun")
        self.image = _TimingSignal(image_warning_s, grace_s, "realtime_image_timeout")
        self.grace_s = grace_s
        self.enabled = False

    @property
    def soft_lag_s(self):
        return self.clock.warning_s

    @property
    def soft_image_s(self):
        return self.image.warning_s

    @property
    def hard_lag_s(self):
        return self.clock.hard_s

    @property
    def hard_image_s(self):
        return self.image.hard_s

    def check_lag(self, lag_s, now_s):
        if self.enabled:
            self.clock.check(lag_s, now_s)

    def check_image(self, age_s, now_s):
        if self.enabled:
            self.image.check(age_s, now_s)

    def remaining_lag_grace_s(self, now_s):
        return self.clock.remaining_grace_s(now_s)

    def remaining_image_grace_s(self, now_s):
        return self.image.remaining_grace_s(now_s)

    def exclude_setup(self, duration_s):
        # The environment advances its pacing epoch by this same untimed duration.
        for signal in (self.clock, self.image):
            for incident in signal.intervals:
                incident["started_s"] += duration_s
            if signal.started_s is not None:
                signal.started_s += duration_s

    def clear_history(self):
        for signal in (self.clock, self.image):
            signal.started_s = None
            signal.intervals.clear()
            signal.peak_s = 0.0

    def image_ready(self, frame, now_s):
        return not self.enabled or (
            self.image.started_s is None
            and frame is not None
            and now_s - frame["snapshot_s"] <= self.image.warning_s
        )

    def report(self, epoch, now_s):
        return {
            "grace_s": self.grace_s,
            "clock": self.clock.report(epoch, now_s),
            "image": self.image.report(epoch, now_s),
        }
