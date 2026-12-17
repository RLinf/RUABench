"""Bounded 2D regions in meters."""

from dataclasses import dataclass

from .config import as_float, as_range, as_vec2


@dataclass(frozen=True)
class Region2D:
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def __post_init__(self):
        for axis in ("x", "y"):
            lo_key, hi_key = f"{axis}_min", f"{axis}_max"
            lo, hi = as_range((getattr(self, lo_key), getattr(self, hi_key)), axis)
            object.__setattr__(self, lo_key, lo)
            object.__setattr__(self, hi_key, hi)

    def inset(self, margin) -> "Region2D":
        gap = as_float(margin, "margin", non_negative=True)
        return Region2D(self.x_min + gap, self.x_max - gap, self.y_min + gap, self.y_max - gap)

    def contains_points(self, pts) -> bool:
        for point in pts:
            x, y = as_vec2(point, "point")
            if not (self.x_min <= x <= self.x_max and self.y_min <= y <= self.y_max):
                return False
        return True

    def sample_xy(self, rng) -> tuple[float, float]:
        return float(rng.uniform(self.x_min, self.x_max)), float(
            rng.uniform(self.y_min, self.y_max)
        )
