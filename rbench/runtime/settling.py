"""Shared reset-time contact settling, excluded from the task clock."""

from contextlib import contextmanager
from math import isfinite


def settling_steps(seconds, dt):
    if type(seconds) not in (int, float) or not isfinite(seconds) or seconds < 0:
        raise ValueError("initial_settle_s must be finite and nonnegative")
    count = round(seconds / dt)
    if abs(count * dt - seconds) > 1e-9:
        raise ValueError("initial_settle_s must cover an integer number of physics steps")
    return count


@contextmanager
def paused_conveyors(scenes):
    """Pause authored belts during initialization and restore their reset speeds."""
    from rbench.env.scene.mechanisms import Conveyor

    saved = []
    try:
        for scene in scenes:
            for device in getattr(scene, "devices", {}).values():
                if isinstance(device, Conveyor):
                    saved.append((device, device.speed_m_s))
                    device.set_speed(0.0)
        yield
    finally:
        for device, speed in saved:
            device.set_speed(speed)
