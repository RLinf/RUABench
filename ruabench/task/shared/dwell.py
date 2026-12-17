"""Continuous holds measured in simulation seconds, independent of evaluation rate."""


def duration_reached(elapsed_s, required_s):
    """Include the exact simulation tick despite roundoff in timestamp subtraction."""
    return elapsed_s >= required_s - 1e-9


def continuous_hold(since, now_s, ready, required_s):
    """Return the updated start time and whether the uninterrupted hold is complete."""
    if not ready:
        return None, False
    if since is None or now_s < since:
        since = now_s
    return since, duration_reached(now_s - since, required_s)
