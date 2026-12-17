"""Select scoring windows once per rollout, independently of evaluation frequency."""

DEFAULT_BATCH_MODE = "auto"

# These tasks consistently cost more to batch in paired 20 Hz runs.
UNBATCHED_TASKS = frozenset(
    {
        "B-KIT-COMPLETE-01",
        "B-MATCH-LAMP-01",
        "B-ORDER-KIT-01",
        "B-TRAY-BALL-01",
        "C-EXTRACT-TITRATE",
        "C-PICKLE-IRON-OXYGEN",
        "DX-EGG-01",
        "W-U01",
        "W-U17",
    }
)


def batch_enabled(task_id: str | None, mode: str = "auto") -> bool:
    """Keep legacy 0/1 overrides and fall back to per-step events without a task ID."""
    mode = mode.strip().lower()
    if mode == "auto":
        return bool(task_id) and task_id not in UNBATCHED_TASKS
    if mode in {"on", "1"}:
        return True
    if mode in {"off", "0", ""}:
        return False
    raise ValueError("RUABENCH_SCORING_BATCH must be auto, on, off, 1 or 0")
