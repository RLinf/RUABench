"""Resolve evaluation speed names and aliases to runtime clock settings."""

from typing import Any

from ruabench.core.clock import normalize_difficulty_preset, resolve_difficulty_settings

# Canonical VLA evaluation matrix: offline + 3 online speed tiers (0.125x / 0.25x / 1.0x).
ONLINE_TIERS: tuple[str, ...] = ("low", "medium", "realtime")
VLA_TIERS: tuple[str, ...] = ("offline", *ONLINE_TIERS)
SUPPORTED_TIERS: tuple[str, ...] = ("offline", "low", "medium", "realtime")
SPEED_ALIASES: dict[str, str] = {
    "0.125x": "low",
    "0.25x": "medium",
    "1x": "realtime",
    "1.0x": "realtime",
}
TIER_TAGS: dict[str, str] = {
    "offline": "offline",
    "low": "low-0.125x",
    "medium": "medium-0.25x",
    "realtime": "realtime-1.0x",
}


def resolve_tier(value: str) -> dict[str, Any]:
    """Resolve an execution tier name/alias into canonical (difficulty, mode, time_scale, tag)."""
    normalized = SPEED_ALIASES.get(str(value).strip().lower(), value)
    canonical = normalize_difficulty_preset(normalized)
    if canonical not in SUPPORTED_TIERS:
        raise ValueError(
            f"unsupported evaluation tier {value!r}; choose from "
            "offline, low (0.125x), medium (0.25x), or realtime (1.0x)"
        )
    mode, time_scale, preset = resolve_difficulty_settings(difficulty=canonical)
    return {
        "difficulty": preset,
        "mode": mode,
        "time_scale": time_scale,
        "tag": TIER_TAGS[preset],
    }
